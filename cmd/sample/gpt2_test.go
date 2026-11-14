package main

import (
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"llm/internal/gpt"
	"llm/internal/gpt2"
	"llm/internal/gpt2/gpt2test"
	"llm/internal/nn"
	"llm/internal/tensor"
	"llm/internal/testutil"
	"llm/internal/tokenizer"
)

// smallGPT2 is the shape of the random GPT that the tests write as GPT-2's
// files: gpt2's small, V = 300, the 256 bytes, 43 merges of a's and
// <|endoftext|> at 299.
var smallGPT2 = gpt.Config{V: 300, T: 16, D: 32, Heads: 4, L: 2}

// gpt2Dir writes a random GPT of smallGPT2's shape as GPT-2's files into a new
// directory (gpt2test), and returns the directory, and the model and the
// tokenizer that gpt2.Load reads from it.
//
// The model writes <|endoftext|> about once in 9 ids (443 of 4,000 plain draws),
// so that a few ids show a sample that ends: its row of the table, and so of
// the head, is half of LN_f's bias b. Each row of Y = g ⊙ x̂ + b has the mean b,
// with |b|² ≈ 8 at d = 32 and entries of N(0, 1/4), so the logit of
// <|endoftext|> is about 4, where the others spread with a σ of about 2.
func gpt2Dir(t *testing.T) (string, *gpt.Model, *tokenizer.BPE) {
	t.Helper()
	src := gpt2test.Random(smallGPT2, 1)
	d, eot := smallGPT2.D, smallGPT2.V-1
	for i, b := range src.Norm.Bias.W.Data {
		src.Tok.Table.W.Data[eot*d+i] = b / 2
	}
	dir := gpt2test.Of(src).Write(t)
	m, tok, err := gpt2.Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	return dir, m, tok
}

// gpt2Parsed returns the config of the flags args after -gpt2 -data dir.
func gpt2Parsed(t *testing.T, dir string, args ...string) config {
	t.Helper()
	cfg, err := parse(append([]string{"-gpt2", "-data", dir}, args...))
	if err != nil {
		t.Fatal(err)
	}
	return cfg
}

// TestRunGPT2 (D10 of tasks/10-gpt2.md): -gpt2 samples the model that gpt2.Load
// reads from -data. The first line names the file of the weights and the
// shape. A prompt is its ids as GPT-2's tokenizer encodes them, with nothing
// in front and no padding, and an empty prompt is <|endoftext|> alone. The
// sample is Generate's ids with the seed, n and sampler of the flags, and with
// -stop, the default, it ends at the first <|endoftext|>, which it counts and
// does not print. Each flag of the base changed alone changes its text, but n,
// which cuts it.
func TestRunGPT2(t *testing.T) {
	dir, m, tok := gpt2Dir(t)
	eot := uint16(smallGPT2.V - 1)
	head := fmt.Sprintf("%s: GPT-2, T = 16, d = 32, h = 4, L = 2, V = 300: %d parameters\n",
		filepath.Join(dir, "gpt2-124m.safetensors"), m.NumParams())
	plain := nn.Sampler{Temp: 1, TopP: 1}
	base := []string{"-prompt", "aaa b", "-seed", "7", "-n", "30", "-stop=false"}
	and := func(args ...string) []string { return slices.Concat(base, args) }
	var baseText string
	endings := map[bool]int{}
	for _, tt := range []struct {
		name   string
		args   []string
		s      nn.Sampler
		seed   uint64
		n      int
		stop   bool
		prompt string
		start  []uint16
	}{
		{"base", base, plain, 7, 30, false, "aaa b", []uint16{257, ' ', 'b'}},
		{"temp", and("-temp", "0.5"), nn.Sampler{Temp: 0.5, TopP: 1}, 7, 30, false, "aaa b", []uint16{257, ' ', 'b'}},
		{"topk", and("-topk", "3"), nn.Sampler{Temp: 1, TopK: 3, TopP: 1}, 7, 30, false, "aaa b", []uint16{257, ' ', 'b'}},
		{"topp", and("-topp", "0.9"), nn.Sampler{Temp: 1, TopP: 0.9}, 7, 30, false, "aaa b", []uint16{257, ' ', 'b'}},
		{"greedy", and("-temp", "0"), nn.Sampler{TopP: 1}, 7, 30, false, "aaa b", []uint16{257, ' ', 'b'}},
		{"seed", and("-seed", "8"), plain, 8, 30, false, "aaa b", []uint16{257, ' ', 'b'}},
		{"prompt", and("-prompt", `a\naa`), plain, 7, 30, false, "a\naa", []uint16{'a', '\n', 256}},
		{"empty prompt", and("-prompt", ""), plain, 7, 30, false, "", []uint16{eot}},
		{"prompt <|endoftext|>", and("-prompt", "<|endoftext|>"), plain, 7, 30, false, "<|endoftext|>",
			[]uint16{'<', '|', 'e', 'n', 'd', 'o', 'f', 't', 'e', 'x', 't', '|', '>'}},
		{"n", and("-n", "20"), plain, 7, 20, false, "aaa b", []uint16{257, ' ', 'b'}},
		{"defaults", nil, plain, 1, 400, true, "", []uint16{eot}},
		{"a setting that stops", []string{"-prompt", "aaa b", "-temp", "0.5", "-topk", "3", "-topp", "0.9", "-seed", "7"},
			nn.Sampler{Temp: 0.5, TopK: 3, TopP: 0.9}, 7, 400, true, "aaa b", []uint16{257, ' ', 'b'}},
		{"a short n", []string{"-n", "3", "-seed", "2"}, plain, 2, 3, true, "", []uint16{eot}},
		{"n = 0", []string{"-n", "0"}, plain, 1, 0, true, "", []uint16{eot}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			out := output(t, gpt2Parsed(t, dir, tt.args...))
			drawn := nn.Take(m.Generate(tensor.NewRNG(tt.seed), tt.start, &tt.s), tt.n)
			kept, ended, until := drawn, false, ""
			if tt.stop {
				until = ", to the first <|endoftext|>"
				if i := slices.Index(drawn, eot); i >= 0 {
					kept, ended = drawn[:i], true
				}
			}
			n, how := len(kept), ""
			if ended {
				n, how = n+1, ", ended by <|endoftext|>"
			}
			want := head + fmt.Sprintf("%v, seed %d, at most %d tokens by Generate%s:\n%s▸%s\n%d tokens drawn by Generate%s\n",
				&tt.s, tt.seed, tt.n, until, tt.prompt, decoded(t, tok, kept), n, how)
			if out != want {
				t.Errorf("the output\n%s\nwant\n%s", out, want)
			}
			endings[ended]++
			text, _ := parts(t, out)
			switch {
			case tt.name == "base":
				baseText = text
				if !slices.Contains(drawn, eot) {
					t.Errorf("without -stop, the 30 ids %v hold no <|endoftext|> to run past", drawn)
				}
			case tt.name == "n":
				if !strings.HasPrefix(baseText, text) || text == baseText {
					t.Errorf("a smaller n gives %q, want a part of %q", text, baseText)
				}
			case !tt.stop && text == baseText:
				t.Errorf("-%s changes nothing of the text %q", tt.name, text)
			}
		})
	}
	if endings[true] == 0 || endings[false] == 0 {
		t.Errorf("%d samples ended and %d did not; the test needs both", endings[true], endings[false])
	}
}

// TestRunGPT2Cache: with -gpt2, -cache=false draws by Sample the ids that
// Generate draws while the text fits in T: after a prompt of 3 ids, the first
// T − 3 + 1 = 14, which with -stop end at the same <|endoftext|>. Its last line
// counts all n ids that Sample drew.
func TestRunGPT2Cache(t *testing.T) {
	dir, _, _ := gpt2Dir(t)
	ended := false
	for _, seed := range []string{"1", "2", "3", "4", "5", "6", "7", "8"} {
		for _, stop := range []string{"-stop=true", "-stop=false"} {
			args := []string{"-prompt", "aaa b", "-n", "14", "-seed", seed, stop}
			text, last := parts(t, output(t, gpt2Parsed(t, dir, args...)))
			stext, slast := parts(t, output(t, gpt2Parsed(t, dir, append(args, "-cache=false")...)))
			if text != stext || !strings.HasPrefix(slast, "14 tokens drawn by Sample") || strings.Contains(last, "ended") != strings.Contains(slast, "ended") {
				t.Errorf("seed %s, %s: by Generate %q, %q; by Sample %q, %q", seed, stop, text, last, stext, slast)
			}
			ended = ended || strings.Contains(slast, "ended")
		}
	}
	if !ended {
		t.Error("no sample ended within T; the test needs one")
	}
}

// TestRunGPT2Errors: -gpt2 with -ckpt, and with -prompts, are refused before
// anything loads, here from a directory that does not exist; so are a missing
// file of GPT-2's, with the command that fetches it, and a file that
// gpt2.Load refuses, with its error, each before anything is printed. A
// failed write is run's error.
func TestRunGPT2Errors(t *testing.T) {
	missing := filepath.Join(t.TempDir(), "missing")
	for _, tt := range []struct {
		args []string
		want string
	}{
		{[]string{"-ckpt", "a.ckpt"}, "-ckpt with -gpt2"},
		{[]string{"-prompts"}, "-prompts with -gpt2"},
		{[]string{"-gpt2=false"}, "no -ckpt: want the checkpoint of a model, as cmd/train -save writes it, or -gpt2"},
	} {
		var b strings.Builder
		err := run(&b, gpt2Parsed(t, missing, tt.args...))
		if err == nil || !strings.Contains(err.Error(), tt.want) || b.Len() != 0 {
			t.Errorf("%v: run = %v, and printed %q; want an error containing %q", tt.args, err, b.String(), tt.want)
		}
	}
	if _, err := os.Stat(missing); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("a refused run made %s: %v", missing, err)
	}

	refused := gpt2test.Of(gpt2test.Random(smallGPT2, 1))
	refused.Config["n_ctx"] = 8
	for _, tt := range []struct {
		name, dir, want string
	}{
		{"no files", t.TempDir(), "gpt2-config.json: no such file or directory (run go run ./cmd/fetch gpt2-config gpt2-vocab gpt2-merges gpt2)"},
		{"a file refused", refused.Write(t), "gpt2: ReadConfig: n_ctx = 8, want 16"},
	} {
		var b strings.Builder
		err := run(&b, gpt2Parsed(t, tt.dir))
		if err == nil || !strings.Contains(err.Error(), tt.want) || b.Len() != 0 {
			t.Errorf("%s: run = %v, and printed %q; want an error containing %q", tt.name, err, b.String(), tt.want)
		}
	}

	dir, _, _ := gpt2Dir(t)
	for _, args := range [][]string{nil, {"-cache=false"}} {
		for n := range 4 {
			if err := run(&testutil.FailAfter{N: n}, gpt2Parsed(t, dir, args...)); !errors.Is(err, testutil.ErrWrite) {
				t.Errorf("%v, a write that fails after %d: run = %v", args, n, err)
			}
		}
	}
	if err := run(io.Discard, gpt2Parsed(t, dir)); err != nil {
		t.Errorf("a writer that works: %v", err)
	}
}
