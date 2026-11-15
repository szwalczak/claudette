package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"llm/internal/dataset"
	"llm/internal/gpt2"
	"llm/internal/gpt2/gpt2test"
	"llm/internal/recipe"
	"llm/internal/testutil"
	"llm/internal/tokenizer"
)

// The tests of -gpt2 (D11 of tasks/10-gpt2.md).

// gpt2V is the V of the tests' GPT-2 tokenizer: the 256 bytes, the 4 merges
// of gpt2test.TokenizerFiles, aa, aaa, aaaa and aaaaa, and <|endoftext|>.
const gpt2V = 261

// gpt2Text is 1,100 lines of 10 characters, 11 chunks of 1,000 as lineText.
// Under GPT-2's split a line is the pieces "aaabcdefg" and "\n", which the
// merges make the 8 tokens aaa, b, c, d, e, f, g and "\n": 1.25 bytes a token.
var gpt2Text = strings.Repeat("aaabcdefg\n", 1100)

// withGPT2 writes the vocab.json and merges.txt of gpt2test.TokenizerFiles(v)
// into dir, under the names that cmd/fetch gives them, and returns dir.
func withGPT2(t *testing.T, dir string, v int) string {
	t.Helper()
	vocab, merges := gpt2test.TokenizerFiles(v)
	writeGPT2(t, dir, vocab, merges)
	return dir
}

// writeGPT2 writes vocab and merges into dir as GPT-2's vocab.json and
// merges.txt.
func writeGPT2(t *testing.T, dir string, vocab, merges []byte) {
	t.Helper()
	for name, data := range map[string][]byte{"gpt2-vocab": vocab, "gpt2-merges": merges} {
		if err := os.WriteFile(gpt2test.Path(dir, name), data, 0o644); err != nil {
			t.Fatal(err)
		}
	}
}

// gpt2Config is -gpt2 on corpus over the data in dir. The flags of training
// are at their zero values, which validate never reads with -gpt2.
func gpt2Config(dir, corpus string) config {
	return config{data: dir, corpus: corpus, gpt2: true}
}

// TestRunGPT2: with -gpt2 the report says the tokenizer is GPT-2's, read and not
// trained, prints its merges without counts, and the tokens of a text as GPT-2's
// merges cut them.
func TestRunGPT2(t *testing.T) {
	cfg := gpt2Config(withGPT2(t, testutil.CorpusDir(t, gpt2Text), gpt2V), "shakespeare")
	cfg.show, cfg.text = 5, "aaaaab"
	want := `shakespeare: 11000 bytes in 11 chunks of 1000 characters: train 9000 bytes, val 1000 bytes
tokenizer: GPT-2's, V = 261, 4 merges and <|endoftext|>, split gpt2
shakespeare: 1.250 bytes per token on train, 1.250 on val

the first 4 merges: id, token
   256 "aa"
   257 "aaa"
   258 "aaaa"
   259 "aaaaa"

"aaaaab": 6 bytes in 3 tokens: id, token
   256 "aa"
   257 "aaa"
    98 "b"
`
	if got := output(t, cfg); got != want {
		t.Errorf("the report:\n%s\nwant:\n%s", got, want)
	}
}

// TestGPT2EndToEnd: GPT-2's tokenizer through cmd/tokenize -gpt2 -out and
// recipe.LoadTokens, on a text and on stories (D11 of tasks/10-gpt2.md). The
// tokenizer's file is GPT-2's tokenizer as gpt2.LoadTokenizer reads it, the
// token file holds the chunks or the stories each encoded alone, a story with
// <|endoftext|> after it, and LoadTokens under GPT-2's name reads them back:
// val and test decode to the text of those of the characters, or of the
// stories, byte for byte.
func TestGPT2EndToEnd(t *testing.T) {
	stories, all := tinyStoriesDir(t, trainStories(30))
	for _, tt := range []struct {
		corpus string
		dir    string
	}{
		{"shakespeare", testutil.CorpusDir(t, gpt2Text)},
		{"tinystories", stories},
	} {
		t.Run(tt.corpus, func(t *testing.T) {
			dir := withGPT2(t, tt.dir, gpt2V)
			cfg := gpt2Config(dir, tt.corpus)
			cfg.out = filepath.Join(dir, "tokens")
			got := output(t, cfg)

			want, err := gpt2.LoadTokenizer(dir)
			if err != nil {
				t.Fatal(err)
			}
			path := filepath.Join(cfg.out, tt.corpus+"-gpt2.bpe")
			if b := readBPE(t, path); tokenizer.Hash(b) != tokenizer.Hash(want) {
				t.Errorf("%s holds another tokenizer than GPT-2's", path)
			}
			if line := fmt.Sprintf("%s: sha256 %x\n", path, tokenizer.Hash(want)); !strings.Contains(got, line) {
				t.Errorf("output lacks %q:\n%s", line, got)
			}

			c, err := recipe.LoadTokens(dir, tt.corpus, recipe.GPT2Tokens)
			if err != nil {
				t.Fatal(err)
			}
			if c.Tok.Size() != gpt2V || c.Stories != (tt.corpus == "tinystories") {
				t.Errorf("LoadTokens: V = %d, stories %v", c.Tok.Size(), c.Stories)
			}
			var segs []string
			var val, test []int
			if c.Stories {
				segs = all
				_, val, test, _ = dataset.StoryParts(tt.corpus, len(segs))
				for k := range segs {
					segs[k] += tokenizer.EndOfText
				}
			} else {
				segs = dataset.Segments(gpt2Text, dataset.Chunk)
				_, val, test = dataset.Parts(len(segs), dataset.ValFrac, dataset.TestFrac, dataset.SplitSeed)
			}
			if len(c.Starts) != len(segs) {
				t.Fatalf("the token file holds %d segments, want %d", len(c.Starts), len(segs))
			}
			for _, part := range []struct {
				name string
				pos  dataset.Ranges
				segs []int
			}{{"val", c.Split.Val, val}, {"test", c.Split.Test, test}} {
				var want strings.Builder
				for _, k := range part.segs {
					want.WriteString(segs[k])
				}
				if text, err := c.Tok.Decode(dataset.Ints(idsAt(c.IDs, part.pos))); err != nil || text != want.String() {
					t.Errorf("%s decodes to %d bytes (%v), want the %d of its segments", part.name, len(text), err, want.Len())
				}
			}
		})
	}
}

// TestParse: -gpt2 refuses each flag of training once it is given, even at its
// default value, since a value given would be ignored, and names the first in
// the flags' order. It prints its refusal alone and the flag package's errors
// with the usage, since main prints neither. Without -gpt2 the flags are read
// as they are given, and so is -gpt2 alone.
func TestParse(t *testing.T) {
	for _, tt := range []struct {
		args  []string
		want  string
		usage bool // printed with the usage
	}{
		{[]string{"-gpt2", "-vocab", "1024"}, "-vocab with -gpt2", false},
		{[]string{"-gpt2", "-split", "gpt2"}, "-split with -gpt2", false},
		{[]string{"-gpt2", "-balance=false"}, "-balance with -gpt2", false},
		{[]string{"-vocab", "2048", "-gpt2"}, "-vocab with -gpt2", false},
		{[]string{"-gpt2", "-vocab", "1024", "-split", "none"}, "-split with -gpt2", false},
		{[]string{"-gpt2", "-vocab"}, "flag needs an argument: -vocab", true},
		{[]string{"-gpt3"}, "flag provided but not defined: -gpt3", true},
	} {
		_, stderr, err := parseStderr(t, tt.args)
		if err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("parse(%q) = %v, want an error containing %q", tt.args, err, tt.want)
			continue
		}
		if line := err.Error() + "\n"; tt.usage && !(strings.HasPrefix(stderr, line) && strings.Contains(stderr, "Usage of")) ||
			!tt.usage && stderr != line {
			t.Errorf("parse(%q) printed %q; want its error, with the usage %v", tt.args, stderr, tt.usage)
		}
	}
	if _, _, err := parseStderr(t, []string{"-h"}); err != flag.ErrHelp {
		t.Errorf("parse(-h) = %v, want flag.ErrHelp", err)
	}
	cfg, _, err := parseStderr(t, []string{"-gpt2", "-corpus", "tinystories", "-out", "o", "-show", "3", "-text", "a", "-data", "d"})
	want := config{data: "d", corpus: "tinystories", gpt2: true, vocab: 1024, split: tokenizer.SplitGPT2, out: "o", show: 3, text: "a"}
	if err != nil || cfg != want {
		t.Errorf("parse with -gpt2 = %+v, %v; want %+v", cfg, err, want)
	}
	cfg, _, err = parseStderr(t, []string{"-corpus", "shakespeare,pan-tadeusz", "-balance", "-vocab", "4096", "-split", "none"})
	want = config{data: "data", corpus: "shakespeare,pan-tadeusz", balance: true, vocab: 4096, split: tokenizer.SplitNone}
	if err != nil || cfg != want {
		t.Errorf("parse without -gpt2 = %+v, %v; want %+v", cfg, err, want)
	}
}

// parseStderr is parse, with what it prints to stderr, which it reads back
// from a file.
func parseStderr(t *testing.T, args []string) (config, string, error) {
	t.Helper()
	f, err := os.Create(filepath.Join(t.TempDir(), "stderr"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	var cfg config
	var parseErr error
	func() {
		defer func(stderr *os.File) { os.Stderr = stderr }(os.Stderr)
		os.Stderr = f
		cfg, parseErr = parse(args)
	}()
	printed, err := os.ReadFile(f.Name())
	if err != nil {
		t.Fatal(err)
	}
	return cfg, string(printed), parseErr
}

// wideGPT2 returns vocab.json and merges.txt of a GPT-2 tokenizer of n merges,
// and so of n + 257 ids: the merges of the first n pairs of bytes, in the
// order of their values, spelled as gpt2test.TokenizerFiles spells the bytes.
func wideGPT2(t *testing.T, n int) (vocab, merges []byte) {
	t.Helper()
	byteIDs := tokenizer.GPT2ByteIDs()
	spell := make([]string, 256)
	ids := map[string]int{}
	for b, id := range byteIDs {
		r := rune(b)
		if id >= 188 {
			r = rune(0x100 + id - 188)
		}
		spell[b] = string(r)
		ids[spell[b]] = id
	}
	merges = []byte("#version: 0.2\n")
	for k := range n {
		a, b := spell[k/256], spell[k%256]
		merges = fmt.Appendf(merges, "%s %s\n", a, b)
		ids[a+b] = 256 + k
	}
	ids[tokenizer.EndOfText] = 256 + n
	vocab, err := json.Marshal(ids)
	if err != nil {
		t.Fatal(err)
	}
	return vocab, merges
}

// TestRunGPT2Errors: GPT-2's files missing or refused, or a tokenizer of more
// ids than a token file holds, are errors, and the corpora's errors stay what
// they are without -gpt2. A tokenizer of 65,536 ids, as many as a uint16
// holds, is not.
func TestRunGPT2Errors(t *testing.T) {
	text := testutil.CorpusDir(t, gpt2Text)
	wide, widest := testutil.CorpusDir(t, gpt2Text), testutil.CorpusDir(t, gpt2Text)
	vocab, merges := wideGPT2(t, 256*256)
	writeGPT2(t, wide, vocab, merges)
	vocab, merges = wideGPT2(t, dataset.MaxVocab-257)
	writeGPT2(t, widest, vocab, merges)
	if err := run(io.Discard, gpt2Config(widest, "shakespeare")); err != nil {
		t.Errorf("run with a GPT-2 of %d ids = %v", dataset.MaxVocab, err)
	}
	refused := withGPT2(t, testutil.CorpusDir(t, gpt2Text), gpt2V)
	if err := os.WriteFile(gpt2test.Path(refused, "gpt2-merges"), nil, 0o644); err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct {
		name    string
		cfg     config
		wantErr string
		missing bool // errors.Is(err, fs.ErrNotExist)
	}{
		{"no GPT-2", gpt2Config(text, "shakespeare"), "(run go run ./cmd/fetch gpt2-vocab gpt2-merges)", true},
		{"merges.txt refused", gpt2Config(refused, "shakespeare"), "tokenizer: ReadGPT2: merges.txt", false},
		{"more ids than a uint16 holds", gpt2Config(wide, "shakespeare"),
			"GPT-2's tokenizer has 65793 ids, but an id is a uint16, which holds at most 65536", false},
		{"texts and stories", gpt2Config(text, "shakespeare,tinystories"), "mixes texts and stories", false},
		{"a corpus twice", gpt2Config(text, "shakespeare,shakespeare"), "names a corpus twice", false},
		{"negative -show", config{data: text, corpus: "shakespeare", gpt2: true, show: -1}, "show = -1", false},
		{"a corpus not fetched", gpt2Config(withGPT2(t, t.TempDir(), gpt2V), "shakespeare"), "(run go run ./cmd/fetch)", true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			err := run(io.Discard, tt.cfg)
			if err == nil || !strings.Contains(err.Error(), tt.wantErr) || errors.Is(err, os.ErrNotExist) != tt.missing {
				t.Errorf("run = %v, want an error containing %q", err, tt.wantErr)
			}
		})
	}
}

// TestFileNameGPT2: GPT-2's files are named gpt2 in the place of the size,
// after the corpora joined as for any tokenizer.
func TestFileNameGPT2(t *testing.T) {
	for corpus, want := range map[string]string{"tinystories": "tinystories-gpt2", "shakespeare,pan-tadeusz": "shakespeare+pan-tadeusz-gpt2"} {
		if got := fileName(config{corpus: corpus, gpt2: true, vocab: 1024, split: tokenizer.SplitNone, balance: true}); got != want {
			t.Errorf("fileName(%q, -gpt2) = %q, want %q", corpus, got, want)
		}
	}
}
