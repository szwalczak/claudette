package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"llm/internal/dataset"
	"llm/internal/gpt"
	"llm/internal/recipe"
	"llm/internal/tensor"
	"llm/internal/testutil"
	"llm/internal/tokenizer"
	"llm/internal/trainer"
)

// abText is 4,000 lines "ąb", 12,000 characters in 16,000 bytes; V = 3. Its 12
// chunks of 1,000 put one in val, one in test and ten in train, as cmd/mlp's tests
// have it.
var abText = strings.Repeat("ąb\n", 4000)

// tokensV is the V of the tokenizer of tokenFiles: the 256 bytes and 2 merges.
const tokensV = 258

// tokenFiles writes what cmd/tokenize -vocab tokensV -out dir/tokens writes of
// text, a corpus "shakespeare": a tokenizer trained on the whole text and the tokens
// of its chunks, each encoded on its own.
func tokenFiles(t *testing.T, dir, text string) {
	t.Helper()
	segs := dataset.Segments(text, dataset.Chunk)
	words := tokenizer.NewWords(tokenizer.SplitGPT2)
	for _, seg := range segs {
		words.Add(seg, 1)
	}
	tok, _, err := tokenizer.TrainBPE(words, tokensV-256)
	if err != nil {
		t.Fatal(err)
	}
	ids, starts, err := tokenizer.EncodeSegments(tok, segs)
	if err != nil {
		t.Fatal(err)
	}
	var bpe, toks bytes.Buffer
	if _, err := tok.WriteTo(&bpe); err != nil {
		t.Fatal(err)
	}
	if err := dataset.WriteTokens(&toks, dataset.Tokens{V: tokensV, Tokenizer: tokenizer.Hash(tok), Starts: starts, IDs: ids}); err != nil {
		t.Fatal(err)
	}
	base := filepath.Join(dir, "tokens", fmt.Sprintf("shakespeare-%d", tokensV))
	if err := os.MkdirAll(filepath.Dir(base), 0o755); err != nil {
		t.Fatal(err)
	}
	for path, data := range map[string][]byte{base + ".bpe": bpe.Bytes(), base + ".shakespeare.tok": toks.Bytes()} {
		if err := os.WriteFile(path, data, 0o644); err != nil {
			t.Fatal(err)
		}
	}
}

// smallConfig is a small GPT on the characters of the corpus in dir, trained for 6
// steps, and a sample of 20 characters after the default prompt.
func smallConfig(dir string) config {
	r := recipe.Phase7()
	r.Vocab, r.Context, r.Emb, r.Heads, r.Layers = 0, 8, 8, 2, 1
	r.Batch, r.Steps, r.Warmup, r.Every = 4, 6, 2, 3
	return config{data: dir, recipe: r, n: 20, prompt: `\n`}
}

func output(t *testing.T, cfg config) string {
	t.Helper()
	var b strings.Builder
	if err := run(&b, cfg); err != nil {
		t.Fatalf("run(%+v): %v", cfg, err)
	}
	return b.String()
}

// TestRun: the report of a small GPT, on characters and on tokens, ends as a report
// should: val at the stride of 1, which is LossAt of the model trained as recipe.New
// trains it, and the model's sample after the prompt, with the seed + 2. The same flags
// give the same output to the byte, and another seed another.
func TestRun(t *testing.T) {
	dir := testutil.CorpusDir(t, abText)
	tokenFiles(t, dir, abText)
	for _, tt := range []struct {
		name  string
		vocab int
		unit  string
		first string // the report's first line
	}{
		{"characters", 0, "character", "shakespeare: 12000 characters in 16000 bytes, V = 3 distinct (ln V = 1.0986 nats)\n"},
		{"tokens", tokensV, "token", "shakespeare: "},
	} {
		t.Run(tt.name, func(t *testing.T) {
			cfg := smallConfig(dir)
			cfg.recipe.Vocab = tt.vocab
			out := output(t, cfg)
			if !strings.HasPrefix(out, tt.first) {
				t.Errorf("the report starts\n%.200s\nwant %q", out, tt.first)
			}
			c, err := recipe.Load(dir, cfg.recipe)
			if err != nil {
				t.Fatal(err)
			}
			x := recipe.New(cfg.recipe, c)
			log := trainer.Run(x.Model, c.IDs, x.Train, c.Split.Val, x.Opt, x.TC)
			val := x.Model.(*gpt.Model).LossAt(c.IDs, c.Split.Val, 1)
			start, err := c.Prompt("\n", 1)
			if err != nil {
				t.Fatal(err)
			}
			sample, err := c.Tok.Decode(x.Model.Sample(tensor.NewRNG(3), start, 20))
			if err != nil {
				t.Fatal(err)
			}
			last := log[len(log)-1]
			for _, want := range []string{
				fmt.Sprintf("step 6  batch %6.4f  train %.4f  val %.4f", last.Batch, last.Train, last.Val),
				fmt.Sprintf("val   loss %.4f nats", last.Val),
				fmt.Sprintf(" bits per byte (S = 4)\nval   loss %.4f nats = %.3f bits per %s = %.3f bits per byte (S = 1)\n",
					val, val/math.Ln2, tt.unit, val*c.BitsPerNat(c.Split.Val)),
			} {
				if !strings.Contains(out, want) {
					t.Errorf("no %q in\n%s", want, out)
				}
			}
			if want := fmt.Sprintf("\nsample of 20 %ss after %q, seed 3:\n%s\n", tt.unit, "\n", strings.ToValidUTF8(sample, "\uFFFD")); !strings.HasSuffix(out, want) {
				t.Errorf("the report ends\n%s\nwant\n%s", out, want)
			}
			if again := output(t, cfg); again != out {
				t.Errorf("the same flags give another report:\n%s\nand\n%s", out, again)
			}
			cfg.recipe.Seed = 2
			if other := output(t, cfg); other == out {
				t.Error("another seed gives the same report")
			}
		})
	}
}

// TestRunPrompt: \n in -prompt stands for a newline; an empty prompt starts from one
// line break, and a prompt is not padded past it, so it reads back in the report.
func TestRunPrompt(t *testing.T) {
	dir := testutil.CorpusDir(t, abText)
	cfg := smallConfig(dir)
	cfg.prompt = `ą\nb`
	if out := output(t, cfg); !strings.Contains(out, fmt.Sprintf("after %q", "ą\nb")) {
		t.Errorf("no prompt in\n%s", out)
	}
	cfg.prompt = ""
	if out := output(t, cfg); !strings.Contains(out, `after ""`) {
		t.Errorf("no empty prompt in\n%s", out)
	}
}

// TestRunFiles: -csv is the log of recipe.New's run, to the byte, which is what the
// same recipe gives twice (Args round-trips in TestRecipeArgs); and -svg writes a chart.
func TestRunFiles(t *testing.T) {
	dir := testutil.CorpusDir(t, abText)
	out := t.TempDir()
	cfg := smallConfig(dir)
	cfg.csv, cfg.svg = filepath.Join(out, "loss.csv"), filepath.Join(out, "loss.svg")
	if err := run(io.Discard, cfg); err != nil {
		t.Fatal(err)
	}
	c, err := recipe.Load(dir, cfg.recipe)
	if err != nil {
		t.Fatal(err)
	}
	x := recipe.New(cfg.recipe, c)
	var want bytes.Buffer
	if err := trainer.WriteCSV(&want, trainer.Run(x.Model, c.IDs, x.Train, c.Split.Val, x.Opt, x.TC)); err != nil {
		t.Fatal(err)
	}
	if got, err := os.ReadFile(cfg.csv); err != nil || !bytes.Equal(got, want.Bytes()) {
		t.Errorf("the CSV is\n%s (%v)\nwant\n%s", got, err, want.Bytes())
	}
	if got, err := os.ReadFile(cfg.svg); err != nil || !bytes.Contains(got, []byte("<svg")) || !bytes.Contains(got, []byte("GPT on shakespeare")) {
		t.Errorf("the chart: %.100s (%v)", got, err)
	}
}

// TestRecipeFlags: the flags of cmd/train that fix a run are the JSON keys of a recipe
// that a GPT reads: all but the model, which is the program, and an MLP's five, and
// the others are -data and those of the sample and the files. With no flag the recipe
// is phase 7's, which Check accepts, with a sample of 500 ids after a line break, read
// from data/.
func TestRecipeFlags(t *testing.T) {
	b, err := json.Marshal(recipe.Recipe{})
	if err != nil {
		t.Fatal(err)
	}
	var keys map[string]any
	if err := json.Unmarshal(b, &keys); err != nil {
		t.Fatal(err)
	}
	own := map[string]bool{"data": true, "n": true, "prompt": true, "csv": true, "svg": true}
	unread := map[string]bool{"model": true, "hidden": true, "norm": true, "residual": true, "gain": true, "act": true}
	var flags, fields []string
	newFlags(&config{}).VisitAll(func(f *flag.Flag) {
		if !own[f.Name] {
			flags = append(flags, f.Name)
		}
	})
	for k := range keys {
		if !unread[k] {
			fields = append(fields, k)
		}
	}
	slices.Sort(fields) // VisitAll goes in the order of the names
	if !slices.Equal(flags, fields) {
		t.Errorf("the flags that fix a run are %v, the keys a GPT reads %v", flags, fields)
	}
	cfg, err := parse(nil)
	if err != nil || cfg.recipe != recipe.Phase7() || cfg.recipe.Check() != nil {
		t.Errorf("no flags: %v, recipe %+v; want phase 7's", err, cfg.recipe)
	}
	if cfg.data != "data" || cfg.n != 500 || cfg.prompt != "\n" || cfg.csv != "" || cfg.svg != "" {
		t.Errorf("no flags: %+v", cfg)
	}
}

// TestRecipeArgs: Args, parsed by cmd/train's flags, gives back the recipe, which
// Check accepts: phase 7's, none; characters and a cut, without dropout; an untied
// head; every shape flag, with another dropout; sgd, adam, and a drop, whose settings
// away from Phase7's Args has to list.
func TestRecipeArgs(t *testing.T) {
	chars := recipe.Phase7()
	chars.Vocab, chars.Dropout, chars.Cut, chars.TrainFrac, chars.Corpus = 0, 0, 10003, 0.25, "pan-tadeusz"
	shape := recipe.Phase7()
	shape.Context, shape.Emb, shape.Layers, shape.Heads, shape.Untied, shape.Dropout = 32, 64, 6, 8, true, 0.3
	sgd := recipe.Phase7()
	sgd.Opt, sgd.Beta2, sgd.WD, sgd.Momentum, sgd.L2, sgd.LR = "sgd", 0, 0, 0.9, 1e-4, 0.1
	adam := recipe.Phase7()
	adam.Opt, adam.WD, adam.L2, adam.Beta2, adam.Seed = "adam", 0, 0.01, 0.95, 1<<63+1
	drop := recipe.Phase7()
	drop.Sched, drop.Drop, drop.Warmup, drop.Clip, drop.Batch, drop.Steps, drop.Every = "drop", 0.5, 0, 0, 16, 800, 40
	for _, tt := range []struct {
		name string
		r    recipe.Recipe
	}{{"phase 7", recipe.Phase7()}, {"characters", chars}, {"shape", shape}, {"sgd", sgd}, {"adam", adam}, {"drop", drop}} {
		if err := tt.r.Check(); err != nil {
			t.Fatalf("%s: Check = %v", tt.name, err)
		}
		cfg, err := parse(tt.r.Args())
		if err != nil || cfg.recipe != tt.r {
			t.Errorf("%s: the flags %q parse to %+v (%v), want %+v", tt.name, tt.r.Args(), cfg.recipe, err, tt.r)
		}
	}
	if args := recipe.Phase7().Args(); len(args) != 0 {
		t.Errorf("Phase7().Args() = %q, want none: phase 7's recipe is cmd/train's defaults", args)
	}
}

// TestRecipeCSV: a recipe's command line gives the log of recipe.New to the byte: the
// first link of done-when 6 of tasks/07-gpt.md, on tokens.
func TestRecipeCSV(t *testing.T) {
	dir := testutil.CorpusDir(t, abText)
	tokenFiles(t, dir, abText)
	r := smallConfig(dir).recipe
	r.Vocab = tokensV
	path := filepath.Join(t.TempDir(), "loss.csv")
	cfg, err := parse(append(r.Args(), "-data", dir, "-csv", path, "-n", "0"))
	if err != nil {
		t.Fatal(err)
	}
	if err := run(io.Discard, cfg); err != nil {
		t.Fatal(err)
	}
	c, err := recipe.Load(dir, r)
	if err != nil {
		t.Fatal(err)
	}
	x := recipe.New(r, c)
	var want bytes.Buffer
	if err := trainer.WriteCSV(&want, trainer.Run(x.Model, c.IDs, x.Train, c.Split.Val, x.Opt, x.TC)); err != nil {
		t.Fatal(err)
	}
	if got, err := os.ReadFile(path); err != nil || !bytes.Equal(got, want.Bytes()) {
		t.Errorf("cmd/train %q wrote\n%s (%v)\nwant recipe.New's log:\n%s", r.Args(), got, err, want.Bytes())
	}
}

// TestRunErrors: what run refuses, before training: a recipe that fails Check, a
// negative -n, a corpus that does not load, with its hint, and a prompt outside the
// characters; and on tokens no prompt is outside the vocabulary.
func TestRunErrors(t *testing.T) {
	dir := testutil.CorpusDir(t, abText)
	for _, tt := range []struct {
		name   string
		change func(cfg *config)
		want   string
	}{
		{"heads", func(cfg *config) { cfg.recipe.Heads = 3 }, "heads = 3, want a divisor of emb = 8"},
		{"cut on tokens", func(cfg *config) { cfg.recipe.Vocab, cfg.recipe.Cut = 1024, 5 }, "cut = 5 with vocab = 1024"},
		{"n", func(cfg *config) { cfg.n = -1 }, "n = -1, want ≥ 0"},
		{"corpus", func(cfg *config) { cfg.data = filepath.Join(dir, "missing") }, "(run go run ./cmd/fetch)"},
		{"tokens", func(cfg *config) { cfg.recipe.Vocab = 1024 }, "(run go run ./cmd/tokenize -corpus shakespeare -vocab 1024 -out data/tokens)"},
		{"window", func(cfg *config) { cfg.recipe.Context = 12000 }, "context = 12000: no window"},
		{"prompt", func(cfg *config) { cfg.prompt = "x" }, `prompt "x"`},
	} {
		t.Run(tt.name, func(t *testing.T) {
			cfg := smallConfig(dir)
			tt.change(&cfg)
			var b strings.Builder
			err := run(&b, cfg)
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("run = %v, want an error containing %q", err, tt.want)
			}
			if b.Len() != 0 {
				t.Errorf("a run that is refused printed %q", b.String())
			}
		})
	}
	tokens := t.TempDir()
	tokenFiles(t, tokens, abText)
	cfg := smallConfig(tokens)
	cfg.recipe.Vocab = tokensV
	cfg.prompt = "😀"
	if out := output(t, cfg); !strings.Contains(out, `after "😀"`) {
		t.Errorf("a prompt of bytes on tokens:\n%s", out)
	}
}

// TestRunDiverges: a model that diverged gets no val at S = 1, whose T passes over val
// would give NaN, and no sample; the log is still written.
func TestRunDiverges(t *testing.T) {
	cfg := smallConfig(testutil.CorpusDir(t, abText))
	cfg.recipe.LR = 1e30
	cfg.csv = filepath.Join(t.TempDir(), "loss.csv")
	out := output(t, cfg)
	if !strings.Contains(out, "training stopped at step") || strings.Contains(out, "(S = 1)") ||
		!strings.HasSuffix(out, "\nno sample from a model that diverged\n") {
		t.Errorf("the report of a run that diverged:\n%s", out)
	}
	if _, err := os.Stat(cfg.csv); err != nil {
		t.Errorf("a run that diverged wrote no log: %v", err)
	}
}

// TestRunWriteErrors: the first failed write of the report, or of a file, is run's
// error, and a report that failed writes no file.
func TestRunWriteErrors(t *testing.T) {
	dir := testutil.CorpusDir(t, abText)
	path := filepath.Join(t.TempDir(), "loss.csv")
	cfg := smallConfig(dir)
	cfg.csv = path
	if err := run(&testutil.FailAfter{N: 3}, cfg); !errors.Is(err, testutil.ErrWrite) {
		t.Errorf("a failing writer: run = %v", err)
	}
	if _, err := os.Stat(path); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("a report that failed wrote a file: %v", err)
	}
	cfg.csv = filepath.Join(path, "missing")
	if err := run(io.Discard, cfg); err == nil {
		t.Error("a CSV in a missing directory: no error")
	}
}
