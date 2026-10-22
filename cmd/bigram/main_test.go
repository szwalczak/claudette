package main

import (
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"unicode/utf8"

	"llm/internal/testutil"
)

// abText is 40 lines "ąb": 120 characters in 160 bytes, since ą takes two.
// Sorted by code point its characters are "\n" = 0, b = 1, ą = 2, so V = 3.
// The 90/10 split cuts at 108 of 120 characters, so train is 36 lines and val 4.
var abText = strings.Repeat("ąb\n", 40)

// corpusDir returns a data directory with text as the file of the corpus
// "shakespeare", which the cleaning leaves as it is.
func corpusDir(t *testing.T, text string) string {
	t.Helper()
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "tinyshakespeare.txt"), []byte(text), 0o644); err != nil {
		t.Fatal(err)
	}
	return dir
}

func abConfig(dir string) config {
	return config{data: dir, corpus: "shakespeare", model: "count", alpha: 1, seed: 1, n: 40}
}

// sampleOf returns the sample in out, the output of run with cfg: the text
// after its header, without the final newline.
func sampleOf(t *testing.T, out string, cfg config) string {
	t.Helper()
	header := fmt.Sprintf("sample of %d characters, seed %d:\n", cfg.n, cfg.seed)
	_, sample, ok := strings.Cut(out, header)
	if !ok {
		t.Fatalf("output lacks %q:\n%s", header, out)
	}
	return strings.TrimSuffix(sample, "\n")
}

func output(t *testing.T, cfg config) string {
	t.Helper()
	var b strings.Builder
	if err := run(&b, cfg); err != nil {
		t.Fatalf("run(%+v): %v", cfg, err)
	}
	return b.String()
}

// TestRunMLE: under the MLE the text "ąb\nąb\n…" is a deterministic chain
// (ą → b → "\n" → ą), so every pair of train and val has probability 1 and both
// losses are 0, and the sample, which starts from "\n", is "ąb\nąb\n…" exactly.
func TestRunMLE(t *testing.T) {
	cfg := abConfig(corpusDir(t, abText))
	cfg.alpha, cfg.n = 0, 7
	want := `shakespeare: 120 characters, V = 3 distinct (ln V = 1.0986 nats)
train: the first 108 characters, val: the last 12
count model, alpha = 0
train loss 0.0000 nats = 0.000 bits per character
val   loss 0.0000 nats = 0.000 bits per character

sample of 7 characters, seed 1:
ąb
ąb
ą
`
	if got := output(t, cfg); got != want {
		t.Errorf("output:\n%s\nwant:\n%s", got, want)
	}
}

// TestRunSmoothed: with α = 1 and V = 3, the 107 train pairs are ą→b ×36,
// b→"\n" ×36 and "\n"→ą ×35 (the last "\n" of train has no successor), so
// P(b|ą) = P("\n"|b) = (36+1)/(36+3) = 37/39 and P(ą|"\n") = (35+1)/(35+3) =
// 36/38. Val has 11 pairs: ×4, ×4 and ×3 of the same three.
func TestRunSmoothed(t *testing.T) {
	cfg := abConfig(corpusDir(t, abText))
	cfg.n = 200
	out := output(t, cfg)

	train := -(72*math.Log(37.0/39) + 35*math.Log(36.0/38)) / 107
	val := -(8*math.Log(37.0/39) + 3*math.Log(36.0/38)) / 11
	for name, nats := range map[string]float64{"train": train, "val  ": val} {
		want := fmt.Sprintf("%s loss %.4f nats = %.3f bits per character\n", name, nats, nats/math.Ln2)
		if !strings.Contains(out, want) {
			t.Errorf("output lacks %q:\n%s", want, out)
		}
	}

	// The sample: n characters of the vocabulary, the same for the same seed,
	// and another one for another seed (the samples only: the header names the
	// seed, so the outputs would differ anyway).
	sample := sampleOf(t, out, cfg)
	if n := utf8.RuneCountInString(sample); n != 200 || strings.Trim(sample, "ąb\n") != "" {
		t.Errorf("sample %q has %d characters, want 200 of ą, b and a newline", sample, n)
	}
	if again := output(t, cfg); again != out {
		t.Errorf("the same flags gave two different outputs:\n%s\n%s", out, again)
	}
	cfg.seed = 2
	if other := sampleOf(t, output(t, cfg), cfg); other == sample {
		t.Errorf("seeds 1 and 2 gave the same sample %q", sample)
	}
}

func TestRunBoundaryValues(t *testing.T) {
	dir := corpusDir(t, abText)
	for _, tt := range []struct {
		name  string
		alpha float64
		n     int
	}{
		{"alpha 0", 0, 5},
		{"the largest alpha", maxAlpha, 5},
		{"an empty sample", 1, 0},
	} {
		cfg := abConfig(dir)
		cfg.alpha, cfg.n = tt.alpha, tt.n
		if out := output(t, cfg); !strings.Contains(out, fmt.Sprintf("sample of %d characters", tt.n)) {
			t.Errorf("%s: no sample in the output:\n%s", tt.name, out)
		}
	}
}

// fetchHint is the hint in the error of a missing corpus file, and only there.
const fetchHint = "run go run ./cmd/fetch"

func TestRunErrors(t *testing.T) {
	dir := corpusDir(t, abText)
	tests := []struct {
		name   string
		change func(*config)
		want   string // a substring of the error
	}{
		{"unknown model", func(c *config) { c.model = "neural" }, `unknown model "neural"`},
		{"negative alpha", func(c *config) { c.alpha = -0.5 }, "alpha"},
		{"NaN alpha", func(c *config) { c.alpha = math.NaN() }, "alpha"},
		{"infinite alpha", func(c *config) { c.alpha = math.Inf(1) }, "alpha"},
		{"alpha above the bound", func(c *config) { c.alpha = math.Nextafter(maxAlpha, math.Inf(1)) }, "alpha"},
		{"negative sample length", func(c *config) { c.n = -1 }, "negative sample length"},
		{"unknown corpus", func(c *config) { c.corpus = "hamlet" }, `"hamlet" is not a fetch source`},
		{"no data directory", func(c *config) { c.data = filepath.Join(dir, "missing") }, fetchHint},
		{"corpus not fetched", func(c *config) { c.corpus = "pan-tadeusz" }, fetchHint},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg := abConfig(dir)
			tt.change(&cfg)
			err := run(io.Discard, cfg)
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("run = %v, want an error containing %q", err, tt.want)
			}
			if err != nil && tt.want != fetchHint && strings.Contains(err.Error(), fetchHint) {
				t.Errorf("run = %v: only a missing file gets the hint", err)
			}
		})
	}

	// Errors that come from the file itself.
	for name, text := range map[string]string{
		"invalid UTF-8":     "ab\n\xff\n",
		"no newline":        "abab",
		"empty corpus file": "",
	} {
		err := run(io.Discard, abConfig(corpusDir(t, text)))
		if err == nil || strings.Contains(err.Error(), fetchHint) {
			t.Errorf("%s: run = %v, want an error without the hint", name, err)
		}
	}
}

var errBoom = errors.New("boom")

// failAfter is a writer whose (n+1)th Write fails, and which counts the calls.
type failAfter struct{ n, calls int }

func (w *failAfter) Write(b []byte) (int, error) {
	w.calls++
	if w.calls > w.n {
		return 0, errBoom
	}
	return len(b), nil
}

// TestRunWriteErrors: a failed write, whichever one it is, is the error that
// run returns, and nothing is written after it.
func TestRunWriteErrors(t *testing.T) {
	cfg := abConfig(corpusDir(t, abText))
	var all failAfter
	all.n = math.MaxInt
	if err := run(&all, cfg); err != nil {
		t.Fatal(err)
	}
	if all.calls < 2 {
		t.Fatalf("run made %d writes, the test needs several", all.calls)
	}
	for n := range all.calls {
		w := &failAfter{n: n}
		if err := run(w, cfg); !errors.Is(err, errBoom) {
			t.Errorf("write %d of %d fails: run = %v, want the write error", n+1, all.calls, err)
		}
		if w.calls != n+1 {
			t.Errorf("write %d of %d fails: run made %d writes, want it to stop at once", n+1, all.calls, w.calls)
		}
	}
}

// TestRunRealCorpora: the default flags on the real files (skipped if they were
// not fetched) give the sizes of tasks/03-bigram.md and the val losses of its
// reference table, to the 4 decimals it prints.
func TestRunRealCorpora(t *testing.T) {
	tests := []struct {
		corpus string
		alpha  float64
		want   []string
	}{
		{"shakespeare", 1, []string{
			"shakespeare: 1115394 characters, V = 65 distinct (ln V = 4.1744 nats)",
			"train: the first 1003854 characters, val: the last 111540",
			"val   loss 2.4819 nats",
		}},
		{"pan-tadeusz", 0.1, []string{
			"pan-tadeusz: 445642 characters, V = 87 distinct (ln V = 4.4659 nats)",
			"train: the first 401077 characters, val: the last 44565",
			"val   loss 2.5523 nats",
		}},
	}
	for _, tt := range tests {
		t.Run(tt.corpus, func(t *testing.T) {
			testutil.Corpus(t, tt.corpus) // skips if the file is missing
			cfg := config{data: testutil.DataDir, corpus: tt.corpus, model: "count", alpha: tt.alpha, seed: 1, n: 200}
			out := output(t, cfg)
			for _, want := range tt.want {
				if !strings.Contains(out, want) {
					t.Errorf("output lacks %q:\n%s", want, out)
				}
			}
		})
	}
}
