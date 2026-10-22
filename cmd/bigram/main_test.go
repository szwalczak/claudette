package main

import (
	"encoding/csv"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"unicode/utf8"

	"llm/internal/bigram"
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

// abConfig is the count model on the corpus in dir; lr and steps are for the
// tests that switch to the neural model (lr 5 is below derivation 8's bound
// 4/maxᵢ(Nᵢ/N) ≈ 12 for abText).
func abConfig(dir string) config {
	return config{data: dir, corpus: "shakespeare", model: "count", alpha: 1, lr: 5, steps: 300, seed: 1, n: 40}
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
	want := `shakespeare: 120 characters in 160 bytes, V = 3 distinct (ln V = 1.0986 nats)
train: the first 108 characters, val: the last 12
count model, alpha = 0
train loss 0.0000 nats = 0.000 bits per character = 0.000 bits per byte
val   loss 0.0000 nats = 0.000 bits per character = 0.000 bits per byte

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
// 36/38. Val has 11 pairs: ×4, ×4 and ×3 of the same three. A bit per
// character is 120/160 bits per byte.
func TestRunSmoothed(t *testing.T) {
	cfg := abConfig(corpusDir(t, abText))
	cfg.n = 200
	out := output(t, cfg)

	train := -(72*math.Log(37.0/39) + 35*math.Log(36.0/38)) / 107
	val := -(8*math.Log(37.0/39) + 3*math.Log(36.0/38)) / 11
	for name, nats := range map[string]float64{"train": train, "val  ": val} {
		want := fmt.Sprintf("%s loss %.4f nats = %.3f bits per character = %.3f bits per byte\n",
			name, nats, nats/math.Ln2, nats/math.Ln2*120/160)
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
		name   string
		change func(*config)
	}{
		{"alpha 0", func(c *config) { c.alpha = 0 }},
		{"the largest alpha", func(c *config) { c.alpha = maxAlpha }},
		{"an empty sample", func(c *config) { c.n = 0 }},
		{"no steps", func(c *config) { c.model, c.steps = "neural", 0 }},
		{"the largest lr × steps", func(c *config) { c.model, c.lr, c.steps = "neural", math.MaxFloat32, 1 }},
	} {
		cfg := abConfig(dir)
		tt.change(&cfg)
		if out := output(t, cfg); !strings.Contains(out, fmt.Sprintf("sample of %d characters", cfg.n)) {
			t.Errorf("%s: no sample in the output:\n%s", tt.name, out)
		}
	}
}

// TestRunNeural: -model neural is bigram's Train on the weighted pairs from
// W = 0, logging about logPoints points: every 3rd of 300 steps, every one of
// 25. The report prints every 10th point and the last one, and the losses of
// the final probabilities; the CSV holds every point, to the bit, as training
// by hand gives them.
func TestRunNeural(t *testing.T) {
	dir := corpusDir(t, abText)
	c, err := load(dir, "shakespeare")
	if err != nil {
		t.Fatal(err)
	}
	tests := []struct {
		steps, every int
		printed      []int // the steps of the progress lines
	}{
		{300, 3, []int{0, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300}},
		{25, 1, []int{0, 10, 20, 25}},
	}
	for _, tt := range tests {
		cfg := abConfig(dir)
		cfg.model, cfg.steps, cfg.csv = "neural", tt.steps, filepath.Join(t.TempDir(), "loss.csv")
		out := output(t, cfg)

		counts := bigram.Count(c.train, 3)
		m := bigram.NewModel(3)
		log := m.Train(counts.Pairs(), bigram.Count(c.val, 3).Pairs(), 5, tt.steps, tt.every)
		p := m.Probs()
		want := []string{
			fmt.Sprintf("neural model: %d steps of gradient descent from W = 0, lr = 5\n", tt.steps),
			"the minimum, the count model with alpha = 0: train 0.0000\n",
			fmt.Sprintf("train loss %.4f nats", bigram.NLL(p, c.train)),
			fmt.Sprintf("val   loss %.4f nats", bigram.NLL(p, c.val)),
		}
		for _, point := range log {
			if slices.Contains(tt.printed, point.Step) {
				want = append(want, fmt.Sprintf("step %*d  train %.4f  val %.4f\n",
					len(strconv.Itoa(tt.steps)), point.Step, point.Train, point.Val))
			}
		}
		for _, line := range want {
			if !strings.Contains(out, line) {
				t.Errorf("%d steps: output lacks %q:\n%s", tt.steps, line, out)
			}
		}
		if lines := strings.Count(out, "\nstep "); lines != len(tt.printed) {
			t.Errorf("%d steps: %d progress lines, want %d (steps %v)", tt.steps, lines, len(tt.printed), tt.printed)
		}
		checkCSV(t, cfg.csv, log)
	}
}

// checkCSV fails t unless the CSV file path holds the header step,train,val and
// then log, to the bit.
func checkCSV(t *testing.T, path string, log []bigram.Point) {
	t.Helper()
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	records, err := csv.NewReader(f).ReadAll()
	if err != nil {
		t.Fatal(err)
	}
	if len(records) != len(log)+1 || strings.Join(records[0], ",") != "step,train,val" {
		t.Fatalf("CSV of %d records with header %v, want %d and step,train,val", len(records), records[0], len(log)+1)
	}
	for k, point := range log {
		step, _ := strconv.Atoi(records[k+1][0])
		train, _ := strconv.ParseFloat(records[k+1][1], 64)
		val, _ := strconv.ParseFloat(records[k+1][2], 64)
		if step != point.Step || train != point.Train || val != point.Val {
			t.Errorf("CSV row %d = %v, want %+v", k, records[k+1], point)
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
		{"unknown model", func(c *config) { c.model = "mlp" }, `unknown model "mlp"`},
		{"negative alpha", func(c *config) { c.alpha = -0.5 }, "alpha"},
		{"NaN alpha", func(c *config) { c.alpha = math.NaN() }, "alpha"},
		{"infinite alpha", func(c *config) { c.alpha = math.Inf(1) }, "alpha"},
		{"alpha above the bound", func(c *config) { c.alpha = math.Nextafter(maxAlpha, math.Inf(1)) }, "alpha"},
		{"negative sample length", func(c *config) { c.n = -1 }, "negative sample length"},
		{"lr 0", func(c *config) { c.lr = 0 }, "lr"},
		{"negative lr", func(c *config) { c.lr = -1 }, "lr"},
		{"NaN lr", func(c *config) { c.lr = math.NaN() }, "lr"},
		{"lr beyond float32", func(c *config) { c.lr, c.steps = 1e39, 0 }, "lr"},
		{"negative steps", func(c *config) { c.steps = -1 }, "negative number of steps"},
		{"lr × steps beyond float32", func(c *config) { c.lr, c.steps = math.MaxFloat32, 2 }, "overflow"},
		{"csv of the count model", func(c *config) { c.csv = "loss.csv" }, "-model neural"},
		{"csv in a missing directory", func(c *config) {
			c.model, c.csv = "neural", filepath.Join(dir, "missing", "loss.csv")
		}, "loss.csv"},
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
// run returns, and nothing is written after it; for either model.
func TestRunWriteErrors(t *testing.T) {
	for _, model := range []string{"count", "neural"} {
		cfg := abConfig(corpusDir(t, abText))
		cfg.model = model
		var all failAfter
		all.n = math.MaxInt
		if err := run(&all, cfg); err != nil {
			t.Fatal(err)
		}
		if all.calls < 2 {
			t.Fatalf("%s: run made %d writes, the test needs several", model, all.calls)
		}
		for n := range all.calls {
			w := &failAfter{n: n}
			if err := run(w, cfg); !errors.Is(err, errBoom) {
				t.Errorf("%s, write %d of %d fails: run = %v, want the write error", model, n+1, all.calls, err)
			}
			if w.calls != n+1 {
				t.Errorf("%s, write %d of %d fails: run made %d writes, want it to stop at once", model, n+1, all.calls, w.calls)
			}
		}
	}
}

// TestRunRealCorpora: the real files (skipped if they were not fetched) give the
// sizes of tasks/03-bigram.md and the losses of its reference table, to the 4
// decimals it prints: the best val losses of the count model, and the train
// loss of the neural model after 100 steps at lr 30, 0.1757 above the minimum
// (the planning simulation: 0.176).
func TestRunRealCorpora(t *testing.T) {
	tests := []struct {
		name   string
		corpus string
		model  string
		alpha  float64
		want   []string
	}{
		{"shakespeare", "shakespeare", "count", 1, []string{
			"shakespeare: 1115394 characters in 1115394 bytes, V = 65 distinct (ln V = 4.1744 nats)",
			"train: the first 1003854 characters, val: the last 111540",
			"val   loss 2.4819 nats = 3.581 bits per character = 3.581 bits per byte",
		}},
		{"pan-tadeusz", "pan-tadeusz", "count", 0.1, []string{
			"pan-tadeusz: 445642 characters in 481182 bytes, V = 87 distinct (ln V = 4.4659 nats)",
			"train: the first 401077 characters, val: the last 44565",
			"val   loss 2.5523 nats = 3.682 bits per character = 3.410 bits per byte",
		}},
		{"shakespeare, neural", "shakespeare", "neural", 1, []string{
			"the minimum, the count model with alpha = 0: train 2.4519",
			"step 100  train 2.6276",
		}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			testutil.Corpus(t, tt.corpus) // skips if the file is missing
			cfg := config{data: testutil.DataDir, corpus: tt.corpus, model: tt.model, alpha: tt.alpha, lr: 30, steps: 100, seed: 1, n: 200}
			out := output(t, cfg)
			for _, want := range tt.want {
				if !strings.Contains(out, want) {
					t.Errorf("output lacks %q:\n%s", want, out)
				}
			}
		})
	}
}
