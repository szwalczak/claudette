package main

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"llm/internal/bigram"
	"llm/internal/dataset"
	"llm/internal/mlp"
	"llm/internal/plot"
	"llm/internal/tensor"
	"llm/internal/testutil"
	"llm/internal/tokenizer"
)

// abText is 4,000 lines "ąb": 12,000 characters in 16,000 bytes, since ą
// takes two; V = 3 ("\n" = 0, b = 1, ą = 2). It is 12 chunks of 1,000, so
// the split of D1 puts one chunk in val, one in test and ten in train.
var abText = strings.Repeat("ąb\n", 4000)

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

// smallConfig is a small model on the corpus in dir, trained for 30 steps
// with the drop of D7 at step 24.
func smallConfig(dir string) config {
	return config{data: dir, corpus: "shakespeare", context: 2, emb: 2, hidden: 4, act: "tanh",
		batch: 8, steps: 30, every: 10, lr: 0.3, drop: 0.8, seed: 1}
}

func output(t *testing.T, cfg config) string {
	t.Helper()
	var b strings.Builder
	if err := run(&b, cfg); err != nil {
		t.Fatalf("run(%+v): %v", cfg, err)
	}
	return b.String()
}

// abSplit returns abText as ids and its split, as run makes them.
func abSplit(t *testing.T) ([]int, dataset.Positions) {
	t.Helper()
	ids, err := tokenizer.NewChar(abText).Encode(abText)
	if err != nil {
		t.Fatal(err)
	}
	return ids, dataset.ChunkSplit(len(ids), 1000, 0.1, 0.1, 1).From(mlp.MaxContext)
}

// trainByHand trains the model of cfg on abText as run should: mlp.New with
// the seed, Train with seed + 1 and DropAt = drop·steps rounded.
func trainByHand(t *testing.T, cfg config) []mlp.Point {
	t.Helper()
	ids, s := abSplit(t)
	m := mlp.New(mlp.Config{V: 3, Context: cfg.context, Emb: cfg.emb, Hidden: cfg.hidden, Act: cfg.act}, tensor.NewRNG(cfg.seed))
	return m.Train(ids, s.Train, s.Val, mlp.TrainConfig{Batch: cfg.batch, Steps: cfg.steps, Every: cfg.every,
		DropAt: int(math.Round(cfg.drop * float64(cfg.steps))), LR: float32(cfg.lr), L2: float32(cfg.l2), Seed: cfg.seed + 1})
}

// TestRun: the report of a small model on abText. The split and the baseline
// are dataset's and bigram's; the parameters are V·d + n·d·H + H + H·V + V =
// 6 + 16 + 4 + 12 + 3 = 41; the progress lines are the log of Train, with the
// seeds and the drop that run passes, to the 4 decimals printed; the final
// losses are the last point's, a bit per character being 12,000/16,000 bits
// per byte. The same flags give the same output, and another seed another.
func TestRun(t *testing.T) {
	cfg := smallConfig(corpusDir(t, abText))
	out := output(t, cfg)

	ids, s := abSplit(t)
	baseline, alpha := bigram.Baseline(ids, s.Train, s.Val, 3)
	log := trainByHand(t, cfg)
	want := []string{
		"shakespeare: 12000 characters in 16000 bytes, V = 3 distinct (ln V = 1.0986 nats)\n",
		fmt.Sprintf("split by chunks of 1000 from position 16: train %d, val %d, test %d positions\n", len(s.Train), len(s.Val), len(s.Test)),
		fmt.Sprintf("baseline: the counted bigram, alpha = %v: val %.4f\n", alpha, baseline),
		"model: n = 2, d = 2, H = 4, tanh: 41 parameters\n",
		fmt.Sprintf("training: 30 steps of 8 positions (%.2f epochs), lr 0.3, lr/10 from step 24, l2 0, seed 1\n", 240/float64(len(s.Train))),
	}
	for _, p := range log {
		want = append(want, fmt.Sprintf("step %2d  batch %6.4f  train %.4f  val %.4f\n", p.Step, p.Batch, p.Train, p.Val))
	}
	end := log[len(log)-1]
	for _, part := range []struct {
		name string
		nats float64
		note string
	}{{"train", end.Train, fmt.Sprintf(" (a sample of %d positions)", len(s.Val))}, {"val  ", end.Val, ""}} {
		want = append(want, fmt.Sprintf("%s loss %.4f nats = %.3f bits per character = %.3f bits per byte%s\n",
			part.name, part.nats, part.nats/math.Ln2, part.nats/math.Ln2*12000/16000, part.note))
	}
	if got := strings.Join(want, ""); out != got {
		t.Errorf("output:\n%s\nwant:\n%s", out, got)
	}
	if !(end.Val < math.Log(3)-0.1) {
		t.Errorf("val loss %v after 30 steps, want well below ln 3: the model should learn something", end.Val)
	}

	if again := output(t, cfg); again != out {
		t.Errorf("the same flags gave two different outputs:\n%s\n%s", out, again)
	}
	cfg.seed = 2
	if other := output(t, cfg); other == out {
		t.Errorf("seeds 1 and 2 gave the same output:\n%s", out)
	}
}

// TestRunVariants: no steps (only the point at step 0, whose losses are
// ln V); no drop (-drop 1); a drop that rounds to step 0, which means none; a
// drop at 0.29·100 = 28.999…, which rounds to step 29; L2, GELU and the
// longest context, which change the training line and the numbers. Each is
// the log of Train with what run passes, and none stops early.
func TestRunVariants(t *testing.T) {
	dir := corpusDir(t, abText)
	tests := []struct {
		name     string
		change   func(*config)
		training string // the training line
	}{
		{"no steps", func(c *config) { c.steps = 0 }, "training: 0 steps of 8 positions (0.00 epochs), lr 0.3, l2 0, seed 1\n"},
		{"no drop", func(c *config) { c.drop = 1 }, ", lr 0.3, l2 0, seed 1\n"},
		{"a drop at step 0", func(c *config) { c.steps, c.drop = 1, 0.4 }, ", lr 0.3, l2 0, seed 1\n"},
		{"a drop at 28.999…", func(c *config) { c.steps, c.drop = 100, 0.29 }, ", lr/10 from step 29, l2 0, seed 1\n"},
		{"l2", func(c *config) { c.l2 = 0.01 }, ", lr/10 from step 24, l2 0.01, seed 1\n"},
		{"gelu, the longest context", func(c *config) { c.act, c.context = "gelu", mlp.MaxContext }, ", lr/10 from step 24, l2 0, seed 1\n"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg := smallConfig(dir)
			tt.change(&cfg)
			out := output(t, cfg)
			if !strings.Contains(out, tt.training) {
				t.Errorf("output lacks %q:\n%s", tt.training, out)
			}
			log := trainByHand(t, cfg)
			digits := len(fmt.Sprint(cfg.steps))
			for _, p := range log {
				if line := fmt.Sprintf("step %*d  batch %6.4f  train %.4f  val %.4f\n", digits, p.Step, p.Batch, p.Train, p.Val); !strings.Contains(out, line) {
					t.Errorf("output lacks %q:\n%s", line, out)
				}
			}
			if n := strings.Count(out, "\nstep "); n != len(log) {
				t.Errorf("%d progress lines, want %d", n, len(log))
			}
			if strings.Contains(out, "training stopped") {
				t.Errorf("output says training stopped:\n%s", out)
			}
		})
	}
}

// TestRunDiverging: a rate so large that the minibatch loss stops being finite
// stops training with a line that says so, and is not an error; the CSV holds
// the log up to the stop.
func TestRunDiverging(t *testing.T) {
	cfg := smallConfig(corpusDir(t, abText))
	cfg.lr, cfg.steps, cfg.csv = 1e30, 50, filepath.Join(t.TempDir(), "loss.csv")
	out := output(t, cfg)
	log := trainByHand(t, cfg)
	end := log[len(log)-1]
	if !(end.Step < 50) {
		t.Fatalf("the log ends at step %d of 50: the rate does not make the loss diverge", end.Step)
	}
	if line := fmt.Sprintf("training stopped at step %d: the minibatch loss is not finite\n", end.Step); !strings.Contains(out, line) {
		t.Errorf("output lacks %q:\n%s", line, out)
	}
	checkCSV(t, cfg.csv, log)
}

// checkCSV fails t unless the CSV file path reads back, with plot.ReadCSV, as
// the header step,batch,train,val and then log, to the bit; a NaN only as a
// NaN, since text does not keep the bits of its payload.
func checkCSV(t *testing.T, path string, log []mlp.Point) {
	t.Helper()
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	header, cols, err := plot.ReadCSV(f)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Join(header, ",") != "step,batch,train,val" || len(cols[0]) != len(log) {
		t.Fatalf("CSV with header %v and %d rows, want step,batch,train,val and %d", header, len(cols[0]), len(log))
	}
	same := func(x, y float64) bool { return x == y || math.IsNaN(x) && math.IsNaN(y) }
	for k, p := range log {
		if int(cols[0][k]) != p.Step || !same(cols[1][k], p.Batch) || !same(cols[2][k], p.Train) || !same(cols[3][k], p.Val) {
			t.Errorf("CSV row %d = %v %v %v %v, want %+v", k, cols[0][k], cols[1][k], cols[2][k], cols[3][k], p)
		}
	}
}

// TestRunFiles: -csv writes the log, which reads back to the bit, and -svg
// draws it: the chart is, byte for byte, plot.Lines of the three losses
// against the step, under the title of the run.
func TestRunFiles(t *testing.T) {
	cfg := smallConfig(corpusDir(t, abText))
	dir := t.TempDir()
	cfg.csv, cfg.svg = filepath.Join(dir, "loss.csv"), filepath.Join(dir, "loss.svg")
	output(t, cfg)
	log := trainByHand(t, cfg)
	checkCSV(t, cfg.csv, log)

	x := make([]float64, len(log))
	series := []plot.Series{{Name: "batch"}, {Name: "train"}, {Name: "val"}}
	for k, p := range log {
		x[k] = float64(p.Step)
		for i, y := range []float64{p.Batch, p.Train, p.Val} {
			series[i].Y = append(series[i].Y, y)
		}
	}
	var want bytes.Buffer
	if err := plot.Lines(&want, "MLP on shakespeare: n = 2, d = 2, H = 4, tanh, lr 0.3", "step", "loss (nats)", x, series); err != nil {
		t.Fatal(err)
	}
	got, err := os.ReadFile(cfg.svg)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got, want.Bytes()) {
		t.Errorf("the chart is not plot.Lines of the log:\n%s", got)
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
		{"unknown activation", func(c *config) { c.act = "relu" }, `unknown activation "relu"`},
		{"context 0", func(c *config) { c.context = 0 }, "context = 0"},
		{"context above the longest", func(c *config) { c.context = mlp.MaxContext + 1 }, "context = 17"},
		{"emb 0", func(c *config) { c.emb = 0 }, "emb = 0"},
		{"hidden 0", func(c *config) { c.hidden = 0 }, "hidden = 0"},
		{"batch 0", func(c *config) { c.batch = 0 }, "batch = 0"},
		{"every 0", func(c *config) { c.every = 0 }, "every = 0"},
		{"negative steps", func(c *config) { c.steps = -1 }, "negative number of steps"},
		{"lr 0", func(c *config) { c.lr = 0 }, "lr = 0"},
		{"NaN lr", func(c *config) { c.lr = math.NaN() }, "lr = NaN"},
		{"lr beyond float32", func(c *config) { c.lr = 1e39 }, "lr = 1e+39"},
		{"drop 0", func(c *config) { c.drop = 0 }, "drop = 0"},
		{"drop above 1", func(c *config) { c.drop = 1.5 }, "drop = 1.5"},
		{"NaN drop", func(c *config) { c.drop = math.NaN() }, "drop = NaN"},
		{"negative l2", func(c *config) { c.l2 = -0.1 }, "l2 = -0.1"},
		{"NaN l2", func(c *config) { c.l2 = math.NaN() }, "l2 = NaN"},
		{"l2 beyond float32", func(c *config) { c.l2 = 1e39 }, "l2 = 1e+39"},
		{"unknown corpus", func(c *config) { c.corpus = "hamlet" }, `"hamlet" is not a fetch source`},
		{"no data directory", func(c *config) { c.data = filepath.Join(dir, "missing") }, fetchHint},
		{"corpus not fetched", func(c *config) { c.corpus = "pan-tadeusz" }, fetchHint},
		{"csv in a missing directory", func(c *config) { c.csv = filepath.Join(dir, "missing", "loss.csv") }, "loss.csv"},
		{"svg in a missing directory", func(c *config) { c.svg = filepath.Join(dir, "missing", "loss.svg") }, "loss.svg"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg := smallConfig(dir)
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

	// Errors that come from the file itself. 9,000 characters are 9 chunks,
	// and ⌊9/10⌋ = 0 of them go to val; 9,003 are 10 chunks, and one does.
	for name, text := range map[string]string{
		"invalid UTF-8":     "ab\n\xff\n",
		"empty corpus file": "",
		"nine chunks":       strings.Repeat("ąb\n", 3000),
	} {
		if err := run(io.Discard, smallConfig(corpusDir(t, text))); err == nil || strings.Contains(err.Error(), fetchHint) {
			t.Errorf("%s: run = %v, want an error without the hint", name, err)
		}
	}
	if err := run(io.Discard, smallConfig(corpusDir(t, strings.Repeat("ąb\n", 3001)))); err != nil {
		t.Errorf("ten chunks: run = %v, want a val split of one chunk", err)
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
// run returns, and nothing is written after it, though training goes on; no
// file is written either.
func TestRunWriteErrors(t *testing.T) {
	cfg := smallConfig(corpusDir(t, abText))
	var all failAfter
	all.n = math.MaxInt
	if err := run(&all, cfg); err != nil {
		t.Fatal(err)
	}
	for n := range all.calls {
		files := t.TempDir()
		cfg.csv, cfg.svg = filepath.Join(files, "loss.csv"), filepath.Join(files, "loss.svg")
		w := &failAfter{n: n}
		if err := run(w, cfg); !errors.Is(err, errBoom) {
			t.Errorf("write %d of %d fails: run = %v, want the write error", n+1, all.calls, err)
		}
		if w.calls != n+1 {
			t.Errorf("write %d of %d fails: run made %d writes, want it to stop at once", n+1, all.calls, w.calls)
		}
		if entries, _ := os.ReadDir(files); len(entries) != 0 {
			t.Errorf("write %d of %d fails: run wrote %v", n+1, all.calls, entries)
		}
	}
}

// TestRunRealCorpora: the real files (skipped if they were not fetched) give
// the split and the bigram baseline of step 1 of tasks/04-mlp.md, the
// parameters of the main model (derivation 1), and at step 0 the loss ln V on
// both splits (D5).
func TestRunRealCorpora(t *testing.T) {
	tests := []struct {
		corpus string
		want   []string
	}{
		{"shakespeare", []string{
			"shakespeare: 1115394 characters in 1115394 bytes, V = 65 distinct (ln V = 4.1744 nats)",
			"split by chunks of 1000 from position 16: train 893394, val 111000, test 110984 positions",
			"baseline: the counted bigram, alpha = 0.01: val 2.4604",
			"model: n = 8, d = 16, H = 256, tanh: 50769 parameters",
			"step 0  batch    NaN  train 4.1744  val 4.1744",
		}},
		{"pan-tadeusz", []string{
			"pan-tadeusz: 445642 characters in 481182 bytes, V = 87 distinct (ln V = 4.4659 nats)",
			"split by chunks of 1000 from position 16: train 357626, val 44000, test 44000 positions",
			"baseline: the counted bigram, alpha = 0.03: val 2.5531",
			"model: n = 8, d = 16, H = 256, tanh: 56775 parameters",
			"step 0  batch    NaN  train 4.4659  val 4.4659",
		}},
	}
	for _, tt := range tests {
		t.Run(tt.corpus, func(t *testing.T) {
			testutil.Corpus(t, tt.corpus) // skips if the file is missing
			cfg := config{data: testutil.DataDir, corpus: tt.corpus, context: 8, emb: 16, hidden: 256, act: "tanh",
				batch: 64, steps: 0, every: 1, lr: 0.3, drop: 0.8, seed: 1}
			out := output(t, cfg)
			for _, want := range tt.want {
				if !strings.Contains(out, want) {
					t.Errorf("output lacks %q:\n%s", want, out)
				}
			}
		})
	}
}
