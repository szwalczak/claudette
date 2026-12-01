package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"tolk/internal/bigram"
	"tolk/internal/cli"
	"tolk/internal/dataset"
	"tolk/internal/mlp"
	"tolk/internal/optim"
	"tolk/internal/plot"
	"tolk/internal/recipe"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
	"tolk/internal/tokenizer"
	"tolk/internal/trainer"
)

// abText is 4,000 lines "ąb": 12,000 characters in 16,000 bytes, since ą
// takes two; V = 3 ("\n" = 0, b = 1, ą = 2). It is 12 chunks of 1,000, so
// the split of D1 puts one chunk in val, one in test and ten in train.
var abText = strings.Repeat("ąb\n", 4000)

// corpusFile is the file of the corpus "shakespeare" in a data directory.
const corpusFile = "tinyshakespeare.txt"

// smallConfig is a small model on the corpus in dir, trained for 30 steps
// with the drop of D7 at step 24, and a sample of 20 characters after the
// default prompt.
func smallConfig(dir string) config {
	return config{data: dir, corpus: "shakespeare", trainFrac: 1, context: 2, emb: 2, hidden: 4, layers: 1, act: "tanh", norm: "none",
		batch: 8, accum: 1, steps: 30, every: 10, lr: 0.3, drop: 0.8, sched: "drop", opt: "sgd", beta2: optim.AdamBeta2, seed: 1, n: 20, prompt: `\n`}
}

func output(t *testing.T, cfg config) string {
	t.Helper()
	var b strings.Builder
	if err := run(&b, cfg); err != nil {
		t.Fatalf("run(%+v): %v", cfg, err)
	}
	return b.String()
}

// abTok is the vocabulary of abText, and of every text of ą, b and newlines
// that run takes, randomLines and the cuts of abText.
var abTok = tokenizer.NewChar(abText)

// abSplit returns text, a text of ą, b and newlines, cut to its first cut
// characters if cut > 0, as ids of abTok and its split, as run makes them.
func abSplit(t *testing.T, text string, cut int) ([]int, dataset.Positions) {
	t.Helper()
	if cut > 0 {
		text = string([]rune(text)[:cut])
	}
	ids, err := abTok.Encode(text)
	if err != nil {
		t.Fatal(err)
	}
	return ids, dataset.ChunkSplit(len(ids), 1000, 0.1, 0.1, 1).From(mlp.MaxContext)
}

// bitsPerByte returns the bits per byte that run should print for a loss of
// nats on the positions pos of ids, ids of abTok: ą (id 2) takes two bytes, the
// others one, and only the positions scored count (D16 of tasks/06-bpe.md).
func bitsPerByte(nats float64, ids, pos []int) float64 {
	n := len(pos)
	for _, t := range pos {
		if ids[t] == 2 {
			n++
		}
	}
	return nats / math.Ln2 * float64(len(pos)) / float64(n)
}

// sampleOf returns the positions of the train loss of a run of cfg.
func sampleOf(cfg config, train dataset.Ranges, val []int) []int {
	return trainer.Config{Seed: cfg.seed + 1}.Sample(train, val)
}

// randomLines returns n characters of lines of an ą, then 1 to 3 b's drawn
// with seed, then a newline. Unlike abText's, its chunks are different texts.
func randomLines(n int, seed uint64) string {
	rng := tensor.NewRNG(seed)
	var text []rune
	for len(text) < n {
		text = append(text, 'ą')
		text = append(text, []rune(strings.Repeat("b", 1+int(3*rng.Float64())))...)
		text = append(text, '\n')
	}
	return string(text[:n])
}

// trainByHand trains the model of cfg on the corpus file in cfg.data, a text
// of ą, b and newlines, cut as cfg says, as run should: mlp.New with the
// layers, the norm, the skips, the gain and the seed, trainer.Run on the train
// chunks that KeepChunks keeps with the split's seed, with seed + 1, the rate
// dropping at drop·steps rounded, or warming up over -warmup steps and then
// following a cosine to lr/10 at the end, the gradient clipped at -clip, and
// the optimizer of cfg: SGD with its momentum and L2, Adam with its β₂ and
// L2, or AdamW with its β₂ and decay, both at β₁ = 0.9. It returns the model
// and the log.
func trainByHand(t *testing.T, cfg config) (*mlp.Model, []trainer.Point) {
	t.Helper()
	text, err := os.ReadFile(filepath.Join(cfg.data, corpusFile))
	if err != nil {
		t.Fatal(err)
	}
	ids, s := abSplit(t, string(text), cfg.cut)
	train := dataset.KeepChunks(s.Train, 1000, cfg.trainFrac, 1)
	m := mlp.New(mlp.Config{V: 3, Context: cfg.context, Emb: cfg.emb, Hidden: cfg.hidden, Layers: cfg.layers,
		Act: cfg.act, Norm: cfg.norm, Residual: cfg.residual, Gain: cfg.gain}, tensor.NewRNG(cfg.seed))
	var opt optim.Optimizer
	switch cfg.opt {
	case "adam":
		opt = optim.NewAdam(m.Params(), 0.9, cfg.beta2, cfg.l2)
	case "adamw":
		opt = optim.NewAdamW(m.Params(), 0.9, cfg.beta2, cfg.wd)
	default:
		opt = optim.NewSGD(m.Params(), float32(cfg.momentum), float32(cfg.l2))
	}
	lr := optim.Drop(float32(cfg.lr), int(math.Round(cfg.drop*float64(cfg.steps))))
	if cfg.sched == "cosine" {
		lr = optim.WarmupCosine(float32(cfg.lr), float32(cfg.lr)/10, cfg.warmup, cfg.steps)
	}
	return m, trainer.Run(m, dataset.Uint16s(ids), train, s.Val.List(), opt, trainer.Config{
		Batch: cfg.batch, Steps: cfg.steps, Every: cfg.every, LR: lr, Clip: cfg.clip, Seed: cfg.seed + 1})
}

// sampleByHand returns the sample of m after the ids prompt that run should
// print: n characters drawn with the seed + 2 of cfg, decoded.
func sampleByHand(t *testing.T, cfg config, m *mlp.Model, prompt []uint16) string {
	t.Helper()
	sample, err := abTok.Decode(dataset.Ints(m.Sample(tensor.NewRNG(cfg.seed+2), prompt, cfg.n, nil)))
	if err != nil {
		t.Fatal(err)
	}
	return sample
}

// TestRun: the report of a small model on abText. The split and the baseline
// are dataset's and bigram's; the parameters are V·d + n·d·H + H + H·V + V =
// 6 + 16 + 4 + 12 + 3 = 41; the progress lines are the log of trainer.Run, with the
// seeds and the drop that run passes, to the 4 decimals printed; the final
// losses are the last point's, in bits per byte over the bytes of the train
// sample and of val; the sample is the trained model's after the prompt "\n"
// padded to the context of 2, two newlines, with the seed + 2. The same flags
// give the same output, and another seed another.
func TestRun(t *testing.T) {
	cfg := smallConfig(testutil.CorpusDir(t, abText))
	out := output(t, cfg)

	ids, s := abSplit(t, abText, 0)
	baseline, alpha := bigram.Baseline(ids, s.Train.List(), s.Val.List(), 3)
	m, log := trainByHand(t, cfg)
	want := []string{
		"shakespeare: 12000 characters in 16000 bytes, V = 3 distinct (ln V = 1.0986 nats)\n",
		fmt.Sprintf("split by chunks of 1000 from position 16: train %d, val %d, test %d positions\n", s.Train.Len(), s.Val.Len(), s.Test.Len()),
		fmt.Sprintf("baseline: the counted bigram, alpha = %v: val %.4f\n", alpha, baseline),
		"model: n = 2, d = 2, H = 4, tanh: 41 parameters\n",
		fmt.Sprintf("training: 30 steps of 8 positions (%.2f epochs), lr 0.3, lr/10 from step 24, l2 0, seed 1\n", 240/float64(s.Train.Len())),
	}
	for _, p := range log {
		want = append(want, fmt.Sprintf("step %2d  batch %6.4f  train %.4f  val %.4f\n", p.Step, p.Batch, p.Train, p.Val))
	}
	end := log[len(log)-1]
	for _, part := range []struct {
		name string
		nats float64
		pos  []int
		note string
	}{{"train", end.Train, sampleOf(cfg, s.Train, s.Val.List()), fmt.Sprintf(" (a sample of %d positions)", s.Val.Len())}, {"val  ", end.Val, s.Val.List(), ""}} {
		want = append(want, fmt.Sprintf("%s loss %.4f nats = %.3f bits per character = %.3f bits per byte%s\n",
			part.name, part.nats, part.nats/math.Ln2, bitsPerByte(part.nats, ids, part.pos), part.note))
	}
	want = append(want, "\nsample of 20 characters after \"\\n\", seed 3:\n"+sampleByHand(t, cfg, m, []uint16{0, 0})+"\n")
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
// longest context, which change the training line and the numbers; three
// layers, with the activation's gain and with a gain of 1, which change the
// model line: 41 + 2·(H² + H) = 81 parameters; a LayerNorm in one layer and
// in three, and a BatchNorm in three, which name it, with 2H more parameters
// per layer, 49 and 105; and the skips of three layers, without a norm and
// with LayerNorm, which are named and add no parameter; and the optimizers:
// SGD with momentum, Adam with and without L2 and with another β₂, and AdamW,
// which the training line names after the rate, with their λ; the cosine
// schedule, with and without a warmup and over no steps, which the line names
// in place of the drop; and clipping, which it names after the λ, and which
// adds the norms and the clipped steps to the progress lines, at a norm that
// some steps are above. Each is the log of trainer.Run with what run passes, and
// none stops early.
func TestRunVariants(t *testing.T) {
	dir := testutil.CorpusDir(t, abText)
	tests := []struct {
		name   string
		change func(*config)
		line   string // a line of the report that the change makes, or its end
	}{
		{"no steps", func(c *config) { c.steps = 0 }, "training: 0 steps of 8 positions (0.00 epochs), lr 0.3, l2 0, seed 1\n"},
		{"no drop", func(c *config) { c.drop = 1 }, ", lr 0.3, l2 0, seed 1\n"},
		{"a drop at step 0", func(c *config) { c.steps, c.drop = 1, 0.4 }, ", lr 0.3, l2 0, seed 1\n"},
		{"a drop at 28.999…", func(c *config) { c.steps, c.drop = 100, 0.29 }, ", lr/10 from step 29, l2 0, seed 1\n"},
		{"l2", func(c *config) { c.l2 = 0.01 }, ", lr/10 from step 24, l2 0.01, seed 1\n"},
		{"gelu, the longest context", func(c *config) { c.act, c.context = "gelu", mlp.MaxContext }, ", lr/10 from step 24, l2 0, seed 1\n"},
		{"three layers", func(c *config) { c.layers = 3 }, "model: n = 2, d = 2, H = 4, L = 3, tanh: 81 parameters\n"},
		{"three layers, gain 1", func(c *config) { c.layers, c.gain = 3, 1 }, "model: n = 2, d = 2, H = 4, L = 3, gain 1, tanh: 81 parameters\n"},
		{"LayerNorm", func(c *config) { c.norm = "layer" }, "model: n = 2, d = 2, H = 4, LayerNorm, tanh: 49 parameters\n"},
		{"three layers, LayerNorm", func(c *config) { c.layers, c.norm = 3, "layer" }, "model: n = 2, d = 2, H = 4, L = 3, LayerNorm, tanh: 105 parameters\n"},
		{"three layers, BatchNorm", func(c *config) { c.layers, c.norm = 3, "batch" }, "model: n = 2, d = 2, H = 4, L = 3, BatchNorm, tanh: 105 parameters\n"},
		{"three layers, residual", func(c *config) { c.layers, c.residual = 3, true }, "model: n = 2, d = 2, H = 4, L = 3, residual, tanh: 81 parameters\n"},
		{"three layers, residual, LayerNorm", func(c *config) { c.layers, c.residual, c.norm = 3, true, "layer" },
			"model: n = 2, d = 2, H = 4, L = 3, residual, LayerNorm, tanh: 105 parameters\n"},
		{"momentum", func(c *config) { c.momentum, c.lr = 0.9, 0.03 }, ", lr 0.03, lr/10 from step 24, momentum 0.9, l2 0, seed 1\n"},
		{"momentum, l2", func(c *config) { c.momentum, c.lr, c.l2 = 0.5, 0.1, 0.01 }, ", lr 0.1, lr/10 from step 24, momentum 0.5, l2 0.01, seed 1\n"},
		{"adam", func(c *config) { c.opt, c.lr, c.lrGiven = "adam", 0.01, true }, ", lr 0.01, lr/10 from step 24, Adam, β₂ 0.999, l2 0, seed 1\n"},
		{"adam, l2, β₂ 0.95", func(c *config) { c.opt, c.lr, c.lrGiven, c.l2, c.beta2 = "adam", 0.01, true, 0.01, 0.95 },
			", lr 0.01, lr/10 from step 24, Adam, β₂ 0.95, l2 0.01, seed 1\n"},
		{"adamw", func(c *config) { c.opt, c.lr, c.lrGiven, c.wd = "adamw", 0.01, true, 0.1 },
			", lr 0.01, lr/10 from step 24, AdamW, β₂ 0.999, weight decay 0.1, seed 1\n"},
		{"cosine", func(c *config) { c.sched = "cosine" }, ", lr 0.3, cosine to lr/10 at step 30, l2 0, seed 1\n"},
		{"warmup, cosine", func(c *config) { c.sched, c.warmup = "cosine", 5 }, ", lr 0.3, warmup 5 steps, cosine to lr/10 at step 30, l2 0, seed 1\n"},
		{"cosine over no steps", func(c *config) { c.sched, c.steps = "cosine", 0 }, ", lr 0.3, cosine to lr/10 at step 0, l2 0, seed 1\n"},
		{"clip", func(c *config) { c.clip = 0.5 }, ", lr 0.3, lr/10 from step 24, l2 0, clip at norm 0.5, seed 1\n"},
		{"adamw, warmup, cosine, clip", func(c *config) {
			c.opt, c.lr, c.lrGiven, c.wd, c.sched, c.warmup, c.clip = "adamw", 0.01, true, 0.01, "cosine", 3, 0.5
		}, ", lr 0.01, warmup 3 steps, cosine to lr/10 at step 30, AdamW, β₂ 0.999, weight decay 0.01, clip at norm 0.5, seed 1\n"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg := smallConfig(dir)
			tt.change(&cfg)
			out := output(t, cfg)
			if !strings.Contains(out, tt.line) {
				t.Errorf("output lacks %q:\n%s", tt.line, out)
			}
			_, log := trainByHand(t, cfg)
			digits := len(fmt.Sprint(cfg.steps))
			clipped := 0
			for _, p := range log {
				line := fmt.Sprintf("step %*d  batch %6.4f  train %.4f  val %.4f", digits, p.Step, p.Batch, p.Train, p.Val)
				if cfg.clip > 0 {
					line += fmt.Sprintf("  norm %6.3f  max %6.3f  clipped %d", p.Norm, p.MaxNorm, p.Clipped)
				}
				if !strings.Contains(out, line+"\n") {
					t.Errorf("output lacks %q:\n%s", line, out)
				}
				clipped += p.Clipped
			}
			if cfg.clip > 0 && clipped == 0 {
				t.Errorf("clipping at %v clipped no step: the case cannot tell whether run clips", cfg.clip)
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
// the log up to the stop. A model that diverged gives no sample, whether
// training stopped or its last step left a val loss that is not finite,
// which no later minibatch loss was there to catch (2 steps at the same rate).
func TestRunDiverging(t *testing.T) {
	const noSample = "\nno sample from a model that diverged\n"
	cfg := smallConfig(testutil.CorpusDir(t, abText))
	cfg.lr, cfg.steps, cfg.csv = 1e30, 50, filepath.Join(t.TempDir(), "loss.csv")
	out := output(t, cfg)
	_, log := trainByHand(t, cfg)
	end := log[len(log)-1]
	if !(end.Step < 50) {
		t.Fatalf("the log ends at step %d of 50: the rate does not make the loss diverge", end.Step)
	}
	if line := fmt.Sprintf("training stopped at step %d: the minibatch loss is not finite\n", end.Step); !strings.Contains(out, line) {
		t.Errorf("output lacks %q:\n%s", line, out)
	}
	if !strings.HasSuffix(out, noSample) {
		t.Errorf("output does not end with %q:\n%s", noSample, out)
	}
	checkCSV(t, cfg.csv, log)

	cfg.steps, cfg.csv = 2, ""
	out = output(t, cfg)
	_, log = trainByHand(t, cfg)
	if end := log[len(log)-1]; end.Stopped() || !end.Diverged() {
		t.Fatalf("2 steps at lr 1e30 end with %+v, want no stop and a val loss that is not finite", end)
	}
	if !strings.HasSuffix(out, noSample) || strings.Contains(out, "training stopped") {
		t.Errorf("output does not end with %q, or says that training stopped:\n%s", noSample, out)
	}
}

// TestRunSample: the sample continues the prompt, in which \n is a newline,
// padded in front with newlines to the context; a prompt as long as the
// context or longer is not padded, and only its last n characters matter; an
// empty prompt is all padding; -n 0 prints an empty sample. The header quotes
// the prompt as it is read. Each sample is Sample of the trained model with
// the seed + 2, so another seed draws another one.
func TestRunSample(t *testing.T) {
	dir := testutil.CorpusDir(t, abText)
	tests := []struct {
		prompt string
		n      int
		quoted string   // the prompt in the header
		ids    []uint16 // the context: "\n" = 0, b = 1, ą = 2
	}{
		{`\n`, 20, `"\n"`, []uint16{0, 0}},
		{"b", 20, `"b"`, []uint16{0, 1}},
		{"", 20, `""`, []uint16{0, 0}},
		{"ąb", 20, `"ąb"`, []uint16{2, 1}},
		{`bb\nąb\n`, 50, `"bb\nąb\n"`, []uint16{1, 0}},
		{`\n`, 0, `"\n"`, []uint16{0, 0}},
	}
	for _, tt := range tests {
		t.Run(fmt.Sprintf("%q, n = %d", tt.prompt, tt.n), func(t *testing.T) {
			for _, seed := range []uint64{1, 2} {
				cfg := smallConfig(dir)
				cfg.prompt, cfg.n, cfg.seed = tt.prompt, tt.n, seed
				out := output(t, cfg)
				m, _ := trainByHand(t, cfg)
				want := fmt.Sprintf("\nsample of %d characters after %s, seed %d:\n%s\n", tt.n, tt.quoted, seed+2, sampleByHand(t, cfg, m, tt.ids))
				if !strings.HasSuffix(out, want) {
					t.Errorf("seed %d: output does not end with %q:\n%s", seed, want, out)
				}
			}
		})
	}
}

// TestRunCut: -cut keeps the first characters of the text. 10,003 characters
// of abText are 3,334 lines "ąb" and an ą, 13,338 bytes, and 11 chunks, one of
// them in val; the report is that of the cut text, and the chart's title
// names the cut. abText cut to all its 12,000 characters is abText, and so is
// abText followed by "xyz" cut to 12,000 (V = 3, not 6): the same report but
// for the name.
func TestRunCut(t *testing.T) {
	cfg := smallConfig(testutil.CorpusDir(t, abText))
	cfg.cut, cfg.svg = 10003, filepath.Join(t.TempDir(), "loss.svg")
	out := output(t, cfg)
	m, log := trainByHand(t, cfg)
	_, s := abSplit(t, abText, cfg.cut)
	want := []string{
		"shakespeare, its first 10003 characters: 10003 characters in 13338 bytes, V = 3 distinct (ln V = 1.0986 nats)\n",
		fmt.Sprintf("split by chunks of 1000 from position 16: train %d, val %d, test %d positions\n", s.Train.Len(), s.Val.Len(), s.Test.Len()),
		fmt.Sprintf("step %2d  batch %6.4f  train %.4f  val %.4f\n", log[len(log)-1].Step, log[len(log)-1].Batch, log[len(log)-1].Train, log[len(log)-1].Val),
		"\nsample of 20 characters after \"\\n\", seed 3:\n" + sampleByHand(t, cfg, m, []uint16{0, 0}) + "\n",
	}
	for _, line := range want {
		if !strings.Contains(out, line) {
			t.Errorf("output lacks %q:\n%s", line, out)
		}
	}
	if s.Val.Len() != 1000 {
		t.Errorf("the cut text has %d val positions, want one chunk", s.Val.Len())
	}
	if svg, err := os.ReadFile(cfg.svg); err != nil || !strings.Contains(string(svg), "MLP on shakespeare, its first 10003 characters: n = 2") {
		t.Errorf("the chart's title does not name the cut (%v):\n%s", err, svg)
	}

	_, whole, _ := strings.Cut(output(t, smallConfig(testutil.CorpusDir(t, abText))), "\n")
	for _, text := range []string{abText, abText + "xyz"} {
		cfg = smallConfig(testutil.CorpusDir(t, text))
		cfg.cut = 12000
		first, rest, _ := strings.Cut(output(t, cfg), "\n")
		if want := "shakespeare, its first 12000 characters: 12000 characters in 16000 bytes, V = 3 distinct (ln V = 1.0986 nats)"; first != want {
			t.Errorf("%d characters cut to 12000: first line %q, want %q", len([]rune(text)), first, want)
		}
		if rest != whole {
			t.Errorf("%d characters cut to 12000 report\n%s\nwant, as abText:\n%s", len([]rune(text)), rest, whole)
		}
	}
}

// TestRunTrainFrac: -train-frac keeps whole train chunks with the split's
// seed, ⌊f·10⌋ of abText's 10. The report says how many positions; the
// baseline is counted on them, and the epochs and the progress lines are
// those of trainer.Run on them. Half the chunks are more than val's one, so the
// train loss is on a sample as large as val; a tenth is one chunk, no more
// than val, so it is on all of train (D7).
func TestRunTrainFrac(t *testing.T) {
	dir := testutil.CorpusDir(t, abText)
	ids, s := abSplit(t, abText, 0)
	for _, tt := range []struct {
		frac   float64
		chunks int
		all    bool // whether the train loss is on all of train
	}{{0.5, 5, false}, {0.1, 1, true}} {
		t.Run(fmt.Sprint(tt.frac), func(t *testing.T) {
			cfg := smallConfig(dir)
			cfg.trainFrac = tt.frac
			out := output(t, cfg)
			kept := dataset.KeepChunks(s.Train, 1000, tt.frac, 1)
			if n := kept.Len(); n > tt.chunks*1000 || n <= (tt.chunks-1)*1000 {
				t.Fatalf("KeepChunks kept %d positions, want %d chunks", n, tt.chunks)
			}
			baseline, alpha := bigram.Baseline(ids, kept.List(), s.Val.List(), 3)
			note := " (a sample of 1000 positions)"
			if tt.all {
				note = fmt.Sprintf(" (all %d positions)", kept.Len())
			}
			_, log := trainByHand(t, cfg)
			end := log[len(log)-1]
			want := []string{
				fmt.Sprintf("train-frac %v: %d of the %d train positions, in whole chunks\n", tt.frac, kept.Len(), s.Train.Len()),
				fmt.Sprintf("baseline: the counted bigram, alpha = %v: val %.4f\n", alpha, baseline),
				fmt.Sprintf("training: 30 steps of 8 positions (%.2f epochs), lr 0.3, lr/10 from step 24", 240/float64(kept.Len())),
				fmt.Sprintf("train loss %.4f nats = %.3f bits per character = %.3f bits per byte%s\n",
					end.Train, end.Train/math.Ln2, bitsPerByte(end.Train, ids, sampleOf(cfg, kept, s.Val.List())), note),
			}
			for _, p := range log {
				want = append(want, fmt.Sprintf("step %2d  batch %6.4f  train %.4f  val %.4f\n", p.Step, p.Batch, p.Train, p.Val))
			}
			for _, line := range want {
				if !strings.Contains(out, line) {
					t.Errorf("output lacks %q:\n%s", line, out)
				}
			}
		})
	}
}

// TestRunTest: -test adds recipe.PrintTest's lines of the trained model, scored
// by its Losses, right after the val loss and before the sample. Without it,
// TestRun's report has no test line. The text has random lines in 30 chunks,
// so that val and test differ and each has 3 chunks to spread over: every chunk
// of abText is the same text, and its val and test losses agree.
func TestRunTest(t *testing.T) {
	text := randomLines(30000, 1)
	cfg := smallConfig(testutil.CorpusDir(t, text))
	cfg.test = true
	out := output(t, cfg)
	ids, s := abSplit(t, text, 0)
	m, log := trainByHand(t, cfg)
	c, err := recipe.Load(cfg.data, cfg.recipe())
	if err != nil {
		t.Fatal(err)
	}
	val := log[len(log)-1].Val
	var test strings.Builder
	c.PrintTest(cli.NewPrinter(&test), func(pos []int) []float64 { return m.Losses(dataset.Uint16s(ids), pos) }, "")
	want := fmt.Sprintf("\nval   loss %.4f nats = %.3f bits per character = %.3f bits per byte\n%s\nsample of",
		val, val/math.Ln2, bitsPerByte(val, ids, s.Val.List()), test.String())
	if !strings.Contains(out, want) || strings.Contains(test.String(), "NaN") {
		t.Errorf("output lacks %q before the sample:\n%s", want, out)
	}
}

// TestRunBytesOfEachPart: bits per byte count the bytes of the positions that
// each loss scored, not the whole text's bytes per character (D16 of
// tasks/06-bpe.md). In this text the chunks of val and test are b's and
// newlines, one byte each, and those of train are mostly ą's, two bytes each:
// 21,000 bytes in 12,000 characters. So val's and test's bits per byte are
// their bits per character, not 12/21 of them, and train's are a little over
// half of its bits per character.
func TestRunBytesOfEachPart(t *testing.T) {
	_, val, test := dataset.Parts(12, 0.1, 0.1, 1)
	var text strings.Builder
	for c := range 12 {
		line := "ąąąąąąąąą\n"
		if slices.Contains(val, c) || slices.Contains(test, c) {
			line = "bbbbbbbbb\n"
		}
		text.WriteString(strings.Repeat(line, 100))
	}
	cfg := smallConfig(testutil.CorpusDir(t, text.String()))
	cfg.test = true
	out := output(t, cfg)
	ids, s := abSplit(t, text.String(), 0)
	m, log := trainByHand(t, cfg)
	end, nats := log[len(log)-1], m.Loss(dataset.Uint16s(ids), s.Test.List())
	for _, line := range []string{
		fmt.Sprintf("val   loss %.4f nats = %.3[2]f bits per character = %.3[2]f bits per byte\n", end.Val, end.Val/math.Ln2),
		fmt.Sprintf("test  loss %.4f nats = %.3[2]f bits per character = %.3[2]f bits per byte, perplexity %.3[3]f per character = %.3[3]f per byte\n",
			nats, nats/math.Ln2, math.Exp(nats)),
		fmt.Sprintf("train loss %.4f nats = %.3f bits per character = %.3f bits per byte (a sample of %d positions)\n", end.Train, end.Train/math.Ln2,
			bitsPerByte(end.Train, ids, sampleOf(cfg, s.Train, s.Val.List())), s.Val.Len()),
	} {
		if !strings.Contains(out, line) {
			t.Errorf("output lacks %q:\n%s", line, out)
		}
	}
}

// checkCSV fails t unless the CSV file path reads back, with plot.ReadCSV, as
// the header step,batch,train,val,norm,max_norm,clipped and then log, to the
// bit; a NaN only as a NaN, since text does not keep the bits of its payload.
func checkCSV(t *testing.T, path string, log []trainer.Point) {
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
	const want = "step,batch,train,val,norm,max_norm,clipped"
	if strings.Join(header, ",") != want || len(cols[0]) != len(log) {
		t.Fatalf("CSV with header %v and %d rows, want %s and %d", header, len(cols[0]), want, len(log))
	}
	for k, p := range log {
		row := make([]float64, len(cols))
		for j := range cols {
			row[j] = cols[j][k]
		}
		if !slices.EqualFunc(row, []float64{float64(p.Step), p.Batch, p.Train, p.Val, p.Norm, p.MaxNorm, float64(p.Clipped)}, testutil.Same) {
			t.Errorf("CSV row %d = %v, want %+v", k, row, p)
		}
	}
}

// TestRunFiles: -csv writes the log, which reads back to the bit, and -svg
// draws it: the chart is, byte for byte, plot.Lines of the three losses
// against the step, under the title of the run, which names the layers, the
// skips, the gain and the norm of a deep model as the report does.
func TestRunFiles(t *testing.T) {
	cfg := smallConfig(testutil.CorpusDir(t, abText))
	dir := t.TempDir()
	cfg.csv, cfg.svg = filepath.Join(dir, "loss.csv"), filepath.Join(dir, "loss.svg")
	output(t, cfg)
	_, log := trainByHand(t, cfg)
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

	cfg.layers, cfg.residual, cfg.gain, cfg.norm = 3, true, 1, "layer"
	cfg.opt, cfg.lr, cfg.lrGiven = "adamw", 0.01, true
	output(t, cfg)
	const title = "MLP on shakespeare: n = 2, d = 2, H = 4, L = 3, residual, gain 1, LayerNorm, tanh, AdamW, β₂ 0.999, lr 0.01"
	if svg, err := os.ReadFile(cfg.svg); err != nil || !strings.Contains(string(svg), title) {
		t.Errorf("the chart of a deep model lacks the title %q (%v):\n%s", title, err, svg)
	}
}

// TestGiven: -lr is given when it is set, even to its default, and not when
// only other flags are, or none. Visit goes through the flags in the order of
// their names, so -l2 comes before -lr and -steps after it.
func TestGiven(t *testing.T) {
	for _, tt := range []struct {
		args []string
		want bool
	}{
		{[]string{"-lr", "0.3"}, true},
		{[]string{"-steps", "10", "-lr=1e-3", "-l2", "0.1"}, true},
		{[]string{"-l2", "0.1", "-steps", "10"}, false},
		{nil, false},
	} {
		fs := flag.NewFlagSet("mlp", flag.ContinueOnError)
		fs.Float64("lr", recipe.Phase4().LR, "")
		fs.Float64("l2", 0, "")
		fs.Int("steps", 0, "")
		if err := fs.Parse(tt.args); err != nil {
			t.Fatalf("Parse(%q): %v", tt.args, err)
		}
		if got := given(fs, "lr"); got != tt.want {
			t.Errorf("given(%q, lr) = %v, want %v", tt.args, got, tt.want)
		}
	}
}

// fetchHint is the hint in the error of a missing corpus file, and only there.
const fetchHint = "run go run ./cmd/fetch"

func TestRunErrors(t *testing.T) {
	dir := testutil.CorpusDir(t, abText)
	tests := []struct {
		name   string
		change func(*config)
		want   string // a substring of the error
	}{
		{"unknown activation", func(c *config) { c.act = "relu" }, `unknown activation "relu"`},
		{"unknown normalization", func(c *config) { c.norm = "group" }, `unknown normalization "group"`},
		{"BatchNorm on batches of one", func(c *config) { c.norm, c.batch = "batch", 1 }, "batch = 1 with BatchNorm, want ≥ 2"},
		{"context 0", func(c *config) { c.context = 0 }, "context = 0"},
		{"context above the longest", func(c *config) { c.context = mlp.MaxContext + 1 }, "context = 17"},
		{"emb 0", func(c *config) { c.emb = 0 }, "emb = 0"},
		{"hidden 0", func(c *config) { c.hidden = 0 }, "hidden = 0"},
		{"layers 0", func(c *config) { c.layers = 0 }, "layers = 0"},
		{"negative gain", func(c *config) { c.layers, c.gain = 3, -1 }, "gain = -1, want"},
		{"NaN gain", func(c *config) { c.layers, c.gain = 3, math.NaN() }, "gain = NaN, want"},
		{"gain beyond float32", func(c *config) { c.layers, c.gain = 3, 1e39 }, "gain = 1e+39, want"},
		{"gain with one layer", func(c *config) { c.gain = 1 }, "gain = 1 with layers = 1"},
		{"residual with one layer", func(c *config) { c.residual = true }, "residual with layers = 1"},
		{"batch 0", func(c *config) { c.batch = 0 }, "batch = 0"},
		{"every 0", func(c *config) { c.every = 0 }, "every = 0"},
		{"negative steps", func(c *config) { c.steps = -1 }, "negative number of steps"},
		{"negative cut", func(c *config) { c.cut = -1 }, "cut = -1"},
		{"negative n", func(c *config) { c.n = -1 }, "n = -1"},
		{"cut beyond the text", func(c *config) { c.cut = 12001 }, "cut = 12001, but shakespeare has 12000 characters"},
		{"cut to one character", func(c *config) { c.cut = 1 }, "its first 1 characters has 1 characters, too few"},
		{"cut too short for val", func(c *config) { c.cut = 9000 }, "its first 9000 characters has 9000 characters, too few"},
		{"prompt outside the vocabulary", func(c *config) { c.prompt = "bx" }, `prompt "bx"`},
		{"lr 0", func(c *config) { c.lr = 0 }, "lr = 0"},
		{"NaN lr", func(c *config) { c.lr = math.NaN() }, "lr = NaN"},
		{"lr beyond float32", func(c *config) { c.lr = 1e39 }, "lr = 1e+39"},
		{"lr whose tenth is 0 in float32", func(c *config) { c.lr = 1e-45 }, "lr = 1e-45, want"},
		{"a warmup whose first rate is 0 in float32", func(c *config) { c.lr, c.sched, c.warmup = 1e-44, "cosine", 20 },
			"lr = 1e-44 gives step 0 the rate 0 in float32"},
		{"unknown schedule", func(c *config) { c.sched = "linear" }, `unknown schedule "linear"`},
		{"negative warmup", func(c *config) { c.sched, c.warmup = "cosine", -1 }, "warmup = -1, want 0 to steps = 30"},
		{"warmup beyond the steps", func(c *config) { c.sched, c.warmup = "cosine", 31 }, "warmup = 31, want 0 to steps = 30"},
		{"drop with cosine", func(c *config) { c.sched, c.drop = "cosine", 0.5 }, "drop = 0.5 with -sched cosine"},
		{"drop 0 with cosine", func(c *config) { c.sched, c.drop = "cosine", 0 }, "drop = 0 with -sched cosine"},
		{"warmup with drop", func(c *config) { c.warmup = 10 }, "warmup = 10 with -sched drop"},
		{"negative clip", func(c *config) { c.clip = -1 }, "clip = -1, want"},
		{"NaN clip", func(c *config) { c.clip = math.NaN() }, "clip = NaN, want"},
		{"infinite clip", func(c *config) { c.clip = math.Inf(1) }, "clip = +Inf, want"},
		{"train-frac 0", func(c *config) { c.trainFrac = 0 }, "train-frac = 0, want"},
		{"train-frac above 1", func(c *config) { c.trainFrac = 1.01 }, "train-frac = 1.01, want"},
		{"NaN train-frac", func(c *config) { c.trainFrac = math.NaN() }, "train-frac = NaN, want"},
		{"train-frac that keeps no chunk", func(c *config) { c.trainFrac = 0.09 }, "train-frac = 0.09 keeps none of the train chunks of shakespeare"},
		{"drop 0", func(c *config) { c.drop = 0 }, "drop = 0"},
		{"drop above 1", func(c *config) { c.drop = 1.5 }, "drop = 1.5"},
		{"NaN drop", func(c *config) { c.drop = math.NaN() }, "drop = NaN"},
		{"negative l2", func(c *config) { c.l2 = -0.1 }, "l2 = -0.1"},
		{"NaN l2", func(c *config) { c.l2 = math.NaN() }, "l2 = NaN"},
		{"l2 beyond float32", func(c *config) { c.l2 = 1e39 }, "l2 = 1e+39"},
		{"unknown optimizer", func(c *config) { c.opt = "lion" }, `unknown optimizer "lion"`},
		{"momentum 1", func(c *config) { c.momentum = 1 }, "momentum = 1, want"},
		{"momentum 1 in float32", func(c *config) { c.momentum = 0.99999999 }, "momentum = 0.99999999, want"},
		{"negative momentum", func(c *config) { c.momentum = -0.5 }, "momentum = -0.5, want"},
		{"NaN momentum", func(c *config) { c.momentum = math.NaN() }, "momentum = NaN, want"},
		{"beta2 1", func(c *config) { c.opt, c.lrGiven, c.beta2 = "adam", true, 1 }, "beta2 = 1, want"},
		{"negative beta2", func(c *config) { c.opt, c.lrGiven, c.beta2 = "adam", true, -0.5 }, "beta2 = -0.5, want"},
		{"NaN beta2", func(c *config) { c.opt, c.lrGiven, c.beta2 = "adam", true, math.NaN() }, "beta2 = NaN, want"},
		{"negative wd", func(c *config) { c.opt, c.lrGiven, c.wd = "adamw", true, -0.1 }, "wd = -0.1, want"},
		{"NaN wd", func(c *config) { c.opt, c.lrGiven, c.wd = "adamw", true, math.NaN() }, "wd = NaN, want"},
		{"wd beyond float32", func(c *config) { c.opt, c.lrGiven, c.wd = "adamw", true, 1e39 }, "wd = 1e+39, want"},
		{"momentum with adam", func(c *config) { c.opt, c.lrGiven, c.momentum = "adam", true, 0.9 }, "momentum = 0.9 with -opt adam"},
		{"momentum with adamw", func(c *config) { c.opt, c.lrGiven, c.momentum = "adamw", true, 0.9 }, "momentum = 0.9 with -opt adamw"},
		{"beta2 with sgd", func(c *config) { c.beta2 = 0.95 }, "beta2 = 0.95 with -opt sgd"},
		{"beta2 0 with sgd", func(c *config) { c.beta2 = 0 }, "beta2 = 0 with -opt sgd"},
		{"l2 with adamw", func(c *config) { c.opt, c.lrGiven, c.l2 = "adamw", true, 0.01 }, "l2 = 0.01 with -opt adamw"},
		{"wd with sgd", func(c *config) { c.wd = 0.01 }, "wd = 0.01 with -opt sgd"},
		{"wd with adam", func(c *config) { c.opt, c.lrGiven, c.wd = "adam", true, 0.01 }, "wd = 0.01 with -opt adam"},
		{"adam without lr", func(c *config) { c.opt = "adam" }, "-opt adam without -lr"},
		{"adamw without lr", func(c *config) { c.opt = "adamw" }, "-opt adamw without -lr"},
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
		if err := run(io.Discard, smallConfig(testutil.CorpusDir(t, text))); err == nil || strings.Contains(err.Error(), fetchHint) {
			t.Errorf("%s: run = %v, want an error without the hint", name, err)
		}
	}
	if err := run(io.Discard, smallConfig(testutil.CorpusDir(t, strings.Repeat("ąb\n", 3001)))); err != nil {
		t.Errorf("ten chunks: run = %v, want a val split of one chunk", err)
	}

	// A text without "\n" cannot pad a prompt shorter than the context of 2,
	// and needs no padding for one as long.
	cfg := smallConfig(testutil.CorpusDir(t, strings.Repeat("ab", 6000)))
	cfg.prompt = "a"
	if err := run(io.Discard, cfg); err == nil || !strings.Contains(err.Error(), `padding it needs "\n"`) {
		t.Errorf("a prompt to pad without a newline: run = %v, want an error about the padding", err)
	}
	cfg.prompt = "ba"
	if err := run(io.Discard, cfg); err != nil {
		t.Errorf("a prompt as long as the context without a newline: run = %v, want no error", err)
	}
}

// TestRunWriteErrors: a failed write, whichever one it is, is the error that
// run returns, and nothing is written after it, though training goes on; no
// file is written either.
func TestRunWriteErrors(t *testing.T) {
	cfg := smallConfig(testutil.CorpusDir(t, abText))
	all := testutil.FailAfter{N: math.MaxInt}
	if err := run(&all, cfg); err != nil {
		t.Fatal(err)
	}
	for n := range all.Calls {
		files := t.TempDir()
		cfg.csv, cfg.svg = filepath.Join(files, "loss.csv"), filepath.Join(files, "loss.svg")
		w := &testutil.FailAfter{N: n}
		if err := run(w, cfg); !errors.Is(err, testutil.ErrWrite) {
			t.Errorf("write %d of %d fails: run = %v, want the write error", n+1, all.Calls, err)
		}
		if w.Calls != n+1 {
			t.Errorf("write %d of %d fails: run made %d writes, want it to stop at once", n+1, all.Calls, w.Calls)
		}
		if entries, _ := os.ReadDir(files); len(entries) != 0 {
			t.Errorf("write %d of %d fails: run wrote %v", n+1, all.Calls, entries)
		}
	}
}

// TestRunRealCorpora: the real files (skipped if they were not fetched) give
// the split and the bigram baseline of step 1 of tasks/04-mlp.md, the
// parameters of the main model (derivation 1), and at step 0 the loss ln V on
// both splits (D5). Shakespeare cut to Pan Tadeusz's 445,642 characters (D12)
// has Pan Tadeusz's split, which depends only on the number of chunks and the
// seed, and 63 of the 65 characters. 3% of Shakespeare's 894 train chunks are
// 26 (step 10), none of them the first, partial one; with -test, the test
// loss at step 0 is ln V too. On the poem the two ways of counting bytes differ
// (D16 of tasks/06-bpe.md): 6.443 bits per character are 5.977 per byte of val's
// 47,427 bytes in 44,000 characters, 5.973 of test's 47,461, and 5.967 by the
// bytes per character of the whole text.
func TestRunRealCorpora(t *testing.T) {
	tests := []struct {
		corpus    string
		cut       int
		trainFrac float64
		want      []string
	}{
		{"shakespeare", 0, 0.03, []string{
			"train-frac 0.03: 26000 of the 893394 train positions, in whole chunks",
			"baseline: the counted bigram, alpha = 0.1: val 2.5097",
			"training: 0 steps of 64 positions (0.00 epochs)",
			"train loss 4.1744 nats = 6.022 bits per character = 6.022 bits per byte (all 26000 positions)",
			"test  loss 4.1744 nats",
		}},
		{"shakespeare", 445642, 1, []string{
			"shakespeare, its first 445642 characters: 445642 characters in 445642 bytes, V = 63 distinct (ln V = 4.1431 nats)",
			"split by chunks of 1000 from position 16: train 357626, val 44000, test 44000 positions",
			"baseline: the counted bigram, alpha = 0.1: val 2.4640",
			"model: n = 8, d = 16, H = 256, tanh: 50223 parameters",
			"step 0  batch    NaN  train 4.1431  val 4.1431",
		}},
		{"shakespeare", 0, 1, []string{
			"shakespeare: 1115394 characters in 1115394 bytes, V = 65 distinct (ln V = 4.1744 nats)",
			"split by chunks of 1000 from position 16: train 893394, val 111000, test 110984 positions",
			"baseline: the counted bigram, alpha = 0.01: val 2.4604",
			"model: n = 8, d = 16, H = 256, tanh: 50769 parameters",
			"step 0  batch    NaN  train 4.1744  val 4.1744",
		}},
		{"pan-tadeusz", 0, 1, []string{
			"pan-tadeusz: 445642 characters in 481182 bytes, V = 87 distinct (ln V = 4.4659 nats)",
			"split by chunks of 1000 from position 16: train 357626, val 44000, test 44000 positions",
			"baseline: the counted bigram, alpha = 0.03: val 2.5531",
			"model: n = 8, d = 16, H = 256, tanh: 56775 parameters",
			"step 0  batch    NaN  train 4.4659  val 4.4659",
			"val   loss 4.4659 nats = 6.443 bits per character = 5.977 bits per byte",
			"test  loss 4.4659 nats = 6.443 bits per character = 5.973 bits per byte",
		}},
	}
	for _, tt := range tests {
		t.Run(fmt.Sprintf("%s, cut %d, train-frac %v", tt.corpus, tt.cut, tt.trainFrac), func(t *testing.T) {
			testutil.Corpus(t, tt.corpus) // skips if the file is missing
			cfg := config{data: testutil.DataDir, corpus: tt.corpus, cut: tt.cut, trainFrac: tt.trainFrac, test: true,
				context: 8, emb: 16, hidden: 256, layers: 1, act: "tanh", norm: "none", batch: 64, accum: 1, steps: 0, every: 1, lr: 0.3, drop: 0.8,
				sched: "drop", opt: "sgd", beta2: optim.AdamBeta2, seed: 1}
			out := output(t, cfg)
			for _, want := range tt.want {
				if !strings.Contains(out, want) {
					t.Errorf("output lacks %q:\n%s", want, out)
				}
			}
		})
	}
}

// TestRecipeFlags: the flags of cmd/mlp that fix a run are the JSON keys of a
// recipe that an MLP reads, all but the model, which is the program, and a
// GPT's own: vocab, heads, untied, dropout (D10 of tasks/07-gpt.md), pos (D3 of
// tasks/11-modern.md) and kv-heads (derivation 8 there), and the precision,
// which a recipe leaves out at ""; the others are -data, -test and those
// of the sample and the files (D4 of tasks/05b-studio.md); with no flag, the
// recipe is phase 4's, which check accepts.
func TestRecipeFlags(t *testing.T) {
	b, err := json.Marshal(recipe.Recipe{})
	if err != nil {
		t.Fatal(err)
	}
	var keys map[string]any
	if err := json.Unmarshal(b, &keys); err != nil {
		t.Fatal(err)
	}
	own := map[string]bool{"data": true, "test": true, "n": true, "prompt": true, "csv": true, "svg": true}
	var flags, fields []string
	newFlags(&config{}).VisitAll(func(f *flag.Flag) {
		if !own[f.Name] {
			flags = append(flags, f.Name)
		}
	})
	unread := map[string]bool{"model": true, "vocab": true, "heads": true, "untied": true, "dropout": true, "pos": true, "kv-heads": true}
	for k := range keys {
		if !unread[k] {
			fields = append(fields, k)
		}
	}
	slices.Sort(fields) // VisitAll goes in the order of the names
	if !slices.Equal(flags, fields) {
		t.Errorf("the flags that fix a run are %v, the recipe's keys %v", flags, fields)
	}

	cfg, err := parse(nil)
	if err != nil || cfg.recipe() != recipe.Phase4() || check(cfg) != nil {
		t.Errorf("no flags: %v, recipe %+v, check %v; want phase 4's recipe %+v", err, cfg.recipe(), check(cfg), recipe.Phase4())
	}
}

// TestRecipeArgs: Args, parsed by cmd/mlp's flags, gives back the recipe,
// which check accepts, for both presets and for values at the edges of what
// Args writes: a float that needs 17 digits (the one after 0.3), a cut, a
// train fraction, a seed beyond 2⁵³; adam at SGD's default rate, which needs
// -lr all the same (without it parse leaves lrGiven unset, and check refuses
// it), and with β₂ = 0, which needs -beta2, whose default is 0.999; a cosine
// without warmup, no drop, and every other setting away from its default,
// micro-batches and a sample of the log included.
// Phase 4's flags are none, and phase 5's command in CLAUDE.md gives
// Phase5().
func TestRecipeArgs(t *testing.T) {
	sgd := recipe.Phase4()
	sgd.Corpus, sgd.Cut, sgd.TrainFrac, sgd.Context, sgd.Emb = "pan-tadeusz", 10003, 0.03, mlp.MaxContext, 24
	sgd.Layers, sgd.Hidden, sgd.Norm, sgd.Gain, sgd.Act = 3, 64, "batch", 1.5, "gelu"
	sgd.LR, sgd.Momentum, sgd.L2, sgd.Drop = math.Nextafter(0.3, 1), 0.9, 1e-4, 1
	sgd.Clip, sgd.Batch, sgd.Accum, sgd.Steps, sgd.Every, sgd.Eval, sgd.Seed = 0.5, 32, 4, 7, 1, 5000, 1<<63+1
	adam := recipe.Phase4()
	adam.Opt, adam.LR, adam.Beta2, adam.L2, adam.Sched, adam.Drop = "adam", 0.3, 0, 0.01, "cosine", 0
	adamw := recipe.Phase5()
	adamw.Residual, adamw.Beta2, adamw.WD, adamw.Warmup = false, 0.95, 0, 0
	for _, tt := range []struct {
		name string
		r    recipe.Recipe
	}{{"phase 4", recipe.Phase4()}, {"phase 5", recipe.Phase5()}, {"sgd", sgd}, {"adam", adam}, {"adamw", adamw}} {
		if err := tt.r.Check(); err != nil {
			t.Fatalf("%s: Check = %v", tt.name, err)
		}
		cfg, err := parse(tt.r.Args())
		if err != nil || cfg.recipe() != tt.r || check(cfg) != nil {
			t.Errorf("%s: the flags %q parse to %+v (%v, check %v), want %+v", tt.name, tt.r.Args(), cfg.recipe(), err, check(cfg), tt.r)
		}
	}
	if cfg, err := parse([]string{"-opt", "adam"}); err != nil || cfg.lrGiven || check(cfg) == nil {
		t.Errorf("-opt adam: parse %v, lrGiven %v, check %v; want an error: adam needs -lr", err, cfg.lrGiven, check(cfg))
	}
	if args := recipe.Phase4().Args(); len(args) != 0 {
		t.Errorf("Phase4().Args() = %q, want none: phase 4's recipe is cmd/mlp's defaults", args)
	}
	const phase5 = "-layers 8 -hidden 128 -norm layer -residual -act gelu -opt adamw -lr 3e-3 -wd 0.01 -sched cosine -warmup 500 -clip 2"
	if cfg, err := parse(strings.Fields(phase5)); err != nil || cfg.recipe() != recipe.Phase5() {
		t.Errorf("phase 5's command parses to %+v (%v), want Phase5() = %+v", cfg.recipe(), err, recipe.Phase5())
	}
}

// TestRecipeCSV: the first link of done-when 2 of tasks/05b-studio.md. cmd/mlp
// run with the flags of a recipe writes, byte for byte, the CSV of the log of
// recipe.New on recipe.Load's corpus trained with its TC, which is what
// cmd/studio will run. Both presets are shortened to 600 steps, past phase
// 5's warmup of 500, with a point every 200 of them.
func TestRecipeCSV(t *testing.T) {
	dir := testutil.CorpusDir(t, abText)
	for _, tt := range []struct {
		name string
		r    recipe.Recipe
	}{{"phase 4", recipe.Phase4()}, {"phase 5", recipe.Phase5()}} {
		t.Run(tt.name, func(t *testing.T) {
			r := tt.r
			r.Steps, r.Every = 600, 200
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
			if err := trainer.WriteCSV(&want, trainer.Run(x.Model, c.IDs, c.Train, c.Split.Val.List(), x.Opt, x.TC)); err != nil {
				t.Fatal(err)
			}
			got, err := os.ReadFile(path)
			if err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(got, want.Bytes()) {
				t.Errorf("cmd/mlp %q wrote\n%s\nwant recipe.New's log:\n%s", r.Args(), got, want.Bytes())
			}
			if n := bytes.Count(got, []byte("\n")); n != 5 {
				t.Errorf("the CSV has %d lines, want a header and the points at steps 0, 200, 400 and 600", n)
			}
		})
	}
}
