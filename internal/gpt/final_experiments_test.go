package gpt_test

import (
	"fmt"
	"io"
	"slices"
	"strings"
	"testing"
	"time"

	"tolk/internal/cli"
	"tolk/internal/gpt"
	"tolk/internal/plot"
	"tolk/internal/recipe"
	"tolk/internal/testutil"
	"tolk/internal/trainer"
)

// The experiment of step 10 of tasks/07-gpt.md: the GPT against everything, at S = 1,
// through recipe, so that go run ./cmd/train repeats each row with the flags its name
// gives. It reads data/tokens, which is not in git (D16), at V = 1024 and 2048. Fifteen
// runs, three at a time, take about 3 h 40 min:
//
//	LLM_LONG=1 LLM_CHARTS=tasks/07-gpt go test -v -timeout 0 -parallel 3 -run 'TestFinal$' ./internal/gpt

// What the rows change of phase 7's recipe. 9000 steps read the poem's characters as
// often as 4000 read its tokens.
var (
	onChars   = func(r *recipe.Recipe) { r.Vocab = 0 }
	vocab2048 = func(r *recipe.Recipe) { r.Vocab = 2048 }
	mlpSize   = func(r *recipe.Recipe) { r.Emb = 52 }
	longer    = func(r *recipe.Recipe) { r.Steps = 9000 }
)

// seeded returns the change to the seed s.
func seeded(s uint64) func(r *recipe.Recipe) {
	return func(r *recipe.Recipe) { r.Seed = s }
}

// finalRuns are the rows of step 10, longest first, so that three at a time fill their
// cores for as long as the last one runs. On tokens each corpus has its p of D12. The
// poem's characters with dropout were no row of the plan: without it they overfit, so
// tokens against characters needs them, as on Shakespeare. The simulation's numbers are
// at S = T/2, and those of d = 52 its nats (round 4) in bits per byte.
var finalRuns = []tokenRun{
	{"Shakespeare, characters, p = 0.1, 12,000 steps", characters(0.1), 0, 0},
	{"Pan Tadeusz, characters, p = 0.1, 9000 steps", tokens("pan-tadeusz", 0.1, onChars, longer), 0, 0},
	{"Pan Tadeusz, characters, p = 0.2, 9000 steps", tokens("pan-tadeusz", 0.2, onChars, longer), 0, 0},
	{"Shakespeare, characters", tokens("shakespeare", 0, onChars), 1.9623, 1.9623},
	{"Pan Tadeusz, characters", tokens("pan-tadeusz", 0, onChars), 2.2940, 2.2808},
	{"Pan Tadeusz, characters, p = 0.1", tokens("pan-tadeusz", 0.1, onChars), 0, 0},
	{"Pan Tadeusz, characters, p = 0.2", tokens("pan-tadeusz", 0.2, onChars), 2.3335, 2.3335},
	{"Shakespeare, V = 1024, seed 1", tokens("shakespeare", 0.1), 0, 0},
	{"Shakespeare, V = 1024, seed 2", tokens("shakespeare", 0.1, seeded(2)), 0, 0},
	{"Shakespeare, V = 1024, seed 3", tokens("shakespeare", 0.1, seeded(3)), 0, 0},
	{"Pan Tadeusz, V = 1024", tokens("pan-tadeusz", 0.2), 2.3001, 0},
	{"Shakespeare, V = 2048", tokens("shakespeare", 0.1, vocab2048), 0, 0},
	{"Pan Tadeusz, V = 2048", tokens("pan-tadeusz", 0.2, vocab2048), 0, 0},
	{"Shakespeare, d = 52", tokens("shakespeare", 0, onChars, mlpSize), 2.1283, 0},
	{"Pan Tadeusz, d = 52", tokens("pan-tadeusz", 0, onChars, mlpSize), 2.3460, 0},
}

// charted are the rows of the chart: each corpus on tokens and on characters, about as
// often read, whose train and val fill the palette's 8 colors.
var charted = []string{"Shakespeare, V = 1024, seed 1", "Shakespeare, characters, p = 0.1, 12,000 steps", "Pan Tadeusz, V = 1024", "Pan Tadeusz, characters, p = 0.2, 9000 steps"}

// sampling returns what a run's samples continue, and their length in ids, about 300
// bytes on tokens as on characters. The prompts are a line break, as cmd/train's default,
// and on tokens the emoji of phase 6's goal, a character that no corpus holds, which a
// model on characters cannot read.
func sampling(r recipe.Recipe) (prompts []string, n int) {
	if r.Vocab == 0 {
		return []string{"\n"}, 300
	}
	return []string{"\n", "🙂\n"}, 120
}

// measure is how a row of TestFinal closes: val at S = 1 and a sample after each prompt,
// as go run ./cmd/train -n -prompt ends the same run.
func measure(t *testing.T, o *tokenOutcome, x *recipe.Run, c *recipe.Corpus) {
	start := time.Now()
	o.atOne = x.Model.(*gpt.Model).LossAt(c.IDs, c.Split.Val.List(), 1)
	t.Logf("val at S = 1: %.4f nats = %.4f bits per byte, in %s", o.atOne, o.valAtOne(), time.Since(start).Round(time.Second))
	var text strings.Builder
	prompts, n := sampling(x.Recipe)
	for _, prompt := range prompts {
		ids, err := c.Prompt(prompt, x.Recipe.Pad())
		if err != nil {
			t.Fatal(err)
		}
		if err := x.PrintSample(cli.NewPrinter(&text), c, lastPoint(o.log), ids, prompt, n); err != nil {
			t.Fatal(err)
		}
	}
	o.samples = text.String()
	t.Log(o.samples)
}

// valAtOne returns val at S = 1 in bits per byte.
func (o tokenOutcome) valAtOne() float64 { return o.atOne * o.valBits }

// finalRow returns the row of a run in the table of TestFinal: tokenRow's, then val at
// S = 1 in nats and in bits per byte.
func finalRow(u tokenRun, o tokenOutcome) string {
	return fmt.Sprintf("%s | %.4f | %.4f", tokenRow(u, o), o.atOne, o.valAtOne())
}

// TestFinal is the experiment of step 10: the numbers the phase ends on. It logs bits
// per byte at every point, the table of step 10 with the simulation in brackets, a
// sample of each run, and the spread of the three seeds, which is this model's noise
// line. Each main model has to end below the deep MLP on its corpus at S = 1, which is
// done-when 4 on tokens and on characters; a GPT of the MLP's size is compared, not
// held to it. The chart is train and val against epochs, as tokens read 2.4 times the
// text per step.
func TestFinal(t *testing.T) {
	testutil.LongExperiment(t)
	done := runTokens(t, finalRuns, measure)
	var lines []plot.Series
	var seeds []float64
	t.Logf("run | N | train ids | epochs | train | val, last (simulation) | best (simulation) | time | val at S = 1, nats | bits per byte")
	for k, u := range finalRuns {
		o := done[k]
		t.Log(finalRow(u, o))
		if line := deepMLPLine[u.r.Corpus]; u.r.Emb == recipe.Phase7().Emb && !(o.valAtOne() < line) {
			t.Errorf("%s: val at S = 1 is %.4f, want it below the deep MLP's %.4f", u.name, o.valAtOne(), line)
		}
		if strings.Contains(u.name, "seed") {
			seeds = append(seeds, o.valAtOne())
		}
		if slices.Contains(charted, u.name) {
			xs, train, val := o.series()
			for i := range xs {
				xs[i] *= o.epochs / float64(u.r.Steps)
			}
			lines = append(lines, plot.Series{Name: u.name + ", train", X: xs, Y: train}, plot.Series{Name: u.name + ", val", X: xs, Y: val})
		}
	}
	low, high := slices.Min(seeds), slices.Max(seeds)
	t.Logf("3 seeds on Shakespeare at V = 1024, at S = 1: %.4f to %.4f, %.4f apart", low, high, high-low)
	testutil.DrawChart(t, "final", func(w io.Writer) error {
		return plot.Lines(w, "Tokens and characters, by how often they read the text", "epochs", "bits per byte", nil, lines)
	})
}

// TestFinalRuns: the rows are the main model of D12 at what their name says, and each
// passes Check, so that a long run cannot end on a mistyped row.
func TestFinalRuns(t *testing.T) {
	has := func(u tokenRun, s string) bool { return strings.Contains(u.name, s) }
	for _, u := range finalRuns {
		checkRow(t, u)
		r := u.r
		if r.WD != 0.01 || r.Untied {
			t.Errorf("%s: %s, λ = %v", u.name, r.Shape(), r.WD)
		}
		vocab, emb, steps, seed := 1024, 128, 4000, uint64(1)
		p := map[string]float64{"shakespeare": 0.1, "pan-tadeusz": 0.2}[r.Corpus]
		if has(u, "characters") || has(u, "d = 52") {
			vocab, p = 0, 0
		}
		if has(u, "V = 2048") {
			vocab = 2048
		}
		if has(u, "d = 52") {
			emb = 52
		}
		if has(u, "p = 0.1") {
			p = 0.1
		}
		if has(u, "p = 0.2") {
			p = 0.2
		}
		if has(u, "12,000") {
			steps = 12000
		}
		if has(u, "9000") {
			steps = 9000
		}
		if has(u, "seed 2") {
			seed = 2
		}
		if has(u, "seed 3") {
			seed = 3
		}
		if r.Vocab != vocab || r.Emb != emb || r.Steps != steps || r.Dropout != p || r.Seed != seed {
			t.Errorf("%s: V = %d, d = %d, %d steps, p = %v, seed %d", u.name, r.Vocab, r.Emb, r.Steps, r.Dropout, r.Seed)
		}
	}
	for _, name := range charted {
		if !slices.ContainsFunc(finalRuns, func(u tokenRun) bool { return u.name == name }) {
			t.Errorf("the chart names %q, which no row is", name)
		}
	}
}

// TestFinalRow: a row is tokenRow's with val at S = 1 in nats and in bits per byte.
func TestFinalRow(t *testing.T) {
	o := tokenOutcome{valBits: 0.5, atOne: 3, log: []trainer.Point{{Step: 500, Val: 4, Train: 3}}}
	if row, want := finalRow(tokenRun{name: "a"}, o), tokenRow(tokenRun{name: "a"}, o)+" | 3.0000 | 1.5000"; row != want {
		t.Errorf("row %q, want %q", row, want)
	}
}

// tiny returns the main model on Shakespeare's characters at a size that trains in a
// moment, and without dropout.
func tiny() recipe.Recipe {
	r := recipe.Phase7()
	r.Vocab, r.Dropout, r.Cut, r.Context, r.Emb, r.Layers, r.Heads = 0, 0, 20000, 8, 16, 1, 2
	r.Batch, r.Steps, r.Warmup, r.Every = 4, 4, 2, 2
	return r
}

// TestMeasure: a row closes with cmd/train's last line, val at S = 1, and with a sample
// after each prompt at the length and the seed Results has them, the emoji on tokens
// only: the path of a long row, on a small GPT that has not trained.
func TestMeasure(t *testing.T) {
	onTokens := tiny()
	onTokens.Corpus, onTokens.Vocab, onTokens.Cut = "pan-tadeusz", 1024, 0
	for _, tc := range []struct {
		name  string
		r     recipe.Recipe
		heads []string
	}{
		{"characters", tiny(), []string{`sample of 300 characters after "\n", seed 3:`}},
		{"tokens", onTokens, []string{`sample of 120 tokens after "\n", seed 3:`, `sample of 120 tokens after "🙂\n", seed 3:`}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := loadRecipe(t, tc.r)
			x := recipe.New(tc.r, c)
			o := tokenOutcome{valBits: c.BitsPerNat(c.Split.Val.List()), log: []trainer.Point{{}}}
			measure(t, &o, x, c)
			want := x.Model.(*gpt.Model).LossAt(c.IDs, c.Split.Val.List(), 1)
			if o.atOne != want || o.valAtOne() != want*o.valBits {
				t.Errorf("val at S = 1 is %v = %v, want %v", o.atOne, o.valAtOne(), want)
			}
			if got := strings.Count(o.samples, "sample of"); got != len(tc.heads) {
				t.Errorf("%d samples, want %d:\n%s", got, len(tc.heads), o.samples)
			}
			for _, head := range tc.heads {
				if !strings.Contains(o.samples, head) {
					t.Errorf("no %q in:\n%s", head, o.samples)
				}
			}
		})
	}
}

// TestRunTokens: each row ends with its closing, on the model it trained, at its own
// place in the result: val at S = 1 is that of the same recipe trained by hand. A closing
// lost on the way would leave it 0, which is below TestFinal's line, so a long run would
// pass on a column of zeros.
func TestRunTokens(t *testing.T) {
	second := tiny()
	second.Seed = 2
	runs := []tokenRun{{name: "seed 1", r: tiny()}, {name: "seed 2", r: second}}
	done := runTokens(t, runs, measure)
	for k, u := range runs {
		c := loadRecipe(t, u.r)
		x := recipe.New(u.r, c)
		trainer.Run(x.Model, c.IDs, x.Train, c.Split.Val.List(), x.Opt, x.TC)
		if got, want := done[k].atOne, x.Model.(*gpt.Model).LossAt(c.IDs, c.Split.Val.List(), 1); got != want {
			t.Errorf("%s: val at S = 1 is %v, want %v", u.name, got, want)
		}
	}
}

// TestRunTokensMissingFile: a row without its file skips the experiment before any row
// trains, not after the hours of those that have theirs.
func TestRunTokensMissingFile(t *testing.T) {
	missing := tiny()
	missing.Vocab, missing.Cut = 99999, 0
	trained := false
	closed := func(*testing.T, *tokenOutcome, *recipe.Run, *recipe.Corpus) { trained = true }
	t.Run("experiment", func(t *testing.T) {
		runTokens(t, []tokenRun{{name: "there", r: tiny()}, {name: "missing", r: missing}}, closed)
		t.Error("a missing file did not skip the experiment")
	})
	if trained {
		t.Error("a row trained before the skip")
	}
}
