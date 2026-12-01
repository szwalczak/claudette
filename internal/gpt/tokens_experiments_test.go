package gpt_test

import (
	"fmt"
	"io"
	"slices"
	"strings"
	"testing"
	"time"

	"tolk/internal/plot"
	"tolk/internal/recipe"
	"tolk/internal/testutil"
	"tolk/internal/trainer"
)

// The experiment of step 8 of tasks/07-gpt.md: the main model of D12 on BPE tokens,
// without dropout, through recipe, as cmd/train runs it. It reads data/tokens, which is
// not in git (D16). Three runs at once take about half an hour:
//
//	LLM_LONG=1 LLM_CHARTS=tasks/07-gpt go test -v -timeout 0 -parallel 3 -run TestTokens ./internal/gpt

// tokenRun is a row of an experiment: a recipe, and the simulation's val in bits per
// byte at the last point of the log and at its best (Reference values), 0 where it has
// none.
type tokenRun struct {
	name             string
	r                recipe.Recipe
	simLast, simBest float64
}

// tokens returns phase 7's recipe on corpus at the dropout p, changed by change.
func tokens(corpus string, p float64, change ...func(r *recipe.Recipe)) recipe.Recipe {
	r := recipe.Phase7()
	r.Corpus, r.Dropout = corpus, p
	for _, c := range change {
		c(&r)
	}
	return r
}

var tokenRuns = []tokenRun{
	{"Shakespeare, tied", tokens("shakespeare", 0), 2.1433, 2.0084},
	{"Shakespeare, untied", tokens("shakespeare", 0, func(r *recipe.Recipe) { r.Untied = true }), 2.0288, 1.9836},
	{"Pan Tadeusz, tied", tokens("pan-tadeusz", 0), 4.2890, 2.4366},
}

// tokenOutcome is what a run left: its log, what a nat is in bits per byte on each
// column of the log, the numbers of derivation 9's table, and val at S = 1 in nats with
// the samples, which only the runs of TestFinal have.
type tokenOutcome struct {
	log                []trainer.Point
	trainBits, valBits float64
	params, trainIDs   int
	epochs             float64
	took               time.Duration
	atOne              float64
	samples            string
}

// closing is what a row does when its training has ended, on its share of the cores
// and with its model, which nothing keeps past the row.
type closing func(t *testing.T, o *tokenOutcome, x *recipe.Run, c *recipe.Corpus)

// val returns the val of point p in bits per byte.
func (o tokenOutcome) val(p trainer.Point) float64 { return p.Val * o.valBits }

// train returns the train of point p in bits per byte.
func (o tokenOutcome) train(p trainer.Point) float64 { return p.Train * o.trainBits }

// best returns the point of the log with the lowest val.
func (o tokenOutcome) best() trainer.Point {
	best := o.log[0]
	for _, p := range o.log {
		if p.Val < best.Val {
			best = p
		}
	}
	return best
}

// run trains u's recipe on c as recipe.New builds it, logging every point in nats and
// in bits per byte, and ends with then.
func (u tokenRun) run(t *testing.T, c *recipe.Corpus, then ...closing) tokenOutcome {
	r := u.r
	x := recipe.New(r, c)
	tc := x.TC
	o := tokenOutcome{params: x.Model.NumParams(), trainIDs: c.Train.Len(),
		trainBits: c.BitsPerNat(tc.Sample(x.Train, c.Split.Val.List())), valBits: c.BitsPerNat(c.Split.Val.List()),
		epochs: float64(r.Steps) * float64(r.Batch*r.Context) / float64(c.Train.Len())}
	tc.Report = func(p trainer.Point) {
		t.Logf("step %4d: batch %.4f, train %.4f = %.4f, val %.4f = %.4f bits per byte, norm %.3f, largest %.3f, clipped %d",
			p.Step, p.Batch, p.Train, o.train(p), p.Val, o.val(p), p.Norm, p.MaxNorm, p.Clipped)
	}
	start := time.Now()
	o.log = trainer.Run(x.Model, c.IDs, x.Train, c.Split.Val.List(), x.Opt, tc)
	o.took = time.Since(start)
	for _, f := range then {
		f(t, &o, x, c)
	}
	return o
}

// sim writes a number of the simulation in brackets, or nothing where it has none.
func sim(x float64) string {
	if x == 0 {
		return ""
	}
	return fmt.Sprintf(" (%.4f)", x)
}

// tokenRow returns the row of a run in the tables of TestTokens and TestDropout, and
// the start of TestFinal's.
func tokenRow(u tokenRun, o tokenOutcome) string {
	last, best := lastPoint(o.log), o.best()
	return fmt.Sprintf("%s | %d | %d | %.1f | %.4f | %.4f%s | %.4f at step %d%s | %s", u.name, o.params, o.trainIDs,
		o.epochs, last.Train, o.val(last), sim(u.simLast), o.val(best), best.Step, sim(u.simBest), o.took.Round(time.Second))
}

// runTokens runs the rows at once, as -parallel lets it, each ending with then, and
// returns what each left, in their order. It fails t's run if one of them fails. If a
// corpus has no files it skips t before any row trains, with the command that writes
// them, and if -run left a row out it skips t at the end, as a table needs them all.
func runTokens(t *testing.T, runs []tokenRun, then ...closing) []tokenOutcome {
	t.Helper()
	for _, u := range runs {
		loadRecipe(t, u.r)
	}
	done := make([]tokenOutcome, len(runs))
	t.Run("runs", func(t *testing.T) {
		for k, u := range runs {
			t.Run(u.name, func(t *testing.T) {
				t.Parallel()
				done[k] = u.run(t, loadRecipe(t, u.r), then...)
			})
		}
	})
	if t.Failed() {
		t.FailNow()
	}
	for _, o := range done {
		if o.log == nil {
			t.Skip("-run left a row out")
		}
	}
	return done
}

// TestTokens is the experiment of step 8: the main model on tokens, without dropout,
// on both corpora, and tied and untied on Shakespeare. It logs bits per byte at every
// point, which is where the overfitting shows, and the table of derivation 9, with the
// simulation in brackets. Val on characters is the line of step 6 and of done-when 4,
// so a run below it has gained by reading tokens.
func TestTokens(t *testing.T) {
	testutil.LongExperiment(t)
	done := runTokens(t, tokenRuns)
	var lines []plot.Series
	t.Logf("run | N | train tokens | epochs | train | val, last (simulation) | best (simulation) | time")
	for k, u := range tokenRuns {
		o := done[k]
		t.Log(tokenRow(u, o))
		last, best := lastPoint(o.log), o.best()
		if !(o.val(last)-o.val(best) > noiseLine) {
			t.Errorf("%s: val ends at %.4f, its best %.4f: no overfitting to show", u.name, o.val(last), o.val(best))
		}
		xs, train, val := o.series()
		lines = append(lines, plot.Series{Name: u.name + ", train", X: xs, Y: train}, plot.Series{Name: u.name + ", val", X: xs, Y: val})
	}
	drawTokens(t, lines)
}

// series returns the steps of the log, and its train and val in bits per byte. Step 0
// has V for a loss, as series says.
func (o tokenOutcome) series() (xs, train, val []float64) {
	for _, p := range o.log[1:] {
		xs, train, val = append(xs, float64(p.Step)), append(train, o.train(p)), append(val, o.val(p))
	}
	return xs, train, val
}

// drawTokens draws the runs' lines into $LLM_CHARTS/tokens.svg, the legend in the top
// left corner, as a val that overfits rises to the other.
func drawTokens(t *testing.T, lines []plot.Series) {
	t.Helper()
	testutil.DrawChart(t, "tokens", func(w io.Writer) error {
		return plot.LinesRising(w, "The main model on tokens, without dropout", "step", "bits per byte", nil, lines)
	})
}

// checkRow holds what the rows of every experiment share: each passes Check, so that a
// long run cannot end on a mistyped row, it has the T, h, L and warmup of D12's main
// model, and its name says its corpus.
func checkRow(t *testing.T, u tokenRun) {
	t.Helper()
	r := u.r
	if err := r.Check(); err != nil {
		t.Errorf("%s: Check = %v", u.name, err)
	}
	if r.Context != 64 || r.Heads != 4 || r.Layers != 4 || r.Warmup != 400 {
		t.Errorf("%s: %s, warmup %d", u.name, r.Shape(), r.Warmup)
	}
	if (r.Corpus == "shakespeare") != strings.Contains(u.name, "Shakespeare") {
		t.Errorf("%s: corpus %s", u.name, r.Corpus)
	}
}

// TestTokenRuns: the rows of the experiment are the main model of D12 on V = 1024 without
// dropout, and only the untied one has a head of its own.
func TestTokenRuns(t *testing.T) {
	for _, u := range tokenRuns {
		checkRow(t, u)
		r := u.r
		if r.Emb != 128 || r.Vocab != 1024 || r.Steps != 4000 || r.Dropout != 0 {
			t.Errorf("%s: %s, %d steps", u.name, r.Shape(), r.Steps)
		}
		if r.Untied != strings.Contains(u.name, "untied") {
			t.Errorf("%s: %+v", u.name, r)
		}
	}
}

// TestTokenOutcome: bits per byte are nats times what a nat is on each column, and the
// best point is the lowest val, not the last.
func TestTokenOutcome(t *testing.T) {
	o := tokenOutcome{trainBits: 0.5, valBits: 0.25, log: []trainer.Point{{Step: 0, Val: 7}, {Step: 500, Val: 4, Train: 3}, {Step: 1000, Val: 5, Train: 2}}}
	if best := o.best(); best.Step != 500 {
		t.Errorf("best = step %d, want 500", best.Step)
	}
	if got := o.val(o.log[1]); got != 1 {
		t.Errorf("val = %v, want 1", got)
	}
	if got := o.train(o.log[1]); got != 1.5 {
		t.Errorf("train = %v, want 1.5", got)
	}
	row := tokenRow(tokenRun{name: "a", simLast: 2, simBest: 3}, o)
	if want := "a | 0 | 0 | 0.0 | 2.0000 | 1.2500 (2.0000) | 1.0000 at step 500 (3.0000) | 0s"; row != want {
		t.Errorf("row %q, want %q", row, want)
	}
	row = tokenRow(tokenRun{name: "b"}, o)
	if want := "b | 0 | 0 | 0.0 | 2.0000 | 1.2500 | 1.0000 at step 500 | 0s"; row != want {
		t.Errorf("row %q, want %q", row, want)
	}
	if xs, train, val := o.series(); !slices.Equal(xs, []float64{500, 1000}) || !slices.Equal(train, []float64{1.5, 1}) || !slices.Equal(val, []float64{1, 1.25}) {
		t.Errorf("series = %v, %v, %v", xs, train, val)
	}
}
