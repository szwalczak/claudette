package gpt_test

import (
	"fmt"
	"io"
	"strings"
	"testing"
	"time"

	"llm/internal/plot"
	"llm/internal/recipe"
	"llm/internal/testutil"
	"llm/internal/trainer"
)

// The experiment of step 8 of tasks/07-gpt.md: the main model of D12 on BPE tokens,
// without dropout, through recipe, as cmd/train runs it. It reads data/tokens, which is
// not in git (D16). Three runs at once take about half an hour:
//
//	LLM_LONG=1 LLM_CHARTS=tasks/07-gpt go test -v -timeout 0 -parallel 3 -run TestTokens ./internal/gpt

// tokenRun is a row of the experiment: a corpus, its head, and the simulation's val in
// bits per byte at the last point of the log and at its best (Reference values, round
// 2).
type tokenRun struct {
	name             string
	corpus           string
	untied           bool
	simLast, simBest float64
}

var tokenRuns = []tokenRun{
	{"Shakespeare, tied", "shakespeare", false, 2.1433, 2.0084},
	{"Shakespeare, untied", "shakespeare", true, 2.0288, 1.9836},
	{"Pan Tadeusz, tied", "pan-tadeusz", false, 4.2890, 2.4366},
}

// recipe returns the run's recipe: phase 7's, on its corpus, with its head.
func (u tokenRun) recipe() recipe.Recipe {
	r := recipe.Phase7()
	r.Corpus, r.Untied = u.corpus, u.untied
	return r
}

// tokenOutcome is what a run left: its log, what a nat is in bits per byte on each
// column of the log, and the numbers of derivation 9's table.
type tokenOutcome struct {
	log                []trainer.Point
	trainBits, valBits float64
	params, trainIDs   int
	epochs             float64
	took               time.Duration
}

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
// in bits per byte.
func (u tokenRun) run(t *testing.T, c *recipe.Corpus) tokenOutcome {
	r := u.recipe()
	x := recipe.New(r, c)
	tc := x.TC
	o := tokenOutcome{params: x.Model.NumParams(), trainIDs: len(c.Train),
		trainBits: c.BitsPerNat(tc.Sample(x.Train, c.Split.Val)), valBits: c.BitsPerNat(c.Split.Val),
		epochs: float64(r.Steps) * float64(r.Batch*r.Context) / float64(len(c.Train))}
	tc.Report = func(p trainer.Point) {
		t.Logf("step %4d: batch %.4f, train %.4f = %.4f, val %.4f = %.4f bits per byte, norm %.3f, largest %.3f, clipped %d",
			p.Step, p.Batch, p.Train, o.train(p), p.Val, o.val(p), p.Norm, p.MaxNorm, p.Clipped)
	}
	start := time.Now()
	o.log = trainer.Run(x.Model, c.IDs, x.Train, c.Split.Val, x.Opt, tc)
	o.took = time.Since(start)
	return o
}

// tokenRow returns the row of a run in TestTokens's table.
func tokenRow(u tokenRun, o tokenOutcome) string {
	last, best := lastPoint(o.log), o.best()
	return fmt.Sprintf("%s | %d | %d | %.1f | %.4f | %.4f (%.4f) | %.4f at step %d (%.4f) | %s", u.name, o.params, o.trainIDs,
		o.epochs, last.Train, o.val(last), u.simLast, o.val(best), best.Step, u.simBest, o.took.Round(time.Second))
}

// TestTokens is the experiment of step 8: the main model on tokens, without dropout,
// on both corpora, and tied and untied on Shakespeare. It logs bits per byte at every
// point, which is where the overfitting shows, and the table of derivation 9, with the
// simulation in brackets. Val on characters is the line of step 6 and of done-when 4,
// so a run below it has gained by reading tokens.
func TestTokens(t *testing.T) {
	testutil.LongExperiment(t)
	done := make([]tokenOutcome, len(tokenRuns))
	t.Run("runs", func(t *testing.T) {
		for k, u := range tokenRuns {
			t.Run(u.name, func(t *testing.T) {
				t.Parallel()
				done[k] = u.run(t, loadRecipe(t, u.recipe()))
			})
		}
	})
	if t.Failed() {
		return
	}
	var lines []plot.Series
	t.Logf("run | N | train tokens | epochs | train | val, last (simulation) | best (simulation) | time")
	for k, u := range tokenRuns {
		o := done[k]
		if o.log == nil {
			t.Skip("a corpus has no token file")
		}
		t.Log(tokenRow(u, o))
		last, best := lastPoint(o.log), o.best()
		if !(o.val(last)-o.val(best) > noiseLine) {
			t.Errorf("%s: val ends at %.4f, its best %.4f: no overfitting to show", u.name, o.val(last), o.val(best))
		}
		var xs, train, val []float64
		for _, p := range o.log[1:] { // step 0 has V for a loss, as series says
			xs, train, val = append(xs, float64(p.Step)), append(train, o.train(p)), append(val, o.val(p))
		}
		lines = append(lines, plot.Series{Name: u.name + ", train", X: xs, Y: train}, plot.Series{Name: u.name + ", val", X: xs, Y: val})
	}
	drawTokens(t, lines)
}

// drawTokens draws the runs' lines into $LLM_CHARTS/tokens.svg, the legend in the top
// left corner, as a val that overfits rises to the other.
func drawTokens(t *testing.T, lines []plot.Series) {
	t.Helper()
	testutil.DrawChart(t, "tokens", func(w io.Writer) error {
		return plot.LinesRising(w, "The main model on tokens, without dropout", "step", "bits per byte", nil, lines)
	})
}

// TestTokenRuns: the rows of the experiment are the main model of D12 on V = 1024, each
// passes Check, and only the untied one has a head of its own.
func TestTokenRuns(t *testing.T) {
	for _, u := range tokenRuns {
		r := u.recipe()
		if err := r.Check(); err != nil {
			t.Errorf("%s: Check = %v", u.name, err)
		}
		if r.Context != 64 || r.Emb != 128 || r.Heads != 4 || r.Layers != 4 || r.Vocab != 1024 || r.Steps != 4000 || r.Warmup != 400 {
			t.Errorf("%s: %s, %d steps", u.name, r.Shape(), r.Steps)
		}
		if r.Untied != strings.Contains(u.name, "untied") || r.Corpus != u.corpus {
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
}
