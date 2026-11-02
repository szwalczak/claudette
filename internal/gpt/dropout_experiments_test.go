package gpt_test

import (
	"fmt"
	"io"
	"strings"
	"testing"

	"llm/internal/plot"
	"llm/internal/recipe"
	"llm/internal/testutil"
)

// The experiments of step 9 of tasks/07-gpt.md: what dropout gives on tokens, at
// three rates on both corpora, with more weight decay and with a longer schedule, and
// on characters over a schedule long enough to overfit. They read data/tokens, which is
// not in git (D16). Ten runs, three at a time, take about 2 h 45 min:
//
//	LLM_LONG=1 LLM_CHARTS=tasks/07-gpt go test -v -timeout 0 -parallel 3 -run 'TestDropout$' ./internal/gpt

// Done-when 4 on tokens: the deep MLP's val on each corpus, in bits per byte.
var deepMLPLine = map[string]float64{"shakespeare": 2.1496, "pan-tadeusz": 2.4000}

// characters returns the main model of D12 on Shakespeare's characters at the dropout
// p, over the 12,000 steps of Reference values, with a point every 1000 as there.
func characters(p float64) recipe.Recipe {
	r := recipe.Phase7()
	r.Vocab, r.Dropout, r.Steps, r.Every = 0, p, 12000, 1000
	return r
}

// dropoutRuns are the rows of step 9, longest first, so that three at a time fill their
// cores for as long as the last one runs. The simulation's numbers are round 3's, and
// its twelve thousand steps in bits per byte, 1.4037 and 1.3553 nats at 1.4427.
var dropoutRuns = []tokenRun{
	{"Shakespeare, characters, p = 0, 12,000 steps", characters(0), 2.0251, 1.9553},
	{"Shakespeare, characters, p = 0.1, 12,000 steps", characters(0.1), 0, 0},
	{"Pan Tadeusz, p = 0.2, 8000 steps", tokens("pan-tadeusz", 0.2, func(r *recipe.Recipe) { r.Steps = 8000 }), 0, 0},
	{"Pan Tadeusz, p = 0.2, λ = 0.1", tokens("pan-tadeusz", 0.2, func(r *recipe.Recipe) { r.WD = 0.1 }), 2.2903, 0},
	{"Shakespeare, p = 0.1", tokens("shakespeare", 0.1), 0, 0},
	{"Shakespeare, p = 0.2", tokens("shakespeare", 0.2), 1.9436, 0},
	{"Shakespeare, p = 0.3", tokens("shakespeare", 0.3), 0, 0},
	{"Pan Tadeusz, p = 0.1", tokens("pan-tadeusz", 0.1), 0, 0},
	{"Pan Tadeusz, p = 0.2", tokens("pan-tadeusz", 0.2), 2.3001, 0},
	{"Pan Tadeusz, p = 0.3", tokens("pan-tadeusz", 0.3), 0, 0},
}

// TestDropout is the experiments of step 9, in one table, as each row takes a core and
// the rows of both fill them better than one after the other. It logs bits per byte at
// every point, and the table of step 9 in Results, with the simulation in brackets. Each
// run on tokens has to end below the deep MLP on its corpus, which done-when 4 asks of
// the main model, and without dropout the poem did not reach even at its best (step 8).
func TestDropout(t *testing.T) {
	testutil.LongExperiment(t)
	done := runTokens(t, dropoutRuns)
	var lines []plot.Series
	t.Logf("run | N | train ids | epochs | train | val, last (simulation) | best (simulation) | time")
	for k, u := range dropoutRuns {
		o := done[k]
		t.Log(tokenRow(u, o))
		if u.r.Vocab == 0 {
			continue
		}
		if last, line := o.val(lastPoint(o.log)), deepMLPLine[u.r.Corpus]; !(last < line) {
			t.Errorf("%s: val ends at %.4f, want it below the deep MLP's %.4f", u.name, last, line)
		}
		if u.r.Steps == 4000 && u.r.WD == recipe.Phase7().WD {
			xs, _, val := o.series()
			lines = append(lines, plot.Series{Name: u.name, X: xs, Y: val})
		}
	}
	testutil.DrawChart(t, "dropout", func(w io.Writer) error {
		return plot.Lines(w, "Val of the main model on tokens, at three rates of dropout", "step", "bits per byte", nil, lines)
	})
}

// TestDropoutRuns: the rows of the experiments are the main model of D12, each passes
// Check, on tokens at V = 1024 and 4000 steps unless they say otherwise, at the p, the
// corpus and the λ of their name.
func TestDropoutRuns(t *testing.T) {
	for _, u := range dropoutRuns {
		r := u.r
		if err := r.Check(); err != nil {
			t.Errorf("%s: Check = %v", u.name, err)
		}
		if r.Context != 64 || r.Emb != 128 || r.Heads != 4 || r.Layers != 4 || r.Warmup != 400 || r.Untied {
			t.Errorf("%s: %s", u.name, r.Shape())
		}
		vocab, steps := 1024, 4000
		if strings.Contains(u.name, "characters") {
			vocab, steps = 0, 12000
		}
		if strings.Contains(u.name, "8000") {
			steps = 8000
		}
		if r.Vocab != vocab || r.Steps != steps {
			t.Errorf("%s: V = %d, %d steps", u.name, r.Vocab, r.Steps)
		}
		if !strings.Contains(u.name+",", fmt.Sprintf("p = %v,", r.Dropout)) {
			t.Errorf("%s: p = %v", u.name, r.Dropout)
		}
		if (r.Corpus == "shakespeare") != strings.Contains(u.name, "Shakespeare") {
			t.Errorf("%s: corpus %s", u.name, r.Corpus)
		}
		wd := 0.01
		if strings.Contains(u.name, "λ = 0.1") {
			wd = 0.1
		}
		if r.WD != wd {
			t.Errorf("%s: λ = %v", u.name, r.WD)
		}
	}
}
