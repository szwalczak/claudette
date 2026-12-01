package mlp

import (
	"fmt"
	"testing"

	"tolk/internal/plot"
	"tolk/internal/testutil"
	"tolk/internal/trainer"
)

// The experiment of step 2 of tasks/05b-studio.md: what stopping a run costs
// against a run planned to be that short (design note 3 there).

// TestStopIsNotShortening is design note 3 of tasks/05b-studio.md: phase 5's
// final network (L = 8, GELU, under the recipe) on both corpora, (a) planned
// for 50,000 steps and stopped through Done in the tick of step 25,000,
// against (b) a run planned for 25,000 steps. Both are initialized from the
// seed 1 and trained from the seed 2 with a point every 2,500 steps, as
// TestFinalNetworks' run of 50,000 steps (c) was: val 1.4900 and 1.7931. The
// two draw the same batches, and their rates agree through the warmup and a
// few steps past step 500, the top of both cosines, where float32 still
// rounds both to η. From then on (a)'s cosine falls half as fast, and at its
// last step it is still at 1.67·10⁻³ = 0.557·η, where (b)'s has reached η/10.
// Charts: the val loss of both runs, per corpus, and their rates.
//
// Predicted before the runs: (a) ends 0.03–0.10 nats above (b) in val, on
// both corpora.
//
// The prediction held, at its low end: +0.039 and +0.033. Not predicted: the
// gap peaks at step 20,000 (0.055 and 0.049) and narrows over the last 5,000
// steps, where (b)'s rate is near η/10 and its val falls more slowly than
// (a)'s; and the two rates are the same in float32 up to step 503, not 500.
func TestStopIsNotShortening(t *testing.T) {
	testutil.LongExperiment(t)
	const planned, stop, every = 50000, 25000, 2500
	corpora := bothCorpora(t)
	stopped, short := make([][]trainer.Point, len(corpora)), make([][]trainer.Point, len(corpora))
	t.Run("runs", func(t *testing.T) {
		for i, c := range corpora {
			cfg := finalNetwork(c.tok.Size(), "gelu", 8)
			t.Run(c.name+"/stopped", func(t *testing.T) {
				t.Parallel()
				done := make(chan struct{})
				tc := recipe(planned, every)
				tc.Done, tc.Tick = done, func(k trainer.Tick) {
					if k.Step == stop {
						close(done)
					}
				}
				stopped[i] = trainLog(c.ids, c.split, cfg, adamW(recipeDecay), tc)
			})
			t.Run(c.name+"/short", func(t *testing.T) {
				t.Parallel()
				short[i] = trainLog(c.ids, c.split, cfg, adamW(recipeDecay), recipe(stop, every))
			})
		}
	})

	long, brief := recipe(planned, every).LR, recipe(stop, every).LR
	apart := 0 // the first step whose rates differ
	for long(apart) == brief(apart) {
		apart++
	}
	t.Logf("the rate of step %d, the last of both: %.4g planned for %d steps, %.4g planned for %d; the two rates differ from step %d on",
		stop-1, long(stop-1), planned, brief(stop-1), stop, apart)
	for i, c := range corpora {
		a, b := last(stopped[i]), last(short[i])
		t.Logf("%s: val every %d steps, stopped:%s", c.name, every, testutil.FormatRow(" %.4f", stretches(stopped[i], valOf)))
		t.Logf("  planned for %d:      %s", stop, testutil.FormatRow(" %.4f", stretches(short[i], valOf)))
		t.Logf("  at step %d: stopped train %.4f, val %.4f; planned train %.4f, val %.4f; the stopped run's val %+.4f",
			stop, a.Train, a.Val, b.Train, b.Val, a.Val-b.Val)
		if len(stopped[i]) != len(short[i]) || a.Step != stop || b.Step != stop || a.Diverged() || b.Diverged() {
			t.Errorf("%s: the stopped run ends %+v after %d points, the short one %+v after %d; want both at step %d, the same points, neither diverged",
				c.name, a, len(stopped[i]), b, len(short[i]), stop)
			continue
		}
		if d := a.Val - b.Val; !(d >= 0.03 && d <= 0.10) {
			t.Errorf("%s: stopped at %d of %d steps, val %.4f, %+.4f against a run planned for %d; want 0.03 to 0.10 above",
				c.name, stop, planned, a.Val, d, stop)
		}
		chart(t, "stop-loss-"+c.name, fmt.Sprintf("%s: stopped at 25,000 of 50,000 steps, or planned for 25,000", c.name),
			"step", "val loss (nats)", stretches(short[i], stepOf), []plot.Series{
				{Name: "stopped at 25,000 of 50,000", Y: stretches(stopped[i], valOf)},
				{Name: "planned for 25,000", Y: stretches(short[i], valOf)},
			})
	}
	var x, rateLong, rateBrief []float64
	for s := 0; s < stop; s += 100 {
		x, rateLong, rateBrief = append(x, float64(s)), append(rateLong, float64(long(s))), append(rateBrief, float64(brief(s)))
	}
	chart(t, "stop-rate", "The recipe's rate, planned for 50,000 steps or for 25,000", "step", "η", x, []plot.Series{
		{Name: "planned for 50,000", Y: rateLong},
		{Name: "planned for 25,000", Y: rateBrief},
	})
}
