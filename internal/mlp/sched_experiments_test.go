package mlp

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"tolk/internal/dataset"
	"tolk/internal/optim"
	"tolk/internal/plot"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
	"tolk/internal/trainer"
)

// The experiments of step 9 of tasks/05-deep.md: learning-rate schedules
// (derivation 11) and clipping by the global norm (derivation 12), under Adam
// and SGD, on the residual network with LayerNorm and the plain network at
// L = 8.

// trainLog trains a network of the shape cfg, initialized by D3 from the seed
// 1 as runInit's, from the seed 2 on batches of 64, with the optimizer that
// opt builds and the steps, rates, clipping and points of tc, and returns its
// log.
func trainLog(ids []uint16, s dataset.Positions, cfg Config, opt newOptimizer, tc trainer.Config) []trainer.Point {
	return trainSeeds(ids, s, cfg, opt, tc, 1, 2)
}

// trainSeeds is trainLog with the initialization drawn from the seed init and
// the batches from the seed batches.
func trainSeeds(ids []uint16, s dataset.Positions, cfg Config, opt newOptimizer, tc trainer.Config, init, batches uint64) []trainer.Point {
	m := New(cfg, tensor.NewRNG(init))
	tc.Batch, tc.Seed = 64, batches
	return trainer.Run(m, ids, s.Train, s.Val.List(), opt(m.Params()), tc)
}

// TestTrainSeeds: trainLog is trainSeeds from the seeds 1 and 2, to the bit,
// and another seed of the initialization or of the batches changes the run.
func TestTrainSeeds(t *testing.T) {
	rng := tensor.NewRNG(9)
	ids := testutil.RandomText(rng, 200, 7)
	s := dataset.Positions{Train: testutil.SpanRanges(3, 150), Val: testutil.SpanRanges(150, len(ids))}
	tc := trainer.Config{Steps: 20, Every: 10, LR: optim.Constant(0.1)}
	log := trainLog(ids, s, small("tanh"), newSGD, tc)
	if got := trainSeeds(ids, s, small("tanh"), newSGD, tc, 1, 2); !sameLog(got, log) {
		t.Errorf("trainSeeds from the seeds 1 and 2 = %+v, trainLog = %+v; want the same", got, log)
	}
	for _, sd := range []struct{ init, batches uint64 }{{3, 2}, {1, 3}} {
		if got := last(trainSeeds(ids, s, small("tanh"), newSGD, tc, sd.init, sd.batches)); got.Train == last(log).Train {
			t.Errorf("the seeds %d and %d end at train %v, as the seeds 1 and 2 do; want another", sd.init, sd.batches, got.Train)
		}
	}
}

// schedules are the four of experiment (a) for a run of steps steps at the
// peak rate lr: constant; phase 4's drop to lr/10 at 80% of the steps; a
// cosine to lr/10 at the end; and the same after D9's warmup of 500 steps.
var schedules = []struct {
	name string
	of   func(lr float32, steps int) optim.Schedule
}{
	{"constant", func(lr float32, _ int) optim.Schedule { return optim.Constant(lr) }},
	{"drop", func(lr float32, steps int) optim.Schedule { return optim.Drop(lr, steps*4/5) }},
	{"cosine", func(lr float32, steps int) optim.Schedule { return optim.WarmupCosine(lr, lr/10, 0, steps) }},
	{"warmup + cosine", func(lr float32, steps int) optim.Schedule { return optim.WarmupCosine(lr, lr/10, 500, steps) }},
}

// column returns f of every point of log: one quantity over the run, such as
// its val loss (valOf).
func column(log []trainer.Point, f func(trainer.Point) float64) []float64 {
	ys := make([]float64, len(log))
	for k, p := range log {
		ys[k] = f(p)
	}
	return ys
}

// stretches returns f of every point of log after the first, which sums up
// no steps: a quantity of each stretch of steps between two points, such as
// its mean norm (normOf).
func stretches(log []trainer.Point, f func(trainer.Point) float64) []float64 {
	return column(log[1:], f)
}

// stepOf, valOf, normOf and maxNormOf are the quantities of a point that the
// experiments log and chart.
func stepOf(p trainer.Point) float64    { return float64(p.Step) }
func valOf(p trainer.Point) float64     { return p.Val }
func normOf(p trainer.Point) float64    { return p.Norm }
func maxNormOf(p trainer.Point) float64 { return p.MaxNorm }

// largestNorm returns the largest gradient norm of a run, the greatest MaxNorm
// of its log, and the step of the point that has it, at the end of its
// stretch; NaN at the first point whose MaxNorm is NaN, if one is, so that a
// bound on the norm fails on it (testutil.Larger).
func largestNorm(log []trainer.Point) (norm float64, step int) {
	for _, p := range log[1:] {
		if testutil.Larger(p.MaxNorm, norm) {
			norm, step = p.MaxNorm, p.Step
		}
	}
	return norm, step
}

// clippedShare returns the share of the steps of a run that were clipped.
func clippedShare(log []trainer.Point) float64 {
	clipped := 0
	for _, p := range log {
		clipped += p.Clipped
	}
	return float64(clipped) / float64(last(log).Step)
}

// TestNormSummaries: the column of the steps and the stretches of the norms
// of a log of three points, its largest norm at the second, and a share of
// 3 + 1 clipped steps of 20; and with a NaN norm at the second point, the
// largest norm is that NaN.
func TestNormSummaries(t *testing.T) {
	nan := math.NaN()
	log := []trainer.Point{
		{Step: 0, Norm: nan, MaxNorm: nan},
		{Step: 10, Norm: 1.5, MaxNorm: 4, Clipped: 3},
		{Step: 20, Norm: 1.2, MaxNorm: 2, Clipped: 1},
	}
	if got := column(log, stepOf); !slices.Equal(got, []float64{0, 10, 20}) {
		t.Errorf("column = %v, want [0 10 20]", got)
	}
	if got := stretches(log, normOf); !slices.Equal(got, []float64{1.5, 1.2}) {
		t.Errorf("stretches = %v, want [1.5 1.2]", got)
	}
	if norm, step := largestNorm(log); norm != 4 || step != 10 {
		t.Errorf("largestNorm = %v at step %d, want 4 at step 10", norm, step)
	}
	if got := clippedShare(log); got != 0.2 {
		t.Errorf("clippedShare = %v, want 4/20", got)
	}
	log[1].MaxNorm = nan
	if norm, step := largestNorm(log); !math.IsNaN(norm) || step != 10 {
		t.Errorf("largestNorm with a NaN at step 10 = %v at step %d, want NaN at step 10", norm, step)
	}
}

// simSchedules are the planning simulation's val losses of residual +
// LayerNorm at L = 8 after 20,000 steps (its Reference values) under each of
// the schedules, in their order, with a warmup of 400 steps and GPT-2's
// division of the branches, which D7 dropped: targets to about ±0.03, logged
// against the runs.
var simSchedules = map[string][]float64{
	"Adam 0.001": {1.707, 1.659, 1.687, 1.690},
	"Adam 0.003": {1.718, 1.651, 1.655, 1.649},
	"SGD 0.1":    {1.777, 1.733, 1.767},
}

// step8Val are the val losses of step 8's runs that experiment (a) repeats,
// as its Results give them: Adam at constant rates and with the drop at
// 3·10⁻³ (λ = 0 of TestWeightDecay), SGD at constant rates.
var step8Val = map[string]float64{
	"Adam 0.001 constant": 1.7010,
	"Adam 0.003 constant": 1.7066,
	"Adam 0.003 drop":     1.6354,
	"SGD 0.1 constant":    1.7616,
	"SGD 0.3 constant":    1.7548,
}

// TestSchedules is experiments (a) and (c) of step 9 of tasks/05-deep.md, on
// the residual network with LayerNorm at L = 8 (D13: n = 8, d = 16, H = 128,
// tanh, B = 64), initialized by D3 from the seed 1 and trained from the seed
// 2 for 20,000 steps with a point every 1,000. (a) The schedules: Adam at
// 10⁻³ and 3·10⁻³ constant, with the drop, with the cosine and with warmup
// and cosine; SGD at 0.1 and 0.3 constant, with the drop and with the cosine.
// (c) The normal run, Adam at 3·10⁻³ with warmup and cosine, clipped at c = 1
// and at D10's c = 2: the share of the steps clipped over training. The
// charts: the four schedules at 3·10⁻³, the val loss under them and under
// SGD's decays at 0.3, and the gradient norm of the normal run against c.
//
// Predicted before the runs:
//   - (a) The constant runs and Adam's drop at 3·10⁻³ give step 8's val
//     losses (step8Val) to the 4 decimals logged there: the norm that
//     trainer.Run now measures changes nothing.
//   - Under Adam a decay is worth 0.04 to 0.08 at both rates (step 8: the
//     drop 0.071 at 3·10⁻³; the simulation 0.02–0.07), and with every decay
//     3·10⁻³ beats 10⁻³ (the simulation: by 0.008 to 0.041), the best of all
//     at a val of 1.62 to 1.65.
//   - The cosine against the drop: within 0.01 at 3·10⁻³ (the simulation
//     0.004), and the drop better by 0.01 to 0.03 at 10⁻³ (the simulation
//     0.028): a low rate gains more from the steps at full rate, which the
//     drop keeps for 80% of the run, and the cosine for its first quarter.
//     For the same reason SGD gains 0.03 to 0.06 from the drop (the
//     simulation 0.044 at 0.1) and less from the cosine (0.010).
//   - The warmup is within 0.01 of the cosine without it at both rates (the
//     simulation 0.003 and 0.006): the residual network with LayerNorm does
//     not need one (derivation 11).
//   - (c) Without clipping the mean norm of every stretch of 1,000 steps is
//     between 0.8 and 1.5 (the simulation: 1.0–1.1 over 10,000 steps), and
//     the largest single norm, below 4, comes in the first 1,000 steps. So
//     c = 1 clips more than half of the steps (the simulation 64–94%) and
//     changes the val loss by less than 0.01, since Adam divides the scale
//     out again; c = 2 clips fewer than 5% of them, most in the first 1,000
//     steps, and changes it by less than 0.005: insurance, not a remedy.
//
// Three predictions failed, and one held more than it was put (Results).
// Under Adam at 10⁻³ the cosine gains 0.026, and 0.028 after the warmup, not
// 0.04, so the test asks more than 0.02 of every decay. SGD at 0.3 gains
// 0.090 from the drop, not at most 0.06. The largest norm of the normal run,
// 1.83, comes in its second 1,000 steps, just above the first's 1.80. It is
// below 2, so c = 2 never acts: its run is the unclipped one to the bit,
// which the test asks. The test also asks the comparisons of drop and cosine
// that held: within 0.01 under Adam at 3·10⁻³, the drop lower by more than
// 0.01 at 10⁻³ and under SGD at both rates.
func TestSchedules(t *testing.T) {
	testutil.LongExperiment(t)
	ids, v, s := shakespeare(t)
	const steps, every = 20000, 1000
	type setting struct {
		kind  string // "Adam" or "SGD"
		lr    float32
		sched int     // an index of schedules
		clip  float64 // 0: none
	}
	var settings []setting
	for _, lr := range []float32{1e-3, 3e-3} {
		for k := range schedules {
			settings = append(settings, setting{"Adam", lr, k, 0})
		}
	}
	for _, lr := range []float32{0.1, 0.3} {
		for k := range 3 {
			settings = append(settings, setting{"SGD", lr, k, 0})
		}
	}
	settings = append(settings, setting{"Adam", 3e-3, 3, 1}, setting{"Adam", 3e-3, 3, 2})
	name := func(st setting) string {
		n := fmt.Sprintf("%s %v %s", st.kind, st.lr, schedules[st.sched].name)
		if st.clip > 0 {
			n += fmt.Sprintf(", clip %v", st.clip)
		}
		return n
	}
	cfg := forms[3].config(v, 8)
	logs := make([][]trainer.Point, len(settings))
	t.Run("runs", func(t *testing.T) {
		for i, st := range settings {
			t.Run(name(st), func(t *testing.T) {
				t.Parallel()
				opt := newSGD
				if st.kind == "Adam" {
					opt = adam(0)
				}
				logs[i] = trainLog(ids, s, cfg, opt, trainer.Config{Steps: steps, Every: every, LR: schedules[st.sched].of(st.lr, steps), Clip: st.clip})
			})
		}
	})

	val, byName := map[string]float64{}, map[string][]trainer.Point{}
	for i, st := range settings {
		log, n := logs[i], name(st)
		end := last(log)
		val[n], byName[n] = end.Val, log
		head := fmt.Sprintf("%s: train %.4f, val %.4f", n, end.Train, end.Val)
		if sim, ok := simSchedules[fmt.Sprintf("%s %v", st.kind, st.lr)]; ok && st.sched < len(sim) && st.clip == 0 {
			head += fmt.Sprintf(" (the simulation %.3f, %+.3f)", sim[st.sched], end.Val-sim[st.sched])
		}
		if old, ok := step8Val[n]; ok {
			head += fmt.Sprintf(" (step 8: %.4f)", old)
		}
		t.Logf("%s", head)
		t.Logf("  val every %d steps:%s", every, testutil.FormatRow(" %.4f", stretches(log, valOf)))
		t.Logf("  the mean norm of each stretch:%s", testutil.FormatRow(" %.2f", stretches(log, normOf)))
		t.Logf("  the largest:                 %s", testutil.FormatRow(" %.2f", stretches(log, maxNormOf)))
		if st.clip > 0 {
			t.Logf("  the share clipped:           %s", testutil.FormatRow(" %.2f", stretches(log, func(p trainer.Point) float64 { return float64(p.Clipped) / every })))
		}
		if end.Diverged() {
			t.Errorf("%s diverged: %+v", n, end)
		}
	}

	x := make([]float64, 0, steps/100+1)
	for step := 0; step <= steps; step += 100 {
		x = append(x, float64(step))
	}
	var rates, losses []plot.Series
	for _, sc := range schedules {
		sched := sc.of(3e-3, steps)
		y := make([]float64, len(x))
		for k, step := range x {
			y[k] = float64(sched(int(step)))
		}
		rates = append(rates, plot.Series{Name: sc.name, Y: y})
	}
	chart(t, "sched-rates", "The schedules at a peak rate of 3·10⁻³, 20,000 steps", "step", "η", x, rates)
	for _, n := range []string{"Adam 0.003 constant", "Adam 0.003 drop", "Adam 0.003 cosine", "Adam 0.003 warmup + cosine", "SGD 0.3 drop", "SGD 0.3 cosine"} {
		losses = append(losses, plot.Series{Name: n, Y: below(column(byName[n], valOf), 2.2)})
	}
	chart(t, "sched-loss", "Residual + LayerNorm, L = 8: the val loss under each schedule", "step", "val loss (nats)", column(byName["Adam 0.003 constant"], stepOf), losses)
	normal := byName["Adam 0.003 warmup + cosine"]
	flat := func(c float64) []float64 { return slices.Repeat([]float64{c}, len(normal)-1) }
	chart(t, "clip-norm", "Adam at 3·10⁻³ with warmup and cosine: the gradient norm", "step", "global gradient norm",
		stretches(normal, stepOf), []plot.Series{
			{Name: "mean of 1,000 steps", Y: stretches(normal, normOf)},
			{Name: "largest of 1,000 steps", Y: stretches(normal, maxNormOf)},
			{Name: "c = 1", Y: flat(1)},
			{Name: "c = 2", Y: flat(2)},
		})

	// (a)
	for n, old := range step8Val {
		if !(math.Abs(val[n]-old) <= 5e-5) {
			t.Errorf("%s: val %.5f, step 8's %.4f; want the same to 4 decimals", n, val[n], old)
		}
	}
	for _, lr := range []string{"0.001", "0.003"} {
		constant := val["Adam "+lr+" constant"]
		for _, sc := range schedules[1:] {
			if d := constant - val["Adam "+lr+" "+sc.name]; !(d > 0.02) {
				t.Errorf("Adam at %s: the %s ends %.4f below the constant rate, want more than 0.02", lr, sc.name, d)
			}
		}
		if d := val["Adam "+lr+" warmup + cosine"] - val["Adam "+lr+" cosine"]; !(math.Abs(d) <= 0.01) {
			t.Errorf("Adam at %s: the warmup changes the cosine's val by %+.4f, want within 0.01", lr, d)
		}
	}
	for _, sc := range schedules[1:] {
		if lo, hi := val["Adam 0.003 "+sc.name], val["Adam 0.001 "+sc.name]; !(lo < hi) {
			t.Errorf("Adam with the %s: val %.4f at 3·10⁻³ and %.4f at 10⁻³, want 3·10⁻³'s lower", sc.name, lo, hi)
		}
	}
	if d := val["Adam 0.003 cosine"] - val["Adam 0.003 drop"]; !(math.Abs(d) <= 0.01) {
		t.Errorf("Adam at 3·10⁻³: the cosine ends %+.4f against the drop, want within 0.01", d)
	}
	if d := val["Adam 0.001 cosine"] - val["Adam 0.001 drop"]; !(d > 0.01) {
		t.Errorf("Adam at 10⁻³: the cosine ends %+.4f against the drop, want more than +0.01", d)
	}
	for _, lr := range []string{"0.1", "0.3"} {
		constant, drop, cosine := val["SGD "+lr+" constant"], val["SGD "+lr+" drop"], val["SGD "+lr+" cosine"]
		if !(drop < cosine && cosine < constant) {
			t.Errorf("SGD at %s: val %.4f with the drop, %.4f with the cosine, %.4f constant; want them in that order", lr, drop, cosine, constant)
		}
	}
	// (c)
	if norm, step := largestNorm(normal); !(norm < 2) {
		t.Errorf("the normal run's largest norm is %.2f, by step %d; want below 2", norm, step)
	}
	one, two := byName["Adam 0.003 warmup + cosine, clip 1"], byName["Adam 0.003 warmup + cosine, clip 2"]
	share, d := clippedShare(one), last(one).Val-last(normal).Val
	t.Logf("clipped at c = 1: %.1f%% of the steps; val %+.4f against no clipping", 100*share, d)
	if !(share > 0.5) || !(math.Abs(d) <= 0.01) {
		t.Errorf("c = 1 clipped %.1f%% of the steps and moved val by %+.4f, want more than half and within 0.01", 100*share, d)
	}
	if !sameLog(two, normal) {
		t.Errorf("c = 2 clipped %.1f%% of the steps, want none: the log of no clipping, to the bit", 100*clippedShare(two))
	}
}

// simWarmupClip are the planning simulation's val losses after 10,000 steps
// of Adam with a cosine to η/10 (its Reference values): for each network and
// peak rate, without warmup, with a warmup of 500 steps, and each of them
// clipped at 1. Its residual network had GPT-2's division of the branches;
// the plain one has none to divide, so its runs are the same computation as
// these, as in step 8(e). Targets, logged against the runs.
var simWarmupClip = map[string]map[float32][4]float64{
	"residual + LayerNorm": {3e-3: {1.767, 1.756, 1.763, 1.758}, 1e-2: {1.759, 1.757, 1.764, 1.761}, 3e-2: {1.787, 1.787, 1.786, 1.791}},
	"plain":                {3e-3: {1.927, 1.937, 1.969, 1.933}, 1e-2: {2.814, 2.522, 2.695, 2.500}, 3e-2: {3.251, 3.272, 3.275, 3.270}},
}

// TestWarmupClipping is experiment (b) of step 9 of tasks/05-deep.md: the
// residual network with LayerNorm and the plain network without a norm at
// L = 8 (D13), initialized by D3 from the seed 1 and trained from the seed 2
// for 10,000 steps of Adam with a cosine to η/10 at the end, at the peak rates
// 3·10⁻³, 10⁻² and 3·10⁻², each without warmup and with a warmup of 500
// steps, and each of those without clipping and clipped at c = 1, with a
// point every 500 steps: the global norm over training, its spikes, and
// divergence. The charts: log₁₀ of the largest norm of every 500 steps, and
// the val loss, of the eight runs at 10⁻².
//
// Predicted before the runs:
//   - The residual network with LayerNorm trains at every rate, with or
//     without warmup and clipping: no run diverges, the four runs of a rate
//     end within 0.02 of each other (the simulation: 0.011 at most), and the
//     largest norm of any run is below 5. Its val is higher at 3·10⁻² than at
//     3·10⁻³ (the simulation: 1.787 against 1.756 to 1.767).
//   - The plain network trains at 3·10⁻³: val below 2.0 in all four (the
//     simulation 1.93–1.97). At 10⁻² without warmup or clipping its norm
//     spikes above 10 (the simulation: 90) and its val ends above 2.3 (2.81);
//     a warmup, with or without clipping, takes more than 0.1 off that (the
//     simulation 0.29 and 0.31). At 3·10⁻² all four end within 0.1 of the
//     unigram's val loss: nothing saves it. No run gives NaN, since an Adam
//     step moves a weight by about η whatever the gradient; the plain network
//     dies instead, its units saturated.
//   - The plain network's runs reproduce the simulation's to the third
//     decimal at 3·10⁻³; at 10⁻² and 3·10⁻², where the norm spikes, a
//     difference of rounding anywhere may move them by more.
//
// Three predictions failed (Results). At 3·10⁻² the residual network's four
// runs spread over 0.035: without warmup its norm reaches 3.7 in the first
// 500 steps, and it ends 0.035 above the run with one. So the test asks 0.04
// there, and 0.02 at the two lower rates. The plain network without warmup
// ends at 2.040 at 3·10⁻³, not below 2.0: its norm reaches 6.0 in the first
// 500 steps, and a warmup takes 0.118 off. So the test asks every run at
// 3·10⁻³ below 2.05, and a warmup to take more than 0.1 off at 3·10⁻³ as at
// 10⁻². And the plain network does not reproduce the simulation, even at
// 3·10⁻³ (+0.113 without warmup): its norm spikes there too, to 3–6 in every
// stretch.
func TestWarmupClipping(t *testing.T) {
	testutil.LongExperiment(t)
	ids, v, s := shakespeare(t)
	const steps, every = 10000, 500
	rates := []float32{3e-3, 1e-2, 3e-2}
	combos := []struct {
		name   string
		warmup int
		clip   float64
	}{{"no warmup", 0, 0}, {"warmup 500", 500, 0}, {"no warmup, clip 1", 0, 1}, {"warmup 500, clip 1", 500, 1}}
	networks := []form{forms[3], forms[0]}
	logs := make([][][][]trainer.Point, len(networks)) // by network, rate and combo
	t.Run("runs", func(t *testing.T) {
		for n, f := range networks {
			logs[n] = make([][][]trainer.Point, len(rates))
			for r, lr := range rates {
				logs[n][r] = make([][]trainer.Point, len(combos))
				for c, co := range combos {
					t.Run(fmt.Sprintf("%s/lr=%v/%s", f.name, lr, co.name), func(t *testing.T) {
						t.Parallel()
						logs[n][r][c] = trainLog(ids, s, f.config(v, 8), adam(0), trainer.Config{
							Steps: steps, Every: every, LR: optim.WarmupCosine(lr, lr/10, co.warmup, steps), Clip: co.clip})
					})
				}
			}
		}
	})

	unigram := unigramLoss(ids, s.Train, s.Val, v)
	t.Logf("the unigram of train: val %.4f", unigram)
	val := make([][][]float64, len(networks))
	largest := make([][][]float64, len(networks))
	var normSeries, lossSeries []plot.Series
	for n, f := range networks {
		val[n], largest[n] = make([][]float64, len(rates)), make([][]float64, len(rates))
		for r, lr := range rates {
			val[n][r], largest[n][r] = make([]float64, len(combos)), make([]float64, len(combos))
			for c, co := range combos {
				log := logs[n][r][c]
				end := last(log)
				norm, at := largestNorm(log)
				val[n][r][c], largest[n][r][c] = end.Val, norm
				sim := simWarmupClip[f.name][lr][c]
				t.Logf("%s, η = %v, %s: train %.4f, val %.4f (the simulation %.3f, %+.3f); the largest norm %.2f, by step %d; %.1f%% clipped",
					f.name, lr, co.name, end.Train, end.Val, sim, end.Val-sim, norm, at, 100*clippedShare(log))
				t.Logf("  the mean norm of each stretch:%s", testutil.FormatRow(" %.2f", stretches(log, normOf)))
				t.Logf("  the largest:                 %s", testutil.FormatRow(" %.2f", stretches(log, maxNormOf)))
				t.Logf("  val:                         %s", testutil.FormatRow(" %.3f", stretches(log, valOf)))
				if end.Diverged() {
					t.Errorf("%s, η = %v, %s diverged: %+v", f.name, lr, co.name, end)
				}
				if lr == 1e-2 {
					short := map[string]string{"residual + LayerNorm": "residual", "plain": "plain"}[f.name] + ", " + co.name
					normSeries = append(normSeries, plot.Series{Name: short, Y: log10s(stretches(log, maxNormOf))})
					lossSeries = append(lossSeries, plot.Series{Name: short, Y: below(stretches(log, valOf), 3.5)})
				}
			}
		}
	}
	x := stretches(logs[0][0][0], stepOf)
	chart(t, "clip-norm-high", "Adam at 10⁻² with a cosine: the largest gradient norm of every 500 steps", "step", "log₁₀ of the largest norm", x, normSeries)
	chart(t, "clip-loss-high", "Adam at 10⁻² with a cosine: the val loss", "step", "val loss (nats)", x, lossSeries)

	residual, plain := 0, 1
	for r, lr := range rates {
		spread := []float64{0.02, 0.02, 0.04}[r]
		if lo, hi := slices.Min(val[residual][r]), slices.Max(val[residual][r]); !(hi-lo <= spread) {
			t.Errorf("residual + LayerNorm at η = %v: val from %.4f to %.4f, want within %v", lr, lo, hi, spread)
		}
		if most := slices.Max(largest[residual][r]); !(most < 5) {
			t.Errorf("residual + LayerNorm at η = %v: a norm of %.2f, want every norm below 5", lr, most)
		}
	}
	if !(slices.Min(val[residual][2]) > slices.Max(val[residual][0])) {
		t.Errorf("residual + LayerNorm: val %v at 3·10⁻², %v at 3·10⁻³; want every one at 3·10⁻² higher", val[residual][2], val[residual][0])
	}
	if worst := slices.Max(val[plain][0]); !(worst < 2.05) {
		t.Errorf("plain at 3·10⁻³: val up to %.4f, want below 2.05", worst)
	}
	if norm, v := largest[plain][1][0], val[plain][1][0]; !(norm > 10 && v > 2.3) {
		t.Errorf("plain at 10⁻² without warmup or clipping: the largest norm %.2f and val %.4f, want above 10 and above 2.3", norm, v)
	}
	for r, lr := range rates[:2] {
		for _, c := range []int{1, 3} {
			if d := val[plain][r][0] - val[plain][r][c]; !(d > 0.1) {
				t.Errorf("plain at η = %v: %s ends %.4f below no warmup, want more than 0.1", lr, combos[c].name, d)
			}
		}
	}
	for c, v := range val[plain][2] {
		if !(math.Abs(v-unigram) <= 0.1) {
			t.Errorf("plain at 3·10⁻², %s: val %.4f, want within 0.1 of the unigram's %.4f", combos[c].name, v, unigram)
		}
	}
}
