package mlp

import (
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"

	"llm/internal/dataset"
	"llm/internal/diag"
	"llm/internal/nn"
	"llm/internal/optim"
	"llm/internal/plot"
	"llm/internal/tensor"
	"llm/internal/testutil"
	"llm/internal/trainer"
)

// The experiment of step 3 of tasks/05-deep.md, and the instruments of its D4
// that the experiments of the later steps read: the diagnostics of a model's
// hidden layers on a fixed batch of train positions, the ratios of its weight
// matrices, and their charts.

// inspectSize is the size of D4's fixed batch of train positions.
const inspectSize = 1024

// inspectBatch returns D4's fixed batch: inspectSize positions of train,
// drawn without replacement from the seed 0 (trainSample), so that every
// model of a split is inspected on the same positions.
func inspectBatch(train []int) []int { return trainSample(tensor.NewRNG(0), train, inspectSize) }

// saturation is phase 4's threshold of a saturated tanh unit, |h| > 0.99.
const saturation = 0.99

// layerStats are D4's diagnostics of one hidden layer, from its Trace.
type layerStats struct {
	in, out, grad diag.Summary // of the activation's input and output, and of ∂L/∂h
	saturated     float64      // the share of the outputs with |h| > saturation
	spread        float64      // the spread of the outputs across the units of a row
}

// diagnose returns the layerStats of every trace.
func diagnose(traces []Trace) []layerStats {
	stats := make([]layerStats, len(traces))
	for l, tr := range traces {
		stats[l] = layerStats{
			in:        diag.Summarize(tr.In.Data),
			out:       diag.Summarize(tr.Out.Data),
			grad:      diag.Summarize(tr.Grad.Data),
			saturated: diag.Saturated(tr.Out.Data, saturation),
			spread:    diag.Spread(tr.Out),
		}
	}
	return stats
}

// logLayers logs the layerStats of every hidden layer under the heading what.
func logLayers(t *testing.T, what string, stats []layerStats) {
	t.Helper()
	t.Logf("%s:", what)
	t.Logf("  layer  input: mean       std  output: mean       std  saturated     spread  ∂L/∂h: std")
	for l, s := range stats {
		t.Logf("  %5d  %11.4f %9.4g  %12.4f %9.4g  %8.2f%%  %9.4g  %10.2e",
			l+1, s.in.Mean, s.in.Std, s.out.Mean, s.out.Std, 100*s.saturated, s.spread, s.grad.Std)
	}
}

// matrices returns the weight matrices of m, the parameters that
// optim.Decayed picks (C, W₁ … W_L, W_out), and their names.
func matrices(m *Model) (names []string, ws []*nn.Param) {
	all := paramNames(m.Config)
	for i, p := range m.Params() {
		if optim.Decayed(p) {
			names, ws = append(names, all[i]), append(ws, p)
		}
	}
	return names, ws
}

// logGradRatios logs log₁₀ of the gradient-to-weight ratio
// std(∂L/∂W)/std(W) (D4) of every matrix of m, from the gradient that
// Inspect left in Grad, and std(W), under the heading what.
func logGradRatios(t *testing.T, what string, m *Model) {
	t.Helper()
	names, ws := matrices(m)
	var b strings.Builder
	for k, w := range ws {
		fmt.Fprintf(&b, "  %s %.2f (std(W) %.4f)", names[k], math.Log10(diag.Ratio(w.Grad.Data, w.W.Data)), diag.Summarize(w.W.Data).Std)
	}
	t.Logf("%s, log₁₀ std(∂L/∂W)/std(W):%s", what, b.String())
}

// tenths returns the mean log₁₀ r of every matrix of u over each tenth of a
// run of steps steps: means[k][j] averages Ratios[k] over the recorded steps
// s with ⌊10·s/steps⌋ = j, leaving out the values that are not finite (W_out's
// +Inf at step 0), and is NaN where none is left. A mean of logarithms is the
// logarithm of the geometric mean of the ratios.
func tenths(u *diag.Updates, steps int) [][]float64 {
	means := make([][]float64, len(u.Ratios))
	for k, rs := range u.Ratios {
		var sum [10]float64
		var count [10]int
		for i, s := range u.Steps {
			if j := 10 * s / steps; finite(rs[i]) {
				sum[j], count[j] = sum[j]+rs[i], count[j]+1
			}
		}
		means[k] = make([]float64, 10)
		for j := range means[k] {
			means[k][j] = sum[j] / float64(count[j]) // 0/0 is NaN
		}
	}
	return means
}

// logTenths logs tenths(u, steps), a line per matrix.
func logTenths(t *testing.T, u *diag.Updates, steps int) {
	t.Helper()
	t.Logf("log₁₀ std(ΔW)/std(W), the mean over each tenth of %d steps:", steps)
	for k, means := range tenths(u, steps) {
		t.Logf("  %-5s%s", u.Names[k], formatRow(" %6.2f", means))
	}
}

// formatRow returns xs as a row of a logged table, each in format.
func formatRow(format string, xs []float64) string {
	var b strings.Builder
	for _, x := range xs {
		fmt.Fprintf(&b, format, x)
	}
	return b.String()
}

// histogramChart draws the densities of the tensors xs, one line each, named
// by names, over bins bins of [lo, hi] (diag.Histogram, whose end bins hold
// what lies beyond them), into $LLM_CHARTS/name.svg (testutil.DrawChart).
func histogramChart(t *testing.T, name, title, xLabel string, lo, hi float64, bins int, names []string, xs []*tensor.Tensor) {
	t.Helper()
	var centres []float64
	series := make([]plot.Series, len(xs))
	for k, x := range xs {
		c, density, nan := diag.Histogram(x.Data, lo, hi, bins)
		if nan > 0 {
			t.Logf("%s, %s: %d NaN left out of the histogram", name, names[k], nan)
		}
		centres, series[k] = c, plot.Series{Name: names[k], Y: density}
	}
	chart(t, name, title, xLabel, "density", centres, series)
}

// updatesChart draws log₁₀ r of every matrix of u against the step into
// $LLM_CHARTS/name.svg (testutil.DrawChart); the values that are not finite are
// left out.
func updatesChart(t *testing.T, name, title string, u *diag.Updates) {
	t.Helper()
	x := make([]float64, len(u.Steps))
	for i, s := range u.Steps {
		x[i] = float64(s)
	}
	series := make([]plot.Series, len(u.Ratios))
	for k, rs := range u.Ratios {
		series[k] = plot.Series{Name: u.Names[k], Y: rs}
	}
	chart(t, name, title, "step", "log₁₀ std(ΔW)/std(W)", x, series)
}

// TestTenths: ratios recorded at steps 0, 10, …, 90 of a run of 100 steps,
// one per tenth, are their own means, +Inf left out; of a run of 200 steps,
// two per tenth until step 100, and none after.
func TestTenths(t *testing.T) {
	u := &diag.Updates{Names: []string{"W"}, Ratios: [][]float64{nil}}
	for s := 0; s < 100; s += 10 {
		u.Steps = append(u.Steps, s)
		u.Ratios[0] = append(u.Ratios[0], float64(-s))
	}
	u.Ratios[0][0] = math.Inf(1)
	nan := math.NaN()
	tests := []struct {
		steps int
		want  []float64
	}{
		{100, []float64{nan, -10, -20, -30, -40, -50, -60, -70, -80, -90}},
		{200, []float64{-10, -25, -45, -65, -85, nan, nan, nan, nan, nan}},
	}
	for _, tt := range tests {
		if got := tenths(u, tt.steps)[0]; !slices.EqualFunc(got, tt.want, testutil.Same) {
			t.Errorf("tenths of %d steps = %v, want %v", tt.steps, got, tt.want)
		}
	}
}

// TestMatrices: the matrices of a model of 3 hidden layers are C, W₁, W₂, W₃
// and W_out, the model's own.
func TestMatrices(t *testing.T) {
	m := New(smallDeep("tanh", 3), tensor.NewRNG(1))
	names, ws := matrices(m)
	if want := []string{"C", "W₁", "W₂", "W₃", "W_out"}; !slices.Equal(names, want) {
		t.Errorf("names %v, want %v", names, want)
	}
	want := []*nn.Param{m.Emb.Table, m.Hidden[0].W, m.Hidden[1].W, m.Hidden[2].W, m.Out.W}
	if !slices.Equal(ws, want) {
		t.Error("the matrices are not the model's C, W₁, W₂, W₃ and W_out")
	}
}

// diagnoseMain trains phase 4's main model of Shakespeare (seed 1) as
// TestTrainedModel does, SGD at η = 0.3 and η/10 from step 40,000 with the
// seed 2, for steps steps (0 for none), through diag.Updates recording its
// matrices every every steps. It returns the model, the log, the Updates, and
// the traces of Inspect on D4's batch after training. A run of 100 steps is
// the start of the run of 50,000 (D4).
func diagnoseMain(t *testing.T, ids []int, v int, s dataset.Positions, steps, every int) (*Model, []trainer.Point, *diag.Updates, []Trace) {
	t.Helper()
	m := New(mainModel(v, "tanh"), tensor.NewRNG(1))
	names, ws := matrices(m)
	u := diag.NewUpdates(optim.NewSGD(m.Params(), 0, 0), names, ws, every)
	log := trainer.Run(m, ids, s.Train, s.Val, u, trainer.Config{Batch: 64, Steps: steps, Every: 5000, LR: optim.Drop(0.3, 40000), Seed: 2})
	_, traces := m.Inspect(ids, inspectBatch(s.Train))
	return m, log, u, traces
}

// TestDiagnostics is the experiment of step 3 of tasks/05-deep.md, its fast
// half: D4's diagnostics of phase 4's main model of Shakespeare (n = 8,
// d = 16, H = 256, tanh) on the fixed batch, at step 0 and after the first
// 100 steps of its training (diagnoseMain), with the update ratios of C, W₁
// and W_out at every step. Phase 4 measured at step 0, over val (its step 6):
// a variance of 1.11 at the input of tanh, a standard deviation of 1.05, and
// 1.23% of the units saturated. Every ∂L/∂h is 0 at step 0, since W_out = 0,
// and so are the gradients of C and W₁ (D4); after 100 steps none is. So the
// first step moves W_out from 0, an update ratio of +Inf, and leaves C and W₁
// as they were, −Inf; every later ratio is finite.
func TestDiagnostics(t *testing.T) {
	testutil.Experiment(t)
	ids, v, s := shakespeare(t)
	m0, _, _, at0 := diagnoseMain(t, ids, v, s, 0, 1)
	stats0 := diagnose(at0)
	logLayers(t, "phase 4's main model at step 0", stats0)
	logGradRatios(t, "at step 0", m0)
	m100, log, u, at100 := diagnoseMain(t, ids, v, s, 100, 1)
	stats100 := diagnose(at100)
	logLayers(t, fmt.Sprintf("after 100 steps (val %.4f)", log[len(log)-1].Val), stats100)
	logGradRatios(t, "after 100 steps", m100)
	logTenths(t, u, 100)

	if st := stats0[0]; !(st.in.Std >= 0.95 && st.in.Std <= 1.15) || !(st.saturated >= 0.005 && st.saturated <= 0.025) {
		t.Errorf("at step 0: input std %v and %v saturated, want about 1.05 and 1.2%%", st.in.Std, st.saturated)
	}
	if !testutil.IsZero(at0[0].Grad.Data) {
		t.Error("∂L/∂h is not 0 at step 0, with W_out = 0")
	}
	if !(stats100[0].grad.Std > 0) {
		t.Errorf("∂L/∂h has a std of %v after 100 steps, want above 0", stats100[0].grad.Std)
	}
	for k, rs := range u.Ratios {
		first := -1
		if u.Names[k] == "W_out" {
			first = 1
		}
		if !math.IsInf(rs[0], first) {
			t.Errorf("%s at step 0: log₁₀ r = %v, want %v", u.Names[k], rs[0], math.Inf(first))
		}
		if i := slices.IndexFunc(rs[1:], func(r float64) bool { return !finite(r) }); i >= 0 {
			t.Errorf("%s at step %d: log₁₀ r = %v, want a finite number after step 0", u.Names[k], u.Steps[i+1], rs[i+1])
		}
	}
}

// TestDiagnosticsTrained is the experiment of step 3 of tasks/05-deep.md, its
// long half: diagnoseMain for TestTrainedModel's 50,000 steps, recording the
// update ratios every 100 steps, and the charts of the step: the histograms
// of h at step 0, after 100 steps and after training, of ∂L/∂h after 100
// steps and after training, and the update ratios over the run. Updates
// changes no update, so the run is phase 4's to the digits printed (val
// 1.6447), and after it 38.2% of the units are saturated over val (phase 4's
// step 8(e)): on D4's 1,024 train positions, within 4 points of that.
func TestDiagnosticsTrained(t *testing.T) {
	testutil.LongExperiment(t)
	ids, v, s := shakespeare(t)
	const steps = 50000
	_, _, _, at0 := diagnoseMain(t, ids, v, s, 0, 1)
	_, _, _, at100 := diagnoseMain(t, ids, v, s, 100, 1)
	m, log, u, at := diagnoseMain(t, ids, v, s, steps, 100)
	for _, p := range log {
		t.Logf("step %5d  batch %6.4f  train %.4f  val %.4f", p.Step, p.Batch, p.Train, p.Val)
	}
	stats := diagnose(at)
	logLayers(t, fmt.Sprintf("after %d steps", steps), stats)
	logGradRatios(t, fmt.Sprintf("after %d steps", steps), m)
	logTenths(t, u, steps)

	if val := log[len(log)-1].Val; !(math.Abs(val-1.6447) <= 5e-5) {
		t.Errorf("val %v after training, want phase 4's 1.6447", val)
	}
	if share := stats[0].saturated; !(math.Abs(share-0.382) <= 0.04) {
		t.Errorf("%v of the units saturated after training, want within 4 points of phase 4's 38.2%%", share)
	}

	moments := []string{"step 0", "100 steps", fmt.Sprintf("%d steps", steps)}
	histogramChart(t, "diag-main-h", "Phase 4's main model: the tanh units h", "h", -1, 1, 50,
		moments, []*tensor.Tensor{at0[0].Out, at100[0].Out, at[0].Out})
	width := 4 * max(diagnose(at100)[0].grad.Std, stats[0].grad.Std)
	histogramChart(t, "diag-main-grad", "Phase 4's main model: the gradient ∂L/∂h", "∂L/∂h", -width, width, 50,
		moments[1:], []*tensor.Tensor{at100[0].Grad, at[0].Grad})
	updatesChart(t, "diag-main-updates", "Phase 4's main model: the update-to-weight ratios", u)
}
