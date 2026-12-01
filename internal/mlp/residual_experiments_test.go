package mlp

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"tolk/internal/diag"
	"tolk/internal/nn"
	"tolk/internal/optim"
	"tolk/internal/plot"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
	"tolk/internal/trainer"
)

// The tests and the experiments of step 7 of tasks/05-deep.md: residual
// connections (derivation 7, D7). The stream of a residual network at step 0,
// and the depth sweep of the four forms of the network under SGD, with GPT-2's
// division of the branches against D7's unscaled ones.

// scaleBranches divides the branch weights W₂ … W_L of m by √(L − 1), GPT-2's
// initialization of the layers that write into the stream (derivation 7), so
// that all its branches together add about as much variance as one. It is an
// experiment's, written into the weights as the broken initializations of
// step 4 are, not a Config field (D7). Panics unless m has L ≥ 2 layers.
func scaleBranches(m *Model) {
	if len(m.Hidden) < 2 {
		panic(fmt.Sprintf("scaleBranches: %d hidden layers, want at least 2", len(m.Hidden)))
	}
	s := float32(1 / math.Sqrt(float64(len(m.Hidden)-1)))
	for _, layer := range m.Hidden[1:] {
		for i := range layer.W.W.Data {
			layer.W.W.Data[i] *= s
		}
	}
}

// TestScaleBranches: at L = 5, W₂ … W₅ become their halves, to the bit, and
// C, W₁, W_out and every bias stay as they were; one layer panics.
func TestScaleBranches(t *testing.T) {
	m, _, _ := newSmall(1, smallDeep("tanh", 5))
	before := clone(m)
	scaleBranches(m)
	branch := map[*nn.Param]bool{}
	for _, layer := range m.Hidden[1:] {
		branch[layer.W] = true
	}
	for i, p := range m.Params() {
		want := before.Params()[i].W.Data
		for j, w := range p.W.Data {
			if branch[p] && w != want[j]/2 || !branch[p] && w != want[j] {
				t.Errorf("%s: %v at %d, from %v; want it halved only in W₂ … W₅", paramNames(m.Config)[i], w, j, want[j])
				break
			}
		}
	}
	testutil.MustPanic(t, "scaleBranches of one layer", func() { scaleBranches(New(small("tanh"), tensor.NewRNG(1))) })
}

// stds returns the standard deviation of x of every trace.
func stds(traces []Trace, x func(Trace) *tensor.Tensor) []float64 {
	s := make([]float64, len(traces))
	for l, tr := range traces {
		s[l] = diag.Summarize(x(tr).Data).Std
	}
	return s
}

// gradOf and streamOf pick the gradient ∂L/∂h_l and the stream Z_l of a trace.
func gradOf(tr Trace) *tensor.Tensor   { return tr.Grad }
func streamOf(tr Trace) *tensor.Tensor { return tr.Z }

// squares returns the square of every x of xs: variances from standard
// deviations.
func squares(xs []float64) []float64 {
	q := make([]float64, len(xs))
	for i, x := range xs {
		q[i] = x * x
	}
	return q
}

// streamVariance returns the variance of every hidden layer's Z_l, the mean
// of the squares about the mean over its B×H entries, from the traces.
func streamVariance(traces []Trace) []float64 { return squares(stds(traces, streamOf)) }

// kurtosis returns E[(x − μ)⁴]/σ⁴ over xs, in float64: 3 for a normal
// distribution, more for heavier tails.
func kurtosis(xs []float32) float64 {
	s := diag.Summarize(xs)
	var m4 float64
	for _, x := range xs {
		d := (float64(x) - s.Mean) / s.Std
		m4 += d * d * d * d
	}
	return m4 / float64(len(xs))
}

// TestKurtosis: ±1 in equal numbers has a kurtosis of 1, and 0, 0, 0, ±2
// (σ = 1) of 4, whatever their scale and shift.
func TestKurtosis(t *testing.T) {
	for _, tt := range []struct {
		xs   []float32
		want float64
	}{{[]float32{-1, 1, -1, 1}, 1}, {[]float32{3, 3, 3, 3, 3, 3, 1, 5}, 4}, {[]float32{0, 0, 0, 0, 0, 0, -20, 20}, 4}} {
		if got := kurtosis(tt.xs); !(math.Abs(got-tt.want) <= 1e-12) {
			t.Errorf("kurtosis(%v) = %v, want %v", tt.xs, got, tt.want)
		}
	}
}

// TestStreamVariance (derivation 7 of tasks/05-deep.md): at initialization
// the stream of a residual network grows with every block. With a norm before
// every activation, each branch reads the stream normalized to unit variance
// and by D3's gain writes H·(g²/H)·E[φ(u)²] = 1 into it, so
//
//	Var(Z_l) = Var(Z₁) + (l − 1)
//
// and with GPT-2's branches (scaleBranches) every block adds 1/(L − 1), and
// the stream ends at Var(Z₁) + 1. Without a norm a branch reads the stream as
// it is, and each block follows the variance map with R = 1 (varianceMap):
//
//	q_{l+1} = q_l + g²·E[φ(√q_l·u)²]
//
// which tanh's saturation bends towards g² per block and GELU's growth
// towards a factor of 1 + g²/2. Measured at step 0 on the main deep network
// (H = 128) at L = 8 and 16, tanh and GELU, on 1,024 positions of a random
// text, with LayerNorm and BatchNorm against the first formula and the
// second, each layer within 10%; and without a norm block by block against
// the map from the measured q_l. tanh's stream stays normal (a kurtosis of
// 3.0 at every layer) and follows the map within 2% per block, and the test
// asks 10%. GELU's doubles per block and grows heavy tails (a kurtosis of up
// to 4.4, at layer 15: a few units carry it), so a block lands 0.81 to 1.35
// times the map's, in either direction, over seeds 1 to 3; the test asks the
// geometric mean of measured/map over the blocks to be within 10% of 1.
func TestStreamVariance(t *testing.T) {
	rng := tensor.NewRNG(8)
	ids := testutil.RandomText(rng, 1024+8, 65)
	pos := testutil.Span(8, len(ids))
	within := func(got, want float64) bool { return math.Abs(got/want-1) <= 0.1 }
	for _, act := range acts {
		_, g := newActivation(act)
		for _, layers := range []int{8, 16} {
			for _, norm := range norms {
				cfg := withResidual(withNorm(deepModel(65, act), norm))
				cfg.Layers = layers
				name := describe(cfg)
				_, traces := New(cfg, tensor.NewRNG(1)).Inspect(ids, pos)
				q := streamVariance(traces)
				t.Logf("%s: Var(Z_l) %s", name, testutil.FormatRow(" %.3g", q))
				if norm == "none" {
					kurt := make([]float64, layers)
					for l, tr := range traces {
						kurt[l] = kurtosis(tr.Z.Data)
					}
					t.Logf("%s: kurtosis of Z_l %s", name, testutil.FormatRow(" %.2f", kurt))
					var logs float64 // Σ ln(measured/map) over the blocks
					for l := 1; l < layers; l++ {
						s := varianceMap(act, g, q[l-1], 2, 1)[1]
						want := s * s
						logs += math.Log(q[l] / want)
						if act == "tanh" && !within(q[l], want) {
							t.Errorf("%s: Var(Z_%d) = %.4g, want q_%d + g²·E[φ(√q·u)²] = %.4g within 10%%", name, l+1, q[l], l, want)
						}
					}
					if mean := math.Exp(logs / float64(layers-1)); !within(mean, 1) {
						t.Errorf("%s: the geometric mean of Var(Z_l)/(q_{l−1} + g²·E[φ(√q·u)²]) over the blocks is %.3f, want within 10%% of 1", name, mean)
					}
					continue
				}
				for l := range layers {
					if want := q[0] + float64(l); !within(q[l], want) {
						t.Errorf("%s: Var(Z_%d) = %.4g, want Var(Z₁) + %d = %.4g within 10%%", name, l+1, q[l], l, want)
					}
				}
				m := New(cfg, tensor.NewRNG(1))
				scaleBranches(m)
				_, traces = m.Inspect(ids, pos)
				scaled := streamVariance(traces)
				t.Logf("%s, branches / √(L − 1): Var(Z_l) %s", name, testutil.FormatRow(" %.3g", scaled))
				for l := range layers {
					if want := scaled[0] + float64(l)/float64(layers-1); !within(scaled[l], want) {
						t.Errorf("%s, branches / √(L − 1): Var(Z_%d) = %.4g, want Var(Z₁) + %d/%d = %.4g within 10%%",
							name, l+1, scaled[l], l, layers-1, want)
					}
				}
			}
		}
	}
}

// form is one of the four networks of the depth sweep of step 7: its norm, and
// whether it has skips.
type form struct {
	name     string
	norm     string
	residual bool
}

// forms are the four of the depth sweep, in the order of the planning
// simulation's table.
var forms = []form{
	{"plain", "none", false},
	{"plain + LayerNorm", "layer", false},
	{"residual", "none", true},
	{"residual + LayerNorm", "layer", true},
}

// config returns the main deep network of v ids (D13) with tanh, in the form
// f, with L = layers.
func (f form) config(v, layers int) Config {
	c := withNorm(deepModel(v, "tanh"), f.norm)
	c.Layers, c.Residual = layers, f.residual
	return c
}

// gpt2 is GPT-2's initialization of a residual network's branches, D3's rule
// divided by √(L − 1) (scaleBranches), as an initialization of runInit.
var gpt2 = initialization{"branches / √(L − 1)", "gpt2", 0, func(m *Model, _ *tensor.RNG) { scaleBranches(m) }}

// simSGD is the planning simulation's sweep under SGD at η = 0.1 with phase
// 4's drop, 20,000 steps, D3's gain and unscaled branches (its Reference
// values): the val loss of each form at L = 1, 2, 4, 8, 16. Targets to about
// ±0.02, logged against the runs.
var simSGD = map[string][]float64{
	"plain":                {1.841, 1.739, 1.659, 1.615, 1.670},
	"plain + LayerNorm":    {1.862, 1.766, 1.679, 1.628, 1.644},
	"residual":             {1.841, 1.763, 1.696, 1.693, 1.800},
	"residual + LayerNorm": {1.862, 1.794, 1.745, 1.711, 1.693},
}

// depthRun is what TestResidualDepth keeps of one configuration: the end of
// its log; r = std(∂L/∂h₁)/std(∂L/∂h_L) and every std(∂L/∂h_l) after the
// first 100 steps; the std of Z_l at step 0 and after training; the
// diagnostics after training; the mean log₁₀ r of W₂ … W_L over each tenth of
// training (hiddenTenths); and the update ratios.
type depthRun struct {
	end                trainer.Point
	ratio              float64
	grads              []float64
	stream0, streamEnd []float64
	stats              []layerStats
	hidden             []float64
	u                  *diag.Updates
}

// TestResidualDepth is experiments (a) and (b) of step 7 of tasks/05-deep.md.
// (a) The depth sweep: the main deep network (D13: n = 8, d = 16, H = 128,
// tanh, B = 64) at L = 1, 2, 4, 8 and 16 in the four forms, plain, plain +
// LayerNorm, residual and residual + LayerNorm, each initialized by D3 from
// the seed 1 and trained from the seed 2 for 20,000 steps of SGD at η = 0.1
// with phase 4's drop to η/10 at step 16,000 (the only optimizer there is so
// far; step 10 repeats the sweep with the final recipe). At L = 1 a residual
// network is the plain one (TestResidualOneLayer) and is not run again. For
// each, after the first 100 steps (a run of its own, D4), the gradient at
// layer 1 against layer L, r = std(∂L/∂h₁)/std(∂L/∂h_L), on D4's batch; and
// the update ratios every 100 steps. (b) GPT-2's division of the branches by
// √(L − 1) (gpt2) against D7's unscaled ones, residual + LayerNorm at L = 4,
// 8 and 16, trained the same way. The charts: the val loss and log₁₀ r
// against log₂ L, and the variance of the stream of residual + LayerNorm at
// L = 16, with and without the division, layer by layer, at step 0 and after
// training.
//
// Predicted before the runs:
//   - The plain network at L = 8 is step 2's run of cmd/mlp (val 1.6148), and
//     plain + LayerNorm step 5's (1.6278): the same configuration.
//   - (a), the val loss, from the planning simulation's sweep (simSGD,
//     targets to about ±0.02): every form gains from L = 1 to 2 and from 2
//     to 4; at L = 2, 4 and 8 the plain network is the best of the four and
//     the residual ones learn the slowest; from L = 8 to 16 the plain network
//     and the residual one without a norm lose more than 0.03, while the
//     residual one with LayerNorm loses at most 0.01.
//   - (a), the gradient. In a plain network it grows by √χ per layer going
//     down (derivation 3; χ = 1.18 at D3's fixed point), so r grows with L, as
//     χ^((L−1)/2) = 1.09, 1.28, 1.78 and 3.46 at L = 2, 4, 8 and 16 (the
//     simulation measured 3 at L = 8 without a norm, above the estimate),
//     with LayerNorm as without. In residual + LayerNorm two effects balance:
//     the identity adds the stream's gradient at every block, and every norm
//     divides by the stream's standard deviation, √l at layer l (derivation
//     7). So Var(dZ_l) = Var(dZ_{l+1})·(1 + χ/l), dZ_L carries 1/√L, and
//     r² ≈ (χ/L)·∏_{l=2}^{L−1} (1 + χ/l): 0.77, 0.81, 0.86 and 0.91, flat with
//     depth. Without a norm the residual stream grows by 1 to 2.5 per block
//     (TestStreamVariance) and saturates tanh, whose φ′ then falls with
//     depth; the same recursion with E[φ′(Z_l)²] gives r of about 2.5 at
//     L = 8 and 6 at L = 16.
//   - (a), why the residual networks learn slower under SGD. By the same
//     recursion the gradient at the stream of residual + LayerNorm is
//     smaller than at plain + LayerNorm's Z_l (1/√8 against 1 at the top of
//     L = 8, 0.79 against 1.64 at layer 2), with weights of the same size: the
//     mean log₁₀ r of W₂ … W_L in the first tenth of training is below that
//     of plain + LayerNorm, by 0.2 to 0.6 at L = 8, and below at L = 16 too.
//   - (b). The division keeps the stream at Var(Z₁) + 1 (TestStreamVariance),
//     so the gradient at the stream is larger, and the branch weights are
//     √(L − 1) times smaller: the mean log₁₀ r of W₂ … W_L in the first tenth
//     is above D7's by more than log₁₀ √(L − 1) = 0.24, 0.42 and 0.59 at L = 4,
//     8 and 16. The val loss: the simulation had 1.733 with the division
//     under the same SGD at L = 8 (its tables of optimizers and schedules)
//     against 1.711 without, so the division costs 0.005 to 0.04 at L = 8,
//     and costs at L = 16 too.
func TestResidualDepth(t *testing.T) {
	testutil.LongExperiment(t)
	ids, v, s := shakespeare(t)
	const steps = 20000
	lr := optim.Drop(0.1, steps*4/5)
	depths := []int{1, 2, 4, 8, 16}
	type variant struct {
		form   form
		layers int
		in     initialization
	}
	var variants []variant
	for _, f := range forms {
		for _, l := range depths {
			if !f.residual || l > 1 {
				variants = append(variants, variant{f, l, initializations[0]})
			}
		}
	}
	for _, l := range depths[2:] {
		variants = append(variants, variant{forms[3], l, gpt2})
	}
	runs := make([]depthRun, len(variants))
	t.Run("runs", func(t *testing.T) {
		for i, vr := range variants {
			t.Run(fmt.Sprintf("%s/%s/L=%d", vr.form.name, vr.in.key, vr.layers), func(t *testing.T) {
				t.Parallel()
				cfg := vr.form.config(v, vr.layers)
				first := runInit(ids, s, vr.in, cfg, newSGD, trainer.Config{Steps: 100, Every: 100, LR: lr}, 100)
				r := runInit(ids, s, vr.in, cfg, newSGD, trainer.Config{Steps: steps, Every: steps / 4, LR: lr}, 100)
				grads := stds(first.atEnd, gradOf)
				runs[i] = depthRun{
					end:       last(r.log),
					ratio:     grads[0] / grads[len(grads)-1],
					grads:     grads,
					stream0:   stds(r.at0, streamOf),
					streamEnd: stds(r.atEnd, streamOf),
					stats:     diagnose(r.atEnd),
					hidden:    hiddenTenths(r.u, steps),
					u:         r.u,
				}
			})
		}
	})

	// val[name][k], ratio[name][k] and first[name][k] (the first tenth of
	// hidden) at depths[k]; a residual network at L = 1 is the plain one, and
	// the GPT-2 runs are NaN below L = 4.
	names := []string{forms[0].name, forms[1].name, forms[2].name, forms[3].name, gpt2.name}
	nans := func() []float64 {
		s := make([]float64, len(depths))
		for k := range s {
			s[k] = math.NaN()
		}
		return s
	}
	val, ratio, first := map[string][]float64{}, map[string][]float64{}, map[string][]float64{}
	for _, name := range names {
		val[name], ratio[name], first[name] = nans(), nans(), nans()
	}
	var stream []plot.Series // residual + LayerNorm at L = 16, with and without the division
	for i, vr := range variants {
		r := runs[i]
		name := vr.form.name
		if vr.in.key == gpt2.key {
			name = gpt2.name
		}
		k := slices.Index(depths, vr.layers)
		val[name][k], ratio[name][k], first[name][k] = r.end.Val, r.ratio, r.hidden[0]
		if vr.layers == 1 {
			for _, f := range forms[2:] {
				if f.norm == vr.form.norm {
					val[f.name][k], ratio[f.name][k] = r.end.Val, r.ratio
				}
			}
		}
		head := fmt.Sprintf("%s, L = %d", name, vr.layers)
		if sim, ok := simSGD[name]; ok {
			t.Logf("%s: train %.4f, val %.4f (the simulation %.3f, %+.3f)", head, r.end.Train, r.end.Val, sim[k], r.end.Val-sim[k])
		} else {
			t.Logf("%s: train %.4f, val %.4f", head, r.end.Train, r.end.Val)
		}
		t.Logf("  after 100 steps, std(∂L/∂h_l):%s; r = %.3f", testutil.FormatRow(" %.2e", r.grads), r.ratio)
		t.Logf("  std(Z_l) at step 0:%s", testutil.FormatRow(" %.2f", r.stream0))
		t.Logf("  std(Z_l) after training:%s", testutil.FormatRow(" %.2f", r.streamEnd))
		logLayers(t, "  after training", r.stats)
		if vr.layers > 1 {
			t.Logf("  W₂ … W_L, the mean log₁₀ r over each tenth:%s", testutil.FormatRow(" %6.2f", r.hidden))
		}
		logTenths(t, r.u, steps)
		if vr.layers == 16 && vr.form == forms[3] {
			for _, at := range []struct {
				when string
				stds []float64
			}{{"step 0", r.stream0}, {"trained", r.streamEnd}} {
				stream = append(stream, plot.Series{Name: fmt.Sprintf("%s, %s", name, at.when), Y: squares(at.stds)})
			}
		}
	}

	x := make([]float64, len(depths))
	for k, l := range depths {
		x[k] = math.Log2(float64(l))
	}
	var valSeries, ratioSeries []plot.Series
	for _, name := range names {
		logs := make([]float64, len(depths))
		for k, r := range ratio[name] {
			logs[k] = math.Log10(r)
		}
		t.Logf("%-22s val %s; r %s", name, testutil.FormatRow(" %.4f", val[name]), testutil.FormatRow(" %.3f", ratio[name]))
		valSeries = append(valSeries, plot.Series{Name: name, Y: val[name]})
		ratioSeries = append(ratioSeries, plot.Series{Name: name, Y: logs})
	}
	chart(t, "res-depth", "Depth under SGD at η = 0.1 with the drop, 20,000 steps", "log₂ L", "val loss (nats)", x, valSeries)
	chart(t, "res-grad", "After 100 steps: the gradient at layer 1 against layer L", "log₂ L", "log₁₀ std(∂L/∂h₁)/std(∂L/∂h_L)", x, ratioSeries)
	layers := make([]float64, 16)
	for l := range layers {
		layers[l] = float64(l + 1)
	}
	chart(t, "res-stream", "The stream of residual + LayerNorm at L = 16", "layer l", "Var(Z_l)", layers, stream)

	at := func(l int) int { return slices.Index(depths, l) }
	for _, tt := range []struct {
		name string
		want float64
	}{{"plain", 1.6148}, {"plain + LayerNorm", 1.6278}} {
		if got := val[tt.name][at(8)]; !(math.Abs(got-tt.want) <= 5e-5) {
			t.Errorf("%s at L = 8: val %v, want the run of steps 2 and 5, %v", tt.name, got, tt.want)
		}
	}
	for _, f := range forms {
		vs := val[f.name]
		if !(vs[at(2)] < vs[at(1)] && vs[at(4)] < vs[at(2)]) {
			t.Errorf("%s: val %v at L = 1, 2, 4; want it to fall", f.name, vs[:3])
		}
	}
	for _, l := range []int{2, 4, 8} {
		for _, f := range forms[1:] {
			if !(val["plain"][at(l)] < val[f.name][at(l)]) {
				t.Errorf("L = %d: the plain network's val %v, %s's %v; want the plain one's lowest", l, val["plain"][at(l)], f.name, val[f.name][at(l)])
			}
		}
	}
	for _, tt := range []struct {
		name   string
		lo, hi float64 // the change of val from L = 8 to 16
	}{{"plain", 0.03, math.Inf(1)}, {"residual", 0.03, math.Inf(1)}, {"residual + LayerNorm", math.Inf(-1), 0.01}} {
		if d := val[tt.name][at(16)] - val[tt.name][at(8)]; !(d > tt.lo && d <= tt.hi) {
			t.Errorf("%s: val changes by %+.4f from L = 8 to 16, want in (%v, %v]", tt.name, d, tt.lo, tt.hi)
		}
	}
	for _, name := range []string{"plain", "plain + LayerNorm"} {
		if rs := ratio[name]; !(rs[at(4)] < rs[at(8)] && rs[at(8)] < rs[at(16)]) {
			t.Errorf("%s: r = %v at L = 4, 8, 16; want it to grow with depth", name, rs[at(4):])
		}
	}
	for k, r := range ratio["residual + LayerNorm"][at(2):] {
		if !(r >= 0.5 && r <= 1.5) {
			t.Errorf("residual + LayerNorm at L = %d: r = %v, want 0.5 to 1.5", depths[k+at(2)], r)
		}
	}
	if p, res := ratio["plain"][at(16)], ratio["residual + LayerNorm"][at(16)]; !(p > 2*res) {
		t.Errorf("L = 16: r = %v for the plain network, %v for residual + LayerNorm; want over twice", p, res)
	}
	for _, tt := range []struct {
		layers int
		lo, hi float64 // residual + LayerNorm's first tenth against plain + LayerNorm's
	}{{8, -0.6, -0.2}, {16, math.Inf(-1), 0}} {
		if d := first["residual + LayerNorm"][at(tt.layers)] - first["plain + LayerNorm"][at(tt.layers)]; !(d >= tt.lo && d <= tt.hi) {
			t.Errorf("L = %d: residual + LayerNorm's mean log₁₀ r of W₂ … W_L in the first tenth is %+.2f against plain + LayerNorm's, want %v to %v",
				tt.layers, d, tt.lo, tt.hi)
		}
	}
	for _, l := range depths[2:] {
		k := at(l)
		if d, want := first[gpt2.name][k]-first["residual + LayerNorm"][k], math.Log10(math.Sqrt(float64(l-1))); !(d > want) {
			t.Errorf("L = %d: the division moves the mean log₁₀ r of W₂ … W_L in the first tenth by %+.2f, want above log₁₀ √(L − 1) = %.2f", l, d, want)
		}
	}
	if d := val[gpt2.name][at(8)] - val["residual + LayerNorm"][at(8)]; !(d >= 0.005 && d <= 0.04) {
		t.Errorf("L = 8: the division changes val by %+.4f, want a cost of 0.005 to 0.04", d)
	}
	if d := val[gpt2.name][at(16)] - val["residual + LayerNorm"][at(16)]; !(d > 0) {
		t.Errorf("L = 16: the division changes val by %+.4f, want a cost", d)
	}
}
