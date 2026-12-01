package mlp

import (
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"
	"testing"

	"tolk/internal/dataset"
	"tolk/internal/diag"
	"tolk/internal/nn"
	"tolk/internal/optim"
	"tolk/internal/plot"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
	"tolk/internal/trainer"
)

// The experiments of step 4 of tasks/05-deep.md: the initialization of the
// plain network of 8 tanh layers, H = 128, without normalization, through the
// diagnostics of step 3. (a) and (d): the variance map of derivation 2,
// computed and measured; (b) and (c): D3's initialization and the six broken
// ones of derivation 4, told apart by their signatures, and trained.

// varianceMap returns the standard deviations of the input of the activation
// of layers 1 … layers of a network without a norm at initialization, by
// derivation 2 of tasks/05-deep.md: √q₁, and then
//
//	q_{l+1} = R·q_l + g²·E[φ(√q_l·u)²],   u ~ N(0, 1)
//
// by quadrature (testutil.NormalMean), through a layer of the model's own
// activation act. R = r is derivation 1's: 0 for a plain network, and 1 for
// a residual one, whose stream adds the variance of every branch (derivation
// 7, step 7).
func varianceMap(act string, gain, q1 float64, layers int, r float64) []float64 {
	a, _ := newActivation(act)
	phi := func(x float64) float64 { return float64(a.Forward(tensor.FromSlice([]float32{float32(x)}, 1)).Data[0]) }
	q := q1
	stds := []float64{math.Sqrt(q)}
	for len(stds) < layers {
		q = r*q + gain*gain*testutil.NormalMean(func(u float64) float64 {
			y := phi(math.Sqrt(q) * u)
			return y * y
		})
		stds = append(stds, math.Sqrt(q))
	}
	return stds
}

// TestVarianceMap: from q₁ = 1, varianceMap gives the standard deviations of
// derivation 2 of tasks/05-deep.md to the digits it prints (half a unit of
// the last), at layers 1 … 8 where it prints them: tanh at the gains of its
// table, W ~ N(0, 1) as the gain √128, and D3's gain, at which q = 1 is the
// fixed point; GELU at D3's gain, which keeps q = 1, and at 1.5 and 5/3, where
// the standard deviation falls from 0.98 to 0.78 and grows to 2.3. And the map
// is an iteration: started from layer 2's q, it gives layers 2 … 8 again.
// With R = 1, a residual stream, it adds g²·E[φ(√q·u)²] to q, which at D3's
// gain and q₁ = 1 is 1 (derivation 7): q₂ = 2, to the rounding of the gains
// to four decimals.
func TestVarianceMap(t *testing.T) {
	tests := []struct {
		act  string
		gain float64
		want []string // layers 1 … 8, "" where derivation 2 prints nothing
	}{
		{"tanh", 0.5, []string{"1", "0.31", "0.14", "0.071", "", "", "", "0.0044"}},
		{"tanh", 1, []string{"1", "0.63", "0.49", "0.41", "0.36", "0.32", "0.29", "0.27"}},
		{"tanh", 1.5, []string{"1", "0.94", "0.92", "0.90", "", "", "", "0.89"}},
		{"tanh", 5.0 / 3, []string{"1", "1.05", "1.07", "1.08", "", "", "", "1.09"}},
		{"tanh", 2, []string{"1", "1.26", "1.38", "1.43", "", "", "", "1.46"}},
		{"tanh", 3, []string{"1", "1.88", "2.36", "2.48", "", "", "", "2.51"}},
		{"tanh", math.Sqrt(128), []string{"1", "7.1", "10.7", "10.9", "", "", "", "10.9"}},
		{"tanh", nn.TanhGain, []string{"1", "1.000", "1.000", "1.000", "1.000", "1.000", "1.000", "1.000"}},
		{"gelu", nn.GELUGain, []string{"1", "1.000", "1.000", "1.000", "1.000", "1.000", "1.000", "1.000"}},
		{"gelu", 1.5, []string{"1", "0.98", "", "", "", "", "", "0.78"}},
		{"gelu", 5.0 / 3, []string{"1", "", "", "", "", "", "", "2.3"}},
	}
	for _, tt := range tests {
		got := varianceMap(tt.act, tt.gain, 1, len(tt.want), 0)
		if len(got) != len(tt.want) {
			t.Fatalf("%s, g = %.4f: %d layers, want %d", tt.act, tt.gain, len(got), len(tt.want))
		}
		for l, s := range tt.want {
			if s == "" {
				continue
			}
			want, err := strconv.ParseFloat(s, 64)
			if err != nil {
				t.Fatal(err)
			}
			decimals := 0
			if i := strings.IndexByte(s, '.'); i >= 0 {
				decimals = len(s) - i - 1
			}
			if !(math.Abs(got[l]-want) <= 0.5*math.Pow(10, -float64(decimals))) {
				t.Errorf("%s, g = %.4f: layer %d has std %.5f, derivation 2 prints %s (all: %.4f)", tt.act, tt.gain, l+1, got[l], s, got)
				break
			}
		}
		rest := varianceMap(tt.act, tt.gain, got[1]*got[1], len(got)-1, 0)
		for l := range rest {
			if !(math.Abs(rest[l]/got[l+1]-1) <= 1e-9) {
				t.Errorf("%s, g = %.4f: from layer 2's q, layer %d has std %v, from q₁ = 1 %v", tt.act, tt.gain, l+2, rest[l], got[l+1])
				break
			}
		}
	}
	for _, act := range acts {
		_, g := newActivation(act)
		if s := varianceMap(act, g, 1, 2, 1)[1]; !(math.Abs(s*s-2) <= 1e-3) {
			t.Errorf("%s, R = 1, D3's gain: q₂ = %v, want q₁ + 1 = 2", act, s*s)
		}
	}
}

// againstMap returns the standard deviation of the input of every layer's
// activation in the plain network of 8 layers, H = 128, through act with the
// gain g, drawn from seed, at step 0 on the positions batch; and the same by
// varianceMap from the measured q₁ (the first layer reads the embeddings of
// the batch, whose second moment is not exactly 1).
func againstMap(ids []uint16, batch []int, v int, act string, g float64, seed uint64) (measured, computed []float64) {
	cfg := deepModel(v, act)
	cfg.Gain = g
	_, traces := New(cfg, tensor.NewRNG(seed)).Inspect(ids, batch)
	for _, tr := range traces {
		measured = append(measured, diag.Summarize(tr.In.Data).Std)
	}
	return measured, varianceMap(act, g, measured[0]*measured[0], cfg.Layers, 0)
}

// TestVarianceMapMeasured is experiments (a) and (d) of step 4 of
// tasks/05-deep.md: in the plain network of 8 layers, H = 128 (seed 1), the
// standard deviation of the input of every layer's activation at step 0, on
// D4's batch, against the variance map (againstMap).
//
//   - (a) tanh at g = 0.5, 1, D3's 1.5925, PyTorch's 5/3, 2 and 3: every layer
//     within 5% of the map.
//   - (d) GELU at 1, D3's 1.5336 and 2. Its map has no stable fixed point
//     (derivation 2), so after 8 layers the standard deviation is far below
//     1, near 1 and far above it: the map from q₁ = 1 gives 0.015, 1.000 and
//     9.5; the test asks for below 0.1, within 25% of 1, and above 4.
//   - The map is the limit of an infinitely wide layer. In a layer of 128
//     units, the mean square over the units is itself a sample, so every layer
//     strays from the map a little. tanh's map at D3's gain has a stable fixed
//     point, which pulls a stray back; GELU's has none, and its strays add up
//     from layer to layer. Over the seeds 1 … 16 at D3's gains, ln(measured/map)
//     at layer 8 averages within ±0.1 of 0, with a standard deviation below
//     0.05 for tanh and above 0.1 for GELU.
func TestVarianceMapMeasured(t *testing.T) {
	testutil.Experiment(t)
	ids, v, s := shakespeare(t)
	batch := inspectBatch(s.Train)
	logged := func(act string, g float64) (measured, computed []float64) {
		measured, computed = againstMap(ids, batch, v, act, g, 1)
		t.Logf("  g = %.4f  measured %s", g, testutil.FormatRow(" %8.4g", measured))
		t.Logf("  %8s  map      %s", "", testutil.FormatRow(" %8.4g", computed))
		return measured, computed
	}
	const header = "%s: the std of the input of the activation, layers 1 … 8, measured and by the variance map:"
	t.Logf(header, "tanh")
	for _, g := range []float64{0.5, 1, nn.TanhGain, 5.0 / 3, 2, 3} {
		measured, computed := logged("tanh", g)
		for l := range measured {
			if !(math.Abs(measured[l]/computed[l]-1) <= 0.05) {
				t.Errorf("tanh, g = %v: layer %d has std %v, the variance map %v", g, l+1, measured[l], computed[l])
			}
		}
	}
	t.Logf(header, "gelu")
	for _, tt := range []struct {
		g    float64
		ok   func(std float64) bool
		want string
	}{
		{1, func(std float64) bool { return std < 0.1 }, "below 0.1"},
		{nn.GELUGain, func(std float64) bool { return math.Abs(std-1) <= 0.25 }, "within 25% of 1"},
		{2, func(std float64) bool { return std > 4 }, "above 4"},
	} {
		measured, _ := logged("gelu", tt.g)
		if last := measured[len(measured)-1]; !tt.ok(last) {
			t.Errorf("GELU, g = %v: std %v at layer 8, want %s", tt.g, last, tt.want)
		}
	}

	const seeds = 16
	for _, tt := range []struct {
		act    string
		gain   float64
		spread func(sd float64) bool
		want   string
	}{
		{"tanh", nn.TanhGain, func(sd float64) bool { return sd < 0.05 }, "below 0.05"},
		{"gelu", nn.GELUGain, func(sd float64) bool { return sd > 0.1 }, "above 0.1"},
	} {
		var sum, sumSq [8]float64
		for seed := uint64(1); seed <= seeds; seed++ {
			measured, computed := againstMap(ids, batch, v, tt.act, tt.gain, seed)
			for l := range measured {
				r := math.Log(measured[l] / computed[l])
				sum[l], sumSq[l] = sum[l]+r, sumSq[l]+r*r
			}
		}
		mean, sd := make([]float64, len(sum)), make([]float64, len(sum))
		for l := range sum {
			mean[l] = sum[l] / seeds
			sd[l] = math.Sqrt(sumSq[l]/seeds - mean[l]*mean[l])
		}
		t.Logf("%s at D3's gain, seeds 1 … %d: ln(measured/map), layers 1 … 8", tt.act, seeds)
		t.Logf("  mean %s", testutil.FormatRow(" %6.3f", mean))
		t.Logf("  sd   %s", testutil.FormatRow(" %6.3f", sd))
		if l := len(sd) - 1; !(math.Abs(mean[l]) <= 0.1) || !tt.spread(sd[l]) {
			t.Errorf("%s: ln(measured/map) at layer 8 has mean %v and sd %v over %d seeds, want within ±0.1 of 0 and %s",
				tt.act, mean[l], sd[l], seeds, tt.want)
		}
	}
}

// initialization is one of the initializations of step 4 of
// tasks/05-deep.md: D3's, or one of the six broken ones of derivation 4. New
// draws the model by D3's rule with Config.Gain = gain, and write, unless it
// is nil, then writes the broken weights into it, drawing from the RNG that
// New drew from: New knows only the rule (D3). key names the charts.
type initialization struct {
	name, key string
	gain      float64
	write     func(m *Model, rng *tensor.RNG)
}

// initializations are D3's and the six of derivation 4, in its order. The
// too-small and the too-large one change every hidden W, W₁ included (step 4);
// the constant one sets every weight of W₁ … W_L to 1/fan-in, so that every
// unit of a layer adds the same inputs with the same weights.
var initializations = []initialization{
	{"D3", "d3", 0, nil},
	{"×0.1", "small", 0, func(m *Model, _ *tensor.RNG) {
		for _, layer := range m.Hidden {
			for i := range layer.W.W.Data {
				layer.W.W.Data[i] *= 0.1
			}
		}
	}},
	{"g = 1", "gain1", 1, nil},
	{"N(0, 1)", "large", 0, func(m *Model, rng *tensor.RNG) {
		for _, layer := range m.Hidden {
			copy(layer.W.W.Data, tensor.Randn(rng, layer.W.W.Shape...).Data)
		}
	}},
	{"zero", "zero", 0, func(m *Model, _ *tensor.RNG) {
		for _, layer := range m.Hidden {
			clear(layer.W.W.Data)
		}
	}},
	{"constant", "constant", 0, func(m *Model, _ *tensor.RNG) {
		for _, layer := range m.Hidden {
			for i := range layer.W.W.Data {
				layer.W.W.Data[i] = 1 / float32(layer.W.W.Shape[0])
			}
		}
	}},
	{"output N(0, 1)", "output", 0, func(m *Model, rng *tensor.RNG) {
		copy(m.Out.W.W.Data, tensor.Randn(rng, m.Out.W.W.Shape...).Data)
	}},
}

// model returns a model of the shape cfg initialized by in, from the seed 1.
func (in initialization) model(cfg Config) *Model {
	cfg.Gain = in.gain
	rng := tensor.NewRNG(1)
	m := New(cfg, rng)
	if in.write != nil {
		in.write(m, rng)
	}
	return m
}

// TestInitializationWeights: each initialization writes the weights step 4
// says, against D3's model from the same seed. ×0.1 is 0.1 times D3's every
// hidden W, W₁ included; N(0, 1) gives every hidden W a standard deviation
// within 2% of 1, and output N(0, 1) gives it W_out; zero makes every hidden W
// 0; constant sets every weight of W₁ … W_L to 1/fan-in. Every other matrix is
// D3's, C always. g = 1 only sets the gain, which TestInitialStd checks.
func TestInitializationWeights(t *testing.T) {
	same := func(w, d3 *nn.Param) bool { return slices.Equal(w.W.Data, d3.W.Data) }
	scaled := func(w, d3 *nn.Param) bool {
		return slices.EqualFunc(w.W.Data, d3.W.Data, func(x, y float32) bool { return x == y*0.1 })
	}
	unit := func(w, _ *nn.Param) bool { return math.Abs(diag.Summarize(w.W.Data).Std-1) <= 0.02 }
	zero := func(w, _ *nn.Param) bool { return testutil.IsZero(w.W.Data) }
	constant := func(w, _ *nn.Param) bool {
		return !slices.ContainsFunc(w.W.Data, func(x float32) bool { return x != 1/float32(w.W.Shape[0]) })
	}
	cfg := deepModel(65, "tanh")
	_, d3 := matrices(initializations[0].model(cfg))
	for _, tt := range []struct {
		key         string
		hidden, out func(w, d3 *nn.Param) bool
	}{
		{"small", scaled, same},
		{"large", unit, same},
		{"zero", zero, same},
		{"constant", constant, same},
		{"output", same, unit},
	} {
		in := initializations[slices.IndexFunc(initializations, func(in initialization) bool { return in.key == tt.key })]
		names, ws := matrices(in.model(cfg))
		for k, w := range ws {
			check := tt.hidden
			switch k {
			case 0:
				check = same
			case len(ws) - 1:
				check = tt.out
			}
			if !check(w, d3[k]) {
				t.Errorf("%s: %s is not what step 4 writes (std %v, D3's %v)",
					in.name, names[k], diag.Summarize(w.W.Data).Std, diag.Summarize(d3[k].W.Data).Std)
			}
		}
	}
}

// newOptimizer builds the optimizer of a run over the parameters of its
// model.
type newOptimizer func(params []*nn.Param) optim.Optimizer

// newSGD builds SGD without momentum or L2, the optimizer of steps 4 to 7.
func newSGD(params []*nn.Param) optim.Optimizer { return optim.NewSGD(params, 0, 0) }

// initRun is one run of step 4: a network of Shakespeare, the main deep one
// (D13) with tanh, without a norm in step 4 and with LayerNorm in step 5, and
// in the forms and depths of step 7, initialized by an initialization and
// trained from the seed 2 through diag.Updates, by SGD at η = 0.1 in steps 4
// and 5 and with phase 4's drop in step 7, by the optimizers of step 8, and
// by the recipe of step 10, on both corpora; the loss of D4's batch at step
// 0, and the traces of Inspect on it at step 0 and after the run. A shorter
// run is the start of a longer one with the same rates over its steps (D4).
type initRun struct {
	m          *Model
	log        []trainer.Point
	u          *diag.Updates
	firstLoss  float64
	at0, atEnd []Trace
}

// runInit trains in's model of the shape cfg with the optimizer that opt
// builds, on batches of 64 from the seed 2 (it sets tc.Batch and tc.Seed, as
// trainLog does), for the steps, at the rates, with the clipping and the
// points of tc, recording the update ratios of its matrices every record
// steps.
func runInit(ids []uint16, s dataset.Positions, in initialization, cfg Config, opt newOptimizer, tc trainer.Config, record int) initRun {
	r := initRun{m: in.model(cfg)}
	batch := inspectBatch(s.Train)
	r.firstLoss, r.at0 = r.m.Inspect(ids, batch)
	names, ws := matrices(r.m)
	r.u = diag.NewUpdates(opt(r.m.Params()), names, ws, record)
	tc.Batch, tc.Seed = 64, 2
	r.log = trainer.Run(r.m, ids, s.Train, s.Val.List(), r.u, tc)
	_, r.atEnd = r.m.Inspect(ids, batch)
	return r
}

// diagnosis is what the signatures of step 4 read: the loss of D4's batch at
// step 0, ln V, and the diagnostics of every hidden layer at step 0 and after
// 100 steps.
type diagnosis struct {
	firstLoss, lnV float64
	at0, at100     []layerStats
}

// everyLayer reports whether f holds for the stats of every layer.
func everyLayer(stats []layerStats, f func(layerStats) bool) bool {
	return !slices.ContainsFunc(stats, func(s layerStats) bool { return !f(s) })
}

// falls reports whether the standard deviation of the input of the
// activation falls by more than factor from each layer to the next.
func falls(stats []layerStats, factor float64) bool {
	for l := 1; l < len(stats); l++ {
		if !(stats[l-1].in.Std > factor*stats[l].in.Std) {
			return false
		}
	}
	return true
}

// TestEveryLayerAndFalls: everyLayer holds when f holds for every layer, and
// not when it fails for one; falls holds when the std of each layer is more
// than factor times the next one's, and not when one pair, the first or the
// last, falls by less.
func TestEveryLayerAndFalls(t *testing.T) {
	positive := func(s layerStats) bool { return s.in.Std > 0 }
	tests := []struct {
		stds         []float64
		every, falls bool // everyLayer(·, positive), falls(·, 2)
	}{
		{[]float64{8, 3, 1}, true, true},
		{[]float64{8, 5, 1}, true, false},
		{[]float64{8, 3, 2}, true, false},
		{[]float64{0, 3, 1}, false, false},
		{[]float64{8, 3, 0}, false, true},
	}
	for _, tt := range tests {
		stats := make([]layerStats, len(tt.stds))
		for l, std := range tt.stds {
			stats[l].in.Std = std
		}
		if got := everyLayer(stats, positive); got != tt.every {
			t.Errorf("everyLayer(%v, std > 0) = %v, want %v", tt.stds, got, tt.every)
		}
		if got := falls(stats, 2); got != tt.falls {
			t.Errorf("falls(%v, 2) = %v, want %v", tt.stds, got, tt.falls)
		}
	}
}

// signatures are those of step 4 of tasks/05-deep.md, written down before
// training from derivation 4, in the order identify tries them. Zero comes
// before constant, since zero is the constant 0 and so has a spread of 0 too;
// ×0.1 before g = 1, since a fall of more than 5 times per layer is also a
// monotone fall of more than 3 from layer 1 to layer 8; and D3's own last,
// since a large output layer leaves the hidden layers as D3 made them.
var signatures = []struct {
	init  string
	holds func(d diagnosis) bool
}{
	{"zero", func(d diagnosis) bool {
		return everyLayer(d.at100, func(s layerStats) bool {
			return s.out.Min == 0 && s.out.Max == 0 && s.grad.Min == 0 && s.grad.Max == 0
		})
	}},
	{"constant", func(d diagnosis) bool {
		noSpread := func(s layerStats) bool { return s.spread == 0 }
		return everyLayer(d.at0, noSpread) && everyLayer(d.at100, noSpread)
	}},
	{"×0.1", func(d diagnosis) bool {
		return falls(d.at0, 5) && d.at0[len(d.at0)-1].in.Std < 1e-5
	}},
	{"g = 1", func(d diagnosis) bool {
		return falls(d.at0, 1) && d.at0[0].in.Std > 3*d.at0[len(d.at0)-1].in.Std
	}},
	{"N(0, 1)", func(d diagnosis) bool {
		return everyLayer(d.at0, func(s layerStats) bool { return s.saturated > 0.75 }) &&
			d.at100[0].grad.Std > 100*d.at100[len(d.at100)-1].grad.Std
	}},
	{"output N(0, 1)", func(d diagnosis) bool {
		return d.firstLoss > 3*d.lnV && d.at100[len(d.at100)-1].saturated > 0.8
	}},
	{"D3", func(d diagnosis) bool {
		return everyLayer(d.at0, func(s layerStats) bool { return s.in.Std >= 0.9 && s.in.Std <= 1.15 && s.saturated < 0.03 })
	}},
}

// identify returns the initialization whose signature d shows first, or ""
// if it shows none.
func identify(d diagnosis) string {
	if names := shows(d); len(names) > 0 {
		return names[0]
	}
	return ""
}

// shows returns every initialization whose signature d shows, in the order
// of signatures.
func shows(d diagnosis) []string {
	var names []string
	for _, s := range signatures {
		if s.holds(d) {
			names = append(names, s.init)
		}
	}
	return names
}

// layerNames names the hidden layers of a model of l of them, "layer 1" …
// "layer l": the series of a chart with a line per layer.
func layerNames(l int) []string {
	names := make([]string, l)
	for i := range names {
		names[i] = fmt.Sprintf("layer %d", i+1)
	}
	return names
}

// TestInitializations is experiment (b) of step 4 of tasks/05-deep.md, and
// done-when item 3: D3's initialization and the six broken ones of the plain
// network of 8 tanh layers, H = 128, diagnosed at step 0 and after 100 steps
// of SGD at η = 0.1 on Shakespeare (runInit). From these diagnostics alone,
// identify names each of the seven, by the signature step 4 wrote down before
// training, and D3's shows none of the six others. The charts, after 100
// steps: the histograms of h and of ∂L/∂h, a line per layer.
func TestInitializations(t *testing.T) {
	testutil.Experiment(t)
	ids, v, s := shakespeare(t)
	const steps = 100
	runs := make([]initRun, len(initializations))
	t.Run("runs", func(t *testing.T) {
		for i, in := range initializations {
			t.Run(in.key, func(t *testing.T) {
				t.Parallel()
				runs[i] = runInit(ids, s, in, deepModel(v, "tanh"), newSGD, trainer.Config{Steps: steps, Every: steps, LR: optim.Constant(0.1)}, steps)
			})
		}
	})

	for i, in := range initializations {
		r := runs[i]
		d := diagnosis{r.firstLoss, math.Log(float64(v)), diagnose(r.at0), diagnose(r.atEnd)}
		t.Logf("%s: first loss %.4f on D4's batch (val %.4f, ln V = %.4f); val %.4f after %d steps; shows %v",
			in.name, r.firstLoss, r.log[0].Val, d.lnV, last(r.log).Val, steps, shows(d))
		logLayers(t, "  at step 0", d.at0)
		logLayers(t, fmt.Sprintf("  after %d steps", steps), d.at100)
		if got := identify(d); got != in.name {
			t.Errorf("%s: the diagnostics identify %q, want %q (shows %v)", in.name, got, in.name, shows(d))
		}

		h := make([]*tensor.Tensor, len(r.atEnd))
		grad := make([]*tensor.Tensor, len(r.atEnd))
		var width float64
		for l, tr := range r.atEnd {
			h[l], grad[l] = tr.Out, tr.Grad
			width = max(width, 4*d.at100[l].grad.Std)
		}
		if width == 0 {
			width = 1 // zero's gradients are all 0
		}
		names := layerNames(len(h))
		histogramChart(t, "init-"+in.key+"-h", fmt.Sprintf("Initialization %s: h after %d steps", in.name, steps), "h", -1, 1, 50, names, h)
		histogramChart(t, "init-"+in.key+"-grad", fmt.Sprintf("Initialization %s: ∂L/∂h after %d steps", in.name, steps), "∂L/∂h",
			-width, width, 50, names, grad)
	}
}

// unigramLoss returns the val loss of the unigram of train: the mean of
// −ln P(ids[t]) over the positions val, with P(j) the share of j among the
// targets ids[t] of the positions train. It is the best a model can do with
// logits that are the same for every context, as a model that learns only
// b_out has (derivation 4: zero).
func unigramLoss(ids []uint16, train, val dataset.Ranges, v int) float64 {
	counts := make([]float64, v)
	for _, t := range train.List() {
		counts[ids[t]]++
	}
	var sum float64
	for _, t := range val.List() {
		sum -= math.Log(counts[ids[t]] / float64(train.Len()))
	}
	return sum / float64(val.Len())
}

// TestUnigramLoss: a train of the targets a, a, b, b gives P(a) = P(b) = ½,
// and a val of a, b, a has the loss ln 2.
func TestUnigramLoss(t *testing.T) {
	ids := []uint16{0, 0, 1, 1, 0, 1, 0}
	if got := unigramLoss(ids, testutil.SpanRanges(0, 4), testutil.SpanRanges(4, 7), 2); !(math.Abs(got-math.Ln2) <= 1e-15) {
		t.Errorf("unigramLoss = %v, want ln 2", got)
	}
}

// TestInitializationsTrained is experiment (c) of step 4 of
// tasks/05-deep.md: each initialization of TestInitializations trained for
// 10,000 steps of SGD at η = 0.1 (runInit), with its update ratios every 20
// steps. Predicted, before training: D3's ends lowest; ×0.1 and zero end
// within 0.01 of the unigram's val loss (3.30 in the planning simulation),
// learning only b_out; N(0, 1) within 0.1 of it. And constant still has a
// spread of 0 in every layer: nothing breaks the symmetry. The charts: the
// val loss of the seven, and per initialization the update ratios of W₁ … W₈
// and of C and W_out (D4).
func TestInitializationsTrained(t *testing.T) {
	testutil.LongExperiment(t)
	ids, v, s := shakespeare(t)
	const steps, every, record = 10000, 1000, 20
	runs := make([]initRun, len(initializations))
	t.Run("runs", func(t *testing.T) {
		for i, in := range initializations {
			t.Run(in.key, func(t *testing.T) {
				t.Parallel()
				runs[i] = runInit(ids, s, in, deepModel(v, "tanh"), newSGD, trainer.Config{Steps: steps, Every: every, LR: optim.Constant(0.1)}, record)
			})
		}
	})

	unigram := unigramLoss(ids, s.Train, s.Val, v)
	t.Logf("the unigram of train: val %.4f", unigram)
	x := make([]float64, len(runs[0].log))
	for k, p := range runs[0].log {
		x[k] = float64(p.Step)
	}
	var series []plot.Series
	end := map[string]float64{}
	for i, in := range initializations {
		r := runs[i]
		val := make([]float64, len(r.log))
		for k, p := range r.log {
			val[k] = p.Val
		}
		end[in.name] = last(r.log).Val
		t.Logf("%s: val every %d steps %s", in.name, every, testutil.FormatRow(" %.4f", val))
		stats := diagnose(r.atEnd)
		logLayers(t, fmt.Sprintf("  after %d steps", steps), stats)
		logGradRatios(t, "  after training", r.m)
		logTenths(t, r.u, steps)
		series = append(series, plot.Series{Name: in.name, Y: below(val, 4.5)})
		hidden, outer := splitUpdates(r.u)
		updatesChart(t, "init-"+in.key+"-updates", fmt.Sprintf("Initialization %s: the update ratios of W₁ … W₈", in.name), hidden)
		updatesChart(t, "init-"+in.key+"-updates-outer", fmt.Sprintf("Initialization %s: the update ratios of C and W_out", in.name), outer)
		if in.name == "constant" && !everyLayer(stats, func(s layerStats) bool { return s.spread == 0 }) {
			t.Errorf("constant: a spread other than 0 after %d steps", steps)
		}
	}
	chart(t, "init-loss", "The seven initializations under SGD at η = 0.1", "step", "val loss (nats)", x, series)

	for name, val := range end {
		if name != "D3" && !(end["D3"] < val) {
			t.Errorf("D3 ends at val %v, %s at %v: want D3's lowest", end["D3"], name, val)
		}
	}
	for _, tt := range []struct {
		name string
		tol  float64
	}{{"×0.1", 0.01}, {"zero", 0.01}, {"N(0, 1)", 0.1}} {
		if !(math.Abs(end[tt.name]-unigram) <= tt.tol) {
			t.Errorf("%s ends at val %v, want within %v of the unigram's %v", tt.name, end[tt.name], tt.tol, unigram)
		}
	}
}

// splitUpdates returns the log of u, whose matrices are those of matrices
// (C, W₁ … W_L, W_out), as two: W₁ … W_L, and C with W_out, the two charts of
// D4.
func splitUpdates(u *diag.Updates) (hidden, outer *diag.Updates) {
	n := len(u.Names) - 1
	hidden = &diag.Updates{Names: u.Names[1:n], Steps: u.Steps, Ratios: u.Ratios[1:n]}
	outer = &diag.Updates{Names: []string{u.Names[0], u.Names[n]}, Steps: u.Steps, Ratios: [][]float64{u.Ratios[0], u.Ratios[n]}}
	return hidden, outer
}

// TestSplitUpdates: the log of C, W₁, W₂, W₃ and W_out splits into W₁, W₂,
// W₃ and into C, W_out, each with its own ratios and every step.
func TestSplitUpdates(t *testing.T) {
	u := &diag.Updates{
		Names:  []string{"C", "W₁", "W₂", "W₃", "W_out"},
		Steps:  []int{0, 5},
		Ratios: [][]float64{{0, 1}, {10, 11}, {20, 21}, {30, 31}, {40, 41}},
	}
	hidden, outer := splitUpdates(u)
	for _, tt := range []struct {
		got    *diag.Updates
		names  []string
		ratios [][]float64
	}{
		{hidden, []string{"W₁", "W₂", "W₃"}, [][]float64{{10, 11}, {20, 21}, {30, 31}}},
		{outer, []string{"C", "W_out"}, [][]float64{{0, 1}, {40, 41}}},
	} {
		if !slices.Equal(tt.got.Names, tt.names) || !slices.Equal(tt.got.Steps, u.Steps) ||
			!slices.EqualFunc(tt.got.Ratios, tt.ratios, slices.Equal) {
			t.Errorf("got %v, steps %v, ratios %v; want %v, steps %v, ratios %v",
				tt.got.Names, tt.got.Steps, tt.got.Ratios, tt.names, u.Steps, tt.ratios)
		}
	}
}
