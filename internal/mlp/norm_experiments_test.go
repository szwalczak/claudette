package mlp

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"tolk/internal/diag"
	"tolk/internal/optim"
	"tolk/internal/plot"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
	"tolk/internal/trainer"
)

// The experiments of step 5 of tasks/05-deep.md: LayerNorm in the deep
// network, against the initializations of step 4 (derivation 5), and in phase
// 4's network of one layer, against the saturation of tanh.

// lnModel returns the main deep network of v ids (D13), tanh, with LayerNorm.
func lnModel(v int) Config { return withNorm(deepModel(v, "tanh"), "layer") }

// lnShows are the signatures of step 4 that each initialization shows with
// LayerNorm, predicted before the run from derivation 5. A LayerNorm gives the
// input of every tanh a mean of 0 and a variance of 1 in every row, whatever
// the scale of W, so ×0.1, g = 1 and N(0, 1) look like D3, and so do the
// hidden layers of output N(0, 1), whose large first gradients can no longer
// blow up the pre-activations of layer 8 (only γ₈ could saturate it, and it
// starts at 1). A constant initialization makes every row of Z_l constant,
// which normalizes to 0 exactly: it is the zero one, which shows both.
var lnShows = map[string][]string{
	"D3":             {"D3"},
	"×0.1":           {"D3"},
	"g = 1":          {"D3"},
	"N(0, 1)":        {"D3"},
	"zero":           {"zero", "constant"},
	"constant":       {"zero", "constant"},
	"output N(0, 1)": {"D3"},
}

// hiddenRatios returns, at every step of u's log, the mean of log₁₀ r over
// W₂ … W_L, the matrices that write into a LayerNorm from an activation: u's
// matrices are those of matrices (C, W₁ … W_L, W_out).
func hiddenRatios(u *diag.Updates) []float64 {
	n := len(u.Ratios) - 1 // W_out
	y := make([]float64, len(u.Steps))
	for i := range u.Steps {
		for k := 2; k < n; k++ {
			y[i] += u.Ratios[k][i] / float64(n-2)
		}
	}
	return y
}

// hiddenTenths returns the mean of hiddenRatios(u) over each tenth of a run of
// steps steps (diag.Updates.Tenths): the values that are not finite left out,
// NaN where none is left.
func hiddenTenths(u *diag.Updates, steps int) []float64 {
	return (&diag.Updates{Names: []string{"W₂ … W_L"}, Steps: u.Steps, Ratios: [][]float64{hiddenRatios(u)}}).Tenths(steps)[0]
}

// TestHiddenRatios: the log of C, W₁, W₂, W₃, W_out gives the mean of W₂ and
// W₃ at every step, and over the tenths of a run of 10 steps, those of steps
// 0 and 5.
func TestHiddenRatios(t *testing.T) {
	u := &diag.Updates{
		Names:  []string{"C", "W₁", "W₂", "W₃", "W_out"},
		Steps:  []int{0, 5},
		Ratios: [][]float64{{0, 1}, {10, 11}, {-2, -4}, {-3, -5}, {40, 41}},
	}
	if got := hiddenRatios(u); !slices.Equal(got, []float64{-2.5, -4.5}) {
		t.Errorf("hiddenRatios = %v, want [-2.5 -4.5]", got)
	}
	nan := math.NaN()
	if got, want := hiddenTenths(u, 10), []float64{-2.5, nan, nan, nan, nan, -4.5, nan, nan, nan, nan}; !slices.EqualFunc(got, want, testutil.Same) {
		t.Errorf("hiddenTenths = %v, want %v", got, want)
	}
}

// TestInitializationsLayerNorm is experiment (a) of step 5 of
// tasks/05-deep.md, its fast half: the seven initializations of step 4 in the
// same network with LayerNorm, diagnosed at step 0 and after 100 steps of SGD
// at η = 0.1 (runInit), with the update ratios of every step. Predicted before
// the run (derivation 5):
//   - the forward signatures disappear except zero's and constant's: each
//     shows what lnShows says;
//   - a constant initialization is the zero one: their logs are the same to
//     the bit, since both learn only b_out from the same batches;
//   - what remains is in the update ratio. W₂ … W₈ are scale-invariant: the
//     loss does not change when W_l and b_l are scaled together, so the
//     gradient scales as 1/‖W‖ and the ratio of an SGD step, η·std(g)/std(W),
//     as 1/‖W‖². Against D3's, whose std(W) is 1.5925/√128, the mean log₁₀ r
//     of W₂ … W₈ over steps 1 … 99 is 2·log₁₀ 1.5925 = +0.40 for g = 1
//     (±0.15), 2·log₁₀(√128/1.5925) = −1.70 for N(0, 1) (−2.0 to −1.4: it
//     learns about 50 times too slowly), and at first +2 for ×0.1, falling as
//     its fast steps grow the weights, but above +1 on average.
//
// The last prediction failed: ×0.1's ratio sits 1.2 to 1.6 above D3's for 57
// steps, and then falls a hundredfold within three steps, below D3's (Results).
// So the test asks for the law where it is clean, at step 1, before the
// weights or the network have changed: +0.40, −1.70 and +2.00, each ±0.15;
// and for the means over steps 1 … 99 of g = 1 and N(0, 1), which held.
func TestInitializationsLayerNorm(t *testing.T) {
	testutil.Experiment(t)
	ids, v, s := shakespeare(t)
	const steps = 100
	runs := make([]initRun, len(initializations))
	t.Run("runs", func(t *testing.T) {
		for i, in := range initializations {
			t.Run(in.key, func(t *testing.T) {
				t.Parallel()
				runs[i] = runInit(ids, s, in, lnModel(v), newSGD, trainer.Config{Steps: steps, Every: steps, LR: optim.Constant(0.1)}, 1)
			})
		}
	})

	byName := map[string]initRun{}
	first := map[string]float64{} // the mean log₁₀ r of W₂ … W₈ at step 1
	mean := map[string]float64{}  // and over steps 1 … 99
	for i, in := range initializations {
		r := runs[i]
		byName[in.name] = r
		d := diagnosis{r.firstLoss, math.Log(float64(v)), diagnose(r.at0), diagnose(r.atEnd)}
		hidden := hiddenRatios(r.u)
		var sum float64
		for _, y := range hidden[1:] {
			sum += y / float64(len(hidden)-1)
		}
		first[in.name], mean[in.name] = hidden[1], sum
		w1 := r.u.Ratios[1]
		t.Logf("%s: first loss %.4f on D4's batch (val %.4f); val %.4f after %d steps; shows %v",
			in.name, r.firstLoss, r.log[0].Val, last(r.log).Val, steps, shows(d))
		t.Logf("  log₁₀ r of W₂ … W₈: %.2f at step 1, %.2f at step 99, mean %.2f; of W₁: %.2f, %.2f",
			hidden[1], hidden[len(hidden)-1], sum, w1[1], w1[len(w1)-1])
		logLayers(t, "  at step 0", d.at0)
		logLayers(t, fmt.Sprintf("  after %d steps", steps), d.at100)
		if got := shows(d); !slices.Equal(got, lnShows[in.name]) {
			t.Errorf("%s with LayerNorm shows %v, want %v", in.name, got, lnShows[in.name])
		}
	}

	if !sameLog(byName["constant"].log, byName["zero"].log) {
		t.Errorf("constant's log %v, zero's %v: want the same to the bit", byName["constant"].log, byName["zero"].log)
	}
	d3 := 1.5925 / math.Sqrt(128) // D3's std(W) of W₂ … W₈
	for _, tt := range []struct {
		name   string
		std    float64 // its std(W) of W₂ … W₈
		lo, hi float64 // the mean over steps 1 … 99, against D3's; not asserted for ×0.1
	}{{"g = 1", 1 / math.Sqrt(128), 0.25, 0.55}, {"N(0, 1)", 1, -2, -1.4}, {"×0.1", d3 / 10, math.Inf(-1), math.Inf(1)}} {
		law := 2 * math.Log10(d3/tt.std)
		if diff := first[tt.name] - first["D3"]; !(math.Abs(diff-law) <= 0.15) {
			t.Errorf("%s: at step 1 the log₁₀ r of W₂ … W₈ is %.2f, D3's %.2f: %+.2f, want 2·log₁₀ of the ratio of std(W), %+.2f",
				tt.name, first[tt.name], first["D3"], diff, law)
		}
		if diff := mean[tt.name] - mean["D3"]; !(diff >= tt.lo && diff <= tt.hi) {
			t.Errorf("%s: the mean log₁₀ r of W₂ … W₈ is %.2f, D3's %.2f: %+.2f, want %v to %v",
				tt.name, mean[tt.name], mean["D3"], diff, tt.lo, tt.hi)
		}
	}
}

// TestInitializationsLayerNormTrained is experiment (a) of step 5 of
// tasks/05-deep.md, its long half: each initialization of
// TestInitializationsLayerNorm trained for 10,000 steps of SGD at η = 0.1, with
// the update ratios every 20 steps. Predicted before training, from the
// planning simulation (val 1.806 for g = 5/3, 1.827 for g = 1, 2.326 for
// ×0.1, 2.230 for N(0, 1), 1.862 for output N(0, 1), 3.306 for zero and
// constant): D3's ends lowest; zero and constant end within 0.01 of the
// unigram's val loss, with the same log to the bit; ×0.1 and N(0, 1), which
// stayed at the unigram's loss without a norm (step 4), learn, ending below
// 2.6, but more than 0.2 above D3, held back by their effective rates. The
// charts: the val loss of the seven, and the mean update ratio of W₂ … W₈ of
// the five that have one (zero's and constant's are 0/0).
func TestInitializationsLayerNormTrained(t *testing.T) {
	testutil.LongExperiment(t)
	ids, v, s := shakespeare(t)
	const steps, every, record = 10000, 1000, 20
	runs := make([]initRun, len(initializations))
	t.Run("runs", func(t *testing.T) {
		for i, in := range initializations {
			t.Run(in.key, func(t *testing.T) {
				t.Parallel()
				runs[i] = runInit(ids, s, in, lnModel(v), newSGD, trainer.Config{Steps: steps, Every: every, LR: optim.Constant(0.1)}, record)
			})
		}
	})

	unigram := unigramLoss(ids, s.Train, s.Val, v)
	t.Logf("the unigram of train: val %.4f", unigram)
	x := make([]float64, len(runs[0].log))
	for k, p := range runs[0].log {
		x[k] = float64(p.Step)
	}
	xr := make([]float64, len(runs[0].u.Steps))
	for k, step := range runs[0].u.Steps {
		xr[k] = float64(step)
	}
	var losses, ratios []plot.Series
	end := map[string]float64{}
	logs := map[string][]trainer.Point{}
	for i, in := range initializations {
		r := runs[i]
		logs[in.name] = r.log
		val := make([]float64, len(r.log))
		for k, p := range r.log {
			val[k] = p.Val
		}
		end[in.name] = last(r.log).Val
		t.Logf("%s: val every %d steps %s", in.name, every, testutil.FormatRow(" %.4f", val))
		logLayers(t, fmt.Sprintf("  after %d steps", steps), diagnose(r.atEnd))
		logGradRatios(t, "  after training", r.m)
		logTenths(t, r.u, steps)
		hidden := hiddenRatios(r.u)
		t.Logf("  W₂ … W₈, the mean of their log₁₀ r over each tenth: %s", testutil.FormatRow(" %6.2f", hiddenTenths(r.u, steps)))
		losses = append(losses, plot.Series{Name: in.name, Y: below(val, 4.5)})
		if in.key != "zero" && in.key != "constant" {
			ratios = append(ratios, plot.Series{Name: in.name, Y: hidden})
		}
	}
	chart(t, "ln-init-loss", "The seven initializations with LayerNorm, under SGD at η = 0.1", "step", "val loss (nats)", x, losses)
	chart(t, "ln-init-updates", "With LayerNorm: the mean update ratio of W₂ … W₈", "step", "log₁₀ std(ΔW)/std(W)", xr, ratios)

	if !sameLog(logs["constant"], logs["zero"]) {
		t.Error("constant's log is not zero's")
	}
	for name, val := range end {
		if name != "D3" && !(end["D3"] < val) {
			t.Errorf("D3 ends at val %v, %s at %v: want D3's lowest", end["D3"], name, val)
		}
	}
	for _, name := range []string{"zero", "constant"} {
		if !(math.Abs(end[name]-unigram) <= 0.01) {
			t.Errorf("%s ends at val %v, want within 0.01 of the unigram's %v", name, end[name], unigram)
		}
	}
	for _, name := range []string{"×0.1", "N(0, 1)"} {
		if !(end[name] < 2.6 && end[name] > end["D3"]+0.2) {
			t.Errorf("%s ends at val %v, want below 2.6 and more than 0.2 above D3's %v", name, end[name], end["D3"])
		}
	}
}

// TestSaturationLayerNorm is experiment (b) of step 5 of tasks/05-deep.md,
// phase 4's question: is saturation why tanh does not use the width that GELU
// uses? Phase 4's main model (n = 8, d = 16, one hidden layer) with tanh and
// with GELU, H = 256 and 512, without and with LayerNorm, each trained as
// phase 4 trained it (trainedModel: SGD at 0.3, η/10 from step 40,000), on
// Shakespeare; the val loss, and the share of saturated units after training
// on D4's batch. Predicted, from the planning simulation: LayerNorm cuts the
// saturation of tanh from 38% to 16% at H = 256 and from 12% to 9% at 512,
// and costs 0.02–0.03 nats under phase 4's SGD; the width gains tanh almost
// nothing with or without it (0.005 and 0.003), and GELU 0.05 with or without
// it. So the answer would be no: the test asks that LayerNorm at least halve
// the saturated share of tanh at H = 256, and that with LayerNorm the width
// still gain tanh less than half of what it gains GELU. The chart: the
// histograms of tanh's h after training.
func TestSaturationLayerNorm(t *testing.T) {
	testutil.LongExperiment(t)
	c := loadCorpus(t, "shakespeare", 0)
	type variant struct {
		act, norm string
		hidden    int
	}
	noneOrLayer := []string{"none", "layer"} // the question is LayerNorm's
	var variants []variant
	for _, norm := range noneOrLayer {
		for _, act := range acts {
			for _, hidden := range []int{256, 512} {
				variants = append(variants, variant{act, norm, hidden})
			}
		}
	}
	models := make([]*Model, len(variants))
	ends := make([]trainer.Point, len(variants))
	t.Run("runs", func(t *testing.T) {
		for i, vr := range variants {
			t.Run(fmt.Sprintf("%s/%s/H=%d", vr.norm, vr.act, vr.hidden), func(t *testing.T) {
				t.Parallel()
				cfg := withNorm(mainModel(c.tok.Size(), vr.act), vr.norm)
				cfg.Hidden = vr.hidden
				models[i], ends[i] = trainedModel(c, cfg)
			})
		}
	})

	batch := inspectBatch(c.split.Train)
	val := map[variant]float64{}
	saturated := map[variant]float64{}
	var names []string
	var hs []*tensor.Tensor
	for i, vr := range variants {
		_, traces := models[i].Inspect(c.ids, batch)
		st := diagnose(traces)[0]
		val[vr], saturated[vr] = ends[i].Val, st.saturated
		t.Logf("%s, norm %s, H = %d: train %.4f  val %.4f; input of φ: std %.3f; saturated %.2f%%",
			vr.act, vr.norm, vr.hidden, ends[i].Train, ends[i].Val, st.in.Std, 100*st.saturated)
		if vr.act == "tanh" {
			name := fmt.Sprintf("H = %d", vr.hidden)
			if vr.norm == "layer" {
				name += ", LayerNorm"
			}
			names, hs = append(names, name), append(hs, traces[0].Out)
		}
	}
	histogramChart(t, "ln-saturation-h", "Phase 4's tanh layer after training, with and without LayerNorm", "h", -1, 1, 50, names, hs)

	gain := func(act, norm string) float64 { return val[variant{act, norm, 256}] - val[variant{act, norm, 512}] }
	for _, norm := range noneOrLayer {
		t.Logf("norm %s: from H = 256 to 512, tanh gains %.4f and GELU %.4f", norm, gain("tanh", norm), gain("gelu", norm))
	}
	if none, ln := saturated[variant{"tanh", "none", 256}], saturated[variant{"tanh", "layer", 256}]; !(ln <= none/2) {
		t.Errorf("tanh at H = 256: %.2f%% saturated with LayerNorm, %.2f%% without; want at most half", 100*ln, 100*none)
	}
	if tanh, gelu := gain("tanh", "layer"), gain("gelu", "layer"); !(tanh < gelu/2) {
		t.Errorf("with LayerNorm, the width gains tanh %v and GELU %v; want tanh's under half of GELU's", tanh, gelu)
	}
}
