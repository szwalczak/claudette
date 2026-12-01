package trainer

import (
	"math"
	"slices"
	"testing"

	"tolk/internal/dataset"
	"tolk/internal/gpt"
	"tolk/internal/mlp"
	"tolk/internal/nn"
	"tolk/internal/optim"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// gradients is an Optimizer that updates nothing and keeps a copy of the
// gradients of params at every Step: what accumulation gives the optimizer.
type gradients struct {
	params []*nn.Param
	steps  [][]float32
}

func (g *gradients) Step(float32) {
	var all []float32
	for _, p := range g.params {
		all = append(all, p.Grad.Data...)
	}
	g.steps = append(g.steps, all)
}

// accumModel is a model of TestAccumIsTheBatch: a fresh one of the same weights
// at every call, its train positions in text, and the batch it trains on.
type accumModel struct {
	name  string
	new   func() Model
	train dataset.Ranges
	batch int
	ks    []int
}

// accumModels returns the models of TestAccumIsTheBatch on text: a GPT at p = 0
// on batches of 12 windows of 16, and phase 5's deep MLP and phase 4's on 40
// positions, with divisors k of their batches that are not powers of two, so
// that 1/k is not exact.
func accumModels(text []uint16) []accumModel {
	g := gpt.Config{V: 40, T: 16, D: 64, Heads: 4, L: 2}
	deep := mlp.Config{V: 40, Context: 4, Emb: 16, Hidden: 128, Layers: 3, Act: "gelu", Norm: "layer", Residual: true}
	plain := mlp.Config{V: 40, Context: 4, Emb: 16, Hidden: 256, Layers: 1, Act: "tanh", Norm: "none"}
	return []accumModel{
		{"gpt", func() Model { return gpt.New(g, tensor.NewRNG(1)) }, gpt.Windows(testutil.SpanRanges(1, len(text)), g.T), 12, []int{2, 3, 4}},
		{"mlp deep", func() Model { return mlp.New(deep, tensor.NewRNG(1)) }, testutil.SpanRanges(4, len(text)), 40, []int{2, 4, 5}},
		{"mlp phase 4", func() Model { return mlp.New(plain, tensor.NewRNG(1)) }, testutil.SpanRanges(4, len(text)), 40, []int{2, 4, 5}},
	}
}

// TestAccumIsTheBatch (done-when 5 and derivation 4 of tasks/08-tinystories.md):
// on a GPT at p = 0 and on two MLPs, k micro-batches give the optimizer the
// gradient of the whole batch, the same B positions, within float32 rounding:
// every entry within 10⁻⁶ of the largest. An optimizer that does not move the
// model is given three batches, so three gradients compare. Trained 20 steps,
// the log is the whole batch's within 10⁻⁶ under SGD with momentum, which
// carries a gradient's rounding linearly into the weights, and under AdamW with
// clipping within 10⁻⁵ of each number, or of 1 for a number below 1. Adam
// divides each entry by its own size. Where the exact gradient is 0, as at the
// bias of an MLP's head, which starts at 0 (p = 1/V = 1/40), for a token that
// is the target of one of B = 40 positions, the ±10⁻¹⁰ that float32 sums leave
// move the weight by up to η·|g|/(|g| + ε), a few hundredths of η, in a
// direction set by the order of the sums. Accum = 1 is Accum = 0 to the bit,
// its log and its weights, under both.
func TestAccumIsTheBatch(t *testing.T) {
	text := testutil.RandomText(tensor.NewRNG(2), 2000, 40)
	optimizers := []struct {
		name string
		new  func([]*nn.Param) optim.Optimizer
		lr   float32
		tol  float64 // of the log: absolute, or relative to the whole batch's number, or to 1 below 1
		rel  bool
	}{
		{"sgd", func(ps []*nn.Param) optim.Optimizer { return optim.NewSGD(ps, 0.9, 0) }, 0.1, 1e-6, false},
		{"adamw", func(ps []*nn.Param) optim.Optimizer {
			return optim.NewAdamW(ps, optim.AdamBeta1, optim.AdamBeta2, 0.01)
		}, 3e-3, 1e-5, true},
	}
	for _, am := range accumModels(text) {
		t.Run(am.name, func(t *testing.T) {
			val := am.train.List()[:60]
			tc := Config{Batch: am.batch, Steps: 3, Every: 3, LR: optim.Constant(1e-3), Seed: 3}
			given := func(k int) [][]float32 {
				m := am.new()
				g := &gradients{params: m.Params()}
				c := tc
				c.Accum = k
				Run(m, text, am.train, val, g, c)
				return g.steps
			}
			whole := given(0)
			for _, k := range am.ks {
				var worst float64 // the largest difference of an entry, against the largest entry
				for s, g := range given(k) {
					var diff, largest float64
					for i, x := range g {
						diff, largest = max(diff, math.Abs(float64(x-whole[s][i]))), max(largest, math.Abs(float64(whole[s][i])))
					}
					worst = max(worst, diff/largest)
				}
				if !(worst <= 1e-6) {
					t.Errorf("k = %d: the gradients differ from the batch's by %.3g of the largest entry, want at most 10⁻⁶", k, worst)
				}
				t.Logf("k = %d: the gradients within %.3g of the largest entry", k, worst)
			}

			for _, o := range optimizers {
				trained := func(k int) ([]Point, []float64) {
					m := am.new()
					c := tc
					c.Accum, c.Steps, c.Every, c.LR, c.Clip = k, 20, 5, optim.Constant(o.lr), 1
					log := Run(m, text, am.train, val, o.new(m.Params()), c)
					return log, numbers(log, m.Params())
				}
				wholeLog, wholeNumbers := trained(0)
				if log, ns := trained(1); !sameLog(log, wholeLog) || !slices.EqualFunc(ns, wholeNumbers, testutil.Same) {
					t.Errorf("%s: Accum = 1 trains otherwise than Accum = 0", o.name)
				}
				for _, k := range am.ks {
					log, _ := trained(k)
					var worst float64 // the largest difference of a number of the log, relative if o.rel
					for i, x := range numbers(log, nil) {
						d, of := math.Abs(x-wholeNumbers[i]), 1.0
						if o.rel {
							of = max(math.Abs(wholeNumbers[i]), 1)
						}
						if !math.IsNaN(d) { // the NaNs of step 0, which sameLog would see
							worst = max(worst, d/of)
						}
					}
					if !(worst <= o.tol) {
						t.Errorf("%s, k = %d: the log of 20 steps differs from the batch's by %.3g, want at most %g", o.name, k, worst, o.tol)
					}
					t.Logf("%s, k = %d: the log of 20 steps within %.3g", o.name, k, worst)
				}
			}
		})
	}
}

// TestAccumulatePanics: Accumulate of 6 positions in 4 parts panics before it
// calls the model, which is nil here.
func TestAccumulatePanics(t *testing.T) {
	testutil.MustPanicWith(t, "6 positions in 4 parts", "trainer: Accumulate: 6 positions in 4 parts", func() {
		Accumulate(nil, nil, make([]int, 6), 4, nil)
	})
}
