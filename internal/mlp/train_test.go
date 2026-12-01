package mlp

import (
	"math"
	"slices"
	"testing"

	"tolk/internal/dataset"
	"tolk/internal/optim"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
	"tolk/internal/trainer"
)

// The experiments of this package write some of their loops by hand and
// compare logs, so they keep four helpers of internal/trainer, which are private
// there (D9 of tasks/07-gpt.md), and the cost of a step, which runs no loop.

// finite reports whether x is neither ±Inf nor NaN.
func finite(x float64) bool { return !math.IsInf(x, 0) && !math.IsNaN(x) }

// draw fills batch with positions of train drawn as trainer.Run draws them:
// train.At(rng.IntN(train.Len())) each, uniformly and with replacement.
func draw(rng *tensor.RNG, train dataset.Ranges, batch []int) {
	for k := range batch {
		batch[k] = train.At(rng.IntN(train.Len()))
	}
}

// trainSample returns n positions of train drawn without replacement with rng,
// in ascending order, as trainer.Run draws its train sample: the first n of a
// partial Fisher–Yates shuffle of train's list, or all of it, and no draw, if
// n ≥ train.Len().
func trainSample(rng *tensor.RNG, train dataset.Ranges, n int) []int {
	s := train.List()
	if n >= len(s) {
		return s
	}
	for i := range n {
		j := i + rng.IntN(len(s)-i)
		s[i], s[j] = s[j], s[i]
	}
	s = s[:n]
	slices.Sort(s)
	return s
}

// sameLog reports whether two logs are equal in every field, to the bit, NaN
// included.
func sameLog(a, b []trainer.Point) bool {
	bits := math.Float64bits
	return slices.EqualFunc(a, b, func(p, q trainer.Point) bool {
		return p.Step == q.Step && bits(p.Batch) == bits(q.Batch) && bits(p.Train) == bits(q.Train) && bits(p.Val) == bits(q.Val) &&
			bits(p.Norm) == bits(q.Norm) && bits(p.MaxNorm) == bits(q.MaxNorm) && p.Clipped == q.Clipped
	})
}

// BenchmarkTrainStep: one step of trainer.Run's loop, ZeroGrad, LossGrad on a batch
// of 64 positions, the gradient's norm and the optimizer's step, of the main
// deep network (D13 of tasks/05-deep.md: L = 8, H = 128, here residual with
// LayerNorm) over V = 65, on a random text; with SGD and with AdamW, whose
// difference is the optimizer's share (BenchmarkStep of internal/optim times
// the steps alone), and with AdamW clipping every step, at c = 10⁻³, whose
// difference from AdamW is the clipping's.
func BenchmarkTrainStep(b *testing.B) {
	rng := tensor.NewRNG(1)
	ids := testutil.RandomText(rng, 10000, 65)
	batch := make([]int, 64)
	for k := range batch {
		batch[k] = MaxContext + rng.IntN(len(ids)-MaxContext)
	}
	for _, bb := range []struct {
		name string
		opt  newOptimizer
		clip float64
	}{
		{"SGD", newSGD, 0},
		{"AdamW", adamW(0.01), 0},
		{"AdamW, clip", adamW(0.01), 1e-3},
	} {
		b.Run(bb.name, func(b *testing.B) {
			m := New(withResidual(withNorm(deepModel(65, "tanh"), "layer")), tensor.NewRNG(1))
			params := m.Params()
			opt := bb.opt(params)
			for b.Loop() {
				m.ZeroGrad()
				m.LossGrad(ids, batch)
				if bb.clip > 0 {
					optim.ClipGradNorm(params, bb.clip)
				} else {
					optim.GradNorm(params)
				}
				opt.Step(1e-3)
			}
		})
	}
}
