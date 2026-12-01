package trainer

import (
	"testing"

	"tolk/internal/gpt"
	"tolk/internal/mlp"
	"tolk/internal/nn"
	"tolk/internal/optim"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// numbers returns every number of a log and then every weight of params, for
// testutil.SameAtWorkers.
func numbers(log []Point, params []*nn.Param) []float64 {
	var xs []float64
	for _, p := range log {
		xs = append(xs, float64(p.Step), p.Batch, p.Train, p.Val, p.Norm, p.MaxNorm, float64(p.Clipped))
	}
	for _, p := range params {
		xs = append(xs, testutil.Float64s(p.W)...)
	}
	return xs
}

// TestRunAtWorkers: D8 of tasks/08-tinystories.md. A GPT and an MLP train 20
// steps and write the same log, and end with the same weights, at 1, 2, 3 and 8
// workers, with every op of more than one unit on its parallel path, as on the
// serial loops. The GPT has dropout, AdamW and clipping. At B = 8 windows of 16
// its ops have several units of every kind: 128 rows are 8 blocks of rows, its
// 64 and 256 columns 2 and 8 blocks of columns, and GELU's 32,768 entries 8
// chunks. The MLP is phase 5's deep recipe, LayerNorm, GELU and the skips under
// AdamW, and phase 4's, tanh under SGD, at B = 40: 3 blocks of rows, and 2 and 3
// chunks of their activations.
func TestRunAtWorkers(t *testing.T) {
	text := testutil.RandomText(tensor.NewRNG(2), 2000, 40)
	tc := Config{Batch: 8, Steps: 20, Every: 5, LR: optim.Constant(3e-3), Clip: 1, Seed: 3}
	t.Run("gpt", func(t *testing.T) {
		testutil.SameAtWorkers(t, func() []float64 {
			m := gpt.New(gpt.Config{V: 40, T: 16, D: 64, Heads: 4, L: 2, Dropout: 0.1}, tensor.NewRNG(1))
			ends := gpt.Windows(testutil.SpanRanges(1, len(text)), m.Config.T)
			opt := optim.NewAdamW(m.Params(), optim.AdamBeta1, optim.AdamBeta2, 0.01)
			return numbers(Run(m, text, ends, ends.List()[:40], opt, tc), m.Params())
		})
	})
	mtc := tc
	mtc.Batch = 40
	for _, c := range []struct {
		name string
		mc   mlp.Config
		opt  func([]*nn.Param) optim.Optimizer
	}{
		{"mlp deep", mlp.Config{V: 40, Context: 4, Emb: 16, Hidden: 128, Layers: 3, Act: "gelu", Norm: "layer", Residual: true},
			func(ps []*nn.Param) optim.Optimizer {
				return optim.NewAdamW(ps, optim.AdamBeta1, optim.AdamBeta2, 0.01)
			}},
		{"mlp phase 4", mlp.Config{V: 40, Context: 4, Emb: 16, Hidden: 256, Layers: 1, Act: "tanh", Norm: "none"},
			func(ps []*nn.Param) optim.Optimizer { return optim.NewSGD(ps, 0, 0) }},
	} {
		t.Run(c.name, func(t *testing.T) {
			testutil.SameAtWorkers(t, func() []float64 {
				m := mlp.New(c.mc, tensor.NewRNG(1))
				pos := testutil.SpanRanges(c.mc.Context, len(text))
				return numbers(Run(m, text, pos, pos.List()[:200], c.opt(m.Params()), mtc), m.Params())
			})
		})
	}
}
