package mlp

import (
	"testing"

	"tolk/internal/optim"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// TestStepAllocatesNoTensor (D10 of tasks/08-tinystories.md): after the first
// of each, a training step and an evaluation of the MLP allocate no tensor:
// under 1 MB, and under one hidden activation of B×H float32s. Phase 4's main
// model trains under SGD, and phase 5's deep network with its skips, GELU and
// AdamW, with each norm. The evaluation runs lossBatch = 4,096 positions at a
// time and the step 128, so a buffer keeps the larger capacity and serves both.
//
// Each count is the least of three measurements (LeastAllocated). Phase 5's
// activation is 64 KiB, and the runtime's own allocations for the goroutines
// of the parallel loops took one measurement of a step and an evaluation to
// 66,216 bytes, where others give 41,000 to 48,000: once, with go test -short
// ./... running every package of a clone with no data (the review of phase
// 11).
func TestStepAllocatesNoTensor(t *testing.T) {
	const b = 128
	deep := func(norm string) Config {
		c := deepModel(65, "gelu")
		c.Norm, c.Residual = norm, true
		return c
	}
	for _, tt := range []struct {
		name string
		c    Config
		adam bool
	}{
		{"phase 4, SGD", mainModel(65, "tanh"), false},
		{"phase 5, no norm", deep("none"), true},
		{"phase 5, LayerNorm", deep("layer"), true},
		{"phase 5, BatchNorm", deep("batch"), true},
	} {
		rng := tensor.NewRNG(1)
		m := New(tt.c, rng)
		ids := testutil.RandomText(rng, 6000, tt.c.V)
		pos := randomPositions(rng, b, MaxContext, len(ids))
		val := testutil.Span(MaxContext, len(ids)) // batches of 4,096 and 1,888 positions
		params := m.Params()
		var opt optim.Optimizer = optim.NewSGD(params, 0, 0)
		if tt.adam {
			opt = optim.NewAdamW(params, optim.AdamBeta1, optim.AdamBeta2, 0.01)
		}
		step := func() {
			m.ZeroGrad()
			m.LossGrad(ids, pos)
			optim.ClipGradNorm(params, 2)
			opt.Step(1e-3)
		}
		for _, run := range []struct {
			what string
			f    func()
		}{
			{"a step", step},
			{"a step and an evaluation", func() { step(); m.Loss(ids, val) }},
		} {
			allocs, bytes := testutil.LeastAllocated(3, 2, run.f)
			activation := float64(b * tt.c.Hidden * 4)
			t.Logf("%s: %s, %.0f allocations, %.0f bytes; an activation is %.0f bytes", tt.name, run.what, allocs, bytes, activation)
			if limit := min(1<<20, activation); !(bytes < limit) {
				t.Errorf("%s: %s allocates %.0f bytes, want fewer than %.0f", tt.name, run.what, bytes, limit)
			}
		}
	}
}
