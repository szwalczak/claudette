package gpt

import (
	"iter"
	"testing"

	"llm/internal/optim"
	"llm/internal/tensor"
	"llm/internal/testutil"
)

// allocShapes are the shapes at which a step must allocate no tensor (step 3 of
// tasks/08-tinystories.md): B = 8, T = 64, L = 2, and then each of B = 32,
// T = 256 and L = 6 in its place.
var allocShapes = []struct{ b, t, l int }{{8, 64, 2}, {32, 64, 2}, {8, 256, 2}, {8, 64, 6}}

// allocConfig is the model of the allocation tests at T = t and L = l, with
// dropout on, so that the masks' buffers count too.
func allocConfig(t, l int) Config {
	return Config{V: 65, T: t, D: 64, Heads: 4, L: l, Dropout: 0.1}
}

// noTensor fails t unless bytes, what a pass allocated, are under 1 MB and
// under one activation of b·t rows of c.D float32s, the smallest tensor that a
// pass would make if a layer did not keep its buffers.
func noTensor(t *testing.T, what string, allocs, bytes float64, c Config, b, rows int) {
	t.Helper()
	activation := float64(rows * c.D * 4)
	t.Logf("%s, B = %d, T = %d, L = %d: %.0f allocations, %.0f bytes; an activation is %.0f bytes",
		what, b, c.T, c.L, allocs, bytes, activation)
	if limit := min(1<<20, activation); !(bytes < limit) {
		t.Errorf("%s, B = %d, T = %d, L = %d: %.0f bytes, want fewer than %.0f", what, b, c.T, c.L, bytes, limit)
	}
}

// TestStepAllocatesNoTensor is done-when 2 of tasks/08-tinystories.md (D10):
// after its first call a training step allocates no tensor, and under 1 MB in
// all, at every shape of allocShapes. What is left is the goroutines and
// closures of the parallel ops and the lists of the parameters, which grow with
// L, and not with B or T.
func TestStepAllocatesNoTensor(t *testing.T) {
	for _, s := range allocShapes {
		c := allocConfig(s.t, s.l)
		allocs, bytes := testutil.Allocated(2, newStep(c, s.b))
		noTensor(t, "a step", allocs, bytes, c, s.b, s.b*s.t)
	}
}

// TestTrainAndEvaluateAllocateNoTensor (D10): training and evaluation alternate
// without allocating after the first of each. A step runs 8 windows and an
// evaluation up to lossBatch = 32 at a time, the last batch fewer, so a buffer
// keeps the larger capacity and serves both.
func TestTrainAndEvaluateAllocateNoTensor(t *testing.T) {
	const b = 8
	c := allocConfig(64, 2)
	m := New(c, tensor.NewRNG(1))
	ids := testutil.RandomText(tensor.NewRNG(2), 40*c.T, c.V)
	ends := []int{c.T, 3 * c.T, 9 * c.T, 11 * c.T, 17 * c.T, 21 * c.T, 30 * c.T, 39 * c.T}
	val := testutil.Span(1, len(ids)) // 80 windows at S = T/2: batches of 32, 32 and 16
	params := m.Params()
	opt := optim.NewAdamW(params, optim.AdamBeta1, optim.AdamBeta2, 0.01)
	allocs, bytes := testutil.Allocated(2, func() {
		m.ZeroGrad()
		m.LossGrad(ids, ends)
		optim.ClipGradNorm(params, 2)
		opt.Step(3e-3)
		m.Loss(ids, val)
	})
	noTensor(t, "a step and an evaluation", allocs, bytes, c, b, b*c.T)
}

// TestGenerateAllocatesNoTensor is done-when 2 of tasks/09-inference.md, as its
// step 5 settles it. Once a sample has filled its window and shifted once, a
// step allocates as often as a pass of one row, whose allocations are the
// closures of the parallel loops (D10 of tasks/08-tinystories.md), and no
// more bytes than that pass and one row of d float32s: no tensor. So it is at
// the start of a window and at its end, which a buffer that grows with the
// window would break, and at every setting. Each count of a step and of the
// pass is the least of three measurements (testutil.LeastAllocated), so that
// what the runtime allocates on its own under load does not count. A shift
// allocates no tensor of its rows either: at a shift of 1 every id past T is
// one, a prefill of T rows.
func TestGenerateAllocatesNoTensor(t *testing.T) {
	c := allocConfig(256, 2)
	m := New(c, tensor.NewRNG(1))
	prompt := testutil.RandomText(tensor.NewRNG(2), c.T, c.V)
	passAllocs, passBytes := testutil.LeastAllocated(3, 20, func() { m.Forward(prompt[:1], 1) })
	t.Logf("a pass of one row: %.0f allocations, %.0f bytes", passAllocs, passBytes)
	const reps, runs = 3, 10 // LeastAllocated calls next reps·(runs + 1) times
	calls := reps * (runs + 1)
	steps := c.T/2 - 1      // in a window, from a shift to T/2 + 1 ids to the next shift
	skip := steps - 2*calls // between the first calls steps and the last
	for _, s := range settings() {
		next, stop := iter.Pull(m.Generate(tensor.NewRNG(3), prompt, s))
		next() // the prefill of a full window
		next() // the first shift
		for _, at := range []string{"at the start of a window", "at its end"} {
			if at == "at its end" {
				for range skip {
					next()
				}
			}
			allocs, bytes := testutil.LeastAllocated(reps, runs, func() { next() })
			t.Logf("%v, a step %s: %.0f allocations, %.0f bytes", s, at, allocs, bytes)
			if allocs > passAllocs || !(bytes < passBytes+float64(4*c.D)) {
				t.Errorf("%v, a step %s: %.0f allocations, %.0f bytes; a pass of one row %.0f, %.0f",
					s, at, allocs, bytes, passAllocs, passBytes)
			}
		}
		stop()
	}
	next, stop := iter.Pull(m.generate(tensor.NewRNG(3), prompt, nil, 1))
	next()
	allocs, bytes := testutil.Allocated(5, func() { next() })
	noTensor(t, "a shift of T rows", allocs, bytes, c, 1, c.T)
	stop()
}
