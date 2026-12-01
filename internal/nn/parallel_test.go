package nn

import (
	"slices"
	"testing"

	"tolk/internal/dataset"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// The shapes of TestParallelOps: 37 rows are 3 blocks of rowBlock, 70 columns 3
// blocks of colBlock, and 37·300 = 11,100 entries 3 chunks of tensor.Chunk, each
// with a last unit cut short.
const (
	parRows, parCols, parWide = 37, 70, 300
)

// randomize fills every entry of the tensors with a draw from N(0, 1) of rng: a
// parameter whose zeros or ones would hide an add.
func randomize(rng *tensor.RNG, ts ...*tensor.Tensor) {
	for _, t := range ts {
		copy(t.Data, tensor.Randn(rng, t.Shape...).Data)
	}
}

// grads returns the Grad of every parameter, as testutil.Float64s.
func grads(ps []*Param) []float64 {
	var xs []float64
	for _, p := range ps {
		xs = append(xs, testutil.Float64s(p.Grad)...)
	}
	return xs
}

// TestParallelOps: D8, D9 and derivation 2 of tasks/08-tinystories.md. Every op
// of the package that runs on every core gives the bits of its serial loop,
// run whole, at 1, 2, 3 and 8 workers, with every op of more than one unit on
// the parallel path: its output, the gradient it returns, and what it adds into
// the Grad of its parameters, twice, so that an add onto a Grad that is not 0 is
// checked too. A block that reads or writes another's columns or rows fails it.
// Dropout's masks are drawn on one goroutine and its scaling is tensor.Mul's, so
// its case checks that the two together keep their bits.
func TestParallelOps(t *testing.T) {
	tests := []struct {
		name string
		run  func(rng *tensor.RNG) []float64
	}{
		{"Tanh", func(rng *tensor.RNG) []float64 {
			var a Tanh
			y := a.Forward(tensor.Randn(rng, parRows, parWide).Scale(2))
			return testutil.Float64s(y, a.Backward(tensor.Randn(rng, parRows, parWide)))
		}},
		{"GELU", func(rng *tensor.RNG) []float64 {
			var a GELU
			y := a.Forward(tensor.Randn(rng, parRows, parWide).Scale(2))
			return testutil.Float64s(y, a.Backward(tensor.Randn(rng, parRows, parWide)))
		}},
		{"SwiGLU", func(rng *tensor.RNG) []float64 {
			var a SwiGLU
			y := a.Forward(tensor.Randn(rng, parRows, 2*parWide).Scale(2))
			return testutil.Float64s(y, a.Backward(tensor.Randn(rng, parRows, parWide)))
		}},
		{"SoftmaxCrossEntropy", func(rng *tensor.RNG) []float64 {
			z := tensor.Randn(rng, parRows, parCols).Scale(3)
			y, w := dataset.Ints(testutil.RandomText(rng, parRows, parCols)), make([]float32, parRows)
			for k := range w {
				w[k] = float32(rng.Float64())
			}
			dz, dw := tensor.New(parRows, parCols), tensor.New(parRows, parCols)
			loss := SoftmaxCrossEntropy(z, y, nil, dz)
			weighted := SoftmaxCrossEntropy(z, y, w, dw)
			return append(testutil.Float64s(dz, dw), loss, weighted)
		}},
		{"LayerNorm", func(rng *tensor.RNG) []float64 {
			l := NewLayerNorm(parCols)
			randomize(rng, l.Gain.W, l.Bias.W)
			x, dy := tensor.Randn(rng, parRows, parCols), tensor.Randn(rng, parRows, parCols)
			y := l.Forward(x, true)
			dx := l.Backward(dy)
			l.Backward(dy)
			return append(testutil.Float64s(y, dx), grads(l.Params())...)
		}},
		{"RMSNorm", func(rng *tensor.RNG) []float64 {
			l := NewRMSNorm(parCols)
			randomize(rng, l.Gain.W)
			x, dy := tensor.Randn(rng, parRows, parCols), tensor.Randn(rng, parRows, parCols)
			y := l.Forward(x, true)
			dx := l.Backward(dy)
			l.Backward(dy)
			return append(testutil.Float64s(y, dx), grads(l.Params())...)
		}},
		{"Linear", func(rng *tensor.RNG) []float64 {
			l := NewLinear(20, parCols, 1, rng)
			randomize(rng, l.B.W)
			x, dy := tensor.Randn(rng, parRows, 20), tensor.Randn(rng, parRows, parCols)
			y := l.Forward(x)
			dx := l.Backward(dy)
			l.Backward(dy)
			return append(testutil.Float64s(y, dx), grads(l.Params())...)
		}},
		{"Embedding", func(rng *tensor.RNG) []float64 {
			e := NewEmbedding(11, parCols, rng)
			ids := dataset.Ints(testutil.RandomText(rng, 2*parRows, 11)) // contexts of 2: every id several times
			y := e.Forward(ids, 2)
			dy := tensor.Randn(rng, parRows, 2*parCols)
			e.Backward(dy)
			e.Backward(dy)
			return testutil.Float64s(y, e.Table.Grad)
		}},
		{"Attention", func(rng *tensor.RNG) []float64 {
			a := NewAttention(12, 3, 0.5, 0.5, rng)
			x, dy := tensor.Randn(rng, 3*6, 12), tensor.Randn(rng, 3*6, 12) // B = 3 windows of 6: 9 units
			y := a.Forward(x, 6)
			dx := a.Backward(dy)
			a.Backward(dy)
			return append(testutil.Float64s(y, dx), grads(a.Params())...)
		}},
		{"Attention.Extend", func(rng *tensor.RNG) []float64 {
			a := NewAttention(12, 3, 0.5, 0.5, rng)
			x, c := tensor.Randn(rng, 9, 12), NewKV(12, 3, 9) // 3 units: a prefill of 6 rows, then 2 and 1
			prefill := clone(a.Extend(rowsOf(x, 0, 6), c))
			step := clone(a.Extend(rowsOf(x, 6, 8), c))
			last := a.Extend(rowsOf(x, 8, 9), c)
			return testutil.Float64s(append([]*tensor.Tensor{prefill, step, last}, slices.Concat(c.kT, c.v)...)...)
		}},
		{"Attention of grouped queries", func(rng *tensor.RNG) []float64 {
			a := NewGroupedAttention(12, 6, 2, 0.5, 0.5, rng)
			x, dy := tensor.Randn(rng, 3*6, 12), tensor.Randn(rng, 3*6, 12) // 18 heads forward, 6 groups backward
			y := a.Forward(x, 6)
			dx := a.Backward(dy)
			return append(testutil.Float64s(y, dx), grads(a.Params())...)
		}},
		{"Attention.Extend of grouped queries", func(rng *tensor.RNG) []float64 {
			a := NewGroupedAttention(12, 6, 2, 0.5, 0.5, rng)
			x, c := tensor.Randn(rng, 9, 12), NewKV(4, 2, 9)
			prefill := clone(a.Extend(rowsOf(x, 0, 6), c))
			last := a.Extend(rowsOf(x, 6, 9), c)
			return testutil.Float64s(append([]*tensor.Tensor{prefill, last}, slices.Concat(c.kT, c.v)...)...)
		}},
		{"Rotary", func(rng *tensor.RNG) []float64 {
			r := NewRotary(10)
			z, dz := tensor.Randn(rng, parRows, parWide), tensor.Randn(rng, parRows, parWide)
			r.Forward(z, parWide-20, parRows, 5) // one window of 37 rows from position 5, its last 2 heads left alone
			r.Backward(dz, parWide-20, parRows, 5)
			return testutil.Float64s(z, dz)
		}},
		{"Attention with RoPE", func(rng *tensor.RNG) []float64 {
			a := NewAttention(12, 3, 0.5, 0.5, rng)
			a.Rotary = NewRotary(4)
			x, dy := tensor.Randn(rng, 3*6, 12), tensor.Randn(rng, 3*6, 12)
			y := a.Forward(x, 6)
			dx := a.Backward(dy)
			a.Backward(dy)
			return append(testutil.Float64s(y, dx), grads(a.Params())...)
		}},
		{"Attention.Extend with RoPE", func(rng *tensor.RNG) []float64 {
			a := NewAttention(12, 3, 0.5, 0.5, rng)
			a.Rotary = NewRotary(4)
			x, c := tensor.Randn(rng, 9, 12), NewKV(12, 3, 9)
			prefill := clone(a.Extend(rowsOf(x, 0, 6), c))
			step := clone(a.Extend(rowsOf(x, 6, 8), c))
			last := a.Extend(rowsOf(x, 8, 9), c)
			return testutil.Float64s(append([]*tensor.Tensor{prefill, step, last}, slices.Concat(c.kT, c.v)...)...)
		}},
		{"Dropout", func(rng *tensor.RNG) []float64 {
			d := NewDropout(0.3)
			y := d.Forward(tensor.Randn(rng, parRows, parWide), rng)
			return testutil.Float64s(y, d.Backward(tensor.Randn(rng, parRows, parWide)))
		}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			testutil.SameAtWorkers(t, func() []float64 { return tt.run(tensor.NewRNG(1)) })
		})
	}
}
