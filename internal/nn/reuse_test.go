package nn

import (
	"math"
	"slices"
	"testing"

	"tolk/internal/tensor"
)

// TestByRowsScratch: on the parallel path every block of rows gets w numbers of
// its own, which no other block's overlap: each block fills its scratch with its
// own mark, and s then holds every mark w times. Below the threshold the one call
// of fn gets w numbers too. The scratch of 37 rows is 3 blocks of rowBlock, the
// last cut short, and s keeps its memory when it holds them.
func TestByRowsScratch(t *testing.T) {
	defer func(w int) { tensor.ParallelWork = w }(tensor.ParallelWork)
	const b, w = 37, 5
	blocks := []int{0, rowBlock, 2 * rowBlock}
	for _, work := range []int{0, math.MaxInt} {
		tensor.ParallelWork = work
		calls := make([]int, b) // by lo, each written by its own block alone
		s := byRowsScratch(make([]float64, 0, 100), b, 1, w, func(lo, hi int, scratch []float64) {
			calls[lo]++
			if len(scratch) != w {
				t.Errorf("ParallelWork %d, rows [%d, %d): %d numbers of scratch, want %d", work, lo, hi, len(scratch), w)
			}
			for i := range scratch {
				scratch[i] = float64(lo + 1)
			}
		})
		if len(s) != len(blocks)*w || cap(s) != 100 {
			t.Errorf("ParallelWork %d: s of length %d and capacity %d, want %d in the memory given", work, len(s), cap(s), len(blocks)*w)
		}
		if work == math.MaxInt {
			if calls[0] != 1 || slices.Index(s, 1) != 0 {
				t.Errorf("below the threshold: %v calls by lo, s = %v; want one at 0, with the first block's scratch", calls, s)
			}
			continue
		}
		for _, lo := range blocks {
			mark := float64(lo + 1)
			n := len(slices.DeleteFunc(slices.Clone(s), func(x float64) bool { return x != mark }))
			if calls[lo] != 1 || n != w {
				t.Errorf("block at row %d: %d calls, its mark %d times in s = %v; want 1 and %d", lo, calls[lo], n, s, w)
			}
		}
	}
}

// TestResultsLiveUntilTheNextCall is the contract of D10 of
// tasks/08-tinystories.md, for every layer: the tensor that Forward returns is
// the layer's own until its next Forward, and the one that Backward returns
// until its next Backward. The test keeps the results of a pass and copies of
// them.
//
//   - Not before: a Backward leaves the result of the Forward as it was, and a
//     Forward that of the Backward.
//   - Then: the next Forward, on another input, writes into the same tensor,
//     which then holds the new numbers and not the kept ones; and so does the
//     next Backward, on another dY.
func TestResultsLiveUntilTheNextCall(t *testing.T) {
	const b, h = 6, 8
	rng := tensor.NewRNG(1)
	x := []*tensor.Tensor{tensor.Randn(rng, b, h), tensor.Randn(rng, b, h)}
	dy := []*tensor.Tensor{tensor.Randn(rng, b, h), tensor.Randn(rng, b, h)}
	half := []*tensor.Tensor{tensor.Randn(rng, b, h/2), tensor.Randn(rng, b, h/2)} // SwiGLU's dY, of h/2 columns
	linear, _, _ := newTestLinear(2, b, h, h)
	ln, _, _ := newTestLayerNorm(3, b, h)
	rms, _, _ := newTestRMSNorm(3, b, h)
	bn, _, _ := newTestBatchNorm(4, b, h)
	attention, _, _ := newTestAttention(5, 2, b/2, h, 2, attentionStd)
	kv := NewKV(h, 2, 2*b)
	emb, _ := newTestEmbedding(6, 10, 4, b, 2)
	ids := [][]int{{1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1, 2}, {9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 9, 8}}
	var tanh Tanh
	var gelu GELU
	var swiglu SwiGLU
	drop := NewDropout(0.5)

	for _, tt := range []struct {
		name     string
		forward  func(k int) *tensor.Tensor
		backward func(k int) *tensor.Tensor // nil for a layer whose Backward returns nothing
	}{
		{"Linear", func(k int) *tensor.Tensor { return linear.Forward(x[k]) }, func(k int) *tensor.Tensor { return linear.Backward(dy[k]) }},
		{"Tanh", func(k int) *tensor.Tensor { return tanh.Forward(x[k]) }, func(k int) *tensor.Tensor { return tanh.Backward(dy[k]) }},
		{"GELU", func(k int) *tensor.Tensor { return gelu.Forward(x[k]) }, func(k int) *tensor.Tensor { return gelu.Backward(dy[k]) }},
		{"SwiGLU", func(k int) *tensor.Tensor { return swiglu.Forward(x[k]) }, func(k int) *tensor.Tensor { return swiglu.Backward(half[k]) }},
		{"LayerNorm", func(k int) *tensor.Tensor { return ln.Forward(x[k], true) }, func(k int) *tensor.Tensor { return ln.Backward(dy[k]) }},
		{"RMSNorm", func(k int) *tensor.Tensor { return rms.Forward(x[k], true) }, func(k int) *tensor.Tensor { return rms.Backward(dy[k]) }},
		{"BatchNorm", func(k int) *tensor.Tensor { return bn.Forward(x[k], true) }, func(k int) *tensor.Tensor { return bn.Backward(dy[k]) }},
		{"Dropout", func(k int) *tensor.Tensor { return drop.Forward(x[k], tensor.NewRNG(7)) }, func(k int) *tensor.Tensor { return drop.Backward(dy[k]) }},
		{"Attention", func(k int) *tensor.Tensor { return attention.Forward(x[k], b/2) }, func(k int) *tensor.Tensor { return attention.Backward(dy[k]) }},
		{"Attention.Extend", func(k int) *tensor.Tensor { return attention.Extend(x[k], kv) }, nil},
		{"Embedding", func(k int) *tensor.Tensor { return emb.Forward(ids[k], 2) }, nil},
	} {
		y := tt.forward(0)
		keptY := slices.Clone(y.Data)
		var dx *tensor.Tensor
		var keptDX []float32
		if tt.backward != nil {
			dx = tt.backward(0)
			keptDX = slices.Clone(dx.Data)
			if !slices.Equal(y.Data, keptY) {
				t.Errorf("%s: Backward changed the result of Forward", tt.name)
			}
		}

		if again := tt.forward(1); again != y {
			t.Errorf("%s: the next Forward returned a new tensor, not the layer's own", tt.name)
		}
		if slices.Equal(y.Data, keptY) {
			t.Errorf("%s: the next Forward left the result of the last as it was", tt.name)
		}
		if tt.backward == nil {
			continue
		}
		if !slices.Equal(dx.Data, keptDX) {
			t.Errorf("%s: Forward changed the result of Backward", tt.name)
		}
		if again := tt.backward(1); again != dx {
			t.Errorf("%s: the next Backward returned a new tensor, not the layer's own", tt.name)
		}
		if slices.Equal(dx.Data, keptDX) {
			t.Errorf("%s: the next Backward left the result of the last as it was", tt.name)
		}
	}
}
