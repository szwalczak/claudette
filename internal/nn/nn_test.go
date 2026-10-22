package nn

import (
	"slices"
	"testing"

	"llm/internal/tensor"
	"llm/internal/testutil"
)

// TestNewParam: W is the tensor given, not a copy; Grad is zeros of W's shape,
// contiguous, in memory of its own, so writing it leaves W alone.
func TestNewParam(t *testing.T) {
	for _, shape := range [][]int{{3}, {2, 3}, {2, 1, 3}, {0, 4}} {
		w := tensor.Randn(tensor.NewRNG(1), shape...)
		saved := slices.Clone(w.Data)
		p := NewParam(w)
		if p.W != w {
			t.Errorf("shape %v: W is not the tensor given", shape)
		}
		if !slices.Equal(p.Grad.Shape, shape) || !p.Grad.IsContiguous() ||
			slices.ContainsFunc(p.Grad.Data, func(g float32) bool { return g != 0 }) {
			t.Errorf("shape %v: Grad is %v, want contiguous zeros of the shape of W", shape, p.Grad)
		}
		for i := range p.Grad.Data {
			p.Grad.Data[i] = 7
		}
		if !slices.Equal(w.Data, saved) {
			t.Errorf("shape %v: writing Grad changed W", shape)
		}
	}
}

func TestNewParamOfViewPanics(t *testing.T) {
	testutil.MustPanic(t, "NewParam of a transposed view", func() { NewParam(tensor.New(2, 3).Transpose(0, 1)) })
}

// TestZeroGrad: every entry of Grad becomes 0, in place, so a slice of
// Grad.Data taken before sees the zeros; W is left alone.
func TestZeroGrad(t *testing.T) {
	w := tensor.Randn(tensor.NewRNG(2), 2, 3)
	saved := slices.Clone(w.Data)
	p := NewParam(w)
	grad := p.Grad.Data
	for i := range grad {
		grad[i] = float32(i) - 2.5
	}
	p.ZeroGrad()
	if slices.ContainsFunc(grad, func(g float32) bool { return g != 0 }) {
		t.Errorf("after ZeroGrad the gradient is %v", grad)
	}
	if !slices.Equal(p.W.Data, saved) {
		t.Errorf("ZeroGrad changed W to %v", p.W.Data)
	}
}
