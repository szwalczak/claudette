package nn

import (
	"slices"
	"testing"

	"llm/internal/tensor"
	"llm/internal/testutil"
)

// probe is the probe loss of D8, f = Σᵢⱼ rᵢⱼ yᵢⱼ, summed in float64: its
// gradient with respect to y is r exactly, so a layer's Backward(r) is the
// gradient of f through the layer, and the only rounding in f is the layer's
// own. r and y have the same shape and are contiguous.
func probe(r, y *tensor.Tensor) float64 {
	var f float64
	for i, ri := range r.Data {
		f += float64(ri) * float64(y.Data[i])
	}
	return f
}

// ones returns a new tensor of the shape filled with 1.
func ones(shape ...int) *tensor.Tensor {
	t := tensor.New(shape...)
	for i := range t.Data {
		t.Data[i] = 1
	}
	return t
}

// asView returns a view of the matrix m that is not contiguous and holds m's
// numbers: a transposed copy of m, transposed back.
func asView(m *tensor.Tensor) *tensor.Tensor {
	return m.Transpose(0, 1).Contiguous().Transpose(0, 1)
}

// isZero reports whether every number of xs is 0.
func isZero(xs []float32) bool {
	return !slices.ContainsFunc(xs, func(x float32) bool { return x != 0 })
}

// checked is one tensor that a gradient check moves, x, and the analytic
// gradient that the check compares with, g.
type checked struct {
	name string
	x, g []float32
}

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
			!isZero(p.Grad.Data) {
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
	if !isZero(grad) {
		t.Errorf("after ZeroGrad the gradient is %v", grad)
	}
	if !slices.Equal(p.W.Data, saved) {
		t.Errorf("ZeroGrad changed W to %v", p.W.Data)
	}
}
