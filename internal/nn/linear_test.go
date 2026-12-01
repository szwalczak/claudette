package nn

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// The gradient check of a layer that is linear in each of its inputs and
// parameters (D8 and derivation 11): through the probe loss, f is linear in
// every number that GradCheck moves, so the central difference has no
// truncation error, and its error is the float32 rounding of the layer's
// outputs divided by the step. The step can then be as large as 1.
const (
	linearStep = 1.0
	linearTol  = 1e-5
)

// newTestLinear returns a layer with in inputs and out outputs whose W and b
// are drawn from N(0, 1), and a batch x of b rows and a probe r, all from
// seed.
func newTestLinear(seed uint64, b, in, out int) (l *Linear, x, r *tensor.Tensor) {
	rng := tensor.NewRNG(seed)
	l = NewLinear(in, out, 1, rng)
	copy(l.B.W.Data, tensor.Randn(rng, out).Data)
	return l, tensor.Randn(rng, b, in), tensor.Randn(rng, b, out)
}

// linearGrads runs a forward and a backward pass of l on x with dY = r, from
// zero gradients, and returns dX.
func linearGrads(l *Linear, x, r *tensor.Tensor) *tensor.Tensor {
	l.W.ZeroGrad()
	l.B.ZeroGrad()
	l.Forward(x)
	return l.Backward(r)
}

// linearChecks are the tensors of a gradient check of l on x: x with dx, and
// W and b with the gradients that Backward added.
func linearChecks(l *Linear, x, dx *tensor.Tensor) []checked {
	return []checked{{"x", x.Data, dx.Data}, {"W", l.W.W.Data, l.W.Grad.Data}, {"b", l.B.W.Data, l.B.Grad.Data}}
}

// TestLinearHandComputed: a 2×3 input through a 3×2 layer, worked out by hand
// (derivation 2). Every number is small and exact in float32.
//
//	X = | 1 2 3 |   W = | 1 −1 |   b = (0.5, −1)   dY = |  1 0 |
//	    |−1 0 2 |       | 0  2 |                        | −2 3 |
//	                    | 3  1 |
//
//	Y = X·W + b = | 10.5 5 |   dW = Xᵀ·dY = |  3 −3 |   db = (−1, 3)
//	              |  5.5 2 |                |  2  0 |
//	                                        | −1  6 |
//
//	dX = dY·Wᵀ = |  1 0  3 |
//	             | −5 6 −3 |
func TestLinearHandComputed(t *testing.T) {
	l := NewLinear(3, 2, 0, nil)
	copy(l.W.W.Data, []float32{1, -1, 0, 2, 3, 1})
	copy(l.B.W.Data, []float32{0.5, -1})
	x := tensor.FromSlice([]float32{1, 2, 3, -1, 0, 2}, 2, 3)
	dy := tensor.FromSlice([]float32{1, 0, -2, 3}, 2, 2)

	y := l.Forward(x)
	dx := l.Backward(dy)
	for _, c := range []struct {
		name      string
		got, want *tensor.Tensor
	}{
		{"Y", y, tensor.FromSlice([]float32{10.5, 5, 5.5, 2}, 2, 2)},
		{"dW", l.W.Grad, tensor.FromSlice([]float32{3, -3, 2, 0, -1, 6}, 3, 2)},
		{"db", l.B.Grad, tensor.FromSlice([]float32{-1, 3}, 2)},
		{"dX", dx, tensor.FromSlice([]float32{1, 0, 3, -5, 6, -3}, 2, 3)},
	} {
		if !slices.Equal(c.got.Shape, c.want.Shape) || !slices.Equal(c.got.Data, c.want.Data) {
			t.Errorf("%s = %v, want %v", c.name, c.got, c.want)
		}
	}
}

// TestNewLinear: W is in×out from N(0, std²), measured on 32,768 draws (the
// sample's standard deviation is within 1.5% of std; the standard error of a
// standard deviation is std/√(2n), 0.4%), b = 0, and both gradients are 0.
// With std = 0, W = 0 and nothing is drawn, so rng may be nil.
func TestNewLinear(t *testing.T) {
	const in, out = 128, 256
	l := NewLinear(in, out, 0.25, tensor.NewRNG(1))
	if !slices.Equal(l.W.W.Shape, []int{in, out}) || !slices.Equal(l.B.W.Shape, []int{out}) {
		t.Fatalf("W has shape %v and b %v, want [%d %d] and [%d]", l.W.W.Shape, l.B.W.Shape, in, out, out)
	}
	var sum, sq float64
	for _, w := range l.W.W.Data {
		sum += float64(w)
		sq += float64(w) * float64(w)
	}
	n := float64(in * out)
	mean := sum / n
	if std := math.Sqrt(sq/n - mean*mean); !(math.Abs(mean) <= 0.01 && math.Abs(std/0.25-1) <= 0.015) {
		t.Errorf("W has mean %.4f and standard deviation %.4f, want 0 and 0.25", mean, std)
	}
	for name, data := range map[string][]float32{"b": l.B.W.Data, "W.Grad": l.W.Grad.Data, "B.Grad": l.B.Grad.Data} {
		if !testutil.IsZero(data) {
			t.Errorf("%s is not all zeros", name)
		}
	}

	if zero := NewLinear(3, 2, 0, nil); !testutil.IsZero(zero.W.W.Data) {
		t.Errorf("std = 0 gives W = %v, want zeros", zero.W.W.Data)
	}
	if got, want := l.Params(), []*Param{l.W, l.B}; !slices.Equal(got, want) {
		t.Error("Params are not W and b")
	}
}

func TestNewLinearBadArgumentsPanic(t *testing.T) {
	rng := tensor.NewRNG(1)
	tests := []struct {
		in, out int
		std     float32
	}{
		{0, 2, 1}, {2, 0, 1}, {-1, 2, 1},
		{2, 2, -1}, {2, 2, float32(math.NaN())}, {2, 2, float32(math.Inf(1))},
	}
	for _, tt := range tests {
		testutil.MustPanic(t, fmt.Sprintf("NewLinear(%d, %d, %v)", tt.in, tt.out, tt.std), func() { NewLinear(tt.in, tt.out, tt.std, rng) })
	}
}

// TestLinearGradCheck checks dX, dW and db through the probe loss with the
// step 1 (D8), on a batch of 5 through a 4×3 layer.
func TestLinearGradCheck(t *testing.T) {
	l, x, r := newTestLinear(1, 5, 4, 3)
	dx := linearGrads(l, x, r)
	f := func() float64 { return testutil.Probe(r, l.Forward(x)) }
	for _, p := range linearChecks(l, x, dx) {
		err := testutil.GradCheck(f, p.x, p.g, linearStep)
		t.Logf("d%s: largest error %.1e", p.name, err)
		if !(err <= linearTol) {
			t.Errorf("d%s: largest error %v, want ≤ %v", p.name, err, linearTol)
		}
	}
}

// TestLinearGradCheckCatchesBugs: the planted bugs of step 3, on a square
// layer (4×4), where the wrong products have the right shapes: Xᵀ·dY replaced
// by dYᵀ·X, dY·Wᵀ replaced by dY·W, and the bias gradient left out. Each
// fails the check by far more than its tolerance.
func TestLinearGradCheckCatchesBugs(t *testing.T) {
	l, x, r := newTestLinear(2, 5, 4, 4)
	linearGrads(l, x, r)
	f := func() float64 { return testutil.Probe(r, l.Forward(x)) }
	for _, bug := range []checked{
		{"dYᵀ·X for Xᵀ·dY", l.W.W.Data, tensor.MatMul(r.Transpose(0, 1), x).Data},
		{"dY·W for dY·Wᵀ", x.Data, tensor.MatMul(r, l.W.W).Data},
		{"no bias gradient", l.B.W.Data, make([]float32, 4)},
	} {
		err := testutil.GradCheck(f, bug.x, bug.g, linearStep)
		t.Logf("%s: error %.2f", bug.name, err)
		if !(err > 100*linearTol) {
			t.Errorf("%s: error %v, want far above the tolerance %v", bug.name, err, linearTol)
		}
	}
}

// TestLinearGradientsAccumulate (D3): a second Backward adds the same
// gradients again, so W.Grad and B.Grad double, exactly (doubling a float32
// is exact), and dX is the same both times. Backward uses the input of the
// last Forward: after Forward(x₁) and Forward(x₂) it is the gradient of x₂.
func TestLinearGradientsAccumulate(t *testing.T) {
	l, x, r := newTestLinear(3, 5, 4, 3)
	dx := clone(linearGrads(l, x, r)) // the layer's own, until its next Backward
	once := slices.Concat(l.W.Grad.Data, l.B.Grad.Data)
	again := l.Backward(r)
	for i, g := range slices.Concat(l.W.Grad.Data, l.B.Grad.Data) {
		if g != 2*once[i] {
			t.Errorf("gradient %d is %v after two Backward calls, want 2·%v", i, g, once[i])
		}
	}
	if !slices.Equal(again.Data, dx.Data) {
		t.Errorf("the second Backward returns dX = %v, the first %v", again.Data, dx.Data)
	}

	other := tensor.Randn(tensor.NewRNG(4), 5, 4)
	l.W.ZeroGrad()
	l.B.ZeroGrad()
	l.Forward(other)
	l.Forward(x)
	l.Backward(r)
	if got := slices.Concat(l.W.Grad.Data, l.B.Grad.Data); !slices.Equal(got, once) {
		t.Errorf("after Forward(other), Forward(x): gradients %v, want those of x, %v", got, once)
	}
}

// TestLinearReadsViews: an x or a dY that is a view gives the Y, dX and
// gradients of its contiguous copy, bit for bit.
func TestLinearReadsViews(t *testing.T) {
	l, x, r := newTestLinear(5, 5, 4, 3)
	run := func(x, r *tensor.Tensor) []float32 {
		y := slices.Clone(l.Forward(x).Data) // the layer's own, until its next Forward
		dx := linearGrads(l, x, r).Data
		return slices.Concat(y, dx, l.W.Grad.Data, l.B.Grad.Data)
	}
	want := run(x, r)
	if got := run(asView(x), r); !slices.Equal(got, want) {
		t.Error("a view of x gives other results than its contiguous copy")
	}
	if got := run(x, asView(r)); !slices.Equal(got, want) {
		t.Error("a view of dY gives other results than its contiguous copy")
	}
}

// TestLinearBadInputPanics: bad shapes and a Backward before any Forward
// panic, and a dY of the wrong shape panics before any gradient is written
// (without the check, a dY one column too wide or too narrow adds part of its
// product into W.Grad first).
func TestLinearBadInputPanics(t *testing.T) {
	l := NewLinear(3, 2, 1, tensor.NewRNG(1))
	testutil.MustPanic(t, "Backward before Forward", func() { l.Backward(tensor.New(4, 2)) })
	for _, shape := range [][]int{{3}, {4, 2}, {4, 3, 1}} {
		testutil.MustPanic(t, fmt.Sprintf("Forward of x %v", shape), func() { l.Forward(tensor.New(shape...)) })
	}
	l.Forward(ones(4, 3))
	for _, shape := range [][]int{{2}, {5, 2}, {4, 1}, {4, 3}, {4, 2, 1}} {
		testutil.MustPanic(t, fmt.Sprintf("Backward of dy %v after a batch of 4", shape), func() { l.Backward(ones(shape...)) })
		if !testutil.IsZero(l.W.Grad.Data) || !testutil.IsZero(l.B.Grad.Data) {
			t.Errorf("Backward of dy %v wrote gradients before it panicked: %v, %v", shape, l.W.Grad.Data, l.B.Grad.Data)
			l.W.ZeroGrad()
			l.B.ZeroGrad()
		}
	}
}
