package nn

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// namedActivation is an activation layer, the name of its type, and k, the
// columns of its input for each column of its output: 1 for Tanh and GELU, of
// each element, and 2 for SwiGLU's gate and value.
type namedActivation struct {
	name string
	a    Activation
	k    int
}

// newActivations returns a new Tanh and a new GELU, the activations of each
// element.
func newActivations() []namedActivation {
	return []namedActivation{{"Tanh", &Tanh{}, 1}, {"GELU", &GELU{}, 1}}
}

// allActivations returns newActivations and a new SwiGLU (D5 of
// tasks/11-modern.md), for the tests that hold for any Activation.
func allActivations() []namedActivation {
	return append(newActivations(), namedActivation{"SwiGLU", &SwiGLU{}, 2})
}

// activationInputs returns b rows of m inputs from N(0, 2²), which reach
// tanh's saturation and the minima of GELU and SiLU, and a probe r from
// N(0, 1) of the same shape, both from seed.
func activationInputs(seed uint64, b, m int) (x, r *tensor.Tensor) {
	return namedActivation{k: 1}.inputs(seed, b, m)
}

// inputs is activationInputs for c: b rows of k·m inputs and a probe r of b
// rows of m, Y's shape. At k = 1 it draws activationInputs' numbers.
func (c namedActivation) inputs(seed uint64, b, m int) (x, r *tensor.Tensor) {
	rng := tensor.NewRNG(seed)
	return tensor.Randn(rng, b, c.k*m).Scale(2), tensor.Randn(rng, b, m)
}

// silu is SwiGLU at a value of 1, b = 1, which is SiLU itself, of each
// element, through the layer, so that SiLU joins the tests of Tanh and GELU
// that read y and dy/dx at each x. x of any shape goes in as one row
// [x | 1 … 1], and Backward returns the gate's half of dX, dY ⊙ SiLU′(x), in
// x's shape. Its results are views of the layer's.
type silu struct {
	l     SwiGLU
	shape []int
}

func (s *silu) Forward(x *tensor.Tensor) *tensor.Tensor {
	n := x.Size()
	row := tensor.New(1, 2*n)
	copy(row.Data, x.Contiguous().Data)
	for j := n; j < 2*n; j++ {
		row.Data[j] = 1
	}
	s.shape = slices.Clone(x.Shape)
	return tensor.FromSlice(s.l.Forward(row).Data, s.shape...)
}

func (s *silu) Backward(dy *tensor.Tensor) *tensor.Tensor {
	n := dy.Size()
	dx := s.l.Backward(tensor.FromSlice(dy.Contiguous().Data, 1, n))
	return tensor.FromSlice(dx.Data[:n], s.shape...)
}

// near reports whether got, made of float32 results, is within
// 2⁻²³·max(1, |want|) of the exact value want: the float32 rounding of a
// result computed in float64, with room for the rounding of an input it was
// computed from.
func near(got, want float64) bool {
	return math.Abs(got-want) <= 0x1p-23*max(1, math.Abs(want))
}

// TestActivationValues: y and dy/dx (the dX of Backward(1)) at a few points,
// against values worked out with bc -l to 50 digits, independently of this
// code: y from the formulas of derivation 4, with tanh(u) = (e^{2u} − 1)/(e^{2u}
// + 1) and π = 4·atan(1), and dy/dx as the central difference of y with the
// step 10⁻¹⁵, not from the formulas for the derivatives. SiLU, y = x/(1 + e^(−x))
// there, also at its minimum, −1 − W(1/e) to float32, where it is −W(1/e) with
// a slope of 0 (Lambert's W(1/e) = 0.27846… by Newton's method in bc).
func TestActivationValues(t *testing.T) {
	tests := []struct {
		name string
		a    Activation
		x    []float32
		y, d []float64
	}{
		{"Tanh", &Tanh{}, []float32{-3, -1, 0, 1, 3},
			[]float64{-0.99505475368673045133, -0.76159415595576488812, 0, 0.76159415595576488812, 0.99505475368673045133},
			[]float64{0.0098660371654401912732, 0.41997434161402606939, 1, 0.41997434161402606939, 0.0098660371654401912732}},
		{"GELU", &GELU{}, []float32{-3, -1, 0, 1, 3},
			[]float64{-0.0036373920817730188378, -0.15880800939172329522, 0, 0.84119199060827670478, 2.9963626079182269812},
			[]float64{-0.011584166630969726204, -0.082964083845782555140, 0.5, 1.0829640838457825551, 1.0115841666309697262}},
		{"SiLU", &silu{}, []float32{-3, -1, 0, 1, 3, -1.2784645427610738},
			[]float64{-0.14227761953270034264, -0.26894142136999512075, 0, 0.73105857863000487925, 2.8577223804672996574, -0.27846454276107379511},
			[]float64{-0.088104106015169617069, 0.072329488128513268211, 0.5, 0.92767051187148673179, 1.0881041060151696171, 0}},
	}
	for _, tt := range tests {
		y := tt.a.Forward(tensor.FromSlice(tt.x, len(tt.x)))
		d := tt.a.Backward(ones(len(tt.x)))
		for i, x := range tt.x {
			if !near(float64(y.Data[i]), tt.y[i]) || !near(float64(d.Data[i]), tt.d[i]) {
				t.Errorf("%s at %v: y = %v, dy/dx = %v; want %v, %v", tt.name, x, y.Data[i], d.Data[i], tt.y[i], tt.d[i])
			}
		}
	}
}

// TestActivationLimits: exact values where the formulas are exact in float32.
// tanh is 0 at 0 with slope 1, and ±1 with slope 0 far from it; GELU is 0 at
// 0 with slope ½, x with slope 1 for large x, and 0 with slope 0 for very
// negative x. So is SiLU, where σ is exactly 1, above 53·ln 2 ≈ 36.7, and
// exactly 0, below −709.8, where e^(−x) overflows. Up to the largest float32,
// nothing is NaN or infinite.
func TestActivationLimits(t *testing.T) {
	const big = math.MaxFloat32
	tests := []struct {
		name string
		a    Activation
		x    []float32
		y, d []float32
	}{
		{"Tanh", &Tanh{}, []float32{0, 10, 100, big, -10, -100, -big},
			[]float32{0, 1, 1, 1, -1, -1, -1}, []float32{1, 0, 0, 0, 0, 0, 0}},
		{"GELU", &GELU{}, []float32{0, 10, 100, big, -10, -100, -big},
			[]float32{0, 10, 100, big, 0, 0, 0}, []float32{0.5, 1, 1, 1, 0, 0, 0}},
		{"SiLU", &silu{}, []float32{0, 37, 100, big, -710, -1e30, -big},
			[]float32{0, 37, 100, big, 0, 0, 0}, []float32{0.5, 1, 1, 1, 0, 0, 0}},
	}
	for _, tt := range tests {
		y := tt.a.Forward(tensor.FromSlice(tt.x, len(tt.x)))
		d := tt.a.Backward(ones(len(tt.x)))
		if !slices.Equal(y.Data, tt.y) || !slices.Equal(d.Data, tt.d) {
			t.Errorf("%s of %v: y = %v, dy/dx = %v; want %v, %v", tt.name, tt.x, y.Data, d.Data, tt.y, tt.d)
		}
	}
}

// TestActivationNonFinite: the contracts for ±Inf and NaN. Tanh gives ±1 and
// NaN; GELU gives +Inf for +Inf, and NaN for −Inf, where ½·x·(1 + t) is −∞·0,
// and for NaN; so does SiLU, where x·σ(x) is −∞·0.
func TestActivationNonFinite(t *testing.T) {
	inf, nan := float32(math.Inf(1)), float32(math.NaN())
	x := tensor.FromSlice([]float32{inf, -inf, nan}, 3)
	for _, c := range []struct {
		name string
		a    Activation
		want []float32
	}{
		{"Tanh", &Tanh{}, []float32{1, -1, nan}},
		{"GELU", &GELU{}, []float32{inf, nan, nan}},
		{"SiLU", &silu{}, []float32{inf, nan, nan}},
	} {
		y := c.a.Forward(x)
		if !slices.EqualFunc(y.Data, c.want, func(a, b float32) bool { return a == b || math.IsNaN(float64(a)) && math.IsNaN(float64(b)) }) {
			t.Errorf("%s of %v = %v, want %v", c.name, x.Data, y.Data, c.want)
		}
	}
}

// TestActivationSymmetry, on 1,000 inputs from N(0, 2²): tanh is odd and its
// derivative even, bit for bit, since math.Tanh is odd; GELU has
// g(x) − g(−x) = x and g′(x) + g′(−x) = 1, because t is odd, and SiLU the same,
// because σ(x) + σ(−x) = 1, up to the float32 rounding of the two terms.
func TestActivationSymmetry(t *testing.T) {
	x, _ := activationInputs(1, 1, 1000)
	minus := x.Scale(-1)
	both := func(a Activation, x *tensor.Tensor) (y, d []float32) {
		return slices.Clone(a.Forward(x).Data), slices.Clone(a.Backward(ones(x.Shape...)).Data)
	}

	y, d := both(&Tanh{}, x)
	yMinus, dMinus := both(&Tanh{}, minus)
	for i, xi := range x.Data {
		if yMinus[i] != -y[i] || dMinus[i] != d[i] {
			t.Errorf("Tanh at ±%v: y = %v and %v, dy/dx = %v and %v", xi, y[i], yMinus[i], d[i], dMinus[i])
		}
	}

	for _, c := range []struct {
		name string
		a    Activation
	}{{"GELU", &GELU{}}, {"SiLU", &silu{}}} {
		y, d = both(c.a, x)
		yMinus, dMinus = both(c.a, minus)
		for i, xi := range x.Data {
			if !near(float64(y[i])-float64(yMinus[i]), float64(xi)) || !near(float64(d[i])+float64(dMinus[i]), 1) {
				t.Errorf("%s at ±%v: g(x) − g(−x) = %v, want x; g′(x) + g′(−x) = %v, want 1", c.name, xi, y[i]-yMinus[i], d[i]+dMinus[i])
			}
		}
	}
}

// TestGains (D3 and derivation 2 of tasks/05-deep.md): TanhGain and GELUGain
// are 1/√E[φ(u)²] for u ~ N(0, 1) to 10⁻⁴, the four decimals they are stored
// with. E[φ(u)²] is computed by testutil.NormalMean, Simpson's rule on
// [−12, 12]: φ(u)² grows no faster than u². GELU is written out here from its
// tanh form, not taken from the layer.
func TestGains(t *testing.T) {
	gelu := func(u float64) float64 {
		return 0.5 * u * (1 + math.Tanh(math.Sqrt(2/math.Pi)*(u+0.044715*u*u*u)))
	}
	for _, tt := range []struct {
		name string
		f    func(float64) float64
		gain float64
	}{{"tanh", math.Tanh, TanhGain}, {"gelu", gelu, GELUGain}} {
		e := testutil.NormalMean(func(u float64) float64 { y := tt.f(u); return y * y })
		g := 1 / math.Sqrt(e)
		t.Logf("%s: E[φ(u)²] = %.8f, 1/√E = %.6f, stored %v", tt.name, e, g, tt.gain)
		if !(math.Abs(g-tt.gain) <= 1e-4) {
			t.Errorf("%s: 1/√E[φ(u)²] = %v, the stored gain %v", tt.name, g, tt.gain)
		}
	}
}

// TestActivationGradCheck checks dX through the probe loss, with the step and
// the tolerance that TestActivationGradCheckStep measured (D8).
func TestActivationGradCheck(t *testing.T) {
	for _, c := range allActivations() {
		x, r := c.inputs(2, 5, 4)
		c.a.Forward(x)
		dx := c.a.Backward(r)
		f := func() float64 { return testutil.Probe(r, c.a.Forward(x)) }
		err := testutil.GradCheck(f, x.Data, dx.Data, testutil.GradStep32)
		t.Logf("%s: largest error %.1e", c.name, err)
		if !(err <= testutil.GradTol32) {
			t.Errorf("%s: largest error %v, want ≤ %v", c.name, err, testutil.GradTol32)
		}
	}
}

// TestActivationGradCheckCatchesBugs: the planted bugs of step 5, tanh's
// derivative as 1 − y instead of 1 − y² and GELU's without its second term,
// ½·(1 + t) alone, fail the check by far more than its tolerance.
func TestActivationGradCheckCatchesBugs(t *testing.T) {
	x, r := activationInputs(3, 5, 4)
	var tanh Tanh
	y := tanh.Forward(x)
	var gelu GELU
	gelu.Forward(x)
	oneMinusY, firstTerm := tensor.New(5, 4), tensor.New(5, 4)
	for i, ri := range r.Data {
		oneMinusY.Data[i] = ri * (1 - y.Data[i])
		firstTerm.Data[i] = ri * float32(0.5*(1+geluT(float64(x.Data[i]))))
	}
	for _, bug := range []struct {
		name string
		a    Activation
		g    *tensor.Tensor
	}{
		{"Tanh: 1 − y for 1 − y²", &tanh, oneMinusY},
		{"GELU: no second term", &gelu, firstTerm},
	} {
		f := func() float64 { return testutil.Probe(r, bug.a.Forward(x)) }
		err := testutil.GradCheck(f, x.Data, bug.g.Data, testutil.GradStep32)
		t.Logf("%s: error %.2f", bug.name, err)
		if !(err > 100*testutil.GradTol32) {
			t.Errorf("%s: error %v, want far above the tolerance %v", bug.name, err, testutil.GradTol32)
		}
	}
}

// TestActivationUsesLastForward (D3): after Forward(x₁) and Forward(x₂),
// Backward gives the dX of x₂; and Backward changes nothing it keeps, so a
// second call returns the same dX.
func TestActivationUsesLastForward(t *testing.T) {
	for i, c := range allActivations() {
		x1, r := c.inputs(4, 5, 4)
		x2, _ := c.inputs(5, 5, 4)
		fresh := allActivations()[i].a
		fresh.Forward(x2)
		want := fresh.Backward(r).Data

		c.a.Forward(x1)
		c.a.Forward(x2)
		if got := c.a.Backward(r).Data; !slices.Equal(got, want) {
			t.Errorf("%s: after Forward(x₁), Forward(x₂), dX = %v, want that of x₂, %v", c.name, got, want)
		}
		if got := c.a.Backward(r).Data; !slices.Equal(got, want) {
			t.Errorf("%s: a second Backward gives dX = %v, the first %v", c.name, got, want)
		}
	}
}

// TestActivationReadsViews: an x or a dY that is a view gives the Y and dX
// of its contiguous copy, bit for bit.
func TestActivationReadsViews(t *testing.T) {
	for _, c := range allActivations() {
		x, r := c.inputs(6, 5, 4)
		run := func(x, r *tensor.Tensor) []float32 {
			return slices.Concat(c.a.Forward(x).Data, c.a.Backward(r).Data)
		}
		want := run(x, r)
		if got := run(asView(x), r); !slices.Equal(got, want) {
			t.Errorf("%s: a view of x gives other results than its contiguous copy", c.name)
		}
		if got := run(x, asView(r)); !slices.Equal(got, want) {
			t.Errorf("%s: a view of dY gives other results than its contiguous copy", c.name)
		}
	}
}

// TestActivationShapes: the layers work on a tensor of any shape, element by
// element: Y and dX have the shape of x and the numbers of its flattened
// copy. A scalar and a tensor with no elements included.
func TestActivationShapes(t *testing.T) {
	for _, shape := range [][]int{{}, {7}, {2, 3, 4}, {0, 5}} {
		x := tensor.Randn(tensor.NewRNG(7), shape...)
		flat := tensor.FromSlice(x.Data, x.Size())
		for _, c := range newActivations() {
			y, dx := clone(c.a.Forward(x)), clone(c.a.Backward(x)) // the layer's own, until its next call
			yFlat, dxFlat := c.a.Forward(flat), c.a.Backward(flat)
			if !slices.Equal(y.Shape, shape) || !slices.Equal(dx.Shape, shape) ||
				!slices.Equal(y.Data, yFlat.Data) || !slices.Equal(dx.Data, dxFlat.Data) {
				t.Errorf("%s of shape %v: Y %v and dX %v, want the shape and the numbers of the flattened %v and %v",
					c.name, shape, y, dx, yFlat.Data, dxFlat.Data)
			}
		}
	}
}

// TestActivationBadInputPanics: Backward before any Forward, and a dY whose
// shape is not that of the last Forward's Y, even with as many elements.
func TestActivationBadInputPanics(t *testing.T) {
	for _, c := range allActivations() {
		m := 4 / c.k // Y's columns
		testutil.MustPanic(t, c.name+": Backward before Forward", func() { c.a.Backward(tensor.New(5, m)) })
		c.a.Forward(tensor.New(5, 4))
		for _, shape := range [][]int{{5 * m}, {m, 5}, {5, m, 1}, {5, m - 1}} {
			testutil.MustPanic(t, fmt.Sprintf("%s: Backward of dy %v after x [5 4]", c.name, shape), func() { c.a.Backward(tensor.New(shape...)) })
		}
	}
}
