package nn

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// siluByBC holds SiLU(a) and SiLU′(a) at the gates of TestSwiGLUByHand, worked
// out with bc -l to 50 digits, as TestActivationValues has them: y = a/(1 +
// e^(−a)) and its central difference at the step 10⁻¹⁵.
var siluByBC = map[float32][2]float64{
	-3: {-0.14227761953270034264, -0.088104106015169617069},
	-1: {-0.26894142136999512075, 0.072329488128513268211},
	0:  {0, 0.5},
	1:  {0.73105857863000487925, 0.92767051187148673179},
	3:  {2.8577223804672996574, 1.0881041060151696171},
}

// TestSwiGLUByHand is derivation 2's layout, on two rows of h = 5: each row of
// x is its gates, then its values, and Y's entry j reads the gate and the
// value at j of its own row,
//
//	Y = SiLU(A) ⊙ B,   dX = [dY ⊙ B ⊙ SiLU′(A) | dY ⊙ SiLU(A)]
//
// against SiLU and SiLU′ from bc, to the bit. Every input is exact in float32,
// and the layer computes in float64 and rounds once (D5 of
// tasks/11-modern.md), so each entry is the float32 nearest to bc's product; a
// SiLU rounded to float32 before it meets b is a rounding too many.
func TestSwiGLUByHand(t *testing.T) {
	const h = 5
	gates := [][]float32{{-3, -1, 0, 1, 3}, {3, 1, 0, -1, -3}}
	values := [][]float32{{2, -0.5, 4, 1, -1}, {-1, 0.5, -4, 3, 0.25}}
	dys := [][]float32{{0.5, 2, -1, 1, 3}, {1, -2, 0.5, 0.25, 4}}
	x, dy := tensor.New(2, 2*h), tensor.New(2, h)
	for i := range 2 {
		copy(x.Data[2*i*h:], gates[i])
		copy(x.Data[(2*i+1)*h:], values[i])
		copy(dy.Data[i*h:], dys[i])
	}
	var a SwiGLU
	y := clone(a.Forward(x))
	dx := a.Backward(dy)
	if !slices.Equal(y.Shape, []int{2, h}) || !slices.Equal(dx.Shape, []int{2, 2 * h}) {
		t.Fatalf("Y of shape %v and dX of %v, want [2 %d] and [2 %d]", y.Shape, dx.Shape, h, 2*h)
	}
	for i := range 2 {
		for j, g := range gates[i] {
			s, b, d := siluByBC[g], float64(values[i][j]), float64(dys[i][j])
			got := [3]float32{y.Data[i*h+j], dx.Data[2*i*h+j], dx.Data[(2*i+1)*h+j]}
			want := [3]float64{s[0] * b, d * b * s[1], d * s[0]}
			for k, name := range []string{"y", "dA", "dB"} {
				if got[k] != float32(want[k]) {
					t.Errorf("row %d, column %d (a = %v, b = %v, dy = %v): %s = %v, want %v, %v rounded once", i, j, g, b, d, name, got[k], float32(want[k]), want[k])
				}
			}
		}
	}
}

// TestSwiGLUGradCheckCatchesBugs: three planted bugs fail the check by far more
// than its tolerance: SiLU′ as σ(a) alone, the derivative of the gate taken as
// if a·σ(a) were linear in a; dA without the value b, as if the gate were the
// whole activation; and the two halves of dX swapped.
func TestSwiGLUGradCheckCatchesBugs(t *testing.T) {
	x, r := namedActivation{k: 2}.inputs(3, 5, 4)
	var a SwiGLU
	a.Forward(x)
	dx := a.Backward(r)
	const h = 4
	sigmaOnly, noValue, swapped := clone(dx), clone(dx), clone(dx)
	for i := range 5 {
		for j := range h {
			k := 2*i*h + j // the gate's entry; k + h is the value's
			v, b, d := float64(x.Data[k]), float64(x.Data[k+h]), float64(r.Data[i*h+j])
			sigmaOnly.Data[k] = float32(d * b * sigmoid(v))
			noValue.Data[k] = float32(d * (sigmoid(v) * (1 + v*(1-sigmoid(v)))))
			swapped.Data[k], swapped.Data[k+h] = dx.Data[k+h], dx.Data[k]
		}
	}
	f := func() float64 { return testutil.Probe(r, a.Forward(x)) }
	for _, bug := range []struct {
		name string
		g    *tensor.Tensor
	}{
		{"SiLU′ as σ(a)", sigmaOnly},
		{"dA without b", noValue},
		{"the halves swapped", swapped},
	} {
		err := testutil.GradCheck(f, x.Data, bug.g.Data, testutil.GradStep32)
		t.Logf("%s: error %.2f", bug.name, err)
		if !(err > 100*testutil.GradTol32) {
			t.Errorf("%s: error %v, want far above the tolerance %v", bug.name, err, testutil.GradTol32)
		}
	}
}

// TestSwiGLUFinite: SiLU(a) and SiLU′(a) are finite for every finite a
// (derivation 2), through the layer at b = 1 and dY = 1, where Y is SiLU(a),
// dA SiLU′(a) and dB SiLU(a) again. The inputs are every float32 whose low 16
// bits are 0, 1, 0x8000 or 0xFFFF: every sign and exponent, the subnormals and
// ±MaxFloat32 among them. Y lies between 0 and a, so |Y| ≤ |a|, and dB has
// Y's bits; |dA| stays below SiLU′'s maximum, 1.0998 near a = 2.4.
func TestSwiGLUFinite(t *testing.T) {
	var as []float32
	for hi := range uint32(1 << 16) {
		for _, lo := range []uint32{0, 1, 0x8000, 0xFFFF} {
			if a := math.Float32frombits(hi<<16 | lo); !math.IsInf(float64(a), 0) && !math.IsNaN(float64(a)) {
				as = append(as, a)
			}
		}
	}
	x := tensor.New(len(as), 2)
	for i, a := range as {
		x.Data[2*i], x.Data[2*i+1] = a, 1
	}
	var l SwiGLU
	y := l.Forward(x)
	dx := l.Backward(ones(len(as), 1))
	var largest float32
	for i, a := range as {
		yi, dA, dB := y.Data[i], dx.Data[2*i], dx.Data[2*i+1]
		between := a >= 0 && yi >= 0 && yi <= a || a <= 0 && yi <= 0 && yi >= a
		finite := !math.IsInf(float64(dA), 0) && !math.IsNaN(float64(dA)) && math.Abs(float64(dA)) < 1.1
		if !between || !finite || math.Float32bits(dB) != math.Float32bits(yi) {
			t.Fatalf("a = %v (%#08x): Y = %v, dA = %v, dB = %v; want Y between 0 and a, |dA| < 1.1, dB = Y",
				a, math.Float32bits(a), yi, dA, dB)
		}
		largest = max(largest, dA)
	}
	t.Logf("%d finite inputs; the largest SiLU′ %.6f", len(as), largest)
}

// TestSwiGLUNonFinite: a NaN or an infinity reaches its own entry of Y and of
// dX alone, as Backward's contract says. A NaN value gives NaN in Y and dA; an
// infinite value times SiLU(1) gives an infinity of its sign, and its gate's
// dA too; dB does not read the value, so it keeps the bits of a row without
// them, as the other entries do. A NaN gate gives NaN everywhere in its
// column; a gate of +Inf gives Y = +Inf, dA = NaN and dB = +Inf, and one of
// −Inf NaN in all three, at b = 1 and dY = 1.
func TestSwiGLUNonFinite(t *testing.T) {
	inf, nan := float32(math.Inf(1)), float32(math.NaN())
	x := tensor.FromSlice([]float32{1, 1, 1, 0.5, nan, -inf, 2, 2}, 1, 8) // gates 1, 1, 1, 0.5; values NaN, −Inf, 2, 2
	clean := tensor.FromSlice([]float32{1, 1, 1, 0.5, 1, 1, 2, 2}, 1, 8)
	var l, ref SwiGLU
	y, dx := l.Forward(x), l.Backward(ones(1, 4))
	wantY, wantDX := ref.Forward(clean), ref.Backward(ones(1, 4))
	isNaN := func(v float32) bool { return math.IsNaN(float64(v)) }
	if !isNaN(y.Data[0]) || !isNaN(dx.Data[0]) || y.Data[1] != -inf || dx.Data[1] != -inf {
		t.Errorf("Y = %v, dX = %v: want NaN in the first column, −Inf in the second", y.Data, dx.Data)
	}
	if !slices.Equal(y.Data[2:], wantY.Data[2:]) || !slices.Equal(dx.Data[2:4], wantDX.Data[2:4]) || !slices.Equal(dx.Data[4:], wantDX.Data[4:]) {
		t.Errorf("Y = %v, dX = %v: the finite columns differ from %v and %v", y.Data, dx.Data, wantY.Data, wantDX.Data)
	}

	gates := tensor.FromSlice([]float32{nan, inf, -inf, 1, 1, 1}, 1, 6) // gates NaN, +Inf, −Inf; values 1
	y, dx = l.Forward(gates), l.Backward(ones(1, 3))
	same := func(got, want []float32) bool {
		return slices.EqualFunc(got, want, func(a, b float32) bool { return testutil.Same(float64(a), float64(b)) })
	}
	if wantY, wantDX := []float32{nan, inf, nan}, []float32{nan, nan, nan, nan, inf, nan}; !same(y.Data, wantY) || !same(dx.Data, wantDX) {
		t.Errorf("gates NaN, +Inf, −Inf: Y = %v, dX = %v, want %v and %v", y.Data, dx.Data, wantY, wantDX)
	}
}

// TestSwiGLUBadInputPanics: Forward of a tensor that is not a matrix of an
// even number of columns, by the layer's own message, and Backward of a dY of
// x's shape, which has Y's elements twice.
func TestSwiGLUBadInputPanics(t *testing.T) {
	var a SwiGLU
	for _, shape := range [][]int{{8}, {2, 2, 2}, {4, 3}, {}} {
		testutil.MustPanicWith(t, fmt.Sprintf("Forward of x %v", shape), "nn: SwiGLU.Forward", func() { a.Forward(tensor.New(shape...)) })
	}
	a.Forward(tensor.New(5, 4))
	testutil.MustPanicWith(t, "Backward of dy [5 4] after x [5 4]", "nn: SwiGLU.Backward", func() { a.Backward(tensor.New(5, 4)) })
	if y := a.Forward(tensor.New(3, 0)); !slices.Equal(y.Shape, []int{3, 0}) {
		t.Errorf("Forward of x [3 0]: Y of shape %v, want [3 0]", y.Shape)
	}
}

// TestSwiGLUAllocates (D10 of tasks/08-tinystories.md): after its first call,
// a Forward and a Backward allocate no tensor: fewer bytes than the batch's Y,
// at most as often as GELU's on the same x. One batch runs on one goroutine,
// the other on every core (b·h ≥ tensor.ParallelWork), where the goroutines of
// the parallel loops allocate too. Each count is the least of three
// measurements (testutil.LeastAllocated).
func TestSwiGLUAllocates(t *testing.T) {
	for _, s := range []struct{ b, h int }{{5, 6}, {64, 512}} {
		x, r := namedActivation{k: 2}.inputs(12, s.b, s.h)
		var swiglu SwiGLU
		var gelu GELU
		geluAllocs, _ := testutil.LeastAllocated(3, 10, func() {
			gelu.Forward(x)
			gelu.Backward(x)
		})
		allocs, bytes := testutil.LeastAllocated(3, 10, func() {
			swiglu.Forward(x)
			swiglu.Backward(r)
		})
		y := float64(4 * s.b * s.h)
		t.Logf("%d rows of 2·%d: %.0f allocations, %.0f bytes a pass; GELU's %.0f allocations; Y is %.0f bytes",
			s.b, s.h, allocs, bytes, geluAllocs, y)
		if allocs > geluAllocs || !(bytes < y) {
			t.Errorf("%d rows of 2·%d: %.0f allocations, %.0f bytes a pass; want at most GELU's %.0f, under Y's %.0f",
				s.b, s.h, allocs, bytes, geluAllocs, y)
		}
	}
}
