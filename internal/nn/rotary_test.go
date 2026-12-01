package nn

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// The decisions and derivations these tests cite are those of
// tasks/11-modern.md.

// u32 is float32's unit roundoff, 2⁻²⁴: half an ulp of 1, the most that one
// rounding to float32 moves a number, relative to it.
const u32 = 1.0 / (1 << 24)

// turnedByHand returns pair i of a head of dh numbers, (x0, x1), turned by
// derivation 3 at position p, by sign·p·θᵢ, in float64 from math.Cos and
// math.Sin.
func turnedByHand(x0, x1 float32, p, i, dh int, sign float64) (float64, float64) {
	phi := sign * float64(p) * math.Pow(RotaryBase, -float64(2*i)/float64(dh))
	c, s := math.Cos(phi), math.Sin(phi)
	return float64(x0)*c - float64(x1)*s, float64(x0)*s + float64(x1)*c
}

// TestRotaryByHand: at d_h = 4, θ₀ = 1 and θ₁ = 10000^(−1/2) = 0.01. At
// position 1, pair 0 of (1, 0) turns to (cos 1, sin 1) and pair 1 of (0, 1) to
// (−sin 0.01, cos 0.01), each the float32 nearest, to the bit; at position 2,
// by twice the angles. Backward turns them back by the opposite angles.
func TestRotaryByHand(t *testing.T) {
	r := NewRotary(4)
	if r.Dh() != 4 || !slices.Equal(r.theta, []float64{1, 0.01}) {
		t.Errorf("d_h = %d, θ = %v, want 4 and [1 0.01]", r.Dh(), r.theta)
	}
	f := func(x float64) float32 { return float32(x) }
	for _, tt := range []struct {
		p        int
		backward bool
		want     []float32
	}{
		{1, false, []float32{f(math.Cos(1)), f(math.Sin(1)), f(-math.Sin(0.01)), f(math.Cos(0.01))}},
		{2, false, []float32{f(math.Cos(2)), f(math.Sin(2)), f(-math.Sin(0.02)), f(math.Cos(0.02))}},
		{1, true, []float32{f(math.Cos(1)), f(-math.Sin(1)), f(math.Sin(0.01)), f(math.Cos(0.01))}},
	} {
		z := tensor.FromSlice([]float32{1, 0, 0, 1}, 1, 4)
		if tt.backward {
			r.Backward(z, 4, 1, tt.p)
		} else {
			r.Forward(z, 4, 1, tt.p)
		}
		if !testutil.SameBits(z.Data, tt.want) {
			t.Errorf("position %d, backward %t: %v, want %v", tt.p, tt.backward, z.Data, tt.want)
		}
	}
}

// TestRotaryWavelengths is derivation 3's: at d_h = 32, pair i has the
// wavelength λᵢ = 2π/θᵢ = 2π·10000^(2i/32), 6.3 positions for pair 0 and about
// 35,300 for pair 15, and λᵢ < 256 for pairs 0 to 6 alone: those turn at
// least once inside a window of 256, and pairs 7 to 15 less than once.
func TestRotaryWavelengths(t *testing.T) {
	r := NewRotary(32)
	var short []int
	for i, theta := range r.theta {
		if 2*math.Pi/theta < 256 {
			short = append(short, i)
		}
	}
	first, last := 2*math.Pi/r.theta[0], 2*math.Pi/r.theta[15]
	t.Logf("λ₀ = %.2f, λ₁₅ = %.0f; pairs with λ < 256: %v", first, last, short)
	if !(math.Abs(first-2*math.Pi) < 1e-12) || !(math.Abs(last-35_333) < 1) || !slices.Equal(short, []int{0, 1, 2, 3, 4, 5, 6}) {
		t.Errorf("λ₀ = %v, λ₁₅ = %v, pairs with λ < 256 %v; want 2π, 35,333 and 0 to 6", first, last, short)
	}
}

// rotaryInputs returns a Rotary of d_h = dh and z, b windows of t rows of
// width columns from N(0, 1), from seed.
func rotaryInputs(seed uint64, dh, b, t, width int) (*Rotary, *tensor.Tensor) {
	return NewRotary(dh), tensor.Randn(tensor.NewRNG(seed), b*t, width)
}

// TestRotaryIsDerivation: Forward and Backward against derivation 3 in
// float64, on 3 windows of 5 rows from n₀ = 7, two heads of 8 turned in rows
// of 24: every turned entry within half its ulp, plus 10⁻¹⁵·(|x₂ᵢ| + |x₂ᵢ₊₁|)
// for the table and the float64 products, at the position n₀ + k mod t of
// its row k, and the last 8 columns as they were, to the bit. Positions near
// 2²⁰ turn by the same rule.
func TestRotaryIsDerivation(t *testing.T) {
	const dh, b, n, width, cols = 8, 3, 5, 24, 16
	for _, n0 := range []int{0, 7, 1 << 20} {
		for _, sign := range []float64{1, -1} {
			r, x := rotaryInputs(uint64(n0)+1, dh, b, n, width)
			z := clone(x)
			if sign > 0 {
				r.Forward(z, cols, n, n0)
			} else {
				r.Backward(z, cols, n, n0)
			}
			var worst float64
			for k := range b * n {
				in, out := x.Data[k*width:(k+1)*width], z.Data[k*width:(k+1)*width]
				for j := 0; j < cols; j += 2 {
					i := (j % dh) / 2
					w0, w1 := turnedByHand(in[j], in[j+1], n0+k%n, i, dh, sign)
					slack := 1e-15 * (math.Abs(float64(in[j])) + math.Abs(float64(in[j+1])))
					for e, want := range []float64{w0, w1} {
						err := math.Abs(float64(out[j+e]) - want)
						worst = max(worst, err/(u32*math.Abs(want)+slack))
						if !(err <= u32*math.Abs(want)+slack) {
							t.Errorf("n₀ = %d, sign %v: row %d, column %d = %v, want %v", n0, sign, k, j+e, out[j+e], want)
						}
					}
				}
				if !testutil.SameBits(out[cols:], in[cols:]) {
					t.Errorf("n₀ = %d, sign %v: row %d changed past column %d", n0, sign, k, cols)
				}
			}
			t.Logf("n₀ = %d, sign %v: the largest error is %.2f of its bound", n0, sign, worst)
		}
	}
}

// TestRotaryKeepsNorms: a turn keeps each pair's norm, and Backward after
// Forward, or Forward after Backward, gives each pair back, up to rounding,
// at d_h = 32 over positions 0 to 1,023. One turn rounds each output once, so
// a pair's norm moves by at most u·|x| (u = 2⁻²⁴, derivation 3), and a turn
// and its reverse move each number by at most 2u·|x|; the tests hold both
// within 1.5 times that, for the table's rounding.
func TestRotaryKeepsNorms(t *testing.T) {
	const dh, n, width = 32, 1024, 64
	r, x := rotaryInputs(5, dh, 1, n, width)
	turned := clone(x)
	r.Forward(turned, width, n, 0)
	there, back := clone(turned), clone(x)
	r.Backward(there, width, n, 0)
	r.Backward(back, width, n, 0)
	r.Forward(back, width, n, 0)
	var normWorst, backWorst float64
	for j := 0; j < n*width; j += 2 {
		norm := math.Hypot(float64(x.Data[j]), float64(x.Data[j+1]))
		moved := math.Abs(math.Hypot(float64(turned.Data[j]), float64(turned.Data[j+1])) - norm)
		normWorst = max(normWorst, moved/(u32*norm))
		if !(moved <= 1.5*u32*norm) {
			t.Errorf("pair at %d: norm %v turned to %v", j, norm, math.Hypot(float64(turned.Data[j]), float64(turned.Data[j+1])))
		}
		for e := range 2 {
			for name, y := range map[string]*tensor.Tensor{"Backward(Forward(x))": there, "Forward(Backward(x))": back} {
				err := math.Abs(float64(y.Data[j+e]) - float64(x.Data[j+e]))
				backWorst = max(backWorst, err/(2*u32*norm))
				if !(err <= 3*u32*norm) {
					t.Errorf("%s at %d = %v, want %v", name, j+e, y.Data[j+e], x.Data[j+e])
				}
			}
		}
	}
	t.Logf("a pair's norm moved by at most %.2f·u·|x|, a turn and its reverse by %.2f·2u·|x|", normWorst, backWorst)
}

// norm returns the Euclidean norm of xs, in float64.
func norm(xs []float32) float64 {
	var s float64
	for _, x := range xs {
		s += float64(x) * float64(x)
	}
	return math.Sqrt(s)
}

// TestRotaryRelative is derivation 3's: the product of a query turned at m and
// a key turned at n depends on m and n only through n − m. So a query at
// m + s and a key at n + s give the score of (m, n), within the rounding of
// both turns: each output moves by at most u·|x| (TestRotaryKeepsNorms), so a
// score by at most 2u·|q|·|k|, and two scores by 4u·|q|·|k|; the test holds
// them within twice that. A distance of one more changes the score by far
// more, so the score does read the distance. d_h = 32, so pairs of every
// wavelength take part.
func TestRotaryRelative(t *testing.T) {
	const dh = 32
	r := NewRotary(dh)
	rng := tensor.NewRNG(3)
	at := func(v *tensor.Tensor, p int) []float32 {
		y := clone(v)
		r.Forward(y, dh, 1, p)
		return y.Data
	}
	score := func(m, n int, q, k *tensor.Tensor) float64 {
		var s float64
		qm, kn := at(q, m), at(k, n)
		for j, x := range qm {
			s += float64(x) * float64(kn[j])
		}
		return s
	}
	var worst float64
	for _, pair := range [][2]int{{0, 0}, {3, 0}, {0, 3}, {10, 4}, {255, 0}, {100, 200}} {
		q, k := tensor.Randn(rng, 1, dh), tensor.Randn(rng, 1, dh)
		norms := norm(q.Data) * norm(k.Data)
		m, n := pair[0], pair[1]
		want := score(m, n, q, k)
		if moved := math.Abs(score(m, n+1, q, k) - want); !(moved > 100*8*u32*norms) {
			t.Errorf("(m, n) = (%d, %d): a distance of one more moved the score by %v only", m, n, moved)
		}
		for _, s := range []int{1, 7, 256, 1000, 1 << 16} {
			err := math.Abs(score(m+s, n+s, q, k) - want)
			worst = max(worst, err/(4*u32*norms))
			if !(err <= 8*u32*norms) {
				t.Errorf("(m, n) = (%d, %d), shifted by %d: score %v, want %v", m, n, s, score(m+s, n+s, q, k), want)
			}
		}
	}
	t.Logf("a shift moved a score by at most %.2f of 4u·|q|·|k|", worst)
}

// TestRotaryGradCheck: the turn is linear in z, so the check holds at h = 1,
// as Linear's does (linearStep, linearTol): Backward of the probe r is the
// gradient of Σ r ⊙ Forward(z), over windows from n₀, a part of the columns
// turned, and heads down to one pair.
func TestRotaryGradCheck(t *testing.T) {
	for _, tt := range []struct{ dh, b, n, n0, width, cols int }{
		{4, 2, 3, 0, 12, 8},
		{2, 1, 5, 9, 6, 6},
		{8, 3, 1, 4, 8, 8},
		{32, 1, 4, 250, 64, 64},
	} {
		r, x := rotaryInputs(uint64(tt.dh+tt.n0), tt.dh, tt.b, tt.n, tt.width)
		probe := tensor.Randn(tensor.NewRNG(uint64(tt.width)), tt.b*tt.n, tt.width)
		f := func() float64 {
			z := clone(x)
			r.Forward(z, tt.cols, tt.n, tt.n0)
			return testutil.Probe(probe, z)
		}
		g := clone(probe)
		r.Backward(g, tt.cols, tt.n, tt.n0)
		err := testutil.GradCheck(f, x.Data, g.Data, linearStep)
		t.Logf("%+v: largest error %.1e", tt, err)
		if !(err <= linearTol) {
			t.Errorf("%+v: largest error %v, want ≤ %v", tt, err, linearTol)
		}
	}
}

// TestRotaryGradCheckCatchesBugs: two planted bugs of the gradient, a turn by
// the same angle in the place of the opposite one, and no turn at all, fail
// the check by far more than its tolerance.
func TestRotaryGradCheckCatchesBugs(t *testing.T) {
	const dh, b, n, n0, width = 4, 2, 4, 1, 8
	r, x := rotaryInputs(9, dh, b, n, width)
	probe := tensor.Randn(tensor.NewRNG(10), b*n, width)
	f := func() float64 {
		z := clone(x)
		r.Forward(z, width, n, n0)
		return testutil.Probe(probe, z)
	}
	for name, bug := range map[string]func(g *tensor.Tensor){
		"the same angle": func(g *tensor.Tensor) { r.Forward(g, width, n, n0) },
		"no turn":        func(*tensor.Tensor) {},
	} {
		g := clone(probe)
		bug(g)
		err := testutil.GradCheck(f, x.Data, g.Data, linearStep)
		t.Logf("%s: largest error %.2f", name, err)
		if !(err > 100*linearTol) {
			t.Errorf("%s: largest error %v, want > %v", name, err, 100*linearTol)
		}
	}
}

// TestRotaryPositionZero: at position 0 cos is 1 and sin is 0, so both passes
// give back every number that is not 0, to the bit, and a later position
// does not.
func TestRotaryPositionZero(t *testing.T) {
	r, x := rotaryInputs(11, 8, 4, 1, 16)
	for _, pass := range []func(*tensor.Tensor, int, int, int){r.Forward, r.Backward} {
		z := clone(x)
		pass(z, 16, 1, 0)
		if !testutil.SameBits(z.Data, x.Data) {
			t.Errorf("position 0 turned %v to %v", x.Data, z.Data)
		}
		pass(z, 16, 1, 1)
		if slices.Equal(z.Data, x.Data) {
			t.Error("position 1 left every number as it was")
		}
	}
}

// TestRotaryNonFinite: a NaN, +Inf or −Inf reaches its own pair only, at
// position 0 too, where its partner meets it as ∞·0: both numbers of its pair
// are NaN or infinite, and every other number has the bits of the same turn
// without it.
func TestRotaryNonFinite(t *testing.T) {
	const dh, n, width = 4, 3, 8
	for _, bad := range []float32{float32(math.NaN()), float32(math.Inf(1)), float32(math.Inf(-1))} {
		for _, at := range []int{0, 5, 2*width + 2, 3*width - 1} {
			r, x := rotaryInputs(12, dh, 1, n, width)
			want := clone(x)
			r.Forward(want, width, n, 0)
			x.Data[at] = bad
			r.Forward(x, width, n, 0)
			pair := at &^ 1
			for j, y := range x.Data {
				if j == pair || j == pair+1 {
					if !notFinite(y) {
						t.Errorf("%v at %d: its pair's %d = %v, want NaN or ±Inf", bad, at, j, y)
					}
				} else if math.Float32bits(y) != math.Float32bits(want.Data[j]) {
					t.Errorf("%v at %d: entry %d = %v, want %v", bad, at, j, y, want.Data[j])
				}
			}
		}
	}
}

// TestRotaryTable: the table grows to the positions a call uses and no
// further, and a result does not depend on the calls before it: a fresh
// Rotary, one that turned nearer positions first, and one that turned
// farther ones first give the same bits at n₀ = 300.
func TestRotaryTable(t *testing.T) {
	const dh, n, width = 8, 4, 16
	_, x := rotaryInputs(13, dh, 2, n, width)
	turn := func(r *Rotary) []float32 {
		z := clone(x)
		r.Forward(z, width, n, 300)
		return z.Data
	}
	fresh := NewRotary(dh)
	want := turn(fresh)
	if got := len(fresh.cos); got != 304*dh/2 || len(fresh.sin) != got {
		t.Errorf("after positions 300 … 303 the table holds %d entries, want %d", got, 304*dh/2)
	}
	for _, first := range []int{0, 1000} {
		r := NewRotary(dh)
		r.Forward(clone(x), width, n, first)
		if got := turn(r); !testutil.SameBits(got, want) {
			t.Errorf("after positions from %d: another turn at 300", first)
		}
	}
}

// TestRotaryTableIsForward: Table(n) holds n·d_h/2 entries of each, and they
// are what Forward turns by: at every position p < n, pair i of (1, 0) turns
// to the float32 of (cos, sin) at p·d_h/2 + i, and pair i of (0, 1) to that
// of (−sin, cos), to the bit. Table grows the table as a turn does, so a
// Table of fewer positions afterwards is a prefix of the same numbers, and
// Table(0) is empty.
func TestRotaryTableIsForward(t *testing.T) {
	const dh, n = 6, 9
	r := NewRotary(dh)
	cos, sin := r.Table(n)
	if len(cos) != n*dh/2 || len(sin) != n*dh/2 || cap(cos) != len(cos) || cap(sin) != len(sin) {
		t.Fatalf("Table(%d) holds %d and %d entries, capacities %d and %d, want %d each, capped", n, len(cos), len(sin), cap(cos), cap(sin), n*dh/2)
	}
	for k := range n {
		rows := tensor.New(2, dh) // two windows of t = 1 at position k: every pair (1, 0), then every pair (0, 1)
		for i := range dh / 2 {
			rows.Data[2*i], rows.Data[dh+2*i+1] = 1, 1
		}
		r.Forward(rows, dh, 1, k)
		for i := range dh / 2 {
			c, s := float32(cos[k*dh/2+i]), float32(sin[k*dh/2+i])
			got := [4]float32{rows.Data[2*i], rows.Data[2*i+1], rows.Data[dh+2*i], rows.Data[dh+2*i+1]}
			if want := [4]float32{c, s, -s, c}; got != want {
				t.Errorf("position %d, pair %d: (1, 0) and (0, 1) turn to %v, want the table's %v", k, i, got, want)
			}
		}
	}
	short, _ := r.Table(3)
	if !slices.Equal(short, cos[:3*dh/2]) {
		t.Errorf("Table(3) after Table(%d): %v, want its prefix %v", n, short, cos[:3*dh/2])
	}
	if c, s := r.Table(0); len(c) != 0 || len(s) != 0 {
		t.Errorf("Table(0) holds %d and %d entries", len(c), len(s))
	}
}

// TestRotaryBadInputPanics: NewRotary of an odd or too small d_h, and either
// pass of a z, cols, t or n₀ that does not fit, by the method's own message;
// and Table of fewer than 0 positions.
func TestRotaryBadInputPanics(t *testing.T) {
	testutil.MustPanicWith(t, "Table(−1)", "nn: Rotary.Table", func() { NewRotary(2).Table(-1) })
	for _, dh := range []int{-2, 0, 1, 3, 7} {
		testutil.MustPanicWith(t, fmt.Sprintf("NewRotary(%d)", dh), "nn: NewRotary", func() { NewRotary(dh) })
	}
	r := NewRotary(4)
	for _, tt := range []struct {
		name        string
		z           *tensor.Tensor
		cols, t, n0 int
	}{
		{"z not a matrix", tensor.New(12), 4, 1, 0},
		{"z a view", tensor.New(8, 6).Transpose(0, 1), 4, 1, 0},
		{"no rows", tensor.New(0, 8), 8, 1, 0},
		{"rows not a multiple of t", tensor.New(5, 8), 8, 2, 0},
		{"t = 0", tensor.New(4, 8), 8, 0, 0},
		{"cols = 0", tensor.New(4, 8), 0, 1, 0},
		{"cols not a multiple of d_h", tensor.New(4, 8), 6, 1, 0},
		{"cols past the columns", tensor.New(4, 8), 12, 1, 0},
		{"a negative n₀", tensor.New(4, 8), 8, 1, -1},
	} {
		testutil.MustPanicWith(t, "Forward: "+tt.name, "nn: Rotary.Forward", func() { r.Forward(tt.z, tt.cols, tt.t, tt.n0) })
		testutil.MustPanicWith(t, "Backward: "+tt.name, "nn: Rotary.Backward", func() { r.Backward(tt.z, tt.cols, tt.t, tt.n0) })
	}
}

// TestRotaryAllocates (D10 of tasks/08-tinystories.md): once its table holds
// the positions, a Forward and a Backward allocate no tensor: fewer bytes than
// z, at most as often as GELU's two passes on a tensor of z's size. One z runs
// on one goroutine, the other on every core, where the goroutines of the
// parallel loops allocate too. Each count is the least of three measurements
// (testutil.LeastAllocated).
func TestRotaryAllocates(t *testing.T) {
	for _, s := range []struct{ rows, cols int }{{37, 64}, {64, 512}} {
		r, z := rotaryInputs(14, 32, 1, s.rows, s.cols)
		var gelu GELU
		geluAllocs, _ := testutil.LeastAllocated(3, 10, func() {
			gelu.Forward(z)
			gelu.Backward(z)
		})
		allocs, bytes := testutil.LeastAllocated(3, 10, func() {
			r.Forward(z, s.cols, s.rows, 0)
			r.Backward(z, s.cols, s.rows, 0)
		})
		size := float64(4 * s.rows * s.cols)
		t.Logf("%d rows of %d: %.0f allocations, %.0f bytes a pass; GELU's %.0f allocations; z is %.0f bytes",
			s.rows, s.cols, allocs, bytes, geluAllocs, size)
		if allocs > geluAllocs || !(bytes < size) {
			t.Errorf("%d rows of %d: %.0f allocations, %.0f bytes a pass; want at most GELU's %.0f, under z's %.0f",
				s.rows, s.cols, allocs, bytes, geluAllocs, size)
		}
	}
}
