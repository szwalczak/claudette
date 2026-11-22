package tensor

import (
	"fmt"
	"math"
	"slices"
	"sync"
	"testing"
	"time"
)

// The tests of bf16 (D11 and derivation 7 of tasks/11-modern.md).

// uBF16 is bf16's unit roundoff, 2⁻⁸: half the spacing of its numbers
// relative to the lower end of their binade.
const uBF16 = 0x1p-8

// pow2 returns 2^q for −1022 ≤ q ≤ 1023, from its bits.
func pow2(q int) float64 { return math.Float64frombits(uint64(q+1023) << 52) }

// nearestBF16 is the reference rounding of D11's tests: the bf16 number
// nearest x, by distances in float64, a tie to the neighbor whose last bit of
// fraction is 0; NaN, ±Inf and ±0 are returned as they are. Its two neighbors
// come from the exponent of x, not from the bits of a float32: for
// |x| ∈ [2^e, 2^(e+1)) the spacing of bf16 numbers is ulp = 2^(e−7), or
// below 2⁻¹²⁶ the subnormal spacing 2⁻¹³³, and the neighbors are
//
//	lo = n·ulp,  hi = (n + 1)·ulp,   n = ⌊|x|/ulp⌋
//
// n is even exactly when lo's last bit of fraction is 0. Past the largest
// bf16, (2⁸ − 1)·2¹²⁰, hi is 2¹²⁸, which stands for +Inf, as IEEE 754 rounds
// as if the exponent were unbounded. x must be 0 or a normal float64, at least
// 2⁻¹⁰²² in magnitude, as every float32 and every sum of these tests is. Every
// step is exact: the scalings are by powers of two, and |x| − lo is below one
// ulp of a number of 53 bits.
func nearestBF16(x float64) float64 {
	a := math.Abs(x)
	if !(a < math.Inf(1)) || a == 0 { // NaN fails a < Inf
		return x
	}
	q := max(int(math.Float64bits(a)>>52)-1023-7, -133) // the spacing's exponent
	ulp := pow2(q)
	n := math.Floor(a * pow2(-q))
	r := n * ulp
	if d := a - r; d > ulp/2 || d == ulp/2 && int64(n)&1 == 1 {
		r += ulp
	}
	if r >= 0x1p128 {
		r = math.Inf(1)
	}
	return math.Copysign(r, x)
}

// TestNearestBF16 checks the reference itself on cases worked by hand, so that
// the exhaustive test compares ToBF16 with something known.
func TestNearestBF16(t *testing.T) {
	for _, tt := range []struct {
		name    string
		x, want float64
	}{
		{"one", 1, 1},
		{"the tie above 1, to even 1", 1 + 0x1p-8, 1},
		{"past the tie above 1", 1 + 0x1p-8 + 0x1p-30, 1 + 0x1p-7},
		{"the tie above 1 + 2⁻⁷, to even 1 + 2⁻⁶", 1 + 3*0x1p-8, 1 + 0x1p-6},
		{"below 2, to 2", 2 - 0x1p-9, 2},
		{"a negative tie", -(1 + 0x1p-8), -1},
		{"−0", math.Copysign(0, -1), math.Copysign(0, -1)},
		{"the largest bf16", 0x1.FEp127, 0x1.FEp127},
		{"below the tie past it", 0x1.FEp127 + 0x1p119 - 0x1p100, 0x1.FEp127},
		{"the tie past it, to Inf", 0x1.FEp127 + 0x1p119, math.Inf(1)},
		{"the largest float32, to Inf", math.MaxFloat32, math.Inf(1)},
		{"−the largest float32, to −Inf", -math.MaxFloat32, math.Inf(-1)},
		{"the smallest bf16, a subnormal", 0x1p-133, 0x1p-133},
		{"half of it, a tie, to even 0", 0x1p-134, 0},
		{"three halves of it, a tie, to even 2⁻¹³²", 3 * 0x1p-134, 0x1p-132},
		{"the smallest float32, to 0", 0x1p-149, 0},
		{"the largest float32 subnormal, up to the smallest normal", 0x1p-126 - 0x1p-149, 0x1p-126},
		{"Inf", math.Inf(1), math.Inf(1)},
	} {
		if got := nearestBF16(tt.x); math.Float64bits(got) != math.Float64bits(tt.want) {
			t.Errorf("%s: nearestBF16(%g) = %g, want %g", tt.name, tt.x, got, tt.want)
		}
	}
	if got := nearestBF16(math.NaN()); !math.IsNaN(got) {
		t.Errorf("nearestBF16(NaN) = %g, want NaN", got)
	}
}

// A pattern's verdict in forPatterns.
const (
	pass = iota // the pattern holds
	fail        // it does not
	skip        // the check does not apply to it
)

// forPatterns calls check on every 32-bit pattern, on all cores, one unit for
// each high half. Under -short it calls it on every 4,099th pattern, and on
// every pattern whose low half is 0x7FFF, 0x8000 or 0x8001: each tie of
// ToBF16 and the patterns next to it. It returns how many patterns it called
// check on, how many of them check skipped, and up to 10 of those it failed,
// ascending. check must not panic (ParallelFor).
func forPatterns(short bool, check func(p uint32) int) (n, skipped int64, bad []uint32) {
	var mu sync.Mutex
	ParallelFor(1<<16, func(h int) {
		var count, skips int64
		var wrong []uint32
		try := func(low uint32) {
			count++
			p := uint32(h)<<16 | low
			switch check(p) {
			case fail:
				if len(wrong) < 10 {
					wrong = append(wrong, p)
				}
			case skip:
				skips++
			}
		}
		if short {
			for _, low := range []uint32{0x7FFF, 0x8000, 0x8001} {
				try(low)
			}
			first := (4099 - (uint32(h)<<16)%4099) % 4099 // the first low of a multiple of 4,099
			for low := first; low < 1<<16; low += 4099 {
				if low < 0x7FFF || low > 0x8001 {
					try(low)
				}
			}
		} else {
			for low := range uint32(1 << 16) {
				try(low)
			}
		}
		mu.Lock()
		n, skipped = n+count, skipped+skips
		bad = append(bad, wrong...)
		mu.Unlock()
	})
	slices.Sort(bad)
	return n, skipped, bad[:min(len(bad), 10)]
}

// verdict returns pass if ok, and fail if not.
func verdict(ok bool) int {
	if ok {
		return pass
	}
	return fail
}

// TestToBF16AllPatterns is D11's test of rounding to nearest: ToBF16 of every
// float32 pattern against nearestBF16, the nearer of its two bf16 neighbors in
// float64, a tie to even, and Inf past the largest bf16. A NaN gives a quiet
// NaN of x's sign that keeps the high half of its payload, and so is never an
// infinity. RoundBF16 is ToBF16's bits followed by 16 zeros. All 2³²
// patterns take a few seconds on every core; under -short, every 4,099th and
// every tie with its neighbors.
func TestToBF16AllPatterns(t *testing.T) {
	start := time.Now()
	n, _, bad := forPatterns(testing.Short(), func(p uint32) int {
		x := math.Float32frombits(p)
		got := ToBF16(x)
		if math.Float32bits(RoundBF16(x)) != uint32(got)<<16 {
			return fail
		}
		if isNaNBits(p) { // p's high half made quiet: a NaN, since the quiet bit is set
			return verdict(got == BF16(p>>16)|bf16Quiet)
		}
		return verdict(math.Float64bits(float64(got.Float32())) == math.Float64bits(nearestBF16(float64(x))))
	})
	for _, p := range bad {
		x := math.Float32frombits(p)
		t.Errorf("ToBF16 of %#08x (%g) = %#04x (%g), want %g", p, x, uint16(ToBF16(x)), ToBF16(x).Float32(), nearestBF16(float64(x)))
	}
	t.Logf("%d patterns in %v", n, time.Since(start).Round(time.Millisecond))
}

// TestToBF16Cases: ToBF16 on the cases of derivation 7, each worked by hand,
// with the bits it gives.
func TestToBF16Cases(t *testing.T) {
	f := math.Float32frombits
	for _, tt := range []struct {
		name string
		x    float32
		want BF16
	}{
		{"1", 1, 0x3F80},
		{"the tie above 1, to even", 1 + 0x1p-8, 0x3F80},
		{"one bit past the tie", 1 + 0x1p-8 + 0x1p-23, 0x3F81},
		{"the tie above 1 + 2⁻⁷, to even", 1 + 3*0x1p-8, 0x3F82},
		{"a negative tie, to even", -(1 + 0x1p-8), 0xBF80},
		{"−0", float32(math.Copysign(0, -1)), 0x8000},
		{"the largest bf16", 0x1.FEp127, 0x7F7F},
		{"one bit below the tie past it", f(0x7F7F7FFF), 0x7F7F},
		{"the tie past it, to Inf", f(0x7F7F8000), 0x7F80},
		{"the largest float32, to Inf", math.MaxFloat32, 0x7F80},
		{"−the largest float32, to −Inf", -math.MaxFloat32, 0xFF80},
		{"Inf", float32(math.Inf(1)), 0x7F80},
		{"−Inf", float32(math.Inf(-1)), 0xFF80},
		{"the smallest float32, to 0", f(1), 0x0000},
		{"the smallest bf16 subnormal", 0x1p-133, 0x0001},
		{"the largest float32 subnormal, to the smallest normal", f(0x007FFFFF), 0x0080},
		{"a NaN whose payload is all low, quiet, not Inf", f(0x7F800001), 0x7FC0},
		{"a signalling NaN with a high payload, quiet", f(0x7F810000), 0x7FC1},
		{"a negative quiet NaN", f(0xFFC00000), 0xFFC0},
		{"a negative NaN whose payload is all low", f(0xFF800001), 0xFFC0},
	} {
		if got := ToBF16(tt.x); got != tt.want {
			t.Errorf("%s: ToBF16(%#08x) = %#04x, want %#04x", tt.name, math.Float32bits(tt.x), uint16(got), uint16(tt.want))
		}
	}
}

// TestBF16Float32: every one of the 2¹⁶ bf16 patterns widens to the float32
// of its bits followed by 16 zeros, and rounds back to itself, a NaN to itself
// made quiet. So RoundBF16 leaves a bf16 number as it is.
func TestBF16Float32(t *testing.T) {
	for i := range 1 << 16 {
		b := BF16(i)
		x := b.Float32()
		if math.Float32bits(x) != uint32(i)<<16 {
			t.Fatalf("BF16(%#04x).Float32() has bits %#08x, want %#08x", i, math.Float32bits(x), uint32(i)<<16)
		}
		want := b
		if isNaNBits(uint32(i) << 16) {
			want |= bf16Quiet
		}
		if got := ToBF16(x); got != want {
			t.Fatalf("ToBF16(BF16(%#04x).Float32()) = %#04x, want %#04x", i, uint16(got), uint16(want))
		}
	}
}

// TestStochasticBF16 is D11's exact test of stochastic rounding: for each x
// of a set, the 2¹⁶ values of r round |x| up to its upper bf16 neighbor for
// exactly low of them, where low is the low half of x's bits, and down to its
// lower neighbor for the rest. So the mean over r is x itself, which the test
// checks exactly: the 2¹⁶ numbers of 8 bits sum in float64 without rounding.
// The set holds normal numbers of every scale and sign, bf16 numbers (low = 0)
// and those one bit below the next (low = 0xFFFF), subnormals, zeros and the
// infinities. Past the largest bf16, rounding up gives Inf, and the mean is
// not checked. A NaN rounds to ToBF16's quiet NaN for every r.
func TestStochasticBF16(t *testing.T) {
	f := math.Float32frombits
	xs := []float32{1, -1, 1 + 0x1p-8, 0.1, -0.1, 3.14159, f(0x3F80FFFF), f(0xBF80FFFF), f(0x3F800001),
		f(0x00001234), f(0x8000FFFF), f(0x007FFFFF), 0, float32(math.Copysign(0, -1)),
		f(0x7F7F0001), f(0x7F7FFFFF), f(0xFF7F8000), float32(math.Inf(1)), float32(math.Inf(-1))}
	rng := NewRNG(1)
	for range 200 {
		xs = append(xs, float32(rng.Normal()*math.Pow(2, float64(rng.IntN(80)-40))))
	}
	for _, x := range xs {
		b := math.Float32bits(x)
		low := b & 0xFFFF
		down, up := f(b&^0xFFFF), f(b&^0xFFFF+0x10000) // the neighbors toward 0 and away from it
		var ups int
		var sum float64
		for r := range 1 << 16 {
			got := StochasticBF16(x, uint16(r))
			switch math.Float32bits(got) {
			case math.Float32bits(up):
				ups++
			case math.Float32bits(down):
			default:
				t.Fatalf("StochasticBF16(%#08x, %#04x) = %#08x, want %#08x or %#08x", b, r, math.Float32bits(got), math.Float32bits(down), math.Float32bits(up))
			}
			sum += float64(got)
		}
		if low == 0 {
			up = down // a bf16 number has one neighbor, itself
		}
		if ups != int(low) {
			t.Errorf("StochasticBF16(%#08x, r) rounds up for %d values of r, want %d", b, ups, low)
		}
		if mean := sum / (1 << 16); !math.IsInf(float64(up), 0) && mean != float64(x) {
			t.Errorf("StochasticBF16(%#08x, r) has the mean %g over r, want x = %g", b, mean, x)
		}
	}
	for _, p := range []uint32{0x7F800001, 0x7FC00000, 0xFF80FFFF, 0x7FBFFFFF} {
		x := f(p)
		for r := range 1 << 16 {
			if got := StochasticBF16(x, uint16(r)); math.Float32bits(got) != math.Float32bits(RoundBF16(x)) {
				t.Fatalf("StochasticBF16(%#08x, %#04x) = %#08x, want ToBF16's quiet NaN %#08x", p, r, math.Float32bits(got), math.Float32bits(RoundBF16(x)))
			}
		}
	}
}

// bf16Mix returns a contiguous tensor of the shape with normal numbers of
// several scales, and among them NaN, ±Inf, −0 and a tie, for the tests of
// RoundBF16Into.
func bf16Mix(seed uint64, shape ...int) *Tensor {
	x := Randn(NewRNG(seed), shape...)
	for i := range x.Data {
		x.Data[i] *= float32(math.Pow(2, float64(i%7-3)))
	}
	special := []float32{float32(math.NaN()), float32(math.Inf(1)), float32(math.Inf(-1)), float32(math.Copysign(0, -1)), 1 + 0x1p-8}
	for i, s := range special {
		if i < len(x.Data) {
			x.Data[len(x.Data)-1-i] = s
		}
	}
	return x
}

// rounded returns RoundBF16 of xs, one by one: what RoundBF16Into must give.
func rounded(xs []float32) []float32 {
	out := make([]float32, len(xs))
	for i, x := range xs {
		out[i] = RoundBF16(x)
	}
	return out
}

// sameBits reports whether a and b hold the same float32 bits, NaNs included.
func sameBits(a, b []float32) bool {
	return slices.EqualFunc(a, b, func(x, y float32) bool { return math.Float32bits(x) == math.Float32bits(y) })
}

// checkBits is checkTensor for data that may hold NaNs: got has the shape
// and holds the bits of want in Data.
func checkBits(t *testing.T, what string, got *Tensor, shape []int, want []float32) {
	t.Helper()
	if !slices.Equal(got.Shape, shape) || !sameBits(got.Data, want) {
		t.Errorf("%s: shape %v, data %v; want %v, %v", what, got.Shape, got.Data, shape, want)
	}
}

// TestRoundBF16Into: each entry is RoundBF16 of src's, in its shape, into a
// new tensor or into dst's memory, NaN-filled to show that every entry is
// written; from a view, in the view's row-major order, with src left as it
// was; in place of a contiguous src, which it returns; and the same bits on 1
// to 8 cores. Once dst holds the shape it allocates no tensor: at most once,
// the closure of its loop, as the elementwise ops do. In place of a view that
// is not contiguous, it panics.
func TestRoundBF16Into(t *testing.T) {
	src := bf16Mix(1, 3, 5)
	orig := slices.Clone(src.Data)
	checkBits(t, "into nil", RoundBF16Into(nil, src), []int{3, 5}, rounded(orig))
	if !sameBits(src.Data, orig) {
		t.Error("RoundBF16Into changed src")
	}

	buf := nanFilled(4, 5)
	data := buf.Data
	if got := RoundBF16Into(buf, src); got != buf || !sameMemory(got.Data, data) {
		t.Error("RoundBF16Into into a buffer that holds the shape did not reuse it")
	}
	checkBits(t, "into a buffer", buf, []int{3, 5}, rounded(orig))

	view := src.Transpose(0, 1)
	checkBits(t, "from a view", RoundBF16Into(nanFilled(5, 3), view), []int{5, 3}, rounded(view.Contiguous().Data))
	if !sameBits(src.Data, orig) {
		t.Error("RoundBF16Into of a view changed src")
	}

	in := FromSlice(slices.Clone(orig), 3, 5)
	if got := RoundBF16Into(in, in); got != in {
		t.Error("RoundBF16Into in place returned another tensor")
	}
	checkBits(t, "in place", in, []int{3, 5}, rounded(orig))

	big := bf16Mix(2, 3*Chunk+5)
	want := rounded(big.Data)
	atWorkers(t, func(t *testing.T, w int) {
		if got := RoundBF16Into(nil, big); !sameBits(got.Data, want) {
			t.Errorf("on %d workers, RoundBF16Into gave other bits than RoundBF16 one by one", w)
		}
	})
	out := RoundBF16Into(nil, src)
	if a := testing.AllocsPerRun(10, func() { RoundBF16Into(out, src) }); a > 1 {
		t.Errorf("RoundBF16Into into a buffer that holds the shape: %v allocations, want at most its loop's closure", a)
	}

	testPanics(t, []panicCase{
		{"in place of a transposed view", func() { RoundBF16Into(view, view) }},
	})
}

// TestBF16ProductExact is derivation 7's claim that a product of two bf16
// numbers is exact in float32: two significands of 8 bits multiply into at
// most 16, and float32 holds 24. It checks every pair of finite bf16 numbers
// (a, b), one pattern of 32 bits a·2¹⁶ + b each, whose exact product, taken in
// float64, lies in float32's normal range [2⁻¹²⁶, MaxFloat32]: their float32
// product is that number. Outside it, past float32's own range, the product
// overflows or loses bits as a subnormal, which the test counts. All 2³² pairs
// take a few seconds on every core; under -short, forPatterns' subset.
func TestBF16ProductExact(t *testing.T) {
	n, outside, bad := forPatterns(testing.Short(), func(p uint32) int {
		a, b := BF16(p>>16).Float32(), BF16(p).Float32()
		exact := float64(a) * float64(b) // at most 16 bits: exact in float64
		// NaN fails m ≤ MaxFloat32
		if m := math.Abs(exact); !(m <= math.MaxFloat32) || m != 0 && m < 0x1p-126 {
			return skip
		}
		return verdict(math.Float64bits(float64(a*b)) == math.Float64bits(exact))
	})
	for _, p := range bad {
		a, b := BF16(p>>16).Float32(), BF16(p).Float32()
		t.Errorf("%g · %g = %g in float32, want %g exactly", a, b, a*b, float64(a)*float64(b))
	}
	t.Logf("%d pairs: %d with a product in float32's normal range or 0, all exact; %d past it or not finite", n, n-outside, outside)
}

// gammaK is derivation 5 of tasks/10b-gpu.md: γ_k = k·u/(1 − k·u), the bound
// of a float32 sum of k products in any order, relative to Σ|aₖbₖ|, with
// u = 2⁻²⁴.
func gammaK(k int) float64 { ku := float64(k) * 0x1p-24; return ku / (1 - ku) }

// TestBF16Product: MatMul of operands rounded by RoundBF16Into, against two
// references in float64 (step 9 of tasks/11-modern.md):
//
//   - the same rounded numbers, Σ âₖb̂ₖ, within the float32 sum's own bound,
//     γ_k·Σ|âₖb̂ₖ| (derivation 5 of tasks/10b-gpu.md): the products are exact,
//     so the sum's roundings are all the error there is;
//   - the numbers before rounding, Σ aₖbₖ, within derivation 7's bound, which
//     adds the operands' rounding, (2u_b + u_b²)·Σ|aₖbₖ| + γ_k·Σ|âₖb̂ₖ|.
//
// The shapes take every path of the product: short and long k, NEON's or the
// Go kernel's, one core or all. It logs each bound's largest ratio of an
// error to it, how loose it is, and the operands' error against
// u_b·√Σ(aₖbₖ)², the size it has when the roundings of random signs cancel as
// √k (derivation 7).
func TestBF16Product(t *testing.T) {
	for _, s := range []struct{ m, k, n int }{{2, 16, 3}, {5, 256, 7}, {3, 4096, 4}, {64, 512, 48}} {
		rng := NewRNG(uint64(s.k))
		a, b := Randn(rng, s.m, s.k), Randn(rng, s.k, s.n)
		ar, br := RoundBF16Into(nil, a), RoundBF16Into(nil, b)
		c := MatMul(ar, br)
		g := gammaK(s.k)
		var worstSum, worstAll, cancel float64
		for i := range s.m {
			for j := range s.n {
				var sr, absR, sa, absA, sq float64
				for p := range s.k {
					pr := float64(ar.Data[i*s.k+p]) * float64(br.Data[p*s.n+j])
					pa := float64(a.Data[i*s.k+p]) * float64(b.Data[p*s.n+j])
					sr, absR, sa, absA, sq = sr+pr, absR+math.Abs(pr), sa+pa, absA+math.Abs(pa), sq+pa*pa
				}
				got := float64(c.Data[i*s.n+j])
				boundSum, boundAll := g*absR, (2*uBF16+uBF16*uBF16)*absA+g*absR
				if e := math.Abs(got - sr); !(e <= boundSum) {
					t.Errorf("%d×%d·%d×%d: C[%d,%d] = %g, %g from Σ âb̂ = %g, past γ_k·Σ|âb̂| = %g", s.m, s.k, s.k, s.n, i, j, got, e, sr, boundSum)
				} else {
					worstSum = max(worstSum, e/boundSum)
				}
				if e := math.Abs(got - sa); !(e <= boundAll) {
					t.Errorf("%d×%d·%d×%d: C[%d,%d] = %g, %g from Σ ab = %g, past derivation 7's %g", s.m, s.k, s.k, s.n, i, j, got, e, sa, boundAll)
				} else {
					worstAll = max(worstAll, e/boundAll)
				}
				cancel = max(cancel, math.Abs(sr-sa)/(uBF16*math.Sqrt(sq)))
			}
		}
		t.Logf("%d×%d·%d×%d: the largest error over its bound %.3g against the rounded operands, %.3g against those before rounding; the operands' error at most %.2f·u_b·√Σ(ab)²",
			s.m, s.k, s.k, s.n, worstSum, worstAll, cancel)
	}
}

// sumBF16 returns the sum of terms accumulated in bf16 from 0, in order, as
// derivation 7 has a bf16 adder: each add rounds the exact sum of the partial
// sum and the term once, to the nearest bf16 (nearestBF16), and the index of
// the last term that moved the partial sum, or −1 if none did. The sum in
// float64 of a bf16 number and a product of two bf16 numbers is exact while
// the two are within 2³⁶ of each other; a term smaller than that leaves a
// partial sum as it is, in float64 and in bf16 alike.
func sumBF16(terms []float64) (s float64, last int) {
	last = -1
	for i, x := range terms {
		if next := nearestBF16(s + x); next != s {
			s, last = next, i
		}
	}
	return s, last
}

// stallAt returns derivation 7's partial sum at which a bf16 sum of positive
// terms of at most m stops moving, 2⁸·2^⌈log₂ m⌉ =: P. At P the spacing is
// 2·P·2⁻⁸, so every term is at most half of it: one below rounds back to P,
// and one equal is a tie that stays at the even P. Below P a term moves the
// sum by at most one spacing, so it reaches P and does not pass it. The ratio
// P/m lies in [2⁸, 2⁹): 2⁸ for m a power of two, toward 2⁹ for m just past
// one, as where m lies in its binade decides.
func stallAt(m float64) float64 {
	frac, e := math.Frexp(m) // m = frac·2^e, frac ∈ [0.5, 1)
	if frac == 0.5 {
		e-- // m is a power of two, 2^(e−1)
	}
	return math.Ldexp(1, e+8)
}

// TestBF16SumStalls: a bf16 sum of one term t, added again and again from 0,
// stops at exactly stallAt(|t|), with t's sign, for every bf16 number t in
// [1, 2) and in two other binades, of both signs. The terms and the partial
// sums are bf16 numbers within 2¹⁰ of each other, so every sum is exact before
// it rounds. It logs the range of P/|t|, within [2⁸, 2⁹), and how many terms
// reach it, against P/|t|: a sum that rounds up counts fewer.
func TestBF16SumStalls(t *testing.T) {
	lo, hi := math.Inf(1), 0.0
	fewest, most := math.Inf(1), 0.0
	for _, scale := range []float64{0x1p-30, 1, 0x1p30} {
		for _, sign := range []float64{1, -1} {
			for j := range 128 {
				term := sign * scale * (1 + float64(j)/128)
				want := math.Copysign(stallAt(math.Abs(term)), term)
				s, steps := 0.0, 0
				for ; steps < 1<<12; steps++ {
					next := nearestBF16(s + term)
					if next == s {
						break
					}
					s = next
				}
				if s != want {
					t.Errorf("the bf16 sum of %g, again and again, stops at %g after %d terms, want %g", term, s, steps, want)
				}
				r := want / term
				lo, hi = min(lo, r), max(hi, r)
				fewest, most = min(fewest, float64(steps)/r), max(most, float64(steps)/r)
			}
		}
	}
	if lo < 0x1p8 || hi >= 0x1p9 {
		t.Errorf("P/|t| from %g to %g, want it in [2⁸, 2⁹)", lo, hi)
	}
	t.Logf("P/|t| from %g to %.1f; the terms that reach P, from %.3f to %.3f of P/|t|", lo, hi, fewest, most)
}

// TestBF16Sum is step 9's experiment (derivation 7): sums of k products of
// rounded operands, k = 16 to 4,096, accumulated in float32 and in bf16,
// against their exact sum in float64, 200 sums at each k for each of two kinds
// of terms:
//
//   - positive: â·b̂ with a, b uniform on [0, 1), a mean of 1/4;
//   - signed: â·b̂ with a, b standard normal, a mean of 0.
//
// It checks the float32 sum within γ_k·Σ|t| (derivation 5 of
// tasks/10b-gpu.md), the bf16 sum within k·u_b/(1 − k·u_b)·Σ|t| while k·u_b
// < 1, past which that bound says nothing, and that a positive bf16 sum never
// passes stallAt of its largest term. It logs the largest errors relative to
// Σ|t| and the bounds; for the positive sums, the bf16 sum over the exact one,
// the share of sums that stopped at stallAt, and where the partial sum last
// moved; for the signed sums, bf16's error against √Σt², the size of a sum of
// random signs. Skips under -short.
func TestBF16Sum(t *testing.T) {
	if testing.Short() {
		t.Skip("experiment; run without -short")
	}
	const sums = 200
	for i, kind := range []string{"positive", "signed"} {
		rng := NewRNG(uint64(i + 1))
		t.Logf("%s terms: k; the largest error / Σ|t| of float32's sum and γ_k, of bf16's and its bound", kind)
		for _, k := range []int{16, 64, 256, 1024, 4096} {
			var worst32, worst16, ratio, worstSize float64
			var stopped int
			lasts := make([]float64, 0, sums)
			for range sums {
				terms := make([]float64, k)
				var exact, abs, largest, sq float64
				var s32 float32
				for i := range terms {
					var a, b float32
					if kind == "positive" {
						a, b = float32(rng.Float64()), float32(rng.Float64())
					} else {
						a, b = float32(rng.Normal()), float32(rng.Normal())
					}
					p := RoundBF16(a) * RoundBF16(b) // exact (TestBF16ProductExact)
					terms[i] = float64(p)
					s32 += p
					exact, abs, largest = exact+float64(p), abs+math.Abs(float64(p)), max(largest, math.Abs(float64(p)))
					sq += float64(p) * float64(p)
				}
				s16, last := sumBF16(terms)
				e32, e16 := math.Abs(float64(s32)-exact)/abs, math.Abs(s16-exact)/abs
				if g := gammaK(k); !(e32 <= g) {
					t.Errorf("%s, k = %d: the float32 sum is %g of Σ|t| from the exact one, past γ_k = %g", kind, k, e32, g)
				}
				if ku := float64(k) * uBF16; ku < 1 && !(e16 <= ku/(1-ku)) {
					t.Errorf("%s, k = %d: the bf16 sum is %g of Σ|t| from the exact one, past k·u_b/(1 − k·u_b) = %g", kind, k, e16, ku/(1-ku))
				}
				worst32, worst16 = max(worst32, e32), max(worst16, e16)
				worstSize = max(worstSize, math.Abs(s16-exact)/math.Sqrt(sq))
				if kind == "positive" {
					p := stallAt(largest)
					if s16 > p {
						t.Errorf("k = %d: a positive bf16 sum reached %g, past derivation 7's %g", k, s16, p)
					}
					if s16 == p {
						stopped++
					}
					ratio += s16 / exact / sums
					lasts = append(lasts, float64(last+1))
				}
			}
			slices.Sort(lasts)
			bound := "none"
			if ku := float64(k) * uBF16; ku < 1 {
				bound = fmt.Sprintf("%.3g", ku/(1-ku))
			}
			line := fmt.Sprintf("  k %4d: float32 %.2g (γ_k %.2g); bf16 %.3g (bound %s)", k, worst32, gammaK(k), worst16, bound)
			if kind == "positive" {
				line += fmt.Sprintf("; bf16/exact %.3f; at P %3d of %d; last moved at term %.0f", ratio, stopped, sums, lasts[sums/2])
			} else {
				line += fmt.Sprintf("; bf16's largest error / √Σt² %.3f", worstSize)
			}
			t.Log(line)
		}
	}
}
