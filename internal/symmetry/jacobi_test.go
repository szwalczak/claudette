package symmetry

import (
	"cmp"
	"fmt"
	"math"
	"slices"
	"testing"

	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// The tests of step 0's numerics (tasks/12c-symmetry.md): Jacobi within
// derivation 12's bounds, in the Frobenius norm, as step 0's Results fixed
// them before the tests ran, and Haar's orthogonal matrices. The
// orthogonality of Jacobi's accumulated turns is held to orthBound, 100·k·u
// and not 10·k·u: the bound fixed first was too tight (step 0's Results).

// orthBound is ‖VᵀV − I‖'s bound for Jacobi's V at size k: a turn errs by
// 3 to 6·u on its two columns, the k²/2 turns of each of about eight sweeps
// add in quadrature to 6 to 12·k·u, and VᵀV − I is about √2 times that: 8 to
// 17·k·u, measured 12 to 22·k·u at k = 64.
func orthBound(k int) float64 { return 100 * float64(k) * u }

// distance returns ‖a − b‖ in the Frobenius norm.
func distance(a, b []float64) float64 {
	var s float64
	for i := range a {
		s += (a[i] - b[i]) * (a[i] - b[i])
	}
	return math.Sqrt(s)
}

// diag returns the k×k matrix with d on its diagonal.
func diag(d []float64) []float64 {
	k := len(d)
	m := make([]float64, k*k)
	for i, x := range d {
		m[i*k+i] = x
	}
	return m
}

// orthogonality returns ‖QᵀQ − I‖ for the rows×cols matrix q.
func orthogonality(q []float64, rows, cols int) float64 {
	return distance(mul(transpose(q, rows, cols), q, cols, rows, cols), identity(cols))
}

// reconstruct returns U·diag(s)·Vᵀ for U r×n and V c×n.
func reconstruct(uu, s, v []float64, r, c, n int) []float64 {
	us := slices.Clone(uu)
	for i := range r {
		for j := range n {
			us[i*n+j] *= s[j]
		}
	}
	return mul(us, transpose(v, c, n), r, n, c)
}

// checkEigen holds Eigen's result for a to derivation 12's bounds: the
// reconstruction, the orthogonality (orthBound), vals ascending, and each
// eigenvalue within 10·k·u·‖a‖ of want (ascending), if want is not nil.
func checkEigen(t *testing.T, name string, a []float64, k int, want []float64) {
	t.Helper()
	vals, vecs := Eigen(a, k)
	bound := 10 * float64(k) * u
	scale := norm(a)
	if d := distance(a, mul(mul(vecs, diag(vals), k, k, k), transpose(vecs, k, k), k, k, k)); !(d <= bound*scale) {
		t.Errorf("%s: ‖A − VΛVᵀ‖ = %.3g, want ≤ 10·k·u·‖A‖ = %.3g", name, d, bound*scale)
	}
	if d := orthogonality(vecs, k, k); !(d <= orthBound(k)) {
		t.Errorf("%s: ‖VᵀV − I‖ = %.3g, want ≤ 100·k·u = %.3g", name, d, orthBound(k))
	}
	if !slices.IsSorted(vals) {
		t.Errorf("%s: eigenvalues %v, want ascending", name, vals)
	}
	for i := range want {
		if d := math.Abs(vals[i] - want[i]); !(d <= bound*scale) {
			t.Errorf("%s: eigenvalue %d is %v, want %v within %.3g", name, i, vals[i], want[i], bound*scale)
		}
	}
}

// TestEigenClosedForms: a diagonal matrix turns nothing, so its eigenvalues
// are its diagonal sorted, to the bit, and V a permutation, to the bit; a 2×2
// matrix [[a, b], [b, c]] has (a+c)/2 ∓ hypot((a−c)/2, b).
func TestEigenClosedForms(t *testing.T) {
	d := []float64{3, -1, 0, 2.5, -7}
	vals, vecs := Eigen(diag(d), len(d))
	want := []float64{-7, -1, 0, 2.5, 3}
	if !slices.Equal(vals, want) {
		t.Errorf("diagonal: eigenvalues %v, want %v to the bit", vals, want)
	}
	for j, x := range want {
		i := slices.Index(d, x)
		for r := range d {
			if e := vecs[r*len(d)+j]; (r == i && e != 1) || (r != i && e != 0) {
				t.Errorf("diagonal: V[%d][%d] = %v, want column %d to be e_%d", r, j, e, j, i)
			}
		}
	}
	for _, c := range []struct{ a, b, c float64 }{
		{2, 1, 2}, {1, 1e-8, 1}, {0, 1, 0}, {5, -3, -2}, {1, 1e-200, 2}, {1e300, 1e300, -1e300}, {-4, 2, 7},
	} {
		m, r := (c.a+c.c)/2, math.Hypot((c.a-c.c)/2, c.b)
		checkEigen(t, fmt.Sprintf("[[%v, %v], [%v, %v]]", c.a, c.b, c.b, c.c), []float64{c.a, c.b, c.b, c.c}, 2, []float64{m - r, m + r})
	}
}

// planted returns Q·diag(l)·Qᵀ for Q Haar from rng, made symmetric to the bit
// by averaging it with its transpose.
func planted(rng *tensor.RNG, l []float64) []float64 {
	k := len(l)
	q := Haar(rng, k)
	a := mul(mul(q, diag(l), k, k, k), transpose(q, k, k), k, k, k)
	for i := range k {
		for j := i + 1; j < k; j++ {
			s := (a[i*k+j] + a[j*k+i]) / 2
			a[i*k+j], a[j*k+i] = s, s
		}
	}
	return a
}

// spectra returns the planted spectra of the tests at size k, each sorted:
// distinct normal draws, two values repeated, half zeros (a positive
// semidefinite P of a pair with dead directions), and a spread of six decades.
func spectra(rng *tensor.RNG, k int) map[string][]float64 {
	distinct, repeated, zeros, spread := make([]float64, k), make([]float64, k), make([]float64, k), make([]float64, k)
	for i := range k {
		distinct[i] = rng.Normal()
		repeated[i] = float64(1 + 2*(i%2))
		if i%2 == 1 {
			zeros[i] = 1 + rng.Float64()
		}
		spread[i] = math.Pow(10, -6*float64(i)/float64(max(k-1, 1)))
	}
	out := map[string][]float64{"distinct": distinct, "repeated": repeated, "zeros": zeros, "spread": spread}
	for _, s := range out {
		slices.Sort(s)
	}
	return out
}

// TestEigenPlanted (derivation 12): Q·Λ·Qᵀ with a planted spectrum, at
// k = 2, 8, 32 and 64, within the bounds.
func TestEigenPlanted(t *testing.T) {
	rng := tensor.NewRNG(1)
	for _, k := range []int{2, 8, 32, 64} {
		ss := spectra(rng, k)
		for _, name := range []string{"distinct", "repeated", "zeros", "spread"} {
			checkEigen(t, fmt.Sprintf("k = %d, %s", k, name), planted(rng, ss[name]), k, ss[name])
		}
	}
}

// TestEigenEdges: the zero matrix turns nothing (eigenvalues 0, V = I), a 1×1
// matrix is its own eigenvalue, and the input is left as it was.
func TestEigenEdges(t *testing.T) {
	vals, vecs := Eigen(make([]float64, 9), 3)
	if !slices.Equal(vals, []float64{0, 0, 0}) || !slices.Equal(vecs, identity(3)) {
		t.Errorf("zero matrix: %v and %v, want zeros and I", vals, vecs)
	}
	if vals, vecs := Eigen([]float64{-2.5}, 1); vals[0] != -2.5 || vecs[0] != 1 {
		t.Errorf("1×1: %v and %v, want −2.5 and 1", vals, vecs)
	}
	a := planted(tensor.NewRNG(2), []float64{1, 2, 3, 4})
	before := slices.Clone(a)
	Eigen(a, 4)
	if !slices.Equal(a, before) {
		t.Error("Eigen changed its input")
	}
}

// TestEigenPanics: a shape that does not fit, an asymmetric or non-finite
// matrix.
func TestEigenPanics(t *testing.T) {
	testutil.MustPanicWith(t, "k = 0", "symmetry: Eigen: 0 numbers for k = 0", func() { Eigen(nil, 0) })
	testutil.MustPanicWith(t, "short", "symmetry: Eigen: 3 numbers for k = 2", func() { Eigen([]float64{1, 2, 3}, 2) })
	testutil.MustPanicWith(t, "asymmetric", "symmetry: Eigen: a[0][1] = 2", func() { Eigen([]float64{1, 2, 3, 4}, 2) })
	testutil.MustPanicWith(t, "NaN", "symmetry: Eigen: a[1][1] = NaN", func() { Eigen([]float64{1, 0, 0, math.NaN()}, 2) })
	testutil.MustPanicWith(t, "Inf", "symmetry: Eigen: a[0][0] = +Inf", func() { Eigen([]float64{math.Inf(1), 0, 0, 1}, 2) })
	testutil.MustPanicWith(t, "−Inf", "symmetry: Eigen: a[0][0] = -Inf", func() { Eigen([]float64{math.Inf(-1), 0, 0, 1}, 2) })
}

// checkSVD holds SVD's result for a (r×c) to derivation 12's bounds at
// k = max(r, c): the reconstruction, U's and V's orthonormal columns
// (orthBound), s
// descending and ≥ 0, and each singular value within 10·k·u·‖a‖ of want
// (descending), if want is not nil.
func checkSVD(t *testing.T, name string, a []float64, r, c int, want []float64) {
	t.Helper()
	uu, s, v := SVD(a, r, c)
	n := min(r, c)
	if len(uu) != r*n || len(s) != n || len(v) != c*n {
		t.Fatalf("%s: U, s and V of %d, %d and %d numbers, want %d, %d and %d", name, len(uu), len(s), len(v), r*n, n, c*n)
	}
	bound := 10 * float64(max(r, c)) * u
	scale := norm(a)
	if d := distance(a, reconstruct(uu, s, v, r, c, n)); !(d <= bound*scale) {
		t.Errorf("%s: ‖A − USVᵀ‖ = %.3g, want ≤ %.3g", name, d, bound*scale)
	}
	if d := orthogonality(uu, r, n); !(d <= orthBound(max(r, c))) {
		t.Errorf("%s: ‖UᵀU − I‖ = %.3g, want ≤ %.3g", name, d, orthBound(max(r, c)))
	}
	if d := orthogonality(v, c, n); !(d <= orthBound(max(r, c))) {
		t.Errorf("%s: ‖VᵀV − I‖ = %.3g, want ≤ %.3g", name, d, orthBound(max(r, c)))
	}
	if !slices.IsSortedFunc(s, func(x, y float64) int { return -cmp.Compare(x, y) }) || s[n-1] < 0 {
		t.Errorf("%s: singular values %v, want descending and ≥ 0", name, s)
	}
	for i := range want {
		if d := math.Abs(s[i] - want[i]); !(d <= bound*scale) {
			t.Errorf("%s: singular value %d is %v, want %v within %.3g", name, i, s[i], want[i], bound*scale)
		}
	}
}

// TestSVDPlanted (derivation 12): U₀·diag(s)·V₀ᵀ with U₀ and V₀ the first
// columns of Haar matrices, square, tall and wide, with distinct, repeated
// and zero singular values.
func TestSVDPlanted(t *testing.T) {
	rng := tensor.NewRNG(3)
	for _, sh := range [][2]int{{1, 1}, {1, 5}, {5, 1}, {2, 2}, {8, 8}, {32, 32}, {64, 64}, {40, 8}, {8, 40}} {
		r, c := sh[0], sh[1]
		n := min(r, c)
		ss := spectra(rng, n)
		for _, name := range []string{"distinct", "repeated", "zeros", "spread"} {
			s := slices.Clone(ss[name])
			for i := range s {
				s[i] = math.Abs(s[i])
			}
			slices.SortFunc(s, func(x, y float64) int { return -cmp.Compare(x, y) })
			u0, v0 := Haar(rng, r), Haar(rng, c)
			a := reconstruct(firstColumns(u0, r, n), s, firstColumns(v0, c, n), r, c, n)
			checkSVD(t, fmt.Sprintf("%d×%d, %s", r, c, name), a, r, c, s)
		}
	}
}

// TestSVDClosedForms: a diagonal matrix turns nothing, so its singular
// values are |d| sorted, to the bit; a 2×2 [[a, b], [0, c]] has σ₁σ₂ = |ac|
// and σ₁² + σ₂² = a² + b² + c², each within 2·10·k·u·‖A‖² (Weyl's error on
// each σ, times the other).
func TestSVDClosedForms(t *testing.T) {
	d := []float64{3, -1, 0, 2.5, -7}
	want := []float64{7, 3, 2.5, 1, 0}
	if _, s, _ := SVD(diag(d), 5, 5); !slices.Equal(s, want) {
		t.Errorf("diagonal: singular values %v, want %v to the bit", s, want)
	}
	checkSVD(t, "diagonal", diag(d), 5, 5, want)
	for _, c := range []struct{ a, b, c float64 }{{1, 2, 3}, {4, 0, 1}, {0, 1, 0}, {1e-8, 1, 1}, {-2, 5, 0.5}} {
		a := []float64{c.a, c.b, 0, c.c}
		name := fmt.Sprintf("[[%v, %v], [0, %v]]", c.a, c.b, c.c)
		checkSVD(t, name, a, 2, 2, nil)
		_, s, _ := SVD(a, 2, 2)
		sq := c.a*c.a + c.b*c.b + c.c*c.c
		tol := 2 * 10 * 2 * u * sq
		if d := math.Abs(s[0]*s[1] - math.Abs(c.a*c.c)); !(d <= tol) {
			t.Errorf("%s: σ₁σ₂ = %v, want |ac| = %v within %.3g", name, s[0]*s[1], math.Abs(c.a*c.c), tol)
		}
		if d := math.Abs(s[0]*s[0] + s[1]*s[1] - sq); !(d <= tol) {
			t.Errorf("%s: σ₁² + σ₂² = %v, want %v within %.3g", name, s[0]*s[0]+s[1]*s[1], sq, tol)
		}
	}
}

// TestSVDRoundingCycle: the 2×2 cores of step 3's toy on which SVD turned
// forever: the first with only its first rule, γ flipping between
// ±1.73·u·√(αβ) by sines of ±1.3·10⁻¹⁶; the other twelve, from twelve of the
// 20 long runs at η = 0.1, past dgesvj's second rule too, γ between 2.19·u and
// 2.46·u. Then a million cores like the toy's, on about 16 of which that rule
// cycles, and 200,000 Gaussian matrices of two rows or two columns: each
// within checkSVD's bounds and without a panic.
func TestSVDRoundingCycle(t *testing.T) {
	for i, bits := range [][4]uint64{
		{0x3ff753955362c6e3, 0xbfde40ae240f2a2e, 0xbfdff6ed1f5ce173, 0x3ff8a5e575b21608},
		{0x3ff1792bf9c4163c, 0xbfd830429a770840, 0xbfd5a1b3d72558a6, 0x3ff1eb647b50a077},
		{0x3ff1933d4223c562, 0xbfde22d3a683ca6f, 0xbfd48966d68f1065, 0x3ff26666245665e5},
		{0x3ff22676869102d2, 0x3fd76c7a41712366, 0x3fdb60f8fe990fc8, 0x3ff22e9caf00f47b},
		{0x3ff2f5e6ad1329a4, 0x3fd67e2871f82fb4, 0x3fd41452878100e6, 0x3ff22077d88ec66f},
		{0x3ff258e71df6b3f4, 0x3fe082ad526a344f, 0x3fcc6c41ea1888a0, 0x3ff316f9d26e73ba},
		{0x3ff2f0af2188d56c, 0xbfcc49362147652c, 0xbfe072b44cf9fec6, 0x3ff0b93c1571b972},
		{0x3ff2029af8bf25d7, 0xbfdfb1ece6d0974e, 0xbfd05cae68742d7d, 0x3ff35943d7fe3331},
		{0x3ff2690a31d44819, 0x3fd98e37099a9db5, 0x3fd6f4a46cb7b2c6, 0x3ff28905a326d1d9},
		{0x3ff3ad9f13247595, 0x3fcb034eb2e29ef3, 0x3fdf32d68b7c1485, 0x3ff1047a0bcd0a07},
		{0x3ff1dd844240acf7, 0x3fdd23805470ef05, 0x3fd1e209b29261da, 0x3ff2ef1c13eb3065},
		{0x3ff2fef84621bd85, 0x3fd63746d6493f5a, 0x3fdb68f0ee40a022, 0x3ff38a86e6d63419},
		{0x3ff224fd3c2ee4fb, 0x3fdd465120ca79fb, 0x3fd1e98618d1a246, 0x3ff3b03098118964},
	} {
		core := make([]float64, 4)
		for j, b := range bits {
			core[j] = math.Float64frombits(b)
		}
		checkSVD(t, fmt.Sprintf("the toy's core %d", i), core, 2, 2, nil)
	}
	rng := tensor.NewRNG(9)
	for i := range 1000000 {
		z := gaussian(rng, 4, 1)
		core := []float64{1.1 + 0.15*z[0], 0.35 * z[1], 0.35 * z[2], 1.1 + 0.15*z[3]}
		checkSVD(t, fmt.Sprintf("a core like the toy's, %d", i), core, 2, 2, nil)
		if t.Failed() {
			return
		}
	}
	for i := range 200000 {
		r, c := 2, 2+i%3
		if i%2 == 1 {
			r, c = c, r
		}
		checkSVD(t, fmt.Sprintf("Gaussian %d, %d×%d", i, r, c), gaussian(rng, r*c, 1), r, c, nil)
		if t.Failed() {
			return
		}
	}
}

// firstColumns returns the first n columns of the rows×cols matrix q.
func firstColumns(q []float64, rows, n int) []float64 {
	cols := len(q) / rows
	out := make([]float64, rows*n)
	for i := range rows {
		copy(out[i*n:(i+1)*n], q[i*cols:i*cols+n])
	}
	return out
}

// TestSVDZeros: a column of exactly 0 gives a singular value of exactly 0,
// and U's column for it is completed so that U stays orthonormal; the zero
// matrix gives zeros, an orthonormal U and V = I. The input is left alone.
func TestSVDZeros(t *testing.T) {
	a := []float64{
		1, 0, 2,
		3, 0, -1,
		0, 0, 4,
		2, 0, 1,
	}
	before := slices.Clone(a)
	checkSVD(t, "zero column", a, 4, 3, nil)
	if _, s, _ := SVD(a, 4, 3); s[2] != 0 {
		t.Errorf("zero column: singular values %v, want the last 0 exactly", s)
	}
	if !slices.Equal(a, before) {
		t.Error("SVD changed its input")
	}
	checkSVD(t, "zero matrix", make([]float64, 12), 4, 3, []float64{0, 0, 0})
	checkSVD(t, "zero matrix, wide", make([]float64, 12), 3, 4, []float64{0, 0, 0})
}

// TestSVDPanics: a shape that does not fit, a non-finite entry.
func TestSVDPanics(t *testing.T) {
	testutil.MustPanicWith(t, "r = 0", "symmetry: SVD: 0 numbers for 0×2", func() { SVD(nil, 0, 2) })
	testutil.MustPanicWith(t, "c = 0", "symmetry: SVD: 0 numbers for 2×0", func() { SVD(nil, 2, 0) })
	testutil.MustPanicWith(t, "−Inf", "symmetry: SVD: a[0] = -Inf", func() { SVD([]float64{math.Inf(-1), 1}, 1, 2) })
	testutil.MustPanicWith(t, "short", "symmetry: SVD: 5 numbers for 2×3", func() { SVD(make([]float64, 5), 2, 3) })
	testutil.MustPanicWith(t, "NaN", "symmetry: SVD: a[1] = NaN", func() { SVD([]float64{1, math.NaN()}, 1, 2) })
}

// TestHaar: Haar's matrices are orthogonal within 10·k·u, one seed gives one
// matrix, and under Haar measure E[(tr Q)²] = 1 at every k ≥ 2 (E[Q_ii²] = 1/k,
// and E[Q_ii·Q_jj] = 0 since a column's sign is a symmetry): within 5
// standard errors over 4,000 draws at k = 8.
func TestHaar(t *testing.T) {
	for _, k := range []int{1, 2, 8, 64} {
		q := Haar(tensor.NewRNG(4), k)
		if d := orthogonality(q, k, k); !(d <= 10*float64(k)*u) {
			t.Errorf("k = %d: ‖QᵀQ − I‖ = %.3g, want ≤ %.3g", k, d, 10*float64(k)*u)
		}
		if !slices.Equal(q, Haar(tensor.NewRNG(4), k)) {
			t.Errorf("k = %d: one seed gave two matrices", k)
		}
	}
	const k, draws = 8, 4000
	rng := tensor.NewRNG(5)
	var sum, sumSq float64
	for range draws {
		q := Haar(rng, k)
		var tr float64
		for i := range k {
			tr += q[i*k+i]
		}
		sum, sumSq = sum+tr*tr, sumSq+tr*tr*tr*tr
	}
	mean := sum / draws
	se := math.Sqrt((sumSq/draws - mean*mean) / draws)
	t.Logf("E[(tr Q)²] at k = %d over %d draws: %.4f ± %.4f", k, draws, mean, se)
	if !(math.Abs(mean-1) <= 5*se) {
		t.Errorf("E[(tr Q)²] = %.4f ± %.4f, want 1 within 5 standard errors", mean, se)
	}
	testutil.MustPanicWith(t, "k = 0", "symmetry: Haar: k = 0", func() { Haar(tensor.NewRNG(1), 0) })
}
