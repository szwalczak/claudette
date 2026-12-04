package symmetry

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// The tests of a pair's moment map and orbit on pairs of Gaussian numbers:
// derivations 1, 3 and 4 of tasks/12c-symmetry.md, with the tolerances that
// step 0's Results fixed before the tests ran.

// gaussian returns n draws of rng.Normal times scale.
func gaussian(rng *tensor.RNG, n int, scale float64) []float64 {
	x := make([]float64, n)
	for i := range x {
		x[i] = scale * rng.Normal()
	}
	return x
}

// randomPair returns a pair of Gaussian X (n×k) and Y (k×m).
func randomPair(rng *tensor.RNG, n, k, m int, torus bool) Pair {
	return Pair{X: gaussian(rng, n*k, 1), Y: gaussian(rng, k*m, 1), N: n, K: k, M: m, Torus: torus}
}

// randomOmega returns a random element of p's compact algebra: a k×k skew
// matrix, or with Torus k/2 angular velocities.
func randomOmega(rng *tensor.RNG, p *Pair) []float64 {
	if p.Torus {
		return gaussian(rng, p.K/2, 1)
	}
	k := p.K
	o := make([]float64, k*k)
	for i := range k {
		for j := i + 1; j < k; j++ {
			o[i*k+j] = rng.Normal()
			o[j*k+i] = -o[i*k+j]
		}
	}
	return o
}

// randomCompact returns a random element Q of p's compact group and Qᵀ: Haar
// on O(k), or with Torus a turn of each pair of channels by a uniform angle.
func randomCompact(rng *tensor.RNG, p *Pair) (q, qt []float64) {
	k := p.K
	if !p.Torus {
		q = Haar(rng, k)
		return q, transpose(q, k, k)
	}
	q = make([]float64, k*k)
	for l := 0; l < k; l += 2 {
		sin, cos := math.Sincos(2 * math.Pi * rng.Float64())
		q[l*k+l], q[l*k+l+1] = cos, -sin
		q[(l+1)*k+l], q[(l+1)*k+l+1] = sin, cos
	}
	return q, transpose(q, k, k)
}

// extremes returns the two ends of the orbit's metric P = S + R that the
// tolerances use: low = min_{i≠j}(p_i + p_j) of P's eigenvalues, or with
// Torus min_l tr P_ll, and high = P's largest eigenvalue.
func extremes(p *Pair) (low, high float64) {
	k, pm := p.K, p.metric()
	vals, _ := Eigen(pm, k)
	if !p.Torus {
		return vals[0] + vals[1], vals[k-1]
	}
	low = math.Inf(1)
	for l := 0; l < k; l += 2 {
		low = min(low, pm[l*k+l]+pm[(l+1)*k+l+1])
	}
	return low, vals[k-1]
}

// tolerance returns step 0's τ = 10·(n + m + k)·κ·u for p, κ = high/low of
// extremes.
func tolerance(p *Pair) float64 {
	low, high := extremes(p)
	return 10 * float64(p.N+p.M+p.K) * (high / low) * u
}

// shapes are the synthetic pairs of the tests: small, a head of S's width at
// d_h = 8, the scores of one under RoPE, a head of d_h = 32, and the torus at
// its smallest.
var shapes = []struct {
	n, k, m int
	torus   bool
}{{9, 4, 7, false}, {33, 8, 32, false}, {33, 8, 33, true}, {65, 32, 64, false}, {17, 2, 5, true}}

// TestMomentPairing (derivation 1): ⟨U, T(M)⟩ = ⟨N(U), M⟩ for every M ∈ gl(k),
// within the rounding of the two sums, 10·(n + m + k)·u of
// ‖U‖·(‖X‖ + ‖Y‖)·‖M‖; and for a torus pair, ⟨U, T(ω)⟩ = ⟨InAlgebra(N(U)), Ω⟩.
func TestMomentPairing(t *testing.T) {
	rng := tensor.NewRNG(6)
	for _, sh := range shapes {
		p := randomPair(rng, sh.n, sh.k, sh.m, false)
		ux, uy := gaussian(rng, sh.n*sh.k, 1), gaussian(rng, sh.k*sh.m, 1)
		m := gaussian(rng, sh.k*sh.k, 1)
		tx, ty := p.Tangent(m)
		left := dot(ux, tx) + dot(uy, ty)
		right := dot(p.Moment(ux, uy), m)
		tol := 10 * float64(sh.n+sh.m+sh.k) * u * math.Hypot(norm(ux), norm(uy)) * (norm(p.X) + norm(p.Y)) * norm(m)
		if d := math.Abs(left - right); !(d <= tol) {
			t.Errorf("%d×%d·%d×%d: ⟨U, T(M)⟩ = %v and ⟨N(U), M⟩ = %v, %.3g apart, want ≤ %.3g", sh.n, sh.k, sh.k, sh.m, left, right, d, tol)
		}
		if !sh.torus {
			continue
		}
		p.Torus = true
		omega := randomOmega(rng, &p)
		tx, ty = p.Tangent(omega)
		left = dot(ux, tx) + dot(uy, ty)
		right = dot(p.InAlgebra(p.Moment(ux, uy)), p.generator("test", omega))
		if d := math.Abs(left - right); !(d <= tol) {
			t.Errorf("%d×%d·%d×%d, torus: ⟨U, T(ω)⟩ = %v and ⟨InAlgebra(N(U)), Ω⟩ = %v, %.3g apart, want ≤ %.3g", sh.n, sh.k, sh.k, sh.m, left, right, d, tol)
		}
	}
}

// TestInAlgebra: with Torus, InAlgebra is the orthogonal projection onto the
// complex scalars of each pair: an element of the algebra is its own image,
// and the rest of a matrix is orthogonal to the algebra; without, it is a
// copy.
func TestInAlgebra(t *testing.T) {
	rng := tensor.NewRNG(7)
	p := Pair{X: make([]float64, 6), Y: make([]float64, 6), N: 1, K: 6, M: 1, Torus: true}
	a := gaussian(rng, 36, 1)
	pa := p.InAlgebra(a)
	if d := distance(p.InAlgebra(pa), pa); d != 0 {
		t.Errorf("InAlgebra is not idempotent: %.3g", d)
	}
	for l := range 3 {
		for _, b := range [][4]float64{{1, 0, 0, 1}, {0, -1, 1, 0}} { // I and J on pair l
			e := make([]float64, 36)
			i := 2 * l
			e[i*6+i], e[i*6+i+1], e[(i+1)*6+i], e[(i+1)*6+i+1] = b[0], b[1], b[2], b[3]
			if r := dot(a, e) - dot(pa, e); !(math.Abs(r) <= 10*u*norm(a)) {
				t.Errorf("pair %d: the rest of a has %v along %v, want 0", l, r, b)
			}
		}
	}
	p.Torus = false
	if !slices.Equal(p.InAlgebra(a), a) {
		t.Error("without Torus, InAlgebra(a) ≠ a")
	}
}

// TestOrbitRecovers (derivations 3 and 4): the part along the orbit of
// U = T(Ω) is Ω itself, and its share 1, within τ; Ω comes back skew to the
// bit.
//
// Both at unit scale and with X and Y times 10⁻³: the projection is
// invariant under scaling the pair, so no absolute threshold may enter it.
func TestOrbitRecovers(t *testing.T) {
	rng := tensor.NewRNG(8)
	for i := range 2 * len(shapes) {
		sh, scale := shapes[i%len(shapes)], []float64{1, 1e-3}[i/len(shapes)]
		p := randomPair(rng, sh.n, sh.k, sh.m, sh.torus)
		for j := range p.X {
			p.X[j] *= scale
		}
		for j := range p.Y {
			p.Y[j] *= scale
		}
		name := fmt.Sprintf("%d×%d·%d×%d torus %v at scale %v", sh.n, sh.k, sh.k, sh.m, sh.torus, scale)
		omega := randomOmega(rng, &p)
		ux, uy := p.Tangent(omega)
		got, sq := p.Orbit(ux, uy)
		tau := tolerance(&p)
		if d := distance(got, omega); !(d <= tau*norm(omega)) {
			t.Errorf("%s: Ω back %.3g from Ω, want ≤ τ·‖Ω‖ = %.3g", name, d, tau*norm(omega))
		}
		share := sq / (dot(ux, ux) + dot(uy, uy))
		if !(math.Abs(share-1) <= tau) {
			t.Errorf("%s: share %v, want 1 within τ = %.3g", name, share, tau)
		}
		for i := range sh.k * sh.k {
			if r, c := i/sh.k, i%sh.k; !sh.torus && got[i] != -got[c*sh.k+r] {
				t.Errorf("%s: Ω[%d][%d] = %v and Ω[%d][%d] = %v, want skew to the bit", name, r, c, got[i], c, r, got[c*sh.k+r])
				break
			}
		}
	}
}

// TestOrbitEquivariant (derivation 3): at (X·Q, Qᵀ·Y), Q in the compact
// group, the velocity (U_X·Q, Qᵀ·U_Y) has the share of U and Ω′ = Qᵀ·Ω·Q (with
// Torus the same ω, the torus being abelian), within τ.
func TestOrbitEquivariant(t *testing.T) {
	rng := tensor.NewRNG(9)
	for _, sh := range shapes {
		p := randomPair(rng, sh.n, sh.k, sh.m, sh.torus)
		name := fmt.Sprintf("%d×%d·%d×%d torus %v", sh.n, sh.k, sh.k, sh.m, sh.torus)
		ux, uy := gaussian(rng, sh.n*sh.k, 1), gaussian(rng, sh.k*sh.m, 1)
		omega, sq := p.Orbit(ux, uy)
		q, qt := randomCompact(rng, &p)
		moved := p
		moved.Act(q, qt)
		omega2, sq2 := moved.Orbit(mul(ux, q, sh.n, sh.k, sh.k), mul(qt, uy, sh.k, sh.k, sh.m))
		tau := tolerance(&p)
		share, share2 := sq/(dot(ux, ux)+dot(uy, uy)), sq2/(dot(ux, ux)+dot(uy, uy))
		dim := sh.k * (sh.k - 1) / 2 // so(k), or the torus's k/2
		if sh.torus {
			dim = sh.k / 2
		}
		t.Logf("%s: share %.4f, the isotropic null dim/(nk + km) = %.4f", name, share, float64(dim)/float64(sh.n*sh.k+sh.k*sh.m))
		if !(math.Abs(share2-share) <= tau*share) {
			t.Errorf("%s: shares %v and %v, want equal within τ = %.3g", name, share, share2, tau)
		}
		want := omega
		if !sh.torus {
			want = mul(mul(qt, omega, sh.k, sh.k, sh.k), q, sh.k, sh.k, sh.k)
		}
		if d := distance(omega2, want); !(d <= tau*norm(omega)) {
			t.Errorf("%s: Ω at Q·θ is %.3g from QᵀΩQ, want ≤ %.3g", name, d, tau*norm(omega))
		}
	}
}

// TestOrbitDead: two directions dead in both factors (X's columns and Y's
// rows 0 and 1 all 0) give p_0 = p_1 = 0 exactly, and Ω's entry between them
// is 0, not NaN; a dead pair of channels on the torus gets ω = 0. The rest
// of Ω is finite.
func TestOrbitDead(t *testing.T) {
	rng := tensor.NewRNG(10)
	for _, torus := range []bool{false, true} {
		p := randomPair(rng, 9, 4, 7, torus)
		for e := range p.N {
			p.X[e*4], p.X[e*4+1] = 0, 0
		}
		for j := range p.M {
			p.Y[j], p.Y[p.M+j] = 0, 0
		}
		omega, sq := p.Orbit(gaussian(rng, 36, 1), gaussian(rng, 28, 1))
		for i, w := range omega {
			if math.IsNaN(w) || math.IsInf(w, 0) {
				t.Fatalf("torus %v: Ω[%d] = %v, want finite", torus, i, w)
			}
		}
		if math.IsNaN(sq) || (torus && omega[0] != 0) || (!torus && omega[1] != 0) {
			t.Errorf("torus %v: ‖T(Ω)‖² = %v and Ω %v, want finite and 0 between the dead directions", torus, sq, omega)
		}
	}
}

// TestOrbitDeadRotated: the dead pair of TestOrbitDead turned by a Haar Q,
// (X·Q, Qᵀ·Y), has its two dead eigenvalues at rounding, not at 0, and the
// rule p_i + p_j ≤ 10·k·u·‖P‖ must still call them dead: Ω at Q·θ is QᵀΩQ
// within τ of the live directions, κ = p_max/p_2 (p_2 the least live
// eigenvalue), and finite.
func TestOrbitDeadRotated(t *testing.T) {
	rng := tensor.NewRNG(11)
	p := randomPair(rng, 9, 4, 7, false)
	for e := range p.N {
		p.X[e*4], p.X[e*4+1] = 0, 0
	}
	for j := range p.M {
		p.Y[j], p.Y[p.M+j] = 0, 0
	}
	ux, uy := gaussian(rng, 36, 1), gaussian(rng, 28, 1)
	omega, _ := p.Orbit(ux, uy)
	vals, _ := Eigen(p.metric(), 4)
	tau := 10 * float64(p.N+p.M+p.K) * (vals[3] / vals[2]) * u
	q, qt := randomCompact(rng, &p)
	moved := p
	moved.Act(q, qt)
	got, sq := moved.Orbit(mul(ux, q, 9, 4, 4), mul(qt, uy, 4, 4, 7))
	if d := distance(got, mul(mul(qt, omega, 4, 4, 4), q, 4, 4, 4)); !(d <= tau*norm(omega)) || math.IsNaN(sq) {
		t.Errorf("Ω at Q·θ is %.3g from QᵀΩQ (‖T(Ω)‖² = %v), want ≤ τ·‖Ω‖ = %.3g", d, sq, tau*norm(omega))
	}
}

// TestPairK1: k = 1 has no compact orbit (so(1) = 0): Ω = 0 and share 0, and
// the moment map is the scalar xᵀu_x − u_y·yᵀ.
func TestPairK1(t *testing.T) {
	p := Pair{X: []float64{1, 2, 3}, Y: []float64{4, 5}, N: 3, K: 1, M: 2}
	if nm := p.Moment([]float64{1, 1, 1}, []float64{1, 0}); !slices.Equal(nm, []float64{6 - 4}) {
		t.Errorf("N(U) = %v, want [2]", nm)
	}
	if omega, sq := p.Orbit([]float64{1, 1, 1}, []float64{1, 0}); !slices.Equal(omega, []float64{0}) || sq != 0 {
		t.Errorf("Orbit gives %v and %v, want [0] and 0", omega, sq)
	}
}

// TestPairPanics: shapes that do not fit.
func TestPairPanics(t *testing.T) {
	p := Pair{X: make([]float64, 6), Y: make([]float64, 6), N: 3, K: 2, M: 3}
	testutil.MustPanicWith(t, "velocity", "symmetry: Moment: a velocity of 5 and 6 numbers, want 6 and 6", func() { p.Moment(make([]float64, 5), make([]float64, 6)) })
	testutil.MustPanicWith(t, "omega", "symmetry: Tangent: 2 numbers, want k² = 4", func() { p.Tangent(make([]float64, 2)) })
	testutil.MustPanicWith(t, "act", "symmetry: Act: 4 and 3 numbers, want k² = 4", func() { p.Act(make([]float64, 4), make([]float64, 3)) })
	testutil.MustPanicWith(t, "algebra", "symmetry: InAlgebra: 3 numbers, want k² = 4", func() { p.InAlgebra(make([]float64, 3)) })
	six, seven := make([]float64, 6), make([]float64, 7)
	testutil.MustPanicWith(t, "drift's U_X", "symmetry: Drift: a velocity of 7 and 6 numbers", func() { p.Drift(seven, six, six, six) })
	testutil.MustPanicWith(t, "drift's U_Y", "symmetry: Drift: a velocity of 6 and 7 numbers", func() { p.Drift(six, seven, six, six) })
	testutil.MustPanicWith(t, "drift's M_X", "symmetry: Drift: a velocity of 7 and 6 numbers", func() { p.Drift(six, six, seven, six) })
	testutil.MustPanicWith(t, "drift's M_Y", "symmetry: Drift: a velocity of 6 and 7 numbers", func() { p.Drift(six, six, six, seven) })
	bad := Pair{X: make([]float64, 5), Y: six, N: 3, K: 2, M: 3}
	testutil.MustPanicWith(t, "null", "symmetry: Null: X of 5", func() { bad.Null() })
	testutil.MustPanicWith(t, "null's variance", "symmetry: NullVariance: X of 5", func() { bad.NullVariance() })
	for _, bad := range []Pair{
		{X: nil, Y: make([]float64, 6), N: 0, K: 2, M: 3},
		{X: nil, Y: nil, N: 3, K: 0, M: 3},
		{X: make([]float64, 6), Y: nil, N: 3, K: 2, M: 0},
		{X: make([]float64, 5), Y: make([]float64, 6), N: 3, K: 2, M: 3},
		{X: make([]float64, 6), Y: make([]float64, 7), N: 3, K: 2, M: 3},
		{X: make([]float64, 3), Y: make([]float64, 3), N: 3, K: 1, M: 3, Torus: true},
	} {
		want := fmt.Sprintf("symmetry: Gram: X of %d and Y of %d numbers at N, K, M = %d, %d, %d (Torus %v)", len(bad.X), len(bad.Y), bad.N, bad.K, bad.M, bad.Torus)
		testutil.MustPanicWith(t, want, want, func() { bad.Gram() })
	}
	p.Torus = true
	testutil.MustPanicWith(t, "angles", "symmetry: Tangent: 2 angles, want k/2 = 1", func() { p.Tangent(make([]float64, 2)) })
}
