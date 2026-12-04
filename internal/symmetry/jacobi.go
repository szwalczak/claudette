package symmetry

import (
	"cmp"
	"fmt"
	"math"
	"slices"
)

// u is the unit roundoff of float64, 2⁻⁵³: half the gap between 1 and the
// next float64. Jacobi's rules and bounds are written in it (derivation 12 of
// tasks/12c-symmetry.md).
const u = 0x1p-53

// maxSweeps is where Eigen and SVD give up. Jacobi converges quadratically
// once the off-diagonal part is small: a matrix of this package's sizes takes
// about eight sweeps, so a hundred means a bug, not a hard matrix.
const maxSweeps = 100

// Eigen returns the eigenvalues of the symmetric k×k matrix a (row-major),
// ascending, and an orthogonal k×k matrix V whose column j is an eigenvector
// of vals[j]:
//
//	a = V·diag(vals)·Vᵀ
//
// by cyclic Jacobi (derivation 12 of tasks/12c-symmetry.md). A sweep visits
// the pairs p < q in row order and turns the plane (p, q) by J, c = cos φ and
// s = sin φ, with t = tan φ the smaller root of t² + 2θt − 1 = 0,
// θ = (a_qq − a_pp)/(2a_pq), so that a′ = JᵀaJ has a′_pq = 0:
//
//	a′_pp = a_pp − t·a_pq,   a′_qq = a_qq + t·a_pq,   a′_pq = 0
//	a′_rp = c·a_rp − s·a_rq,   a′_rq = s·a_rp + c·a_rq   (r ≠ p, q)
//	V′ = V·J:   v′_rp = c·v_rp − s·v_rq,   v′_rq = s·v_rp + c·v_rq
//
// It turns unless |a_pq| ≤ u·√|a_pp|·√|a_qq|, u = 2⁻⁵³, a relative rule that
// keeps the small eigenvalues of a positive semidefinite matrix, and stops
// after a sweep that turns nothing. A turn sets a_pq to 0 exactly, so rounding
// cannot keep it turning. Then, in the Frobenius norm, a − V·diag(vals)·Vᵀ and
// VᵀV − I lie within 10·k·u of ‖a‖ and of 1 (the tests hold it at k ≤ 64). A
// diagonal a turns nothing: its own diagonal, sorted, and V a permutation. a is
// left as it is.
//
// Panics unless k ≥ 1, len(a) = k², every entry is finite and a is symmetric
// to the bit; and if maxSweeps sweeps do not converge.
func Eigen(a []float64, k int) (vals, vecs []float64) {
	if k < 1 || len(a) != k*k {
		panic(fmt.Sprintf("symmetry: Eigen: %d numbers for k = %d, want k ≥ 1 and k²", len(a), k))
	}
	for i := range k {
		for j := range k {
			if x := a[i*k+j]; math.IsNaN(x) || math.IsInf(x, 0) || x != a[j*k+i] {
				panic(fmt.Sprintf("symmetry: Eigen: a[%d][%d] = %v and a[%d][%d] = %v, want finite and symmetric", i, j, x, j, i, a[j*k+i]))
			}
		}
	}
	a = slices.Clone(a)
	v := identity(k)
	for sweep := 0; ; sweep++ {
		if sweep == maxSweeps {
			panic(fmt.Sprintf("symmetry: Eigen: no convergence in %d sweeps at k = %d", maxSweeps, k))
		}
		turned := false
		for p := range k {
			for q := p + 1; q < k; q++ {
				apq, app, aqq := a[p*k+q], a[p*k+p], a[q*k+q]
				if math.Abs(apq) <= u*math.Sqrt(math.Abs(app))*math.Sqrt(math.Abs(aqq)) {
					continue
				}
				turned = true
				c, s, t := rotation(app, aqq, apq)
				a[p*k+p], a[q*k+q] = app-t*apq, aqq+t*apq
				a[p*k+q], a[q*k+p] = 0, 0
				for r := range k {
					if r != p && r != q {
						arp, arq := a[r*k+p], a[r*k+q]
						a[r*k+p], a[r*k+q] = c*arp-s*arq, s*arp+c*arq
						a[p*k+r], a[q*k+r] = a[r*k+p], a[r*k+q]
					}
					vrp, vrq := v[r*k+p], v[r*k+q]
					v[r*k+p], v[r*k+q] = c*vrp-s*vrq, s*vrp+c*vrq
				}
			}
		}
		if !turned {
			break
		}
	}
	diag := make([]float64, k)
	for i := range k {
		diag[i] = a[i*k+i]
	}
	order := sorted(diag, false)
	return permute(diag, 1, k, order), permute(v, k, k, order)
}

// rotation returns c, s and t = s/c of the turn that zeroes the off-diagonal
// entry of the 2×2 matrix [[app, apq], [apq, aqq]] (or of the Gram matrix of
// two columns, in SVD): t the root of t² + 2θt − 1 = 0 of least size,
// θ = (aqq − app)/(2apq), so |φ| ≤ π/4. math.Hypot keeps a θ past 10¹⁵⁴ from
// overflowing, and an infinite θ (apq far below the diagonal's difference)
// gives t = 0. apq is not 0.
func rotation(app, aqq, apq float64) (c, s, t float64) {
	theta := (aqq - app) / (2 * apq)
	t = 1 / (math.Abs(theta) + math.Hypot(1, theta))
	if theta < 0 {
		t = -t
	}
	c = 1 / math.Sqrt(1+t*t)
	return c, t * c, t
}

// SVD returns the thin singular value decomposition of the r×c matrix a
// (row-major), with n = min(r, c):
//
//	a = U·diag(s)·Vᵀ,   U r×n and V c×n with orthonormal columns, s descending, ≥ 0
//
// by one-sided Jacobi (Hestenes) on the columns of a, or of aᵀ when r < c,
// whose U and V then swap (derivation 12 of tasks/12c-symmetry.md). A sweep
// turns each pair of columns a_p, a_q with α = ‖a_p‖², β = ‖a_q‖² and
// γ = a_p·a_q by the turn of Eigen's 2×2 matrix [[α, γ], [γ, β]], which makes
// them orthogonal, and V the same way. It turns unless |γ| ≤ √r·u·√(αβ)
// (LAPACK's dgesvj uses the same, from memory): γ is recomputed each time,
// and its rounding for orthogonal columns is about u/√2 of √(αβ), a few times
// below it. It stops after a sweep that turns nothing, or whose turns were all
// of columns orthogonal within the floor (r + 2)·u: columns whose entries each
// lie within u of an exactly orthogonal pair have |x·y| ≤ 2u·‖x‖‖y‖, and the
// dot product's r roundings add r·u·‖x‖‖y‖ (Higham's γ_r), so a γ below the
// floor cannot tell them from orthogonal and a turn by it only stirs the
// rounding. With few terms that rounding can sit above √r·u, and the turns
// then flip γ's sign without end: 2×2 cores of step 3's toy did at 1.73·u,
// and between 2.19·u and 2.46·u, the latter past dgesvj's second rule too
// (|γ|/√(αβ) ≤ √c·√r·u and c·|γ|/√(αβ)·|s| ≤ √r·u, from memory), which cycled
// on 330 of 2·10⁷ cores like the toy's where the floor cycles on none. Then
// s_j = ‖a_j‖ and U's column a_j/s_j. A column of exactly 0 gives s_j = 0, and
// U's column is completed by Gram–Schmidt from the standard basis, so U stays
// orthonormal. a is left as it is.
//
// Panics unless r, c ≥ 1, len(a) = r·c and every entry is finite; and if
// maxSweeps sweeps do not converge.
func SVD(a []float64, r, c int) (uu, s, v []float64) {
	if r < 1 || c < 1 || len(a) != r*c {
		panic(fmt.Sprintf("symmetry: SVD: %d numbers for %d×%d, want r, c ≥ 1 and r·c", len(a), r, c))
	}
	for i, x := range a {
		if math.IsNaN(x) || math.IsInf(x, 0) {
			panic(fmt.Sprintf("symmetry: SVD: a[%d] = %v, want finite", i, x))
		}
	}
	if r < c {
		v, s, uu = SVD(transpose(a, r, c), c, r)
		return uu, s, v
	}
	w, v := slices.Clone(a), identity(c)
	tol := math.Sqrt(float64(r)) * u
	for sweep := 0; ; sweep++ {
		if sweep == maxSweeps {
			panic(fmt.Sprintf("symmetry: SVD: no convergence in %d sweeps at %d×%d", maxSweeps, r, c))
		}
		turned := false
		var worst float64 // the sweep's largest |γ|/√(αβ) of a turn
		for p := range c {
			for q := p + 1; q < c; q++ {
				var alpha, beta, gamma float64
				for i := range r {
					x, y := w[i*c+p], w[i*c+q]
					alpha, beta, gamma = alpha+x*x, beta+y*y, gamma+x*y
				}
				if math.Abs(gamma) <= tol*math.Sqrt(alpha)*math.Sqrt(beta) {
					continue
				}
				turned = true
				cs, sn, _ := rotation(alpha, beta, gamma)
				worst = max(worst, math.Abs(gamma)/(math.Sqrt(alpha)*math.Sqrt(beta)))
				turn(w, r, c, p, q, cs, sn)
				turn(v, c, c, p, q, cs, sn)
			}
		}
		if !turned || worst <= float64(r+2)*u {
			break
		}
	}
	s = make([]float64, c)
	for j := range c {
		var sq float64
		for i := range r {
			sq += w[i*c+j] * w[i*c+j]
		}
		s[j] = math.Sqrt(sq)
		if s[j] > 0 {
			for i := range r {
				w[i*c+j] /= s[j]
			}
		}
	}
	order := sorted(s, true)
	s, w, v = permute(s, 1, c, order), permute(w, r, c, order), permute(v, c, c, order)
	complete(w, s, r, c)
	return w, s, v
}

// turn applies the plane turn (c, s) to columns p and q of the rows×cols
// matrix m: m_p ← c·m_p − s·m_q, m_q ← s·m_p + c·m_q.
func turn(m []float64, rows, cols, p, q int, c, s float64) {
	for i := range rows {
		x, y := m[i*cols+p], m[i*cols+q]
		m[i*cols+p], m[i*cols+q] = c*x-s*y, s*x+c*y
	}
}

// complete replaces each column j of the r×c matrix w with s_j = 0, which is
// 0 itself, by a unit vector orthogonal to every other column: the standard
// basis vector of largest residual after Gram–Schmidt against the columns so
// far, taken twice. The columns of s_j > 0 are orthonormal already, and the
// zeros come last, since s is descending.
func complete(w, s []float64, r, c int) {
	for j := range c {
		if s[j] > 0 {
			continue
		}
		best, bestNorm := []float64(nil), -1.0
		for e := range r {
			x := make([]float64, r)
			x[e] = 1
			orthogonalize(x, w, r, c, j)
			if n := norm(x); n > bestNorm {
				best, bestNorm = x, n
			}
		}
		for i := range r {
			w[i*c+j] = best[i] / bestNorm
		}
	}
}

// sorted returns the stable order of vals, ascending or with desc descending:
// order[to] = from.
func sorted(vals []float64, desc bool) []int {
	order := make([]int, len(vals))
	for j := range order {
		order[j] = j
	}
	slices.SortStableFunc(order, func(i, j int) int {
		if desc {
			i, j = j, i
		}
		return cmp.Compare(vals[i], vals[j])
	})
	return order
}

// permute returns a new rows×k matrix whose column to is column order[to] of
// m (a slice of k numbers is the 1×k case).
func permute(m []float64, rows, k int, order []int) []float64 {
	out := make([]float64, rows*k)
	for to, from := range order {
		for i := range rows {
			out[i*k+to] = m[i*k+from]
		}
	}
	return out
}
