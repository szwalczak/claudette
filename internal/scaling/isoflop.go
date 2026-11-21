package scaling

import (
	"fmt"
	"math"
)

// Vertex is the best size of one budget's isoFLOP curve in one count of N
// (derivation 6 of tasks/11-modern.md): the vertex of the parabola of least
// squares, in x = ln N, through the final losses of the budget's runs.
type Vertex struct {
	C     float64 // the budget, in FLOPs
	Count Count   // the count of N whose logarithm x is
	A     float64 // the parabola's a, its curvature: a minimum only if a > 0
	X     float64 // x* = −b/(2a)
	Loss  float64 // the parabola at x*: c − b²/(4a)
	N     float64 // N_opt = e^(x*), in Count
	K     float64 // k*, where the family has N_opt parameters in Count (Count.K)
	D     float64 // D_opt = Tokens(C, k*), the tokens that C trains k* on
}

// Ratio returns D/N, the tokens a parameter at the vertex, in its count.
func (v Vertex) Ratio() float64 { return v.D / v.N }

// IsoVertex returns the vertex of the budget c's isoFLOP curve in count
// (derivation 6): the parabola y = a·x² + b·x + c' of least squares
// (Parabola) through the points (ln N(kᵢ), valsᵢ), N in count, its vertex
// x* = −b/(2a), and the size there, N_opt = e^(x*), k* = count.K(N_opt) and
// D_opt = Tokens(c, k*).
//
// A size may come more than once, a point for each seed of its runs. The
// parabola through all of them is the one through each size's mean loss
// when every size has as many (derivation 6).
//
// ok is false, and the vertex has only C, Count and A, its other fields NaN,
// where the curve has no minimum, a ≤ 0 or NaN (Parabola's NaNs), or where
// e^(x*) is not a finite N above 0, as when a nearly flat parabola puts x*
// past 709.
//
// Panics unless c is finite and above 0, len(ks) = len(vals), every k ≥ 1,
// and ks holds at least three distinct sizes, which a parabola needs.
func IsoVertex(c float64, count Count, ks []int, vals []float64) (v Vertex, ok bool) {
	if !(c > 0 && c <= math.MaxFloat64) || len(ks) != len(vals) {
		panic(fmt.Sprintf("scaling: IsoVertex at a budget of %v with %d sizes and %d losses, want a finite budget above 0 and a loss for each size",
			c, len(ks), len(vals)))
	}
	x := make([]float64, len(ks))
	for i, k := range ks {
		if k < 1 {
			panic(fmt.Sprintf("scaling: IsoVertex of the size k = %d, want k ≥ 1", k))
		}
		x[i] = math.Log(count.N(float64(k)))
	}
	if d := distinct(x); d < 3 {
		panic(fmt.Sprintf("scaling: IsoVertex of %d distinct sizes, want at least 3", d))
	}
	a, b, cc := Parabola(x, vals)
	nan := math.NaN()
	v = Vertex{C: c, Count: count, A: a, X: nan, Loss: nan, N: nan, K: nan, D: nan}
	xs := -b / (2 * a)
	n := math.Exp(xs)
	if !(a > 0) || !(n > 0 && n <= math.MaxFloat64) {
		return v, false
	}
	v.X, v.Loss, v.N = xs, cc-b*b/(4*a), n
	v.K = count.K(n)
	v.D = Tokens(c, v.K)
	return v, true
}

// Optimum's grid: ln k by 10⁻⁴ from k = 1/16 to 256, N from 8.7·10³ to
// 2.1·10¹¹ in Chinchilla's count, far past the family's sizes 2 to 8.
const (
	optLo, optHi = 1.0 / 16, 256.0
	optStep      = 1e-4
)

// Optimum returns the size k of the family at which the law l, fitted with N
// in count, puts the least loss at the budget c (derivation 6): the k that
// minimizes
//
//	l.Loss(count.N(k), Tokens(c, k))
//
// with c's exact FLOPs a token, 3·fwd(k), rather than 6N. The law's own
// optimum, (αA/(βB))^(1/(α+β))·(C/6)^(β/(α+β)), assumes C = 6ND, which the
// family's attention and head do not keep. It searches a grid of ln k by
// 10⁻⁴ from k = 1/16 to 256 (optLo, optHi), so k is found to 5·10⁻⁵ of
// itself, and assumes nothing of the loss's shape between them.
//
// ok is false, and k is NaN, where the least loss lies at an end of the grid,
// or where no loss is below +∞, as for a law of NaNs: the law has no optimum
// among the sizes, as where A = 0, which makes the smallest model best, or
// B = 0, which makes the largest.
//
// Panics unless c is finite and above 0, as IsoVertex does.
func Optimum(l Law, count Count, c float64) (k float64, ok bool) {
	if !(c > 0 && c <= math.MaxFloat64) {
		panic(fmt.Sprintf("scaling: Optimum at a budget of %v, want a finite budget above 0", c))
	}
	lo := math.Log(optLo)
	last := int(math.Round((math.Log(optHi) - lo) / optStep)) // the grid's points are 0 … last
	best, at := math.Inf(1), -1
	for i := 0; i <= last; i++ {
		k := math.Exp(lo + float64(i)*optStep)
		if loss := l.Loss(count.N(k), Tokens(c, k)); loss < best {
			best, at = loss, i
		}
	}
	if at <= 0 || at >= last {
		return math.NaN(), false
	}
	return math.Exp(lo + float64(at)*optStep), true
}
