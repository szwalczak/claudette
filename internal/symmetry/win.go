package symmetry

import (
	"cmp"
	"fmt"
	"math"
	"slices"

	"tolk/internal/tensor"
)

// Which rows of a head can win: step 6 of tasks/12c-symmetry.md, derivation
// 10. A GPT's logits are z = C·h, C the head's v×d table (no bias) and
// h = LN_f(x) = β + γ⊙u, where u = (x − μ)/√(σ² + ε) has mean 0 and
// ‖u‖² = d·σ²/(σ² + ε) < d. So h lies on the ellipsoid
//
//	E = {β + γ⊙u : u ∈ H, ‖u‖ < √d},   H = {u : Σ_k u_k = 0}
//
// and text puts u within 10⁻⁶ of the sphere ‖u‖ = √d, where σ² ≫ ε. Row i
// wins at u when z_i is above every other logit, that is when its margin
//
//	m(u) = z_i − max_{j≠i} z_j = min_{j≠i} (b_j + a_j·u) > 0,
//	b_j = (c_i − c_j)·β,   a_j = P(γ⊙(c_i − c_j)),   P = I − 𝟙𝟙ᵀ/d
//
// is positive. m is the least of affine functions, so it is concave, and its
// maximum M over the closed ball ‖u‖ ≤ √d of H is a convex problem. A strict
// win is an open condition, so row i wins somewhere on E iff M > 0. Any λ in
// the simplex of the other rows bounds M from above, since a least is below
// every mean, and the minimax theorem makes the bound tight at the best λ:
//
//	m(u) ≤ Σ_j λ_j·(b_j + a_j·u) ≤ g(λ) = (c_i − c̄_λ)·β + √d·‖P(γ⊙(c_i − c̄_λ))‖
//
// with c̄_λ = Σ_j λ_j·c_j. So a point u with m(u) > 0 shows that row i wins,
// and a λ with g(λ) < 0 that it never does. At phase 12's grow, c_i is the
// mean of the others, and λ uniform gives c̄_λ = c_i and g = 0.

// winTaus are the temperatures, in nats, at which CanWin's ascent smooths the
// margin, in turn: the gap that smoothing leaves, 2τ·ln(v − 1), is 0.065
// nats at the last one and GPT-2's v of 50,260.
var winTaus = []float64{1, 0.3, 0.1, 0.03, 0.01, 0.003}

// winSteps is the most steps of ascent that CanWin takes at one temperature.
const winSteps = 2000

// winGain is the least rise of m_τ, in units of τ, by which a step keeps
// CanWin at its temperature. Below it the ascent crawls along a ridge of m_τ,
// and what it would still gain moves the bounds by far less than the
// smoothing's own τ·ln(v − 1).
const winGain = 1e-4

// winHalvings is how many times one step of the ascent may halve its rate
// before it takes no step, and so ends its temperature: the rate is then
// below what the rounding of m_τ lets backtracking see.
const winHalvings = 60

// winDrop is how far below the largest weight of the softmax q a weight is
// dropped, in nats: e⁻⁴⁰ ≈ 4·10⁻¹⁸, whose rows cannot move the gradient.
const winDrop = 40

// winBlock is how many rows of C one unit of a pass computes the logits of.
const winBlock = 64

// winColumns is how many numbers of c̄_q one unit of a gradient sums.
const winColumns = 32

// Weight is a row of a λ of CanWin, and its weight.
type Weight struct {
	Row    int
	Weight float64
}

// Win is CanWin's answer for one row of a head: the point where its margin
// was largest of those the ascent visited, and the least bound it found.
// Margin ≤ M ≤ Bound, so at most one of Wins and Never holds; neither holds
// when |M| is within the gap that the ascent left.
type Win struct {
	Row    int
	Margin float64   // m(U), nats: positive when the row wins at h = β + γ⊙U
	U      []float64 // the point of Margin, in H, ‖U‖ ≤ √d
	Bound  float64   // g(Lambda), nats: at least m at every point of E
	Lambda []Weight  // the λ of Bound: its rows of weight > 0, heaviest first, ties by row
	Passes int       // how many passes over C the ascent took
}

// Wins reports whether the margin found is positive: the row wins at U, and
// at the points of E near it.
func (w Win) Wins() bool { return w.Margin > 0 }

// Never reports whether the bound found is negative: the row wins nowhere on
// E.
func (w Win) Never() bool { return w.Bound < 0 }

// CanWin asks whether row i of the head c (v×d, row-major) can win behind a
// LayerNorm of gain γ and bias β, by the bounds that this file's first comment
// derives. It maximizes the smoothed margin
//
//	m_τ(u) = z_i − τ·ln Σ_{j≠i} e^{z_j/τ},   m(u) − τ·ln(v − 1) ≤ m_τ(u) ≤ m(u)
//
// over the ball ‖u‖ ≤ √d of H, from u = 0 (h = β), at each τ of winTaus in
// turn, by projected gradient ascent: at most winSteps steps at each τ, until
// a step rises by less than winGain·τ. A step's rate starts at each τ as the
// radius over the gradient's norm, and is never more than twice the radius
// over the current gradient's norm, a step across the ball. It halves until
// the step rises by at least what a smooth concave function promises, and
// doubles after it. A gradient of 0 ends the temperature at once.
// m_τ is concave, and its gradient is
//
//	∇m_τ(u) = Σ_{j≠i} q_j·a_j = P(γ⊙(c_i − c̄_q)),   q = softmax_{j≠i}(z_j/τ)
//
// so the weights of each gradient are a λ, and every point visited gives both
// bounds on M: m(u) below and g(q) above. At the maximizer of m_τ they are at
// most 2τ·ln(v − 1) apart (Gibbs's variational principle, derivation 10). A
// weight of q below e⁻⁴⁰ of the largest is dropped and the rest renormalized,
// so λ stays in the simplex. Everything is in float64, each logit summed over
// its d products in order, and the passes over C run on every core to the
// same bits at any number of workers.
//
// Panics unless v ≥ 2, d ≥ 2, len(c) = v·d, 0 ≤ i < v, len(gain) =
// len(bias) = d, and every number is finite.
func CanWin(c []float32, v, d, i int, gain, bias []float32) Win {
	if v < 2 || d < 2 || len(c) != v*d || i < 0 || i >= v || len(gain) != d || len(bias) != d {
		panic(fmt.Sprintf("symmetry: CanWin: row %d of %d numbers as %d×%d, gain of %d and bias of %d, want v, d ≥ 2, row in [0, v) and gain and bias of d", i, len(c), v, d, len(gain), len(bias)))
	}
	for _, xs := range [][]float32{c, gain, bias} {
		for k, x := range xs {
			if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
				panic(fmt.Sprintf("symmetry: CanWin: number %d of a slice of %d is %v, want a finite number", k, len(xs), x))
			}
		}
	}
	p := newWinProblem(c, v, d, i, gain, bias)
	u := make([]float64, d)
	p.logits(u)
	best := Win{Row: i, Margin: p.margin(), U: slices.Clone(u), Bound: math.Inf(1)}
	var lambda []Weight
	for _, tau := range winTaus {
		f := p.smooth(tau) // the last pass was at u
		var rate float64
		for n := range winSteps {
			grad, q, g := p.gradient(tau)
			if g < best.Bound {
				best.Bound, lambda = g, q
			}
			gn := norm(grad)
			if gn == 0 {
				break // u maximizes m_τ: no step can rise
			}
			reach := 2 * p.r / gn // a step across the ball
			if n == 0 {
				rate = reach / 2
			}
			next, fNext, nextRate := p.step(u, grad, f, min(rate, reach), tau)
			if m := p.margin(); m > best.Margin {
				best.Margin, best.U = m, slices.Clone(next)
			}
			rise := fNext - f
			u, f, rate = next, fNext, nextRate
			if rise <= winGain*tau {
				break
			}
		}
	}
	best.Lambda = lambda
	slices.SortStableFunc(best.Lambda, func(a, b Weight) int { return cmp.Compare(b.Weight, a.Weight) })
	best.Passes = p.passes
	return best
}

// step takes one step of projected gradient ascent on m_τ from y, where the
// last pass was, m_τ(y) = fy and its gradient grad: next = Π(y + rate·grad),
// the rate halved until m_τ(next) ≥ fy + grad·(next − y) − ‖next − y‖²/(2·rate),
// as an L-smooth concave function promises at rate ≤ 1/L. It returns next,
// m_τ(next), the last pass at next, and the rate doubled for the next step.
// After winHalvings halvings without that rise, the rounding of m_τ hides any
// step: it returns y, fy and the rate halved that often, the last pass at y
// again.
func (p *winProblem) step(y, grad []float64, fy, rate, tau float64) (next []float64, fNext, nextRate float64) {
	for range winHalvings {
		next = p.project(y, grad, rate)
		p.logits(next)
		fNext = p.smooth(tau)
		var rise, sq float64
		for k := range next {
			s := next[k] - y[k]
			rise += grad[k] * s
			sq += s * s
		}
		if fNext >= fy+rise-sq/(2*rate) {
			return next, fNext, 2 * rate
		}
		rate /= 2
	}
	p.logits(y)
	return y, fy, rate
}

// winProblem is CanWin's question: the head's rows as the caller's float32,
// and in float64 γ, β, c_i, the radius √d, and h and the logits at the last
// point a pass computed.
type winProblem struct {
	c          []float32
	v, d, i    int
	gain, bias []float64
	ci         []float64
	r          float64
	h, z       []float64 // h = β + γ⊙u and z = C·h at the last pass
	passes     int
}

// newWinProblem returns the problem of row i of c, which CanWin has checked.
func newWinProblem(c []float32, v, d, i int, gain, bias []float32) *winProblem {
	p := &winProblem{c: c, v: v, d: d, i: i, r: math.Sqrt(float64(d)),
		gain: make([]float64, d), bias: make([]float64, d), ci: make([]float64, d),
		h: make([]float64, d), z: make([]float64, v)}
	for k := range d {
		p.gain[k], p.bias[k], p.ci[k] = float64(gain[k]), float64(bias[k]), float64(c[i*d+k])
	}
	return p
}

// logits sets h = β + γ⊙u and z = C·h, each z_j summed over k in order, in
// blocks of rows on every core.
func (p *winProblem) logits(u []float64) {
	for k := range p.d {
		p.h[k] = p.bias[k] + p.gain[k]*u[k]
	}
	tensor.ForBlocks(p.v, winBlock, p.v*p.d, func(lo, hi int) {
		for j := lo; j < hi; j++ {
			var s float64
			for k, x := range p.c[j*p.d : (j+1)*p.d] {
				s += float64(x) * p.h[k]
			}
			p.z[j] = s
		}
	})
	p.passes++
}

// rival returns the largest logit but z_i.
func (p *winProblem) rival() float64 {
	top := math.Inf(-1)
	for j, x := range p.z {
		if j != p.i {
			top = max(top, x)
		}
	}
	return top
}

// margin returns m = z_i − max_{j≠i} z_j at the last pass.
func (p *winProblem) margin() float64 { return p.z[p.i] - p.rival() }

// smooth returns m_τ = z_i − τ·ln Σ_{j≠i} e^{z_j/τ} at the last pass, the sum
// taken about the largest rival.
func (p *winProblem) smooth(tau float64) float64 {
	top := p.rival()
	var sum float64
	for j, x := range p.z {
		if j != p.i {
			sum += math.Exp((x - top) / tau)
		}
	}
	return p.z[p.i] - top - tau*math.Log(sum)
}

// gradient returns, at the last pass, the gradient of m_τ, its weights q as a
// λ (those above e⁻⁴⁰ of the largest, renormalized, in the order of the
// rows), and their bound g(q). Each number of c̄_q is summed over the rows in
// order, in blocks of columns on every core.
func (p *winProblem) gradient(tau float64) (grad []float64, q []Weight, g float64) {
	top := p.rival()
	var sum float64
	for j, x := range p.z {
		if e := (x - top) / tau; j != p.i && e >= -winDrop {
			w := math.Exp(e)
			q = append(q, Weight{j, w})
			sum += w
		}
	}
	for n := range q {
		q[n].Weight /= sum
	}
	cbar := make([]float64, p.d)
	tensor.ForBlocks(p.d, winColumns, len(q)*p.d, func(lo, hi int) {
		for _, w := range q {
			row := p.c[w.Row*p.d : (w.Row+1)*p.d]
			for k := lo; k < hi; k++ {
				cbar[k] += w.Weight * float64(row[k])
			}
		}
	})
	diff := make([]float64, p.d)
	grad = make([]float64, p.d)
	for k := range p.d {
		diff[k] = p.ci[k] - cbar[k]
		grad[k] = p.gain[k] * diff[k]
	}
	center(grad)
	return grad, q, dot(diff, p.bias) + p.r*norm(grad)
}

// project returns u + rate·grad projected onto the ball ‖·‖ ≤ √d of H: its
// mean taken out, and scaled to the sphere if it lies outside.
func (p *winProblem) project(u, grad []float64, rate float64) []float64 {
	next := make([]float64, p.d)
	for k := range next {
		next[k] = u[k] + rate*grad[k]
	}
	center(next)
	if n := norm(next); n > p.r {
		for k := range next {
			next[k] *= p.r / n
		}
	}
	return next
}

// center subtracts the mean of x from each of its numbers: P·x.
func center(x []float64) {
	var mean float64
	for _, a := range x {
		mean += a
	}
	mean /= float64(len(x))
	for k := range x {
		x[k] -= mean
	}
}
