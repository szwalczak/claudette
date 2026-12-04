package symmetry

import "math"

// u32 is the unit roundoff of float32, 2⁻²⁴: a stored weight is the exact
// result of its step within u32 of it, relatively.
const u32 = 0x1p-24

// Balance returns D = S − R = XᵀX − Y·Yᵀ, k×k and symmetric to the bit: what
// gradient flow conserves (derivation 1 of tasks/12c-symmetry.md), and what
// weight decay and an optimizer's part along the leaves move (derivation 2).
//
// Panics unless p's slices fit its shape.
func (p *Pair) Balance() []float64 {
	s, r := p.Gram()
	for i := range s {
		s[i] -= r[i]
	}
	return s
}

// Parts is one step's change of a pair's balance, D' − D, in the three parts
// of derivation 2 of tasks/12c-symmetry.md, each k×k and symmetric to the
// bit, and Floor, the bound on how far the balance of the stored float32
// weights can be from their sum.
type Parts struct {
	Optimizer, Decay, Finite []float64
	Floor                    float64
}

// Sum returns Optimizer + Decay + Finite, the step's change of the balance in
// exact arithmetic.
func (s Parts) Sum() []float64 {
	d := make([]float64, len(s.Optimizer))
	for i := range d {
		d[i] = s.Optimizer[i] + s.Decay[i] + s.Finite[i]
	}
	return d
}

// BalanceStep returns the parts of the change of p's balance under the step
// of an optimizer with decoupled decay, at the rate η and the decay λ, along
// the direction U = (ux, uy):
//
//	X' = X − η·(U_X + λ·X_w),   Y' = Y − η·(U_Y + λ·Y_w)
//
// with X_w the decayed rows of X (DecX) and Y_w the decayed columns of Y
// (DecY), the others 0. With S_w = X_wᵀX_w, R_w = Y_w·Y_wᵀ and sym A =
// (A + Aᵀ)/2, derivation 2 expands X'ᵀX' − Y'·Y'ᵀ into
//
//	D' − D = −2η·sym N(U)                                          Optimizer
//	         − ηλ(2 − ηλ)·(S_w − R_w)                                Decay
//	         + η²·[U_XᵀU_X − U_Y·U_Yᵀ + 2λ·sym(X_wᵀU_X − U_Y·Y_wᵀ)]   Finite
//
// an identity, since a decayed row of X and a bias row share no entry, so
// XᵀX_w = S_w (and so for Y). Each bracket is a balance or a moment of a pair
// of p's shape: S_w − R_w is the balance of (X_w, Y_w), U_XᵀU_X − U_Y·U_Yᵀ that
// of U, and X_wᵀU_X − U_Y·Y_wᵀ the moment of U at (X_w, Y_w). SGD with L2 is
// this step with U = G and λ its L2, whose Optimizer part is 0 to rounding
// (derivation 1); AdamW is it with U its direction and λ its decay; Adam with
// L2 has λ = 0, its L2 inside U.
//
// Floor bounds ‖D̃' − D − Sum‖, D̃' the balance of X' and Y' stored in
// float32. A stored entry is x' + e with |e| ≤ u₃₂·(|x'| + 2η·|v|), V = U +
// λ·X_w the step's velocity: one rounding of the result, and for SGD's
// float32 arithmetic two of its update, η·v and v itself. Then
// ‖X̃'ᵀX̃' − X'ᵀX'‖ ≤ 2‖X'‖·‖E‖ + ‖E‖², so
//
//	Floor = 2u₃₂·[‖X'‖·(‖X'‖ + 2η‖V_X‖) + ‖Y'‖·(‖Y'‖ + 2η‖V_Y‖)]·(1 + 2u₃₂)
//
// the last factor for ‖E‖² and the float64 sums, both far smaller. It is a
// worst case (Cauchy–Schwarz): roundings of random sign add as a square root.
//
// Panics unless p's slices fit its shape and (ux, uy) is a velocity of it.
func (p *Pair) BalanceStep(ux, uy []float64, eta, lambda float64) Parts {
	p.check("BalanceStep", ux, uy)
	k := p.K
	w := Pair{X: make([]float64, len(p.X)), Y: make([]float64, len(p.Y)), N: p.N, K: k, M: p.M}
	for i := range p.N {
		if p.DecX[i] {
			copy(w.X[i*k:(i+1)*k], p.X[i*k:(i+1)*k])
		}
	}
	for i := range k {
		for j := range p.M {
			if p.DecY[j] {
				w.Y[i*p.M+j] = p.Y[i*p.M+j]
			}
		}
	}
	u := Pair{X: ux, Y: uy, N: p.N, K: k, M: p.M}
	opt, decay, cross, fin := sym(p.Moment(ux, uy), k), w.Balance(), sym(w.Moment(ux, uy), k), u.Balance()
	c := eta * lambda * (2 - eta*lambda) // 1 − (1 − ηλ)², without its cancellation
	for i := range opt {
		opt[i] *= -2 * eta
		decay[i] *= -c
		fin[i] = eta * eta * (fin[i] + 2*lambda*cross[i])
	}
	return Parts{Optimizer: opt, Decay: decay, Finite: fin,
		Floor: 2 * u32 * (stepFloor(p.X, w.X, ux, eta, lambda) + stepFloor(p.Y, w.Y, uy, eta, lambda)) * (1 + 2*u32)}
}

// stepFloor returns ‖x'‖·(‖x'‖ + 2η‖v‖) for one factor x, its decayed part
// xw and its direction ux: v = ux + λ·xw and x' = x − η·v.
func stepFloor(x, xw, ux []float64, eta, lambda float64) float64 {
	var after, vel float64
	for i := range x {
		v := ux[i] + lambda*xw[i]
		a := x[i] - eta*v
		after += a * a
		vel += v * v
	}
	after = math.Sqrt(after)
	return after * (after + 2*eta*math.Sqrt(vel))
}

// sym returns (a + aᵀ)/2 of a k×k matrix, symmetric to the bit.
func sym(a []float64, k int) []float64 {
	s := make([]float64, len(a))
	for i := range k {
		for j := i; j < k; j++ {
			v := (a[i*k+j] + a[j*k+i]) / 2
			s[i*k+j], s[j*k+i] = v, v
		}
	}
	return s
}
