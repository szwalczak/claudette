package symmetry

// What a step puts along the leaf through a pair: step 2 of
// tasks/12c-symmetry.md, by derivation 3 and its Results.

// Drift is what an Adam's step puts along the compact orbit through a pair,
// the leaf that the loss cannot see (step 2 of tasks/12c-symmetry.md):
//
//   - Share, ‖T(Ω)‖²/‖U‖² of the direction U = m̂/(√v̂ + ε) (Pair.Orbit): the
//     part of the step's square that moves along the leaf;
//   - First, the same of the first moment m̂, the direction before the
//     preconditioner: each gradient in it was orthogonal to the leaf where it
//     was taken (derivation 1), so only the path since puts it there;
//   - Sin2, sin²θ of the angle θ between U and m̂ over the pair's entries:
//     the part of U's square that the preconditioner turned away from m̂.
//
// Writing U = π⊙m̂ with π = 1/(√v̂ + ε), the part of U along m̂ is π̄·m̂, π̄ the
// mean of π weighted by m̂², and the rest π̄·δ⊙m̂, δ = π/π̄ − 1, so that
// sin²θ = s²/(1 + s²), s² the m̂²-weighted variance of δ: the spread of
// Adam's 1/√v̂ over the pair, where the step is. If what the preconditioner
// turns has no relation to the leaf, it lands there at the isotropic rate
// (Null), and
//
//	Share ≈ (1 − Sin2)·First + Sin2·Null
//
// the prediction of step 2's Results.
type Drift struct {
	Share, First, Sin2 float64
}

// Drift returns the Drift of the direction U = (ux, uy) whose first moment
// is M = (mx, my), at p; its ratios are NaN where U or M is 0. Sin2 is
// ‖U − c·M‖²/‖U‖² with c = ⟨U, M⟩/‖M‖², which keeps a small angle's digits
// that 1 − cos² would cancel; M's scale, m against m̂, changes nothing.
//
// Panics unless p's slices fit its shape and U and M are velocities of it,
// and as Orbit does.
func (p *Pair) Drift(ux, uy, mx, my []float64) Drift {
	p.check("Drift", ux, uy)
	p.check("Drift", mx, my)
	uu, mm := dot(ux, ux)+dot(uy, uy), dot(mx, mx)+dot(my, my)
	c := (dot(ux, mx) + dot(uy, my)) / mm
	var rest float64
	for _, side := range [][2][]float64{{ux, mx}, {uy, my}} {
		for i, v := range side[0] {
			r := v - c*side[1][i]
			rest += r * r
		}
	}
	return Drift{Share: p.shareOf(ux, uy), First: p.shareOf(mx, my), Sin2: rest / uu}
}

// Null returns the share along the compact orbit through p of a velocity
// whose law does not change under the rotations of the pair's n·k + k·m
// entries, an isotropic Gaussian among them:
//
//	r/D,   r = k(k − 1)/2, or k/2 with Torus,   D = n·k + k·m
//
// exactly in expectation, since such a U/‖U‖ is uniform on the sphere and the
// orbit's tangent is a subspace of dimension r. For an iid Gaussian U the
// share is Beta(r/2, (D − r)/2), of variance NullVariance. r is the orbit's
// dimension where P = S + R has no two directions dead together (Orbit); a
// pair with such directions has a smaller one.
//
// Panics unless p's slices fit its shape.
func (p *Pair) Null() float64 {
	r, d := p.dims("Null")
	return r / d
}

// NullVariance returns the variance of the share of an iid Gaussian velocity
// at p, Beta(r/2, (D − r)/2)'s: 2r(D − r)/(D²(D + 2)), with r and D as Null
// has them. Its relative spread, about √(2/r), is 6.4% at S's r = 496 and 35%
// on the torus of M's scores, r = 16.
//
// Panics unless p's slices fit its shape.
func (p *Pair) NullVariance() float64 {
	r, d := p.dims("NullVariance")
	return 2 * r * (d - r) / (d * d * (d + 2))
}

// dims returns the dimension r of p's compact orbit and D of its entries;
// what names the caller for a panic.
func (p *Pair) dims(what string) (r, d float64) {
	p.check(what, nil, nil)
	k := float64(p.K)
	r = k * (k - 1) / 2
	if p.Torus {
		r = k / 2
	}
	return r, float64(p.N*p.K + p.K*p.M)
}

// shareOf returns the share of a velocity U along p's compact orbit,
// ‖T(Ω)‖²/‖U‖² (Orbit).
func (p *Pair) shareOf(ux, uy []float64) float64 {
	_, sq := p.Orbit(ux, uy)
	return sq / (dot(ux, ux) + dot(uy, uy))
}
