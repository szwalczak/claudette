package symmetry

import (
	"io"
	"slices"
	"strconv"

	"tolk/internal/gpt"
	"tolk/internal/optim"
	"tolk/internal/tensor"
)

// Step 5 of tasks/12c-symmetry.md: AdamW with its part along the leaves
// taken out of every step (derivation 8).

// Horizontal returns the horizontal part of the velocity U = (ux, uy) at p,
// U less its orthogonal projection on the tangent of the compact orbit
// through p (Orbit), and the share of U's square that it took out:
//
//	U_h = U − T(Ω),   share = ‖T(Ω)‖²/‖U‖²
//
// with Ω and ‖T(Ω)‖² of Orbit, on O(k) or with Torus on RoPE's torus
// (derivations 3, 4 and 8 of tasks/12c-symmetry.md). Then, within Orbit's
// rounding:
//
//   - skew N(U_h) = 0, and with Torus its part in the torus's algebra: U_h is
//     orthogonal to the orbit, and Orbit of U_h is 0;
//   - ⟨G, U_h⟩ = ⟨G, U⟩ for a gradient G, since ⟨G, T(Ω)⟩ = ⟨N(G), Ω⟩ and
//     N(G) = 0 (derivation 1): the loss's first-order change is U's;
//   - ‖U_h‖² = ‖U‖² − ‖T(Ω)‖², the projection being orthogonal.
//
// Where the part along the orbit is 0, at k = 1 among others, whose O(1) has
// no orbit, Ω and T(Ω) are 0 and U_h is U to the bit. The share is NaN for U = 0. ux and uy are not
// changed.
//
// Panics unless p's slices fit its shape and (ux, uy) is a velocity of it,
// and as Orbit does.
func (p *Pair) Horizontal(ux, uy []float64) (hx, hy []float64, share float64) {
	omega, sq := p.Orbit(ux, uy)
	hx, hy = slices.Clone(ux), slices.Clone(uy)
	tx, ty := p.Tangent(omega)
	for i, v := range tx {
		hx[i] -= v
	}
	for i, v := range ty {
		hy[i] -= v
	}
	return hx, hy, sq / (dot(ux, ux) + dot(uy, uy))
}

// Horizontal is horizontal AdamW (derivation 8 of tasks/12c-symmetry.md, D5),
// an optim.Optimizer: its Step is an Adam's Moments, then for every head's
// two pairs the horizontal part of their direction at the weights before the
// step (Pair.Horizontal), then Apply of every parameter with its direction,
// AdamW's decay added as Apply adds it. So:
//
//   - each pair moves across the leaves only: its direction has no part
//     along the compact orbit, O(d_h) or RoPE's torus for the scores, and
//     the loss's first-order change is the Adam's;
//   - decay is left as it is, being horizontal already: ⟨(X_w, Y_w), T(Ω)⟩ =
//     ⟨S_w − R_w, Ω⟩ = 0, a symmetric matrix against a skew one;
//   - every number outside the heads' pairs moves as under the Adam alone, to
//     the bit, and so does every number at d_h = 1, where O(1) has no orbit.
//
// A head's values and scores, and the heads, occupy disjoint entries, so
// their projections commute. Each pair is projected from the weights and
// the direction alone, on every core, one pair a unit (tensor.ParallelFor),
// so a run has the same bits at any number of workers. It keeps no state of
// its own, no warm start of the eigenvectors among it (derivation 8): its
// state is the Adam's (m and v of the raw gradients), and MarshalBinary and
// UnmarshalBinary are the Adam's, so a checkpoint resumes a run under it to
// the bit.
//
// Each step writes one CSV row, if it has a writer (writeShares): step, the
// step's index from 0 as a Schedule counts it; lr; then name.share for every
// pair, the share of the Adam's direction that the step took out
// (Pair.Horizontal), the pairs named and ordered as HeadPairs names them. It
// is the Drift's Share of Watch for AdamW's own direction.
type Horizontal struct {
	split
	rows
}

// NewHorizontal returns the horizontal AdamW of a, an Adam built from m's
// parameters (or some of them, each of m's), which writes its CSV into w, the
// header at the first step, or nothing if w is nil. The Adam is kept, as is m:
// Step moves m's weights through it.
//
// Panics for a model whose heads Heads refuses (GQA, LoRA), and unless every
// block's Proj and Out, where the heads live, are among a's parameters.
func NewHorizontal(a *optim.Adam, m *gpt.Model, w io.Writer) *Horizontal {
	return &Horizontal{split: newSplit("NewHorizontal", a, m), rows: newRows(w)}
}

// Step takes horizontal AdamW's step at the rate lr, and writes its row.
func (x *Horizontal) Step(lr float32) {
	step := x.adam.Steps()
	x.adam.Moments(x.dir)
	shares := x.project()
	x.apply(lr)
	x.writeShares(x.model, step, lr, shares)
}

// project replaces the direction of every head's two pairs by its
// horizontal part at the weights, and returns the share that each pair's
// projection took out, in HeadPairs' order.
func (x *Horizontal) project() []float64 {
	ws := flatten(Heads(x.model))
	hs := heads(x.model, x.direction)
	shares := make([]float64, len(ws))
	tensor.ParallelFor(len(hs), func(i int) {
		h := &hs[i]
		h.Values.X, h.Values.Y, shares[2*i] = ws[2*i].Horizontal(h.Values.X, h.Values.Y)
		h.Scores.X, h.Scores.Y, shares[2*i+1] = ws[2*i+1].Horizontal(h.Scores.X, h.Scores.Y)
		put(x.model, h, x.direction, "Horizontal")
	})
	return shares
}

// writeShares writes the row of a step of the shares' CSV of Horizontal
// and Rotated: step, the step's index from 0 as a Schedule counts it, which is
// the steps that the Adam took before it, those of a run it resumed among
// them; lr; and each pair's share. Before the first row it writes the
// header: step, lr and name.share for every pair of m, in HeadPairs' order.
func (r *rows) writeShares(m *gpt.Model, step int, lr float32, shares []float64) {
	if !r.begun {
		_, names := HeadPairs(Heads(m))
		h := []string{"step", "lr"}
		for _, n := range names {
			h = append(h, n+".share")
		}
		r.write(h)
		r.begun = true
	}
	row := []string{strconv.Itoa(step), format(float64(lr))}
	for _, s := range shares {
		row = append(row, format(s))
	}
	r.write(row)
}
