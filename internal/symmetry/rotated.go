package symmetry

import (
	"io"

	"tolk/internal/gpt"
	"tolk/internal/nn"
	"tolk/internal/optim"
	"tolk/internal/tensor"
)

// Rotated is AdamW in a basis of each head's pairs drawn once from Haar
// measure (D9 of tasks/12c-symmetry.md): OrthoAdam restricted to the heads,
// an optim.Optimizer. With Q a pair's basis, k×k orthogonal, Adam runs on
// the coordinates (X·Q, Qᵀ·Y) in the place of (X, Y). Its Step
//
//  1. turns the gradient of every pair into its basis, G ← (G_X·Q, Qᵀ·G_Y),
//     in place, rounded to float32, since ∂L/∂(X·Q) = G_X·Q;
//  2. takes the Adam's Moments of every parameter, from those gradients;
//  3. turns each pair's direction back, U ← (U'_X·Qᵀ, Q·U'_Y);
//  4. applies every parameter with its direction (optim.Adam.Apply).
//
// Decay is the same in either basis, since Q mixes a pair's k hidden
// coordinates and AdamW decays whole rows of X and columns of Y. So a pair
// moves as AdamW would move (X·Q, Qᵀ·Y), turned back: it keeps AdamW's drift
// along the leaf, but toward the coordinates of Q rather than of the head.
// Every number outside the heads' pairs moves as under the Adam alone, to the
// bit. The turn is a change of the optimizer's coordinates and keeps the
// model's function whatever Q is, RoPE's scores, which O(d_h) does not keep,
// among them.
//
// After Step the gradients of the pairs are left turned. The Adam's state is
// of the turned gradients, and the bases are drawn from the seed again, so
// Rotated keeps no state of its own: MarshalBinary and UnmarshalBinary are
// the Adam's, and a checkpoint resumes a run under Rotated of the same seed
// to the bit (not under the Adam alone, whose m and v are of the raw
// gradients). Each pair is turned alone on every core, so a run has the same
// bits at any number of workers.
//
// Each step writes one CSV row, if it has a writer, as Horizontal does:
// step, lr and name.share for every pair, the share of the direction turned
// back along the compact orbit through the weights before the step (Orbit),
// which is Watch's Share of the direction that the step takes.
type Rotated struct {
	split
	rows
	qs [][]float64 // the basis of every pair, k×k, in HeadPairs' order
}

// NewRotated returns AdamW a in bases drawn from tensor.NewRNG(seed), one
// Haar matrix of O(d_h) for each of m's pairs in HeadPairs' order (Haar),
// which writes its CSV into w, or nothing if w is nil. The Adam is kept, as is
// m: Step moves m's weights through it.
//
// Panics as NewHorizontal does.
func NewRotated(a *optim.Adam, m *gpt.Model, seed uint64, w io.Writer) *Rotated {
	x := &Rotated{split: newSplit("NewRotated", a, m), rows: newRows(w)}
	rng := tensor.NewRNG(seed)
	for _, p := range flatten(Heads(m)) {
		x.qs = append(x.qs, Haar(rng, p.K))
	}
	return x
}

// Basis returns the basis Q of pair i, in HeadPairs' order: Rotated's own
// slice, which the caller must not change.
func (x *Rotated) Basis(i int) []float64 { return x.qs[i] }

// Step takes the step of AdamW in the pairs' bases at the rate lr, and
// writes its row.
func (x *Rotated) Step(lr float32) {
	step, ws := x.adam.Steps(), flatten(Heads(x.model))
	turnPairs(x, grads, false)
	x.adam.Moments(x.dir)
	turnPairs(x, x.direction, true)
	ds := flatten(heads(x.model, x.direction))
	shares := make([]float64, len(ws))
	tensor.ParallelFor(len(ws), func(i int) { shares[i] = ws[i].shareOf(ds[i].X, ds[i].Y) })
	x.apply(lr)
	x.writeShares(x.model, step, lr, shares)
}

// Turn turns head i's two pairs, of Heads' order, into Rotated's bases:
// (X·Q, Qᵀ·Y) for each, its values' with the basis of pair 2i and its
// scores' with that of pair 2i + 1, as HeadPairs orders them. A pair's Gram
// matrices become Qᵀ·S·Q and Qᵀ·R·Q: what Rotated's Adam sees of the head.
func (x *Rotated) Turn(h *Head, i int) { x.turn(h, i, false) }

// turn turns head i's two pairs into their bases, or with back out of them,
// (X·Qᵀ, Q·Y).
func (x *Rotated) turn(h *Head, i int, back bool) {
	for j, p := range []*Pair{&h.Values, &h.Scores} {
		q := x.qs[2*i+j]
		qt := transpose(q, p.K, p.K)
		if back {
			p.Act(qt, q)
		} else {
			p.Act(q, qt)
		}
	}
}

// turnPairs turns every pair of the numbers that of picks from x's model
// into its basis, or with back out of it, and puts them back, one head a
// unit on every core.
func turnPairs[F number](x *Rotated, of func(*nn.Param) []F, back bool) {
	hs := heads(x.model, of)
	tensor.ParallelFor(len(hs), func(i int) {
		x.turn(&hs[i], i, back)
		put(x.model, &hs[i], of, "Rotated")
	})
}
