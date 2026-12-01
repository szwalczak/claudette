package nn

import (
	"fmt"
	"math"

	"tolk/internal/tensor"
)

// RotaryBase is the base of Rotary's frequencies, 10,000, as Su et al. (2021)
// and LLaMA take it (D6 of tasks/11-modern.md).
const RotaryBase = 10000

// Rotary is rotary positions, RoPE (Su et al. 2021): derivation 3 of
// tasks/11-modern.md. It turns each vector of a head's queries and keys by its
// position, so that the product of a query at m and a key at n depends on m
// and n only through n − m. A vector x of d_h numbers is d_h/2 pairs
// (x₂ᵢ, x₂ᵢ₊₁), interleaved as Su et al. write them, and at position p pair i
// turns by the angle φ = p·θᵢ, θᵢ = 10000^(−2i/d_h):
//
//	x′₂ᵢ   = x₂ᵢ·cos φ − x₂ᵢ₊₁·sin φ
//	x′₂ᵢ₊₁ = x₂ᵢ·sin φ + x₂ᵢ₊₁·cos φ
//
// that is x′ = R_p·x, R_p block-diagonal in the 2×2 rotations R(p·θᵢ). Each
// block has R(α)ᵀ = R(−α) and R(α)·R(β) = R(α + β), so q′ₘ·k′ₙ =
// qₘᵀ·R_(n−m)·kₙ. The map is linear in x, so given dX′ = ∂L/∂X′ the gradient
// is
//
//	dX = R_pᵀ·dX′ = R_(−p)·dX′
//
// the turn by the opposite angle, which Backward makes. Pair 0 turns by p
// radians, a wavelength of 2π positions, and the last pair the slowest: at
// d_h = 32, a wavelength of about 35,300.
//
// Contract:
//   - the table's angles p·θᵢ and their cos and sin are float64, and each pair
//     is computed in float64 from the float32 inputs and rounds once: an
//     output lies within half its ulp, plus about 10⁻¹⁶·(|x₂ᵢ| + |x₂ᵢ₊₁|)
//     from the table, of the exact turn of its inputs
//   - so a turn keeps each pair's norm, and Backward after Forward gives x
//     back, up to that rounding
//   - each pair alone: a NaN or an infinity reaches its own pair only
//   - position 0 gives back every number that is not 0, to the bit, as
//     cos 0 = 1 and sin 0 = 0; a zero may change its sign there
//   - each entry of the table is computed from p and i alone, so a result does
//     not depend on the positions that earlier calls used, nor, as each row
//     is computed alone, on the number of cores
//
// The table holds the positions 0 … P−1, the most that a call has used, and a
// call past them grows it, which allocates; another call allocates no tensor.
// A cache that rolls (KV.Drop) turns every new row at a new position, so its
// table grows with the sequence, 8·d_h bytes a position, as append grows a
// slice (derivation 9 of tasks/11-modern.md).
// The blocks of a model share one Rotary (D6). A call may grow the table, so
// two calls must not run at the same time.
type Rotary struct {
	dh       int
	theta    []float64 // θᵢ, for i < d_h/2
	cos, sin []float64 // of p·θᵢ, at p·d_h/2 + i, for the positions p that the table holds
}

// NewRotary returns the turns of a head of dh numbers, with an empty table.
//
// Panics unless dh is even and ≥ 2: RoPE turns pairs.
func NewRotary(dh int) *Rotary {
	if dh < 2 || dh%2 != 0 {
		panic(fmt.Sprintf("nn: NewRotary: d_h = %d, want an even number ≥ 2: RoPE turns pairs", dh))
	}
	r := &Rotary{dh: dh, theta: make([]float64, dh/2)}
	for i := range r.theta {
		r.theta[i] = math.Pow(RotaryBase, -float64(2*i)/float64(dh))
	}
	return r
}

// Dh returns d_h, the numbers of a head that r turns.
func (r *Rotary) Dh() int { return r.dh }

// Forward turns, in place, the first cols columns of every row of z, cut into
// vectors of d_h: row k is at position n₀ + k mod t, so B windows of t rows
// each start at n₀. Attention turns the Q and K columns of Proj's output, the
// first d + G·d_h, of windows from position 0, or of the rows of an Extend
// from the position after those that its cache holds.
//
// Panics unless z is a contiguous matrix of B·t rows, B ≥ 1 and t ≥ 1, cols
// is a multiple of d_h from d_h to z's columns, and n₀ ≥ 0.
func (r *Rotary) Forward(z *tensor.Tensor, cols, t, n0 int) { r.turn("Forward", z, cols, t, n0, 1) }

// Backward turns dz in place as Forward turns z, by the opposite angles: the
// gradient of what Forward read, given that of what it wrote (dX = R_(−p)·dX′).
// It holds no parameters and keeps nothing, so it needs no Forward before it.
//
// Panics as Forward does.
func (r *Rotary) Backward(dz *tensor.Tensor, cols, t, n0 int) {
	r.turn("Backward", dz, cols, t, n0, -1)
}

// turn is Forward at sign = 1 and Backward at sign = −1, the sign of every
// sin: exact, so a turn back uses the table's own numbers. pass names the
// method in a panic. It grows the table to n₀ + t positions first, then turns
// the rows by blocks, on every core for a large z.
func (r *Rotary) turn(pass string, z *tensor.Tensor, cols, t, n0 int, sign float64) {
	if len(z.Shape) != 2 || !z.IsContiguous() || t < 1 || z.Shape[0] < 1 || z.Shape[0]%t != 0 {
		panic(fmt.Sprintf("nn: Rotary.%s: z has shape %v, want a contiguous matrix of B·t rows with B ≥ 1, for t = %d", pass, z.Shape, t))
	}
	width := z.Shape[1]
	if cols < r.dh || cols%r.dh != 0 || cols > width || n0 < 0 {
		panic(fmt.Sprintf("nn: Rotary.%s: cols = %d of %d and n₀ = %d, want a multiple of d_h = %d up to %d, and n₀ ≥ 0", pass, cols, width, n0, r.dh, width))
	}
	r.grow(n0 + t)
	half := len(r.theta)
	byRows(z.Shape[0], cols, func(lo, hi int) {
		for k := lo; k < hi; k++ {
			at := (n0 + k%t) * half
			cos, sin := r.cos[at:at+half], r.sin[at:at+half]
			row := z.Data[k*width : k*width+cols]
			for v := 0; v < cols; v += r.dh {
				x := row[v : v+r.dh]
				for i, c := range cos {
					s := sign * sin[i]
					x0, x1 := float64(x[2*i]), float64(x[2*i+1])
					x[2*i], x[2*i+1] = float32(x0*c-x1*s), float32(x0*s+x1*c)
				}
			}
		}
	})
}

// Table returns the cos and the sin of the angles p·θᵢ by which Forward turns
// pair i at position p, for the positions p < n, at p·d_h/2 + i: the table,
// grown to n positions first. The GPU's model rounds them once to float32 (D7
// of tasks/11-modern.md). The slices are the Rotary's own, capped, to be read
// until a call grows the table again.
//
// Panics unless n ≥ 0.
func (r *Rotary) Table(n int) (cos, sin []float64) {
	if n < 0 {
		panic(fmt.Sprintf("nn: Rotary.Table: n = %d positions, want ≥ 0", n))
	}
	r.grow(n)
	k := n * len(r.theta)
	return r.cos[:k:k], r.sin[:k:k]
}

// grow makes the table hold the positions 0 … n−1, computing the entries of
// those it lacks, each from its p and i alone.
func (r *Rotary) grow(n int) {
	for p := len(r.cos) / len(r.theta); p < n; p++ {
		for _, theta := range r.theta {
			s, c := math.Sincos(float64(p) * theta)
			r.cos, r.sin = append(r.cos, c), append(r.sin, s)
		}
	}
}
