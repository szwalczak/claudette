package scaling

import (
	"fmt"
	"math"

	"tolk/internal/gpt"
)

// The family of sizes of the isoFLOP runs (D10 of tasks/11-modern.md).
const (
	familyV  = 4096 // TinyStories' tokens (D2)
	familyT  = 256  // the context (D2)
	familyDh = 32   // d/k: k heads of 32
)

// Forward returns the FLOPs of a token's forward pass through a GPT of the
// shape c (derivation 4 of tasks/11-modern.md), two for each multiply-add of
// a product, with w and h the widths of the MLP, c.Fc1Out() and c.Hidden(),
// and k = G·d_h the columns of K and of V (c.KV(), derivation 8 there):
//
//	fwd = 2·L·(d·(d + 2k) + d² + d·w + h·d) + 2·L·(2·T·d) + 2·d·V
//
// In GPT-2's layout k = d and w = h = 4d, and fwd = 24·L·d² + 4·L·T·d +
// 2·d·V. With SwiGLU w = 2h, so the MLP's 16d² becomes 6dh: at S, 258,048 a
// block in the place of 262,144. With G < H heads of keys and values Proj's
// 6d² becomes 2d·(d + 2k): at S, 2·128·(128 + 64) = 49,152 at G = 1, in the
// place of 98,304.
//
// Its three terms are:
//   - the block's four matrices: Proj d×(d + 2k), Out d×d, Fc₁ d×w and Fc₂
//     h×d;
//   - attention: a row of Q against all T keys of each head, Q·Kᵀ, and its
//     sum over all T values, A·V, the masked half included, as nn.Attention
//     computes them, whatever G is, since each head of queries reads its
//     group's keys and values;
//   - the head, d×V.
//
// It leaves out the elementwise work of the norms, the activation, SwiGLU's
// gate times its value among it, the softmax and RoPE's turns, about 6d a
// token in a block (derivation 3 of tasks/11-modern.md), and the tables'
// lookups, which multiply nothing. An untied head costs what a tied one does,
// and so does dropout. A training token costs 3·fwd: the backward pass makes
// two products for each one of the forward pass.
func Forward(c gpt.Config) int64 {
	d := float64(c.D)
	_, k := c.KV()
	block := d*(d+2*float64(k)) + d*d + d*float64(c.Fc1Out()) + float64(c.Hidden())*d
	return int64(forward(float64(c.V), float64(c.T), d, float64(c.L), block))
}

// forward is Forward's count at real V, T, d and L, with block the weights
// of a block's four matrices, d·(d + 2k) + d² + d·w + h·d, 12d² in GPT-2's
// layout. It is exact in float64 at integers below 2⁵³, which every GPT here
// is far below.
func forward(v, t, d, l, block float64) float64 { return 2*l*block + 4*l*t*d + 2*d*v }

// Family returns the model k of the family of D10: d = 32k, L = k and k
// heads of 32, at V = 4096 and T = 256, in GPT-2's layout with a tied head
// and without dropout. k = 4 is S, and k = 6 phase 8's deeper M.
//
// Panics unless k ≥ 1.
func Family(k int) gpt.Config {
	if k < 1 {
		panic(fmt.Sprintf("scaling: Family(%d), want k ≥ 1", k))
	}
	return gpt.Config{V: familyV, T: familyT, D: familyDh * k, Heads: k, L: k}
}

// FamilySize returns the size of the family's model at a real k (D10,
// derivation 6): n, its parameters, Chinchilla's count; nonEmb, its blocks'
// alone, Kaplan's count; and fwd, the FLOPs of a token's forward pass, as
// Forward counts them. With d = 32k and L = k each is a polynomial in k:
//
//	n      = (V + T)·d + 2d + L·(12d² + 13d) = 12288k³ + 416k² + 139328k
//	nonEmb =                  L·(12d² + 13d) = 12288k³ + 416k²
//	fwd    = 24·L·d² + 4·L·T·d + 2·d·V       = 24576k³ + 32768k² + 262144k
//
// nonEmb leaves out the two tables, V·d and T·d, and the final LayerNorm's
// 2d, as derivation 6 defines Kaplan's count. At an integer k the three are
// gpt.Model.NumParams of Family(k), its blocks' parameters and
// Forward(Family(k)), exactly; between two integers they are what the
// vertex of an isoFLOP curve needs, which falls between two sizes.
func FamilySize(k float64) (n, nonEmb, fwd float64) {
	d, l := familyDh*k, k
	nonEmb = l * (12*d*d + 13*d)
	n = (familyV+familyT)*d + 2*d + nonEmb
	return n, nonEmb, forward(familyV, familyT, d, l, 12*d*d)
}

// Tokens returns D = c/(3·fwd(k)), the tokens that a budget of c FLOPs
// trains the family's model k on, at a real k > 0 (D10, derivation 6): a
// training token costs 3·fwd (Forward).
func Tokens(c, k float64) float64 {
	_, _, fwd := FamilySize(k)
	return c / (3 * fwd)
}

// Count is a way to count the parameters of the family's model, and so the
// N of an isoFLOP curve and of a law (derivation 6): Chinchilla's, every
// parameter, or Kaplan's, the blocks' alone. At a small size the embedding
// is much of N, 74% at k = 2 and 15% at k = 8, so the two counts put the
// optimum at other sizes and give the power laws other exponents.
type Count int

const (
	Chinchilla Count = iota // every parameter: FamilySize's n
	Kaplan                  // the blocks' alone: FamilySize's nonEmb
)

// String names the count as Results does: Chinchilla's count or Kaplan's.
func (c Count) String() string {
	if c == Kaplan {
		return "Kaplan's count"
	}
	return "Chinchilla's count"
}

// N returns the parameters of the family's model at a real k ≥ 0 in the
// count c, FamilySize's n or nonEmb.
func (c Count) N(k float64) float64 {
	n, nonEmb, _ := FamilySize(k)
	if c == Kaplan {
		return nonEmb
	}
	return n
}

// K returns the real k at which the family's model has n parameters in the
// count c: N's inverse, by bisection (derivation 6). It is how a vertex's
// N_opt, which falls between two sizes, becomes a size k* and its D_opt.
//
// Both counts are polynomials in k with coefficients ≥ 0 and a positive
// term of degree 1 or 2 (FamilySize), so N is 0 at k = 0 and grows with k,
// and one k has N(k) = n. K brackets it in [0, hi], doubling hi from 1 until
// N(hi) ≥ n, and halves the bracket until no float64 lies between its ends.
// It returns the upper end: a k with N(k) ≥ n and N(k⁻) < n, where k⁻ is
// the float64 below k, so N(k) is n to the rounding of N.
//
// Panics unless n is finite and above 0.
func (c Count) K(n float64) float64 {
	if !(n > 0 && n <= math.MaxFloat64) {
		panic(fmt.Sprintf("scaling: Count.K(%v), want a finite n > 0", n))
	}
	lo, hi := 0.0, 1.0
	for c.N(hi) < n {
		lo, hi = hi, 2*hi
	}
	for {
		mid := lo + (hi-lo)/2
		if mid <= lo || mid >= hi {
			return hi
		}
		if c.N(mid) < n {
			lo = mid
		} else {
			hi = mid
		}
	}
}
