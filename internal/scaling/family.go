package scaling

import (
	"fmt"

	"llm/internal/gpt"
)

// The family of sizes of the isoFLOP runs (D10 of tasks/11-modern.md).
const (
	familyV  = 4096 // TinyStories' tokens (D2)
	familyT  = 256  // the context (D2)
	familyDh = 32   // d/k: k heads of 32
)

// Forward returns the FLOPs of a token's forward pass through a GPT of the
// shape c, in GPT-2's layout (derivation 4 of tasks/11-modern.md), two for
// each multiply-add of a product:
//
//	fwd = 2·L·(3d² + d² + 4d² + 4d²) + 2·L·(2·T·d) + 2·d·V
//	    = 24·L·d² + 4·L·T·d + 2·d·V
//
// Its three terms are:
//   - the block's four matrices: Proj d×3d, Out d×d, Fc₁ d×4d and Fc₂ 4d×d;
//   - attention: a row of Q against all T keys of each head, Q·Kᵀ, and its
//     sum over all T values, A·V, the masked half included, as nn.Attention
//     computes them;
//   - the head, d×V.
//
// It leaves out the elementwise work of the norms, GELU and the softmax, and
// the tables' lookups, which multiply nothing. An untied head costs what a
// tied one does, and so does dropout. A training token costs 3·fwd: the
// backward pass makes two products for each one of the forward pass.
func Forward(c gpt.Config) int64 {
	return int64(forward(float64(c.V), float64(c.T), float64(c.D), float64(c.L)))
}

// forward is Forward's count at real V, T, d and L, exact in float64 at
// integers below 2⁵³, which every GPT here is far below.
func forward(v, t, d, l float64) float64 { return 24*l*d*d + 4*l*t*d + 2*d*v }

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
	return n, nonEmb, forward(familyV, familyT, d, l)
}
