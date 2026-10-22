package nn

import "fmt"

// Draw inverts the cumulative distribution of the probabilities p at
// u ∈ [0, 1) (derivation 4 of tasks/03-bigram.md): it returns the first j with
// Σₖ≤ⱼ pₖ > u, summed in float64, left to right. A uniform u makes P(j) = pⱼ,
// so Draw(p, rng.Float64()) samples from p.
//
// Contract:
//   - an entry with p[j] = 0 is never returned: the sum does not move at j
//   - the rounding of float32 probabilities can leave their total below 1, and
//     a u above the total then finds no j; the result is the last j with
//     p[j] > 0 (not len(p)−1, which may be an impossible outcome)
//
// Panics if no entry of p is positive.
func Draw(p []float32, u float64) int {
	var cum float64
	for j, x := range p {
		cum += float64(x)
		if u < cum {
			return j
		}
	}
	for j := len(p) - 1; j >= 0; j-- {
		if p[j] > 0 {
			return j
		}
	}
	panic(fmt.Sprintf("nn: Draw: no entry of %v is positive", p))
}
