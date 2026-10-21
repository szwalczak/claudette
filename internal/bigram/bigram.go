// Package bigram is the first language model of the project: the probability of
// the next character given only the previous one, a V × V matrix of transition
// probabilities. The counting model is here; the neural model, which learns the
// same matrix by gradient descent, joins it in this package.
// The plan and derivations are in tasks/03-bigram.md.
//
// Conventions:
//   - A text is a []int of token ids in [0, V) (internal/tokenizer).
//   - A model is anything that produces a V × V row-stochastic float32 tensor P,
//     P[i][j] = P(next = j | previous = i); NLL and Sample take that matrix (D4).
//   - Losses are mean negative log-likelihoods in nats (natural log); bits are
//     nats / ln 2.
//   - Counting and the construction of P run in float64 and round once to float32.
//   - An id outside [0, V) and a P of the wrong shape are programmer errors and
//     panic.
package bigram

import (
	"fmt"
	"math"

	"llm/internal/tensor"
)

// Counts is the count matrix of a text (derivation 1): C[i*V+j] is how many
// times character j directly follows character i. The loss of a text under any
// bigram model depends on the text only through C, so C is all the model sees
// of its training data.
type Counts struct {
	V int
	C []int // V×V, row-major
}

// Count counts the consecutive pairs (ids[t], ids[t+1]) of a text over the
// vocabulary [0, v).
//
// Contract:
//   - Σ C = max(len(ids)−1, 0): a text of fewer than two ids has no pair
//   - the last id of the text has no successor, so its row can stay empty
//
// Panics if an id is outside [0, v). The check matters: an id j = v would
// otherwise land silently on the cell (i+1, 0).
func Count(ids []int, v int) *Counts {
	for t, id := range ids {
		if id < 0 || id >= v {
			panic(fmt.Sprintf("bigram: Count: id %d at index %d is outside [0, %d)", id, t, v))
		}
	}
	c := &Counts{V: v, C: make([]int, v*v)}
	for t := 0; t+1 < len(ids); t++ {
		c.C[ids[t]*v+ids[t+1]]++
	}
	return c
}

// Probs returns the V×V matrix of additively smoothed probabilities
// (derivations 2 and 3):
//
//	Pᵢⱼ = (Cᵢⱼ + α) / (Nᵢ + αV),   Nᵢ = Σⱼ Cᵢⱼ
//
// Contract:
//   - α = 0 is the maximum likelihood estimate Cᵢⱼ/Nᵢ; α → ∞ is the uniform
//     matrix 1/V; α = 1 is Laplace's add-one smoothing
//   - every row sums to 1 (up to the rounding to float32)
//   - a row with Nᵢ = 0 has no data, and is uniform for every α, including 0
//   - with α = 0 a zero count stays a zero probability; with α > 0 every entry is
//     positive (float32 underflows only for α below about 10⁻⁴⁰·Nᵢ)
//
// Panics unless α ≥ 0 and α·V is finite (NaN and ±Inf included).
func (c *Counts) Probs(alpha float64) *tensor.Tensor {
	v := c.V
	if !(0 <= alpha && alpha*float64(v) <= math.MaxFloat64) {
		panic(fmt.Sprintf("bigram: Probs: alpha = %v, want 0 ≤ alpha with alpha·V finite", alpha))
	}
	p := tensor.New(v, v)
	for i := range v {
		row := c.C[i*v : (i+1)*v]
		n := 0
		for _, count := range row {
			n += count
		}
		a := alpha
		if n == 0 && a == 0 {
			a = 1 // an empty row: any pseudo-count gives the uniform row
		}
		denom := float64(n) + a*float64(v)
		for j, count := range row {
			p.Data[i*v+j] = float32((float64(count) + a) / denom)
		}
	}
	return p
}

// NLL returns the mean negative log-likelihood, in nats, of the text ids under
// the transition matrix p (derivation 1):
//
//	L = −(1/N) Σₜ ln P[ids[t], ids[t+1]],   N = len(ids) − 1
//
// Contract:
//   - NLL of the uniform matrix is ln V, for any text
//   - +Inf if some pair of the text has P = 0: one impossible event ruins the mean
//   - NaN if the text has fewer than two ids (a mean of nothing)
//   - the sum is taken in float64, left to right
//
// A p that is a view (a transposed matrix, say) is read through Contiguous.
//
// Panics unless p is a square matrix and both ids of every pair are in [0, V).
func NLL(p *tensor.Tensor, ids []int) float64 {
	if len(p.Shape) != 2 || p.Shape[0] != p.Shape[1] {
		panic(fmt.Sprintf("bigram: NLL: P has shape %v, want a square matrix", p.Shape))
	}
	v := p.Shape[0]
	if len(ids) < 2 {
		return math.NaN()
	}
	p = p.Contiguous()
	var sum float64
	for t := 0; t+1 < len(ids); t++ {
		i, j := ids[t], ids[t+1]
		if i < 0 || i >= v || j < 0 || j >= v {
			panic(fmt.Sprintf("bigram: NLL: pair (%d, %d) at index %d is outside [0, %d)", i, j, t, v))
		}
		sum -= math.Log(float64(p.Data[i*v+j]))
	}
	return sum / float64(len(ids)-1)
}
