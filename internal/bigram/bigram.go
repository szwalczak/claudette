// Package bigram is the first language model of the project: the probability of
// the next character given only the previous one, a V × V matrix of transition
// probabilities, built twice: by counting (bigram.go), and by a neural model
// that learns a table of logits by gradient descent (model.go, train.go).
// The plan and derivations are in tasks/03-bigram.md. tasks/04-mlp.md added
// CountAt and NLLAt, which count and score the targets of a chunked split, and
// Baseline, the counted bigram that the MLP of phase 4 is compared with; and it
// moved the softmax, the cross-entropy and the draw of a sample, first written
// here, to internal/nn. tasks/08-tinystories.md added CountRanges, NLLRanges and
// BaselineRanges, which read a text as a model reads it, at positions held as
// runs, so that a corpus of 550 million tokens is counted without a copy or a
// list; and tasks/09-inference.md Losses, the loss of each position, from
// which a report reads the standard error of the baseline's test.
//
// Conventions:
//   - A text is a []int of token ids in [0, V) (internal/tokenizer), or the
//     []uint16 that a model reads (D5 of tasks/08-tinystories.md).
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

	"tolk/internal/dataset"
	"tolk/internal/nn"
	"tolk/internal/tensor"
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

// CountAt counts the pairs (ids[t−1], ids[t]) for the positions t in pos: the
// counts of the targets of one part of a split (D1 of tasks/04-mlp.md), each
// with the character before it, which may lie in a chunk of another part.
//
// Contract:
//   - Σ C = len(pos); a position listed twice is counted twice
//   - Count(ids, v) = CountAt(ids, [1, 2, …, len(ids)−1], v)
//
// Panics if a position is outside [1, len(ids)) or an id of its pair is
// outside [0, v).
func CountAt(ids, pos []int, v int) *Counts {
	c := &Counts{V: v, C: make([]int, v*v)}
	for _, t := range pos {
		i, j := pairAt("CountAt", ids, t, v)
		c.C[i*v+j]++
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
	v := vocabSize("NLL", p)
	if len(ids) < 2 {
		return math.NaN()
	}
	p = p.Contiguous()
	var sum float64
	for t := 1; t < len(ids); t++ {
		i, j := pairAt("NLL", ids, t, v)
		sum -= math.Log(float64(p.Data[i*v+j]))
	}
	return sum / float64(len(ids)-1)
}

// NLLAt returns the mean negative log-likelihood, in nats, of the targets at
// the positions pos of the text ids under the transition matrix p, each given
// the character before it (D1 of tasks/04-mlp.md):
//
//	L = −(1/N) Σ_{t ∈ pos} ln P[ids[t−1], ids[t]],   N = len(pos)
//
// Contract:
//   - NLL(p, ids) = NLLAt(p, ids, [1, 2, …, len(ids)−1]), bit for bit: the same
//     loop over the same terms, in the same order
//   - +Inf if some pair has P = 0; NaN if pos is empty
//   - the sum is taken in float64, in the order of pos
//
// A p that is a view is read through Contiguous.
//
// Panics unless p is a square matrix, every position is in [1, len(ids)) and
// both ids of its pair are in [0, V).
func NLLAt(p *tensor.Tensor, ids, pos []int) float64 {
	v := vocabSize("NLLAt", p)
	p = p.Contiguous()
	var sum float64
	for _, t := range pos {
		i, j := pairAt("NLLAt", ids, t, v)
		sum -= math.Log(float64(p.Data[i*v+j]))
	}
	return sum / float64(len(pos))
}

// alphas is the grid of α of the counting baselines of phase 4 (step 1 of
// tasks/04-mlp.md): each counting model is scored at the α of the grid that
// gives it the lowest val loss.
var alphas = []float64{0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 2}

// Baseline returns the val loss of the bigram counted at the train positions
// (CountAt) and scored at the val positions (NLLAt), at the α of the grid
// 0.001, 0.003, …, 1, 2 (alphas) that gives the lowest val loss, and that α:
// the baseline of done-when item 2 of
// tasks/04-mlp.md, which cmd/mlp prints next to the MLP.
//
// Panics as CountAt and NLLAt do.
func Baseline(ids, train, val []int, v int) (loss, alpha float64) {
	c := CountAt(ids, train, v)
	return bestAlpha(func(alpha float64) float64 { return NLLAt(c.Probs(alpha), ids, val) })
}

// CountRanges is CountAt of a text as a model reads it, uint16 (D5 of
// tasks/08-tinystories.md), at positions held as runs (D6 there): it counts the
// pairs (text[t−1], text[t]) for the positions t of pos, with no list of them and
// no copy of the text. So the 550 million train positions of TinyStories cost the
// table alone.
//
// Contract: CountRanges(text, pos, v) = CountAt(dataset.Ints(text), pos.List(), v).
//
// Panics if a position is outside [1, len(text)) or an id of its pair is
// outside [0, v).
func CountRanges(text []uint16, pos dataset.Ranges, v int) *Counts {
	c := &Counts{V: v, C: make([]int, v*v)}
	for _, run := range pos.Runs() {
		for t := run.Lo; t < run.Hi; t++ {
			i, j := pairAt("CountRanges", text, t, v)
			c.C[i*v+j]++
		}
	}
	return c
}

// NLLRanges is NLLAt of a text as a model reads it at positions held as runs,
// as CountRanges is CountAt's.
//
// Contract:
//   - NLLRanges(p, text, pos) = NLLAt(p, dataset.Ints(text), pos.List()), bit for
//     bit: the same terms in the same order, ascending
//   - +Inf if some pair has P = 0; NaN if pos is empty
//
// Panics as NLLAt does.
func NLLRanges(p *tensor.Tensor, text []uint16, pos dataset.Ranges) float64 {
	v := vocabSize("NLLRanges", p)
	p = p.Contiguous()
	var sum float64
	for _, run := range pos.Runs() {
		for t := run.Lo; t < run.Hi; t++ {
			i, j := pairAt("NLLRanges", text, t, v)
			sum -= math.Log(float64(p.Data[i*v+j]))
		}
	}
	return sum / float64(pos.Len())
}

// Losses returns the loss of every position of pos, in order, under the
// transition matrix p: the terms of NLLAt, one per position, of a text as a
// model reads it,
//
//	ℓₜ = −ln P[text[t−1], text[t]]   (nats)
//
// so that a test number's standard error can be read from how they spread over
// the segments of a text (derivation 10 of tasks/09-inference.md).
//
// Contract:
//   - their sum in order, over len(pos), is NLLAt(p, dataset.Ints(text), pos),
//     bit for bit
//   - +Inf for a pair with P = 0; no positions give none
//
// A p that is a view is read through Contiguous.
//
// Panics as NLLAt does.
func Losses(p *tensor.Tensor, text []uint16, pos []int) []float64 {
	v := vocabSize("Losses", p)
	p = p.Contiguous()
	losses := make([]float64, len(pos))
	for k, t := range pos {
		i, j := pairAt("Losses", text, t, v)
		losses[k] = -math.Log(float64(p.Data[i*v+j]))
	}
	return losses
}

// BaselineRanges is Baseline of a text as a model reads it, its train and val
// held as runs: the bigram counted at the train positions (CountRanges), scored
// at the val positions (NLLRanges) at the α of the grid that suits val best. It
// gives Baseline's loss and α, bit for bit, and is the line that the models of
// tasks/08-tinystories.md have to beat on the tokens of the stories.
//
// Panics as CountRanges and NLLRanges do.
func BaselineRanges(text []uint16, train, val dataset.Ranges, v int) (loss, alpha float64) {
	c := CountRanges(text, train, v)
	return bestAlpha(func(alpha float64) float64 { return NLLRanges(c.Probs(alpha), text, val) })
}

// bestAlpha returns the lowest val(α) over alphas, and its α: the first of a
// tie, and the first α if every loss is +Inf or NaN. A NaN never wins against
// a number.
func bestAlpha(val func(alpha float64) float64) (loss, alpha float64) {
	loss, alpha = val(alphas[0]), alphas[0]
	for _, a := range alphas[1:] {
		if l := val(a); l < loss || math.IsNaN(loss) && !math.IsNaN(l) {
			loss, alpha = l, a
		}
	}
	return loss, alpha
}

// pairAt returns the pair (ids[t−1], ids[t]) that ends at position t, of a
// text of ints or of uint16. who names the caller in the panic for a position
// outside [1, len(ids)) or an id outside [0, v).
func pairAt[ID int | uint16](who string, ids []ID, t, v int) (i, j int) {
	if t < 1 || t >= len(ids) {
		panic(fmt.Sprintf("bigram: %s: position %d is outside [1, %d)", who, t, len(ids)))
	}
	i, j = int(ids[t-1]), int(ids[t])
	if i < 0 || i >= v || j < 0 || j >= v {
		panic(fmt.Sprintf("bigram: %s: pair (%d, %d) at position %d is outside [0, %d)", who, i, j, t, v))
	}
	return i, j
}

// Sample walks the Markov chain of p (derivation 4): starting from the id
// first, it draws n times the next id from the row of the previous one (with
// nn.Draw), and returns the n ids drawn. first itself is not part of the
// result.
//
//	idₜ₊₁ ~ P[idₜ, ·],   id₀ = first
//
// Contract:
//   - an entry with P = 0 is never drawn: with α = 0 every pair of the sample
//     occurs in the training text, except after a character that has no
//     successor there (its row is uniform)
//   - the same p, seed, first and n give the same sample; the draws consume n
//     values of rng.Float64, one per id
//   - n = 0 gives an empty sample
//   - a long sample has the letter frequencies of the training text, and under
//     P its loss approaches the entropy rate Σᵢ πᵢ H(Pᵢ), which for the MLE is
//     the training loss
//
// p must be row-stochastic: every row non-negative and summing to 1. Only the
// rows that the walk enters are read, and a view is read through Contiguous.
//
// Panics unless p is a square matrix, first is in [0, V), n ≥ 0 and each row
// that the walk enters has a positive entry.
func Sample(p *tensor.Tensor, rng *tensor.RNG, first, n int) []int {
	v := vocabSize("Sample", p)
	if first < 0 || first >= v {
		panic(fmt.Sprintf("bigram: Sample: first = %d is outside [0, %d)", first, v))
	}
	if n < 0 {
		panic(fmt.Sprintf("bigram: Sample: n = %d, want n ≥ 0", n))
	}
	p = p.Contiguous()
	ids := make([]int, n)
	prev := first
	for t := range ids {
		prev = nn.Draw(p.Data[prev*v:(prev+1)*v], rng.Float64())
		ids[t] = prev
	}
	return ids
}

// vocabSize returns V for a V×V matrix p. who names the caller in the panic
// for any other shape.
func vocabSize(who string, p *tensor.Tensor) int {
	if len(p.Shape) != 2 || p.Shape[0] != p.Shape[1] {
		panic(fmt.Sprintf("bigram: %s: P has shape %v, want a square matrix", who, p.Shape))
	}
	return p.Shape[0]
}
