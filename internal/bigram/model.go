package bigram

import (
	"fmt"
	"slices"

	"llm/internal/tensor"
)

// Pairs is the training data of a bigram model: the examples (X[k], Y[k]),
// "Y[k] follows X[k]", each with a weight (D7). Weight = nil weighs every pair
// 1. The loss of a model on Pairs is the weighted mean Σₖ wₖ ℓₖ / Σₖ wₖ.
type Pairs struct {
	X, Y   []int
	Weight []float32
}

// AllPairs returns the N = len(ids) − 1 consecutive pairs (ids[t], ids[t+1])
// of a text, in order, each with weight 1: the honest per-example data, one
// row of logits per character. X and Y are copies, so ids may change later.
// A text of fewer than two ids has no pairs.
func AllPairs(ids []int) Pairs {
	n := max(len(ids)-1, 0) // the number of pairs
	// ids[len(ids)−n:] is ids[1:] when there are pairs, and empty, not out of
	// range, for an empty text.
	return Pairs{X: slices.Clone(ids[:n]), Y: slices.Clone(ids[len(ids)-n:])}
}

// Pairs returns every distinct pair (i, j) of the counted text once, weighted
// by its count Cᵢⱼ (D7), in row-major order: i, then j. The order is fixed, so
// the float sums of a loss over them are the same on every run.
//
// Contract:
//   - at most V² pairs, and Σ weights = Σ C = N
//   - a model has the same loss and gradient on c.Pairs() as on AllPairs of the
//     counted text, up to the order of the sums: the data enter a bigram model
//     only through C (derivation 2)
//   - a count is exact as a float32 weight up to 2²⁴ = 16,777,216
func (c *Counts) Pairs() Pairs {
	var p Pairs
	for i := range c.V {
		for j := range c.V {
			if n := c.C[i*c.V+j]; n > 0 {
				p.X = append(p.X, i)
				p.Y = append(p.Y, j)
				p.Weight = append(p.Weight, float32(n))
			}
		}
	}
	return p
}

// Model is the neural bigram model (D6): a V×V table of logits W, whose row i
// becomes P(next | previous = i) through a softmax. Gradient descent on the
// cross-entropy moves W (step 7); the counting model is the minimum it
// approaches.
//
// W and Grad are contiguous V×V tensors. W starts at 0, the uniform model;
// Grad holds ∂L/∂W after LossGrad.
type Model struct {
	V       int
	W, Grad *tensor.Tensor
}

// NewModel returns a model over a vocabulary of v ids with W = 0, so every
// row of Probs is uniform and the loss of any data is ln V.
func NewModel(v int) *Model {
	return &Model{V: v, W: tensor.New(v, v), Grad: tensor.New(v, v)}
}

// Loss returns the weighted mean cross-entropy of the pairs p (derivation 6):
//
//	L = Σₖ wₖ (LSE(W[xₖ]) − W[xₖ, yₖ]) / Σₖ wₖ
//
// It is forward only: Grad is left as it is.
//
// Panics if an id of p is outside [0, V), X and Y differ in length, or the
// weights are not as softmaxCE wants them (B of them, finite, ≥ 0, with a
// positive sum; so p must have at least one pair).
func (m *Model) Loss(p Pairs) float64 {
	return softmaxCE(m.gather(p.X), p.Y, p.Weight, nil)
}

// LossGrad returns Loss(p) and sets Grad to ∂L/∂W (derivation 7): the gradient
// of each example's logits, dZ[k] = (wₖ/W)(softmax(W[xₖ]) − onehot(yₖ)), added
// into the row of W that the example read,
//
//	∂L/∂W[i] = Σ_{k: xₖ = i} dZ[k]
//
// which is Xᵀ·dZ for the one-hot matrix X, without the zeros. Rows of W that
// no pair reads get 0. Grad is overwritten, not accumulated.
//
// Panics as Loss does.
func (m *Model) LossGrad(p Pairs) float64 {
	z := m.gather(p.X)
	dz := tensor.New(z.Shape...)
	loss := softmaxCE(z, p.Y, p.Weight, dz)
	m.scatterAdd(p.X, dz)
	return loss
}

// Probs returns the model's V×V transition matrix, the softmax of every row of
// W (derivation 5), computed in float64 and rounded once to float32:
//
//	P[i][j] = e^(W[i][j]−mᵢ) / Σₖ e^(W[i][k]−mᵢ),   mᵢ = maxₖ W[i][k]
//
// It is row-stochastic for any finite W, and it is what NLL and Sample take
// (D4).
func (m *Model) Probs() *tensor.Tensor {
	v := m.V
	p := tensor.New(v, v)
	e := make([]float64, v)
	for i := range v {
		_, s := expShifted(m.W.Data[i*v:(i+1)*v], e)
		for j := range v {
			p.Data[i*v+j] = float32(e[j] / s)
		}
	}
	return p
}

// gather returns the logits of the examples whose previous ids are x, a new
// len(x)×V matrix with Z[k] = W[x[k]] (derivation 7): the product X·W of the
// one-hot matrix X with W, at the cost of a copy. Panics if an id is outside
// [0, V).
func (m *Model) gather(x []int) *tensor.Tensor {
	v := m.V
	z := tensor.New(len(x), v)
	for k, i := range x {
		if i < 0 || i >= v {
			panic(fmt.Sprintf("bigram: Model: id %d of pair %d is outside [0, %d)", i, k, v))
		}
		copy(z.Data[k*v:(k+1)*v], m.W.Data[i*v:(i+1)*v])
	}
	return z
}

// scatterAdd sets Grad to Xᵀ·dz for the one-hot matrix X of x (derivation 7):
// row k of dz is added into row x[k] of Grad. The sums run in float64, left to
// right, and are rounded once to float32 (D7), so a row read by 10⁵ examples
// does not carry a float32 running sum. dz is len(x)×V and x is in [0, V), as
// gather has checked.
func (m *Model) scatterAdd(x []int, dz *tensor.Tensor) {
	v := m.V
	sum := make([]float64, v*v)
	for k, i := range x {
		row := sum[i*v : (i+1)*v]
		for j, g := range dz.Data[k*v : (k+1)*v] {
			row[j] += float64(g)
		}
	}
	for c, s := range sum {
		m.Grad.Data[c] = float32(s)
	}
}
