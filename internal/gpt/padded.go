package gpt

import (
	"fmt"
	"math"

	"tolk/internal/dataset"
)

// Padded is a batch of B windows that are given whole, not cut from one text
// (D7 and D9 of tasks/12-finetune.md): conversations, each its own window,
// padded on the right to the longest of their batch. X holds the B·T inputs,
// window b at X[b·T : (b+1)·T], Y the target of each row, and W its weight in
// the mean: 1 for a row that is scored, a reply's id or its <|end|>, and 0 for
// one that is not, a user's id, the template's or a pad (D6). Other weights
// weigh as nn.SoftmaxCrossEntropy's do. T is the windows' length, 1 ≤ T ≤
// Config.T, and row b·T + i sits at position i of its window, as in Forward.
//
// A row reads only the rows up to it in its window (causality), so a pad on
// the right changes no row before it, and a row of weight 0 sends back no
// gradient (derivations 1 and 3 there): a padded batch is its windows alone,
// each weighed by the sum of its weights.
//
// The plan names it Windows, which in this package names the ends of the
// windows of a text (phase 7).
type Padded struct {
	X, Y []uint16
	T    int
	W    []float32
}

// LossGradPadded returns the mean cross-entropy of the rows of p, weighed by
// their weights (derivation 1 of tasks/12-finetune.md),
//
//	L = Σ_r w_r ℓ_r / W,   W = Σ_r w_r,   ℓ_r = LSE(z_r) − z_r[y_r]
//
// and adds ∂L/∂θ into the Grad of every parameter θ, backpropagating
//
//	∂L/∂z_r = (w_r/W)·(p_r − e_{y_r})
//
// from nn.SoftmaxCrossEntropy. A row of weight 0 gets a dZ of exactly 0; it
// reaches the rows after it through attention alone, as their context. It is
// LossGrad's pass on windows that are given, with a weight on every row: given
// LossGrad's B windows of Config.T whole, every weight 1, it gives LossGrad's
// loss and gradient, to the bit. Gradients accumulate, and at p > 0 it draws
// masks, as LossGrad does.
//
// Panics unless p fits the model: 1 ≤ T ≤ Config.T, X of B ≥ 1 windows of T,
// Y and W of one entry a row, every id of X and Y in [0, V), every weight
// finite and ≥ 0, and W > 0; all of it before any pass. A model that diverged
// gives a loss that is not finite, without a panic, as LossGrad does.
func (m *Model) LossGradPadded(p Padded) float64 {
	p.Check(m.Config)
	m.targets = dataset.AppendInts(m.targets[:0], p.Y)
	return m.pass(m.ints(p.X), m.targets, p.T, p.W, m.drop, nil)
}

// LossPadded returns LossGradPadded's mean L and its weight W, from a pass
// without masks and without a gradient, as Loss is to LossGrad: an
// evaluation's. W is summed in float64 in the order of the rows, as
// nn.SoftmaxCrossEntropy sums it, so the mean over all the rows of many
// batches is Σ_b W_b·L_b / Σ_b W_b.
//
// Only the rows of weight > 0 go through the head (LogitsAt's rows, to the
// bit), which at GPT-2's V is most of a pass. A row of weight 0 adds an exact
// 0 to LossGradPadded's sums, so at p = 0 L is LossGradPadded's loss, to the
// bit.
//
// Panics as LossGradPadded does.
func (m *Model) LossPadded(p Padded) (mean, weight float64) {
	weight = p.Check(m.Config)
	m.rows, m.targets, m.weights = m.rows[:0], m.targets[:0], m.weights[:0]
	for r, w := range p.W {
		if w > 0 {
			m.rows = append(m.rows, r)
			m.targets = append(m.targets, int(p.Y[r]))
			m.weights = append(m.weights, w)
		}
	}
	return m.ce.Loss(m.LogitsAt(p.X, p.T, m.rows), m.targets, m.weights, nil), weight
}

// Check panics unless p fits a model of the shape c, as LossGradPadded
// requires, and returns W = Σ_r w_r, summed in float64 in the order of the
// rows, as nn.SoftmaxCrossEntropy sums it: so w_r/W is the cross-entropy's
// coefficient of row r, to the bit. The GPU's model checks its batches by it
// too (step 6 of tasks/12-finetune.md), so both refuse the same batches with
// the same messages.
func (p Padded) Check(c Config) float64 {
	n := len(p.X)
	if p.T < 1 || p.T > c.T || n == 0 || n%p.T != 0 {
		panic(fmt.Sprintf("gpt: Padded: %d inputs in windows of T = %d, want B ≥ 1 windows and 1 ≤ T ≤ %d", n, p.T, c.T))
	}
	if len(p.Y) != n || len(p.W) != n {
		panic(fmt.Sprintf("gpt: Padded: %d inputs, %d targets and %d weights, want one of each a row", n, len(p.Y), len(p.W)))
	}
	var total float64
	for r := range n {
		if int(p.X[r]) >= c.V || int(p.Y[r]) >= c.V {
			panic(fmt.Sprintf("gpt: Padded: row %d has the input %d and the target %d, want ids in [0, %d)", r, p.X[r], p.Y[r], c.V))
		}
		w := float64(p.W[r])
		if !(w >= 0 && !math.IsInf(w, 1)) { // NaN fails w >= 0
			panic(fmt.Sprintf("gpt: Padded: row %d has the weight %v, want a finite weight ≥ 0", r, w))
		}
		total += w
	}
	if !(total > 0) {
		panic("gpt: Padded: the weights sum to 0, so the mean loss is undefined")
	}
	return total
}
