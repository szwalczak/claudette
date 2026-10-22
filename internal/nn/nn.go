// Package nn is the machinery of the neural models from phase 4 on: trainable
// parameters, layers with a Forward and a hand-derived Backward, softmax with
// cross-entropy, and the draw of a sample from a distribution. The plan and
// derivations are in tasks/04-mlp.md. Softmax, cross-entropy and the draw were
// written and derived for the bigram model of phase 3 (tasks/03-bigram.md,
// derivations 4–6), and moved here when the MLP became their second user.
//
// Conventions:
//   - Tensors are float32. Sums that a loss or a probability depends on run in
//     float64 and round once to float32.
//   - Gradients accumulate: a Backward adds into the Grad of its parameters,
//     until ZeroGrad (D3).
//   - A shape that does not fit and an id outside the vocabulary are programmer
//     errors and panic.
package nn

import (
	"fmt"

	"llm/internal/tensor"
)

// Param is a trainable tensor W and the gradient of the loss with respect to
// it, Grad, of the same shape (D3 of tasks/04-mlp.md). Backward passes add
// into Grad, so it holds the sum over every Backward since the last ZeroGrad.
// Both are contiguous, so a layer or an update can loop over W.Data and
// Grad.Data side by side.
type Param struct{ W, Grad *tensor.Tensor }

// NewParam returns a Param with the weights w, kept and not copied, and a
// gradient of zeros of w's shape. Panics unless w is contiguous.
func NewParam(w *tensor.Tensor) *Param {
	if !w.IsContiguous() {
		panic(fmt.Sprintf("nn: NewParam: a view of shape %v, want a contiguous tensor", w.Shape))
	}
	return &Param{W: w, Grad: tensor.New(w.Shape...)}
}

// ZeroGrad sets every entry of Grad to 0 and leaves W alone.
func (p *Param) ZeroGrad() {
	clear(p.Grad.Data)
}
