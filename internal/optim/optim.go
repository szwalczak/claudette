// Package optim updates the parameters of a model from their gradients: an
// Optimizer takes one step at the learning rate that a Schedule gives for that
// step, after the training loop has clipped the gradients at a global norm.
// The plan and derivations are in tasks/05-deep.md (D8–D10; derivations
// 8–12). SGD with L2 regularization and the drop of the rate are phase 4's
// (tasks/04-mlp.md, D7 and derivation 8), moved here from internal/mlp when
// phase 5 came to need more than one optimizer: SGD with momentum, Adam with
// L2, and AdamW with decoupled weight decay; and more than one schedule: a
// warmup and a cosine decay. Phase 11 stores an Adam's parameters in bf16,
// rounded to nearest or stochastically after each step (BF16, D12 of
// tasks/11-modern.md).
//
// Conventions:
//   - An optimizer is built from the parameters it updates, as PyTorch's are,
//     keeps them (the model's own, not copies) and owns their state (D8).
//   - Step reads every Grad and leaves it as it is: zeroing the gradients
//     before the next LossGrad is the caller's (D3 of tasks/04-mlp.md).
//   - Its state, what its steps have accumulated, is bytes that MarshalBinary
//     writes and UnmarshalBinary reads, for a checkpoint (D12 of
//     tasks/08-tinystories.md); its settings are not state.
//   - A bad argument is a programmer error and panics.
package optim

import (
	"fmt"
	"math"

	"tolk/internal/nn"
)

// Optimizer updates every parameter it was built with from its Grad, at the
// rate lr, which a Schedule supplies (D8). Grad is left as it is.
type Optimizer interface{ Step(lr float32) }

// Decayed reports whether L2 regularization and weight decay apply to p, in
// every optimizer (derivation 10): to a parameter of rank ≥ 2, a matrix that
// multiplies an input (the embeddings C and every W), and never to a vector,
// which shifts or scales (a bias b, a norm's γ and β). It is phase 4's rule,
// which named C, W₁ and W₂ by hand.
func Decayed(p *nn.Param) bool { return len(p.W.Shape) >= 2 }

// ValidRate reports whether lr can be a learning rate: positive and finite,
// 0 < lr ≤ math.MaxFloat32, which NaN is not. The schedules check their rates
// with it when they are built, and a training loop the rate of every step it
// will take.
func ValidRate(lr float32) bool { return lr > 0 && lr <= math.MaxFloat32 }

// checkRate panics unless lr is a ValidRate; what names the caller.
func checkRate(what string, lr float32) {
	if !ValidRate(lr) {
		panic(fmt.Sprintf("optim: %s: rate %v, want a positive finite number", what, lr))
	}
}
