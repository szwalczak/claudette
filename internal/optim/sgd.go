package optim

import (
	"fmt"
	"math"

	"llm/internal/nn"
)

// SGD is stochastic gradient descent with L2 regularization (D8; derivation 8
// of tasks/04-mlp.md). One Step at the rate η updates every parameter element
// by element in float32:
//
//	w ← w − η·(∂L/∂w + λ·w)   for a decayed parameter (Decayed): C and every W
//	b ← b − η·∂L/∂b           for the others: the biases
//
// With a zero gradient a decayed weight shrinks by the factor 1 − ηλ per step:
// for SGD, L2 regularization is weight decay. Momentum comes in step 8.
type SGD struct {
	params []*nn.Param
	l2     float32
}

// NewSGD returns SGD over params with the momentum μ and the L2
// regularization λ = l2. The params are kept, not copied, so that a Step
// changes the model they came from.
//
// Panics unless momentum is 0 (step 8 brings μ ≠ 0) and l2 is finite and ≥ 0.
func NewSGD(params []*nn.Param, momentum, l2 float32) *SGD {
	if momentum != 0 {
		panic(fmt.Sprintf("optim: NewSGD: momentum %v, want 0 (momentum comes in step 8 of tasks/05-deep.md)", momentum))
	}
	if !(l2 >= 0 && l2 <= math.MaxFloat32) { // NaN is neither
		panic(fmt.Sprintf("optim: NewSGD: l2 %v, want a finite number ≥ 0", l2))
	}
	return &SGD{params: params, l2: l2}
}

// Step updates every parameter from its Grad at the rate lr, and leaves Grad
// as it is. Each update is written as phase 4's Model.Step wrote it,
// w -= lr * (g + l2*w) and w -= lr * g: Go may fuse x·y + z into one rounding,
// and does on arm64, so the same expression is what keeps phase 4's numbers
// to the bit (D8; TestPhase4Logs of internal/mlp decides, not a reading of
// the code).
func (o *SGD) Step(lr float32) {
	for _, p := range o.params {
		if Decayed(p) {
			l2 := o.l2
			for i, g := range p.Grad.Data {
				p.W.Data[i] -= lr * (g + l2*p.W.Data[i])
			}
			continue
		}
		for i, g := range p.Grad.Data {
			p.W.Data[i] -= lr * g
		}
	}
}
