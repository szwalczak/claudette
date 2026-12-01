package optim

import (
	"fmt"
	"math"

	"tolk/internal/nn"
)

// SGD is stochastic gradient descent with momentum and L2 regularization (D8;
// derivation 8, and derivation 8 of tasks/04-mlp.md). One Step at the rate η
// updates every parameter element by element in float32, with the velocity v
// of the element (0 before the first step), the momentum μ and λ = l2:
//
//	v ← μ·v + (∂L/∂w + λ·w),   w ← w − η·v   for a decayed parameter (Decayed): C and every W
//	v ← μ·v + ∂L/∂b,           b ← b − η·v   for the others: the biases, γ and β
//
// So v_t = Σ_k μ^(t−k)·g_k, which for a constant gradient g tends to
// g/(1 − μ): momentum multiplies the rate by 1/(1 − μ). With μ = 0 there is
// no velocity and the step is w ← w − η·(∂L/∂w + λ·w), phase 4's; with a zero
// gradient it multiplies a decayed weight by 1 − ηλ: for SGD, L2
// regularization is weight decay.
type SGD struct {
	params       []*nn.Param
	momentum, l2 float32
	velocity     [][]float32 // one per parameter, of its size; nil for μ = 0
}

// NewSGD returns SGD over params with the momentum μ and the L2
// regularization λ = l2. The params are kept, not copied, so that a Step
// changes the model they came from; for μ ≠ 0 it allocates a velocity of
// their size.
//
// Panics unless 0 ≤ momentum < 1 and l2 is finite and ≥ 0.
func NewSGD(params []*nn.Param, momentum, l2 float32) *SGD {
	if !(momentum >= 0 && momentum < 1) { // NaN is neither
		panic(fmt.Sprintf("optim: NewSGD: momentum %v, want 0 ≤ μ < 1", momentum))
	}
	if !(l2 >= 0 && l2 <= math.MaxFloat32) {
		panic(fmt.Sprintf("optim: NewSGD: l2 %v, want a finite number ≥ 0", l2))
	}
	o := &SGD{params: params, momentum: momentum, l2: l2}
	if momentum != 0 {
		o.velocity = zeros(params)
	}
	return o
}

// sgdPrefix starts the state of an SGD.
const sgdPrefix = "sgd:"

// MarshalBinary returns the state of o (D12 of tasks/08-tinystories.md): "sgd:"
// and the velocity of every parameter in order, as float32 little-endian;
// without momentum there is none, and the state is "sgd:" alone. The momentum
// and λ are what o was built with, not state. It never returns an error.
func (o *SGD) MarshalBinary() ([]byte, error) {
	return appendFloats([]byte(sgdPrefix), o.velocity), nil
}

// UnmarshalBinary sets the state of o to b, which MarshalBinary wrote of an SGD
// over parameters of the same sizes and with momentum as o has it, or without
// as o has none, so that o steps from there as that one would have. It returns
// an error, and leaves o as it was, unless b starts with "sgd:" and is as long
// as o's velocity.
func (o *SGD) UnmarshalBinary(b []byte) error {
	n := 0
	if o.velocity != nil {
		n = 4 * count(o.params)
	}
	data, err := stateData("SGD", sgdPrefix, b, n)
	if err != nil {
		return err
	}
	readFloats(data, o.velocity)
	return nil
}

// Step updates every parameter from its Grad at the rate lr, and leaves Grad
// as it is. Without momentum each update is written as phase 4's Model.Step
// wrote it, w -= lr * (g + l2*w): Go may fuse x·y + z into one rounding, and
// does on arm64, so the same expression is what keeps phase 4's numbers to the
// bit (D8; TestPhase4Logs of internal/trainer decides, not a reading of the code).
// A vector's l2 is 0, and g + 0·w is g.
func (o *SGD) Step(lr float32) {
	for k, p := range o.params {
		l2 := o.l2
		if !Decayed(p) {
			l2 = 0
		}
		if o.velocity == nil {
			for i, g := range p.Grad.Data {
				p.W.Data[i] -= lr * (g + l2*p.W.Data[i])
			}
			continue
		}
		mu, v := o.momentum, o.velocity[k]
		for i, g := range p.Grad.Data {
			v[i] = mu*v[i] + (g + l2*p.W.Data[i])
			p.W.Data[i] -= lr * v[i]
		}
	}
}
