package micrograd

import (
	"fmt"

	"tolk/internal/tensor"
)

// Activation is the function a neuron applies to its weighted sum z.
type Activation int

const (
	Linear Activation = iota // z itself: no node is added
	Tanh                     // tanh z
	ReLU                     // max(0, z)
)

// apply returns act(z): z itself for Linear, otherwise a new node.
// It panics for an Activation other than the three above.
func (act Activation) apply(z *Value) *Value {
	switch act {
	case Linear:
		return z
	case Tanh:
		return z.Tanh()
	case ReLU:
		return z.ReLU()
	}
	panic(fmt.Sprintf("micrograd: unknown activation %d", act))
}

// Neuron maps n inputs x₁ … xₙ to one output
//
//	z = w₁x₁ + … + wₙxₙ + b    out = act(z)
//
// with one weight per input and a bias. The weights and the bias are leaves,
// the parameters that training changes. A neuron has no gradient code of its
// own: Backward applies the chain rule through the Mul, Sum and activation
// nodes that Forward builds, which gives
//
//	∂out/∂wᵢ = act′(z)·xᵢ    ∂out/∂b = act′(z)    ∂out/∂xᵢ = act′(z)·wᵢ
//
// with act′(z) = 1 for Linear, 1 − tanh²z for Tanh, and 1 if z > 0, else 0,
// for ReLU.
type Neuron struct {
	W   []*Value // weights w₁ … wₙ, one per input
	B   *Value   // bias b
	Act Activation
}

// newNeuron returns a neuron with nin inputs whose weights w₁ … wₙ and then
// bias b are the next nin + 1 samples u of r mapped to U(−1, 1) as 2u − 1
// (D7).
func newNeuron(r *tensor.RNG, nin int, act Activation) *Neuron {
	uniform := func() *Value { return New(2*r.Float64() - 1) }
	n := &Neuron{W: make([]*Value, nin), Act: act}
	for i := range n.W {
		n.W[i] = uniform()
	}
	n.B = uniform()
	return n
}

// Forward returns act(Σᵢ wᵢxᵢ + b) as a new graph on top of x and the
// neuron's parameters: n Mul nodes, one Sum (D4) and, unless Act is Linear,
// one activation node. It panics if len(x) differs from the number of
// weights.
func (n *Neuron) Forward(x []*Value) *Value {
	if len(x) != len(n.W) {
		panic(fmt.Sprintf("micrograd: neuron with %d weights got %d inputs", len(n.W), len(x)))
	}
	terms := make([]*Value, len(n.W)+1)
	for i, w := range n.W {
		terms[i] = w.Mul(x[i])
	}
	terms[len(n.W)] = n.B
	return n.Act.apply(Sum(terms...))
}

// Layer is nout neurons that read the same nin inputs, so it maps nin values
// to nout.
type Layer struct {
	Neurons []*Neuron
}

// Forward returns the output of each neuron on x, in order.
func (l *Layer) Forward(x []*Value) []*Value {
	out := make([]*Value, len(l.Neurons))
	for i, n := range l.Neurons {
		out[i] = n.Forward(x)
	}
	return out
}

// MLP is a multilayer perceptron: a chain of layers, each reading the outputs
// of the one before.
type MLP struct {
	Layers []*Layer
}

// NewMLP returns an MLP with nin inputs and one layer per entry of nouts,
// nouts[i] neurons wide: 2-16-16-1 is NewMLP(r, 2, []int{16, 16, 1}, act).
// The hidden layers use act; the last one is Linear, so its outputs are raw
// scores. Layer i has (nin_i + 1)·nouts[i] parameters, where nin_i is the
// width of the layer before. All are drawn from U(−1, 1) in the order
// Parameters lists them, so the same seed gives the same MLP.
func NewMLP(r *tensor.RNG, nin int, nouts []int, act Activation) *MLP {
	m := &MLP{Layers: make([]*Layer, len(nouts))}
	for i, nout := range nouts {
		if i == len(nouts)-1 {
			act = Linear
		}
		m.Layers[i] = &Layer{Neurons: make([]*Neuron, nout)}
		for j := range nout {
			m.Layers[i].Neurons[j] = newNeuron(r, nin, act)
		}
		nin = nout
	}
	return m
}

// Forward returns the outputs of the last layer on x, one per neuron, as a
// new graph. It panics if len(x) is not the MLP's number of inputs.
func (m *MLP) Forward(x []*Value) []*Value {
	for _, l := range m.Layers {
		x = l.Forward(x)
	}
	return x
}

// Parameters returns every weight and bias of the MLP: layer by layer, neuron
// by neuron, each neuron's weights and then its bias. These are the leaves the
// graph is built from, not copies, so a training step reads their Grad and
// changes their Data.
func (m *MLP) Parameters() []*Value {
	var ps []*Value
	for _, l := range m.Layers {
		for _, n := range l.Neurons {
			ps = append(ps, n.W...)
			ps = append(ps, n.B)
		}
	}
	return ps
}

// ZeroGrad sets the gradient of every parameter to 0. Backward adds to the
// gradients of leaves (D5), so each training step calls ZeroGrad before
// Backward; without it, a step would see the sum of all gradients so far
// (derivation 4).
func ZeroGrad(params []*Value) {
	for _, p := range params {
		p.Grad = 0
	}
}

// Leaves returns a new leaf for each number in xs, in order: the input of
// Forward for one data point.
func Leaves(xs []float64) []*Value {
	vs := make([]*Value, len(xs))
	for i, x := range xs {
		vs[i] = New(x)
	}
	return vs
}

// MSE returns the mean squared error of the scores against the labels
// (derivation 8):
//
//	L = (1/n)·Σᵢ (sᵢ − yᵢ)²    ∂L/∂sᵢ = 2(sᵢ − yᵢ)/n
//
// It is built from Sub, Pow, Sum and Mul, so its gradient comes from theirs.
// Every score is pulled toward its label, even one already on the right side
// with a margin. The MSE of no scores is 0·(1/0) = NaN. It panics if
// len(scores) != len(ys).
func MSE(scores []*Value, ys []float64) *Value {
	return meanLoss(scores, ys, func(s *Value, y float64) *Value { return s.Sub(New(y)).Pow(2) })
}

// Hinge returns the mean hinge (max-margin) loss of the scores against labels
// ±1 (derivation 8):
//
//	L = (1/n)·Σᵢ max(0, 1 − yᵢsᵢ)    ∂L/∂sᵢ = −yᵢ/n if yᵢsᵢ < 1, else 0
//
// It is built as ReLU(1 − y·s) per point, so its gradient comes from the ops;
// at the kink yᵢsᵢ = 1 it is 0, as ReLU′(0) is (D6). A point on the right side
// with a margin of at least 1 adds nothing to the loss or the gradient: only
// points near the boundary or on its wrong side move it. The hinge loss of no
// scores is NaN. It panics if len(scores) != len(ys).
func Hinge(scores []*Value, ys []float64) *Value {
	return meanLoss(scores, ys, func(s *Value, y float64) *Value { return New(1).Sub(New(y).Mul(s)).ReLU() })
}

// meanLoss returns (1/n)·Σᵢ f(sᵢ, yᵢ) over the n scores: the terms f builds,
// one Sum, and a product with the constant 1/n. For n = 0 that is
// 0·(1/0) = NaN. It panics if len(scores) != len(ys).
func meanLoss(scores []*Value, ys []float64, f func(s *Value, y float64) *Value) *Value {
	checkLabels(scores, ys)
	terms := make([]*Value, len(scores))
	for i, s := range scores {
		terms[i] = f(s, ys[i])
	}
	return Sum(terms...).Mul(New(1 / float64(len(scores))))
}

// Accuracy returns the fraction of points classified correctly, those whose
// score has the sign of the label: yᵢ·sᵢ > 0 for labels ±1 (D8). A score of 0,
// on the decision boundary, or NaN counts as wrong. The accuracy of no points
// is 0/0 = NaN. It panics if len(scores) != len(ys).
func Accuracy(scores []*Value, ys []float64) float64 {
	checkLabels(scores, ys)
	var correct int
	for i, s := range scores {
		if ys[i]*s.Data > 0 {
			correct++
		}
	}
	return float64(correct) / float64(len(scores))
}

// checkLabels panics unless there is one label per score.
func checkLabels(scores []*Value, ys []float64) {
	if len(scores) != len(ys) {
		panic(fmt.Sprintf("micrograd: %d scores but %d labels", len(scores), len(ys)))
	}
}
