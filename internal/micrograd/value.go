package micrograd

import "fmt"

// Value is one scalar node of a computation graph (decisions D2, D3).
//
// A leaf, made by New, is an input, a parameter or a constant. Every other
// node is made by an op, which computes Data from its operands and records
// them together with the local derivatives
//
//	local[i] = ∂Data/∂inputs[i]
//
// evaluated at the operands' values at that moment. That is all the backward
// pass needs: along each edge the chain rule is inputs[i].Grad += local[i]·Grad.
//
// Ops never change their operands, and a node's op, inputs and local
// derivatives are fixed when it is created. Changing a leaf's Data later does
// not update the nodes computed from it (their Data and local derivatives keep
// the old values): to evaluate at new values, build the graph again, as every
// training step does.
type Value struct {
	Data  float64 // the result of the forward pass
	Grad  float64 // ∂L/∂(this value) after L.Backward(); accumulates on leaves
	Label string  // optional name, shown by String

	op     string    // "+", "*", …; "" for a leaf
	inputs []*Value  // the operands in order; one node may appear twice (a·a)
	local  []float64 // local[i] = ∂Data/∂inputs[i]; len(local) == len(inputs)
}

// New returns a leaf holding data, with gradient 0 and no inputs.
func New(data float64) *Value { return &Value{Data: data} }

// Add returns a new node a + b (derivation 2):
//
//	out = a + b    ∂out/∂a = 1    ∂out/∂b = 1
//
// a.Add(a) is allowed: a is then an input twice, each edge with derivative 1,
// and the two contributions sum to ∂(a + a)/∂a = 2.
func (a *Value) Add(b *Value) *Value {
	return &Value{Data: a.Data + b.Data, op: "+", inputs: []*Value{a, b}, local: []float64{1, 1}}
}

// Mul returns a new node a · b (derivation 2):
//
//	out = a·b    ∂out/∂a = b    ∂out/∂b = a
//
// The derivative with respect to each factor is the other factor's value at
// the time of the call. a.Mul(a) records (a, a), which sum to ∂(a²)/∂a = 2a.
func (a *Value) Mul(b *Value) *Value {
	return &Value{Data: a.Data * b.Data, op: "*", inputs: []*Value{a, b}, local: []float64{b.Data, a.Data}}
}

// String describes the node alone, on one line: the label if there is one,
// the value, the op unless it is a leaf, and the gradient, e.g.
// "L = -8 (*, grad 1)" or "2 (grad 0)" for an unlabeled leaf. Numbers are in
// the shortest form that reads back as the same float64. The inputs are not
// shown.
func (v *Value) String() string {
	s := fmt.Sprint(v.Data)
	if v.Label != "" {
		s = v.Label + " = " + s
	}
	if v.op != "" {
		return fmt.Sprintf("%s (%s, grad %v)", s, v.op, v.Grad)
	}
	return fmt.Sprintf("%s (grad %v)", s, v.Grad)
}
