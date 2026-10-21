package micrograd

import (
	"fmt"
	"math"
	"slices"
)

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

	op     string    // "+", "*", "^2", "exp", …; "" for a leaf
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

// unary returns a new node op(a) with value data and local derivative
// d = ∂data/∂a: an op of one operand is fully described by these two numbers.
func (a *Value) unary(op string, data, d float64) *Value {
	return &Value{Data: data, op: op, inputs: []*Value{a}, local: []float64{d}}
}

// Pow returns a new node aᵏ for a constant exponent k (derivation 2, D6):
//
//	out = aᵏ    ∂out/∂a = k·aᵏ⁻¹
//
// Both come from math.Pow, which is defined for every a when k is an integer
// and only for a ≥ 0 otherwise. Outside that, and at a = 0 for k < 1, the
// value or the derivative is ±Inf or NaN, e.g. 0⁻¹ = +Inf, (−2)^0.5 = NaN.
// The op is shown with its exponent, e.g. "^2".
func (a *Value) Pow(k float64) *Value {
	return a.unary("^"+fmt.Sprint(k), math.Pow(a.Data, k), k*math.Pow(a.Data, k-1))
}

// Exp returns a new node eᵃ (derivation 2):
//
//	out = eᵃ    ∂out/∂a = eᵃ = out
//
// It overflows to +Inf for a > ln(max float64) ≈ 709.78.
func (a *Value) Exp() *Value {
	e := math.Exp(a.Data)
	return a.unary("exp", e, e)
}

// Log returns a new node ln a, the natural logarithm (derivation 2, D6):
//
//	out = ln a    ∂out/∂a = 1/a
//
// Log(0) is −Inf with derivative +Inf, and Log(a) for a < 0 is NaN, as in
// package math.
func (a *Value) Log() *Value {
	return a.unary("log", math.Log(a.Data), 1/a.Data)
}

// Tanh returns a new node tanh a (derivation 2):
//
//	out = tanh a    ∂out/∂a = 1 − tanh²a = 1 − out²
//
// math.Tanh stays accurate for large |a|, where it is ±1 and the derivative 0.
// 1 − out² is accurate to about 10⁻¹⁶ in absolute terms, but loses relative
// digits as |a| grows, because out² is then close to 1.
func (a *Value) Tanh() *Value {
	t := math.Tanh(a.Data)
	return a.unary("tanh", t, 1-t*t)
}

// ReLU returns a new node max(0, a) (derivation 2, D6):
//
//	out = max(0, a)    ∂out/∂a = 1 if a > 0, else 0
//
// At the kink a = 0 the derivative is taken to be 0, a valid subgradient. A
// NaN stays NaN, so a NaN loss is not hidden.
func (a *Value) ReLU() *Value {
	var d float64
	if a.Data > 0 {
		d = 1
	}
	return a.unary("relu", max(0, a.Data), d)
}

// Sum returns a new node v₀ + v₁ + … + vₙ₋₁ with n inputs (D4):
//
//	out = Σ vᵢ    ∂out/∂vᵢ = 1 for each i
//
// One node instead of a chain of n − 1 Add nodes. A Value may appear more
// than once, and Sum() of nothing is 0. Sum copies the slice of operands, so
// changing the caller's slice later does not change the graph (D3).
func Sum(vs ...*Value) *Value {
	var s float64
	for _, v := range vs {
		s += v.Data
	}
	return &Value{Data: s, op: "sum", inputs: slices.Clone(vs), local: slices.Repeat([]float64{1}, len(vs))}
}

// Neg returns −a, built as a·(−1) (D4): a constant leaf −1 and a product, so
// ∂(−a)/∂a = −1 comes from Mul's rule with no code of its own.
func (a *Value) Neg() *Value { return a.Mul(New(-1)) }

// Sub returns a − b, built as a + (−b) (D4): ∂/∂a = 1 and ∂/∂b = 1·(−1) by
// the chain rule through Add and Neg.
func (a *Value) Sub(b *Value) *Value { return a.Add(b.Neg()) }

// Div returns a / b, built as a·b⁻¹ (D4): ∂/∂a = b⁻¹ and
// ∂/∂b = a·(−1)·b⁻² = −a/b² by the chain rule through Mul and Pow. It rounds
// twice, 1/b and then the product, so its relative error against a/b is up to
// about 2⁻⁵², twice that of a/b, e.g. 49/49 gives 1 − 2⁻⁵³. Division by 0
// gives ±Inf or NaN (D6).
func (a *Value) Div(b *Value) *Value { return a.Mul(b.Pow(-1)) }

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
