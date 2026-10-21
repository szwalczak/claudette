package micrograd

import (
	"math"
	"slices"
	"testing"
)

// TestOps checks what New and each primitive op record (decision D2): the
// value, the op, the operands in order (the same pointers, not copies) and the
// local derivatives of derivation 2. Values are compared exactly with package
// math, which the ops call. The leaf rows are checked after all the ops were
// built from them, so they also check that ops leave their operands unchanged
// (D3), and the slice passed to Sum is changed after the call, which must not
// change the node.
func TestOps(t *testing.T) {
	a, b := New(2), New(-3)
	th := math.Tanh(2)
	xs := []*Value{a, b, a}
	sum := Sum(xs...)
	xs[0] = b
	tests := []struct {
		name   string
		v      *Value
		op     string
		data   float64
		inputs []*Value
		local  []float64
	}{
		{"a + b", a.Add(b), "+", -1, []*Value{a, b}, []float64{1, 1}},
		{"a · b", a.Mul(b), "*", -6, []*Value{a, b}, []float64{-3, 2}},
		{"a + a", a.Add(a), "+", 4, []*Value{a, a}, []float64{1, 1}},
		{"a · a", a.Mul(a), "*", 4, []*Value{a, a}, []float64{2, 2}},
		{"a³", a.Pow(3), "^3", 8, []*Value{a}, []float64{12}},
		{"a⁻¹", a.Pow(-1), "^-1", 0.5, []*Value{a}, []float64{-0.25}},
		{"exp a", a.Exp(), "exp", math.Exp(2), []*Value{a}, []float64{math.Exp(2)}},
		{"log a", a.Log(), "log", math.Log(2), []*Value{a}, []float64{0.5}},
		{"tanh a", a.Tanh(), "tanh", th, []*Value{a}, []float64{1 - th*th}},
		{"relu a", a.ReLU(), "relu", 2, []*Value{a}, []float64{1}},
		{"Σ(a, b, a)", sum, "sum", 1, []*Value{a, b, a}, []float64{1, 1, 1}},
		{"Σ()", Sum(), "sum", 0, nil, nil},
		{"leaf a", a, "", 2, nil, nil},
		{"leaf b", b, "", -3, nil, nil},
	}
	for _, tt := range tests {
		v := tt.v
		if v.Data != tt.data || v.op != tt.op || v.Grad != 0 {
			t.Errorf("%s: Data %v, op %q, Grad %v; want %v, %q, 0", tt.name, v.Data, v.op, v.Grad, tt.data, tt.op)
		}
		if !slices.Equal(v.inputs, tt.inputs) {
			t.Errorf("%s: inputs %v, want the operands %v themselves (same pointers)", tt.name, v.inputs, tt.inputs)
		}
		if !slices.Equal(v.local, tt.local) {
			t.Errorf("%s: local %v, want %v", tt.name, v.local, tt.local)
		}
	}
}

// TestDomainEdges checks the ops at and beyond the edges of their domains
// (D6): no panic, the value and the gradient that package math gives, and
// ReLU′(a) = 0 at the kink and below it. ReLU keeps a NaN, so a NaN loss
// stays visible.
func TestDomainEdges(t *testing.T) {
	inf, nan := math.Inf(1), math.NaN()
	sqrt := func(a *Value) *Value { return a.Pow(0.5) }
	inv := func(a *Value) *Value { return a.Pow(-1) }
	tests := []struct {
		name          string
		f             func(*Value) *Value
		a, data, grad float64 // grad: ∂f/∂a after Backward
	}{
		{"log 0", (*Value).Log, 0, -inf, inf},
		{"log −1", (*Value).Log, -1, nan, -1},
		{"√0", sqrt, 0, 0, inf},
		{"√−2", sqrt, -2, nan, nan},
		{"0⁻¹", inv, 0, inf, -inf},
		{"relu 0", (*Value).ReLU, 0, 0, 0},
		{"relu −2", (*Value).ReLU, -2, 0, 0},
		{"relu NaN", (*Value).ReLU, nan, nan, 0},
	}
	for _, tt := range tests {
		if data, grad := valueAndGrad(tt.f, tt.a); !same(data, tt.data) || !same(grad, tt.grad) {
			t.Errorf("%s: value %v, gradient %v; want %v, %v", tt.name, data, grad, tt.data, tt.grad)
		}
	}
}

// same reports whether x and y are equal or both NaN.
func same(x, y float64) bool { return x == y || math.IsNaN(x) && math.IsNaN(y) }

// TestComposedOps checks the values of Neg, Sub and Div, which are built from
// the primitives (D4). Gradcheck cannot catch a wrong formula here, such as
// b − a for a − b, because the gradients would match the wrong value; this
// test does. Neg and Sub are exact in floating point too, so a − b must equal
// the float64 difference, computed at run time (the constant 0.1 − 0.3 would
// be exact). Div rounds twice, so it is allowed 2 units of roundoff relative
// to a/b: 49/49 is 1 − 2⁻⁵³.
func TestComposedOps(t *testing.T) {
	x, y := 0.1, 0.3
	tests := []struct {
		name      string
		v         *Value
		want, tol float64 // tol: relative
	}{
		{"−2", New(2).Neg(), -2, 0},
		{"−(−0.5)", New(-0.5).Neg(), 0.5, 0},
		{"2 − (−3)", New(2).Sub(New(-3)), 5, 0},
		{"0.1 − 0.3", New(x).Sub(New(y)), x - y, 0},
		{"−3 / 4", New(-3).Div(New(4)), -0.75, 0},
		{"2 / (−3)", New(2).Div(New(-3)), 2.0 / -3, 2 * unitRoundoff},
		{"49 / 49", New(49).Div(New(49)), 1, 2 * unitRoundoff},
	}
	for _, tt := range tests {
		if got := tt.v.Data; !(math.Abs(got-tt.want) <= tt.tol*math.Abs(tt.want)) { // a NaN fails
			t.Errorf("%s = %.17g, want %.17g (relative tolerance %.1e)", tt.name, got, tt.want, tt.tol)
		}
	}
}

// TestComposedTanh is the experiment of step 4 (derivation 2): tanh built from
// primitives as (e²ᵃ − 1)/(e²ᵃ + 1) against the Tanh op. On a grid of 1001
// points a ∈ [−5, 5] the two must agree to rounding error in value and
// gradient. At a = 400, e²ᵃ overflows to +Inf, so the composed form gives
// (Inf − 1)·(Inf + 1)⁻¹ = Inf·0 = NaN, while Tanh gives 1 with gradient 0.
// Run with -v for the differences and the node counts.
func TestComposedTanh(t *testing.T) {
	composed := func(a *Value) *Value {
		e := a.Mul(New(2)).Exp()
		return e.Sub(New(1)).Div(e.Add(New(1)))
	}
	t.Logf("nodes: composed %d, Tanh %d", len(composed(New(0)).topoSort()), len(New(0).Tanh().topoSort()))

	var maxData, maxGrad float64
	for i := range 1001 {
		x := float64(i)/100 - 5
		d1, g1 := valueAndGrad(composed, x)
		d2, g2 := valueAndGrad((*Value).Tanh, x)
		maxData = max(maxData, math.Abs(d1-d2))
		maxGrad = max(maxGrad, math.Abs(g1-g2))
	}
	t.Logf("|a| ≤ 5: max difference %.1e in value, %.1e in gradient", maxData, maxGrad)
	if !(max(maxData, maxGrad) <= 1e-14) { // a NaN fails; max keeps it
		t.Errorf("|a| ≤ 5: max difference %.1e in value, %.1e in gradient, want ≤ 1e-14", maxData, maxGrad)
	}

	d1, g1 := valueAndGrad(composed, 400)
	d2, g2 := valueAndGrad((*Value).Tanh, 400)
	t.Logf("a = 400: composed %v (gradient %v), Tanh %v (gradient %v)", d1, g1, d2, g2)
	if !math.IsNaN(d1) || d2 != 1 || g2 != 0 {
		t.Errorf("a = 400: composed %v, Tanh %v (gradient %v); want NaN, 1 (0)", d1, d2, g2)
	}
}

// example is derivation 1's table for L = (a·b + c)·f at a = 2, b = −3,
// c = 10, f = −2, with e = a·b and d = e + c: every node with its value and
// ∂L/∂node. All are small integers, so float64 computes them exactly.
var example = []struct {
	label      string
	data, grad float64
}{
	{"a", 2, 6}, {"b", -3, -4}, {"c", 10, -2}, {"f", -2, 4},
	{"e", -6, -2}, {"d", 4, -2}, {"L", -8, 1},
}

// exampleGraph builds the graph of example and returns its nodes, labeled, in
// the order of the table, and its root L, the last of them.
func exampleGraph() (nodes []*Value, L *Value) {
	a, b, c, f := New(2), New(-3), New(10), New(-2)
	e := a.Mul(b)
	d := e.Add(c)
	L = d.Mul(f)
	nodes = []*Value{a, b, c, f, e, d, L}
	for i, n := range nodes {
		n.Label = example[i].label
	}
	return nodes, L
}

// TestForwardExample checks the value of every node of derivation 1's example.
func TestForwardExample(t *testing.T) {
	nodes, _ := exampleGraph()
	for i, n := range nodes {
		if want := example[i].data; n.Data != want {
			t.Errorf("%s = %v, want %v", n.Label, n.Data, want)
		}
	}
}

// TestString checks the one-line format with and without a label and an op.
// String reads only Data, Grad, Label and op, so most nodes are written as
// literals; the sum 0.1 + 0.2 is computed at run time to get a float64 whose
// shortest exact form is long.
func TestString(t *testing.T) {
	tests := []struct {
		name string
		v    *Value
		want string
	}{
		{"leaf", New(2), "2 (grad 0)"},
		{"labeled leaf", &Value{Data: 2, Grad: 6, Label: "a"}, "a = 2 (grad 6)"},
		{"op", New(2).Mul(New(-3)), "-6 (*, grad 0)"},
		{"labeled op", &Value{Data: -8, Grad: 1, Label: "L", op: "*"}, "L = -8 (*, grad 1)"},
		{"shortest exact form", New(0.1).Add(New(0.2)), "0.30000000000000004 (+, grad 0)"},
		{"exponent", &Value{Data: 1e-8, Grad: -2.5e20, Label: "x"}, "x = 1e-08 (grad -2.5e+20)"},
	}
	for _, tt := range tests {
		if got := tt.v.String(); got != tt.want {
			t.Errorf("%s: got %q, want %q", tt.name, got, tt.want)
		}
	}
}
