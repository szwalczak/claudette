package micrograd

import (
	"slices"
	"testing"
)

// TestOps checks what New, Add and Mul record (decision D2): the value, the
// op, the operands in order (the same pointers, not copies) and the local
// derivatives of derivation 2. The leaf rows are checked after all the ops
// were built from them, so they also check that ops leave their operands
// unchanged (D3).
func TestOps(t *testing.T) {
	a, b := New(2), New(-3)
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
