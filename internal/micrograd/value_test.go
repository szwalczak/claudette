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
			t.Errorf("%s: inputs %v, want %v", tt.name, v.inputs, tt.inputs)
		}
		if !slices.Equal(v.local, tt.local) {
			t.Errorf("%s: local %v, want %v", tt.name, v.local, tt.local)
		}
	}
}

// TestForwardExample computes derivation 1's example L = (a·b + c)·f at
// a = 2, b = −3, c = 10, f = −2: e = a·b = −6, d = e + c = 4, L = d·f = −8.
// The values are small integers, so float64 gets them exactly.
func TestForwardExample(t *testing.T) {
	a, b, c, f := New(2), New(-3), New(10), New(-2)
	e := a.Mul(b)
	d := e.Add(c)
	L := d.Mul(f)
	tests := []struct {
		name string
		v    *Value
		want float64
	}{
		{"e = a·b", e, -6},
		{"d = e + c", d, 4},
		{"L = d·f", L, -8},
	}
	for _, tt := range tests {
		if tt.v.Data != tt.want {
			t.Errorf("%s = %v, want %v", tt.name, tt.v.Data, tt.want)
		}
	}
}

// labeled sets v's label and gradient and returns v, so that a test table can
// build a described node in one expression.
func labeled(v *Value, label string, grad float64) *Value {
	v.Label, v.Grad = label, grad
	return v
}

func TestString(t *testing.T) {
	tests := []struct {
		name string
		v    *Value
		want string
	}{
		{"leaf", New(2), "2 (grad 0)"},
		{"labeled leaf", labeled(New(2), "a", 6), "a = 2 (grad 6)"},
		{"op", New(2).Mul(New(-3)), "-6 (*, grad 0)"},
		{"labeled op", labeled(New(4).Mul(New(-2)), "L", 1), "L = -8 (*, grad 1)"},
		{"shortest exact form", New(0.1).Add(New(0.2)), "0.30000000000000004 (+, grad 0)"},
		{"exponent", labeled(New(1e-8), "x", -2.5e20), "x = 1e-08 (grad -2.5e+20)"},
	}
	for _, tt := range tests {
		if got := tt.v.String(); got != tt.want {
			t.Errorf("%s: got %q, want %q", tt.name, got, tt.want)
		}
	}
}
