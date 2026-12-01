package micrograd

import (
	"math"
	"testing"

	"tolk/internal/tensor"
)

// TestBackwardExample checks every gradient of derivation 1's example against
// the table computed by hand there. The gradients are small integers, so they
// must match exactly.
func TestBackwardExample(t *testing.T) {
	nodes, L := exampleGraph()
	L.Backward()
	for i, n := range nodes {
		if want := example[i].grad; n.Grad != want {
			t.Errorf("∂L/∂%s = %v, want %v", n.Label, n.Grad, want)
		}
	}
}

// TestBackwardReusedNode checks fan-out (derivation 1): a node used twice, by
// one consumer or by several, gets the sum of their contributions. Assigning
// instead of adding would give a + a the gradient 1 instead of 2.
func TestBackwardReusedNode(t *testing.T) {
	tests := []struct {
		name string
		f    func(a *Value) *Value
		want float64 // ∂f/∂a at a = 3
	}{
		{"a + a", func(a *Value) *Value { return a.Add(a) }, 2},
		{"a · a", func(a *Value) *Value { return a.Mul(a) }, 6},                        // 2a
		{"a · a · a", func(a *Value) *Value { return a.Mul(a).Mul(a) }, 27},            // 3a²
		{"(a + a) · a", func(a *Value) *Value { return a.Add(a).Mul(a) }, 12},          // 4a
		{"a · a + a · a", func(a *Value) *Value { return a.Mul(a).Add(a.Mul(a)) }, 12}, // 4a
		{"Σ(a, a, a)", func(a *Value) *Value { return Sum(a, a, a) }, 3},
	}
	for _, tt := range tests {
		if _, got := valueAndGrad(tt.f, 3); got != tt.want {
			t.Errorf("%s: ∂/∂a = %v, want %v", tt.name, got, tt.want)
		}
	}
}

// valueAndGrad returns f(x) and f′(x), computed by Backward from a new leaf
// holding x.
func valueAndGrad(f func(*Value) *Value, x float64) (value, grad float64) {
	a := New(x)
	v := f(a)
	v.Backward()
	return v.Data, a.Grad
}

// diamond returns L = (u + c)·(u·c) with u = a·b: a graph of 7 nodes in which
// u and c have two consumers each, so it is a DAG with shared nodes rather
// than a tree (derivation 3).
func diamond(a, b, c *Value) *Value {
	u := a.Mul(b)
	return u.Add(c).Mul(u.Mul(c))
}

// TestTopoSort checks derivation 3 on several graphs: every node is listed
// exactly once, after all its inputs, and the root comes last. Without the
// visited set, u, a, b and c of the diamond would be listed twice.
func TestTopoSort(t *testing.T) {
	a := New(2)
	nodes, L := exampleGraph()
	tests := []struct {
		name  string
		root  *Value
		nodes int // distinct nodes in the graph
	}{
		{"leaf", New(1), 1},
		{"a · a", a.Mul(a), 2},
		{"example", L, len(nodes)},
		{"diamond", diamond(New(2), New(3), New(-1)), 7},
	}
	for _, tt := range tests {
		order := tt.root.topoSort()
		if len(order) != tt.nodes || order[len(order)-1] != tt.root {
			t.Errorf("%s: %d nodes with %v last, want %d with the root last", tt.name, len(order), order[len(order)-1], tt.nodes)
		}
		pos := make(map[*Value]int)
		for i, n := range order {
			pos[n] = i
		}
		for i, n := range order {
			for _, in := range n.inputs {
				if j, ok := pos[in]; !ok || j >= i {
					t.Errorf("%s: input %v of node %d (%v) is not listed before it", tt.name, in, i, n)
				}
			}
		}
	}
}

// TestBackwardTwice checks decision D5 on derivation 1's example: a second
// Backward adds the gradient to every leaf again, exactly doubling it, and
// leaves the interior gradients as they were, since those are reset first.
// A lone leaf is a graph of its own: each Backward on it adds ∂x/∂x = 1.
func TestBackwardTwice(t *testing.T) {
	nodes, L := exampleGraph()
	L.Backward()
	L.Backward()
	for i, n := range nodes {
		want := example[i].grad
		if n.op == "" {
			want *= 2
		}
		if n.Grad != want {
			t.Errorf("after two Backward calls ∂L/∂%s = %v, want %v", n.Label, n.Grad, want)
		}
	}

	x := New(5)
	x.Backward()
	first := x.Grad
	x.Backward()
	if first != 1 || x.Grad != 2 {
		t.Errorf("Backward on a leaf, twice: Grad %v, then %v; want 1, then 2", first, x.Grad)
	}
}

// TestGradCheck runs gradCheck on every op and on expressions that reuse a
// node, at 100 random points each (every parameter from N(0, 1), fixed seed).
// Where an op needs it, a draw x is moved away from a domain edge or kink
// (derivation 2) by at least 0.1, far beyond the step h: to 0.1 + |x| for
// ln a and √a, and away from 0 with its sign kept for ReLU and 1/b. The
// parameters are the same leaves at every point, so a stale gradient left from
// the previous point would show up as an error, and after each check their
// Data must be exactly the values drawn.
func TestGradCheck(t *testing.T) {
	positive := func(x float64) float64 { return 0.1 + math.Abs(x) }
	nonzero := func(x float64) float64 { return math.Copysign(0.1+math.Abs(x), x) }
	tests := []struct {
		name   string
		n      int                   // number of parameters p[0], p[1], …
		domain func(float64) float64 // moves a draw into f's domain; nil: all of ℝ
		f      func(p []*Value) *Value
	}{
		{"a + b", 2, nil, func(p []*Value) *Value { return p[0].Add(p[1]) }},
		{"a · b", 2, nil, func(p []*Value) *Value { return p[0].Mul(p[1]) }},
		{"a · a", 1, nil, func(p []*Value) *Value { return p[0].Mul(p[0]) }},
		{"(a·b + c)·f", 4, nil, func(p []*Value) *Value { return p[0].Mul(p[1]).Add(p[2]).Mul(p[3]) }},
		{"diamond", 3, nil, func(p []*Value) *Value { return diamond(p[0], p[1], p[2]) }},
		{"a²", 1, nil, func(p []*Value) *Value { return p[0].Pow(2) }},
		{"√a", 1, positive, func(p []*Value) *Value { return p[0].Pow(0.5) }},
		{"a⁻¹", 1, nonzero, func(p []*Value) *Value { return p[0].Pow(-1) }},
		{"exp a", 1, nil, func(p []*Value) *Value { return p[0].Exp() }},
		{"log a", 1, positive, func(p []*Value) *Value { return p[0].Log() }},
		{"tanh a", 1, nil, func(p []*Value) *Value { return p[0].Tanh() }},
		{"relu a", 1, nonzero, func(p []*Value) *Value { return p[0].ReLU() }},
		{"Σ(a, b, c)", 3, nil, func(p []*Value) *Value { return Sum(p[0], p[1], p[2]) }},
		{"−a", 1, nil, func(p []*Value) *Value { return p[0].Neg() }},
		{"a − b", 2, nil, func(p []*Value) *Value { return p[0].Sub(p[1]) }},
		{"a / b", 2, nonzero, func(p []*Value) *Value { return p[0].Div(p[1]) }},
		{"neuron", 5, nil, func(p []*Value) *Value { return Sum(p[0].Mul(p[1]), p[2].Mul(p[3]), p[4]).Tanh() }},
		{"MSE", 3, nil, func(p []*Value) *Value { return MSE(p, []float64{1, -1, 0.5}) }},
		// kinks at s = ±1, where a draw comes within h with probability about 10⁻⁶
		{"hinge", 3, nil, func(p []*Value) *Value { return Hinge(p, []float64{1, -1, 1}) }},
	}
	r := tensor.NewRNG(1)
	for _, tt := range tests {
		params := make([]*Value, tt.n)
		for i := range params {
			params[i] = New(0)
		}
		loss := func() *Value { return tt.f(params) }
		var worst float64
		for range 100 {
			drawn := make([]float64, tt.n)
			for i, p := range params {
				p.Data = r.Normal()
				if tt.domain != nil {
					p.Data = tt.domain(p.Data)
				}
				drawn[i] = p.Data
			}
			worst = max(worst, gradCheck(loss, params))
			for i, p := range params {
				if p.Data != drawn[i] {
					t.Errorf("%s: gradCheck left parameter %d at %v, want %v", tt.name, i, p.Data, drawn[i])
				}
			}
		}
		t.Logf("%-12s max error %.1e", tt.name, worst)
		if !(worst <= gradTol) { // not >, so that a NaN fails
			t.Errorf("%s: max error %.1e, want ≤ %.0e", tt.name, worst, gradTol)
		}
	}
}

// TestGradCheckCatchesBug feeds gradCheck a hand-built product node whose
// local derivative for a is 2b instead of b. The analytic gradient is then 2b
// against a numeric b, so derivation 5's error is |b|/max(1, 2|b|): 1/2 for
// |b| ≥ 1/2, where it is relative, and |b| below that, where it is absolute.
// Either is far above gradTol.
func TestGradCheckCatchesBug(t *testing.T) {
	tests := []struct{ b, want float64 }{
		{-3, 0.5},
		{0.5, 0.5},
		{0.25, 0.25},
		{0.01, 0.01},
	}
	for _, tt := range tests {
		a, b := New(2), New(tt.b)
		buggyMul := func() *Value {
			return &Value{Data: a.Data * b.Data, op: "*", inputs: []*Value{a, b}, local: []float64{2 * b.Data, a.Data}}
		}
		if got := gradCheck(buggyMul, []*Value{a, b}); !(math.Abs(got-tt.want) <= gradTol) { // a NaN fails
			t.Errorf("b = %v: error %v, want %v", tt.b, got, tt.want)
		}
	}
}
