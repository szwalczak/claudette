package micrograd

import (
	"fmt"
	"math"
	"strings"
	"testing"

	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// TestNewMLP checks the shape of a new MLP: one layer per entry of nouts, each
// neuron with one weight per output of the layer before, act in the hidden
// layers and Linear in the last, Σ (nin + 1)·nout parameters, and one output
// of Forward per neuron of the last layer.
func TestNewMLP(t *testing.T) {
	tests := []struct {
		nin    int
		nouts  []int
		params int // Σ (nin + 1)·nout
	}{
		{2, []int{16, 16, 1}, 337}, // 3·16 + 17·16 + 17·1
		{2, []int{3, 3, 1}, 25},    // 3·3 + 4·3 + 4·1
		{3, []int{4, 2}, 26},       // 4·4 + 5·2
		{1, []int{1}, 2},           // one Linear neuron
	}
	for _, tt := range tests {
		name := fmt.Sprint(tt.nin, tt.nouts)
		m := NewMLP(tensor.NewRNG(1), tt.nin, tt.nouts, ReLU)
		if len(m.Layers) != len(tt.nouts) {
			t.Errorf("%s: %d layers, want %d", name, len(m.Layers), len(tt.nouts))
			continue
		}
		nin := tt.nin
		for i, l := range m.Layers {
			act := ReLU
			if i == len(m.Layers)-1 {
				act = Linear
			}
			if len(l.Neurons) != tt.nouts[i] {
				t.Errorf("%s: layer %d has %d neurons, want %d", name, i, len(l.Neurons), tt.nouts[i])
			}
			for j, n := range l.Neurons {
				if len(n.W) != nin || n.Act != act {
					t.Errorf("%s: neuron %d of layer %d has %d weights and activation %d, want %d and %d", name, j, i, len(n.W), n.Act, nin, act)
				}
			}
			nin = tt.nouts[i]
		}
		if got := len(m.Parameters()); got != tt.params {
			t.Errorf("%s: %d parameters, want %d", name, got, tt.params)
		}
		if got, want := len(m.Forward(Leaves(make([]float64, tt.nin)))), tt.nouts[len(tt.nouts)-1]; got != want {
			t.Errorf("%s: %d outputs, want %d", name, got, want)
		}
	}
}

// TestNewMLPWeights checks the initialization (D7): the parameters, in the
// order Parameters lists them, are the next samples u of the RNG mapped to
// U(−1, 1) as 2u − 1. So the same seed gives the same weights, and an MLP that
// ignored r would fail for one of the two seeds.
func TestNewMLPWeights(t *testing.T) {
	for _, seed := range []uint64{1, 2} {
		m := NewMLP(tensor.NewRNG(seed), 2, []int{3, 3, 1}, Tanh)
		r := tensor.NewRNG(seed)
		for i, p := range m.Parameters() {
			if want := 2*r.Float64() - 1; p.Data != want {
				t.Errorf("seed %d: parameter %d is %v, want %v", seed, i, p.Data, want)
			}
		}
	}
}

// TestNeuronForward checks one neuron with weights (2, −3) and bias 0.5 for
// each activation, on two inputs that give the weighted sums z = −0.5 and
// z = 5.5, exact in float64: ReLU must differ from Linear for z < 0 only.
func TestNeuronForward(t *testing.T) {
	tests := []struct {
		act  Activation
		x    []float64
		want float64
	}{
		{Linear, []float64{1, 1}, -0.5},
		{Linear, []float64{1, -1}, 5.5},
		{Tanh, []float64{1, 1}, math.Tanh(-0.5)},
		{Tanh, []float64{1, -1}, math.Tanh(5.5)},
		{ReLU, []float64{1, 1}, 0},
		{ReLU, []float64{1, -1}, 5.5},
	}
	for _, tt := range tests {
		n := &Neuron{W: Leaves([]float64{2, -3}), B: New(0.5), Act: tt.act}
		if got := n.Forward(Leaves(tt.x)).Data; got != tt.want {
			t.Errorf("activation %d, x = %v: got %v, want %v", tt.act, tt.x, got, tt.want)
		}
	}
}

// TestMLPForward checks how Forward wires a hand-built 2-2-2 MLP on x = (3, 1).
// The hidden layer gives h = (relu(x₁ − x₂), relu(x₁ + x₂)) = (2, 4), the
// output layer (h₁ + 10h₂, h₁ − h₂ + 0.5) = (42, −1.5). Feeding a neuron the
// wrong input, swapping two neurons' outputs, or running the layers in the
// other order changes the result (gradcheck would not notice: it checks the
// gradient of whatever function Forward computes).
func TestMLPForward(t *testing.T) {
	neuron := func(act Activation, b float64, w ...float64) *Neuron {
		return &Neuron{W: Leaves(w), B: New(b), Act: act}
	}
	m := &MLP{Layers: []*Layer{
		{Neurons: []*Neuron{neuron(ReLU, 0, 1, -1), neuron(ReLU, 0, 1, 1)}},
		{Neurons: []*Neuron{neuron(Linear, 0, 1, 10), neuron(Linear, 0.5, 1, -1)}},
	}}
	out := m.Forward(Leaves([]float64{3, 1}))
	if len(out) != 2 || out[0].Data != 42 || out[1].Data != -1.5 {
		t.Errorf("got %v, want 42 and -1.5", out)
	}
}

// TestNNPanics checks that Forward panics with its own message on a wrong
// number of inputs, too many as well as too few, and on an unknown activation,
// not with a runtime error from an index or a nil pointer further on; and
// that the losses and Accuracy panic when the scores and labels differ in
// number.
func TestNNPanics(t *testing.T) {
	m := NewMLP(tensor.NewRNG(1), 2, []int{3, 1}, Tanh)
	tests := []struct {
		name string
		f    func()
	}{
		{"1 input for 2", func() { m.Forward(Leaves([]float64{1})) }},
		{"3 inputs for 2", func() { m.Forward(Leaves([]float64{1, 2, 3})) }},
		{"activation 3", func() { (&Neuron{B: New(0), Act: 3}).Forward(nil) }},
		{"MSE, 2 scores for 1 label", func() { MSE(Leaves([]float64{1, 2}), []float64{1}) }},
		{"Hinge, 2 scores for 1 label", func() { Hinge(Leaves([]float64{1, 2}), []float64{1}) }},
		{"Accuracy, 1 score for 2 labels", func() { Accuracy(Leaves([]float64{1}), []float64{1, -1}) }},
	}
	for _, tt := range tests {
		func() {
			defer func() {
				if r := recover(); !strings.HasPrefix(fmt.Sprint(r), "micrograd: ") {
					t.Errorf("%s: panic %v, want one from micrograd", tt.name, r)
				}
			}()
			tt.f()
		}()
	}
}

// TestLeavesZeroGrad checks that Leaves wraps each number in a new leaf, in
// order, and that ZeroGrad resets the gradients Backward left on them.
func TestLeavesZeroGrad(t *testing.T) {
	xs := []float64{1, -2, 0.5}
	vs := Leaves(xs)
	if len(vs) != len(xs) {
		t.Fatalf("%d leaves, want %d", len(vs), len(xs))
	}
	Sum(vs...).Backward() // each Grad is now 1
	ZeroGrad(vs)
	for i, v := range vs {
		if v.Data != xs[i] || v.op != "" || v.Grad != 0 {
			t.Errorf("leaf %d: %v with op %q, want %v with no op and grad 0", i, v, v.op, xs[i])
		}
	}
}

// TestMLPGradCheck runs gradCheck on every parameter of a 2-3-3-1 MLP, with
// tanh and with ReLU hidden units, at 10 initializations (seeds 0–9). The
// loss is the MSE over 4 points from N(0, 1)² with labels ±1. For ReLU a
// pre-activation within h of the kink would spoil the difference, but that
// has probability about 10⁻⁶ (derivation 5).
//
// With tanh every parameter must also get a nonzero gradient, as it does
// almost surely: otherwise a Parameters that returned copies of the weights,
// not the leaves the graph is built from, would pass with 0 against 0. With
// ReLU a dead unit gives exact zeros; their number is logged (run with -v).
func TestMLPGradCheck(t *testing.T) {
	ys := []float64{-1, 1, 1, -1}
	tests := []struct {
		name string
		act  Activation
	}{
		{"tanh", Tanh},
		{"relu", ReLU},
	}
	for _, tt := range tests {
		var worst float64
		var zeros, total int
		for seed := range uint64(10) {
			r := tensor.NewRNG(seed)
			m := NewMLP(r, 2, []int{3, 3, 1}, tt.act)
			xs := make([][]float64, len(ys))
			for i := range xs {
				xs[i] = []float64{r.Normal(), r.Normal()}
			}
			loss := func() *Value { return MSE(scoresOf(m, xs), ys) }
			params := m.Parameters()
			worst = max(worst, gradCheck(loss, params))
			for i, p := range params {
				if p.Grad == 0 {
					zeros++
					if tt.act == Tanh {
						t.Errorf("%s, seed %d: parameter %d has gradient 0", tt.name, seed, i)
					}
				}
			}
			total += len(params)
		}
		t.Logf("%s: max error %.1e, zero gradients %d of %d", tt.name, worst, zeros, total)
		if !(worst <= gradTol) { // not >, so that a NaN fails
			t.Errorf("%s: max error %.1e, want ≤ %.0e", tt.name, worst, gradTol)
		}
	}
}

// scoresOf returns m's first output on each point of xs, as new graphs.
func scoresOf(m *MLP, xs [][]float64) []*Value {
	s := make([]*Value, len(xs))
	for i, x := range xs {
		s[i] = m.Forward(Leaves(x))[0]
	}
	return s
}

// TestMSE checks MSE's value and its gradient ∂L/∂sᵢ = 2(sᵢ − yᵢ)/n
// (derivation 8). With n = 4 every number is exact in float64; the MSE of no
// scores is NaN.
func TestMSE(t *testing.T) {
	tests := []struct {
		s, y, grad []float64
		want       float64
	}{
		// (0 + 9 + 2.25 + 4)/4; 2·(0, −3, 1.5, 2)/4
		{[]float64{1, -2, 0.5, 3}, []float64{1, 1, -1, 1}, []float64{0, -1.5, 0.75, 1}, 3.8125},
		{[]float64{-3}, []float64{1}, []float64{-8}, 16},
		{nil, nil, nil, math.NaN()},
	}
	for _, tt := range tests {
		s := Leaves(tt.s)
		loss := MSE(s, tt.y)
		loss.Backward()
		if !testutil.Same(loss.Data, tt.want) {
			t.Errorf("MSE(%v, %v) = %v, want %v", tt.s, tt.y, loss.Data, tt.want)
		}
		for i, v := range s {
			if v.Grad != tt.grad[i] {
				t.Errorf("MSE(%v, %v): ∂L/∂s%d = %v, want %v", tt.s, tt.y, i, v.Grad, tt.grad[i])
			}
		}
	}
}

// TestHinge checks the hinge loss and its gradient ∂L/∂sᵢ = −yᵢ/n where
// yᵢsᵢ < 1, else 0 (derivation 8): a point with a margin of 1 or more adds
// nothing, also exactly at the kink yᵢsᵢ = 1. Every number is exact in
// float64; the hinge loss of no scores is NaN.
func TestHinge(t *testing.T) {
	tests := []struct {
		s, y, grad []float64
		want       float64
	}{
		// (0 + 0.5 + 2 + 2)/4; margins 2, 0.5, −1, −1
		{[]float64{2, 0.5, -1, 1}, []float64{1, 1, 1, -1}, []float64{0, -0.25, -0.25, 0.25}, 1.125},
		{[]float64{1, -1}, []float64{1, -1}, []float64{0, 0}, 0}, // margins exactly 1
		{nil, nil, nil, math.NaN()},
	}
	for _, tt := range tests {
		s := Leaves(tt.s)
		loss := Hinge(s, tt.y)
		loss.Backward()
		if !testutil.Same(loss.Data, tt.want) {
			t.Errorf("Hinge(%v, %v) = %v, want %v", tt.s, tt.y, loss.Data, tt.want)
		}
		for i, v := range s {
			if v.Grad != tt.grad[i] {
				t.Errorf("Hinge(%v, %v): ∂L/∂s%d = %v, want %v", tt.s, tt.y, i, v.Grad, tt.grad[i])
			}
		}
	}
}

// TestAccuracy checks that a point counts as correct exactly when its score
// has the sign of its label: a score of 0 or NaN is wrong.
func TestAccuracy(t *testing.T) {
	tests := []struct {
		s, y []float64
		want float64
	}{
		{[]float64{2, -0.5, 0.1, -3}, []float64{1, -1, 1, -1}, 1},
		{[]float64{2, -0.5, 0.1, -3}, []float64{-1, 1, -1, 1}, 0},
		{[]float64{2, 0, math.NaN(), -3}, []float64{1, 1, 1, 1}, 0.25},
		{[]float64{0, 0}, []float64{1, -1}, 0},
		{nil, nil, math.NaN()},
	}
	for _, tt := range tests {
		if got := Accuracy(Leaves(tt.s), tt.y); !testutil.Same(got, tt.want) {
			t.Errorf("Accuracy(%v, %v) = %v, want %v", tt.s, tt.y, got, tt.want)
		}
	}
}
