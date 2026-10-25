package optim

import (
	"math"
	"slices"
	"testing"

	"llm/internal/nn"
	"llm/internal/tensor"
	"llm/internal/testutil"
)

// TestSGDStepByHand (D8; derivation 8 of tasks/04-mlp.md): one step moves
// every entry of a matrix by −lr·(g + l2·w) and every entry of a vector by
// −lr·g, computed here in float64 from the numbers before the step; they
// agree to float32 rounding. l2 = 0.5 is large, so that a decayed vector would
// be off by lr·l2·|b| ≈ 0.15, and l2 = 0 moves the matrix as the vector.
// Grad is left as it is.
func TestSGDStepByHand(t *testing.T) {
	const lr = 0.3
	for _, l2 := range []float32{0, 0.5} {
		rng := tensor.NewRNG(1)
		params := []*nn.Param{param(rng, 2, 3), param(rng, 3)}
		var before, grads [][]float32
		for _, p := range params {
			before, grads = append(before, slices.Clone(p.W.Data)), append(grads, slices.Clone(p.Grad.Data))
		}
		NewSGD(params, 0, l2).Step(lr)
		for i, p := range params {
			decay := float64(l2)
			if i == 1 { // the vector
				decay = 0
			}
			for j, got := range p.W.Data {
				w, g := float64(before[i][j]), float64(grads[i][j])
				if want := w - lr*(g+decay*w); !(math.Abs(float64(got)-want) <= 1e-6) {
					t.Errorf("l2 %v: param %d (shape %v), [%d] = %v after the step, want %v − %v·(%v + %v·%v) = %v",
						l2, i, p.W.Shape, j, got, w, lr, g, decay, w, want)
				}
			}
			if !slices.Equal(p.Grad.Data, grads[i]) {
				t.Errorf("l2 %v: Step changed the gradient of param %d", l2, i)
			}
		}
	}
}

// TestSGDWeightDecay (derivation 8 of tasks/04-mlp.md): with a zero gradient,
// every step multiplies an entry of a matrix by 1 − lr·l2 and leaves a vector
// alone. With lr = l2 = 0.5 every product is exact in float32 (0.75ᵏ needs the
// bits of 3ᵏ, under 2²⁴ for k ≤ 15), so after k steps an entry of 1 is 0.75ᵏ
// exactly.
func TestSGDWeightDecay(t *testing.T) {
	const steps = 10
	params := []*nn.Param{nn.NewParam(tensor.New(2, 3)), nn.NewParam(tensor.New(3))}
	for _, p := range params {
		for j := range p.W.Data {
			p.W.Data[j] = 1
		}
	}
	opt := NewSGD(params, 0, 0.5)
	for range steps {
		opt.Step(0.5)
	}
	for i, p := range params {
		want := float32(math.Pow(0.75, steps))
		if i == 1 {
			want = 1
		}
		for j, got := range p.W.Data {
			if got != want {
				t.Errorf("param %d (shape %v), [%d] = %v after %d steps, want %v", i, p.W.Shape, j, got, steps, want)
			}
		}
	}
}

// TestNewSGDPanics: a momentum other than 0 (until step 8), and an l2 that is
// negative or not finite.
func TestNewSGDPanics(t *testing.T) {
	params := []*nn.Param{param(tensor.NewRNG(1), 2, 3)}
	nan, inf := float32(math.NaN()), float32(math.Inf(1))
	for _, tt := range []struct {
		name         string
		momentum, l2 float32
	}{
		{"momentum 0.9", 0.9, 0},
		{"momentum −0.9", -0.9, 0},
		{"momentum NaN", nan, 0},
		{"l2 −0.01", 0, -0.01},
		{"l2 NaN", 0, nan},
		{"l2 +Inf", 0, inf},
	} {
		testutil.MustPanic(t, "NewSGD with "+tt.name, func() { NewSGD(params, tt.momentum, tt.l2) })
	}
}
