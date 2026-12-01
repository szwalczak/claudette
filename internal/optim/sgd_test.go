package optim

import (
	"math"
	"slices"
	"testing"

	"tolk/internal/nn"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// TestSGDStepByHand (D8; derivation 8, and derivation 8 of tasks/04-mlp.md):
// two steps, each with gradients of its own, move every entry of a matrix by
// v ← μ·v + (g + l2·w), w ← w − lr·v, and every entry of a vector the same
// way with l2 = 0, computed here in float64 from the weights before each step
// and a velocity of its own; they agree to float32 rounding. l2 = 0.5 is
// large, so that a decayed vector would be off by lr·l2·|b| ≈ 0.15, and with
// μ = 0.9 the second step carries the first one's velocity (lr·μ·|v₁| ≈ 0.27).
// Grad is left as it is.
func TestSGDStepByHand(t *testing.T) {
	const lr = 0.3
	for _, mu := range []float32{0, 0.9} {
		for _, l2 := range []float32{0, 0.5} {
			rng := tensor.NewRNG(1)
			params := []*nn.Param{param(rng, 2, 3), param(rng, 3)}
			opt := NewSGD(params, mu, l2)
			velocity := [][]float64{make([]float64, 6), make([]float64, 3)}
			for step := 1; step <= 2; step++ {
				if step == 2 {
					redraw(rng, params)
				}
				before, grads := copies(params)
				opt.Step(lr)
				for i, p := range params {
					decay := float64(l2)
					if i == 1 { // the vector
						decay = 0
					}
					for j, got := range p.W.Data {
						w, g := float64(before[i][j]), float64(grads[i][j])
						velocity[i][j] = float64(mu)*velocity[i][j] + g + decay*w
						if want := w - lr*velocity[i][j]; !(math.Abs(float64(got)-want) <= 1e-6) {
							t.Errorf("μ %v, l2 %v, step %d: param %d (shape %v), [%d] = %v, want %v − %v·%v = %v",
								mu, l2, step, i, p.W.Shape, j, got, w, lr, velocity[i][j], want)
						}
					}
					if !slices.Equal(p.Grad.Data, grads[i]) {
						t.Errorf("μ %v, l2 %v, step %d: Step changed the gradient of param %d", mu, l2, step, i)
					}
				}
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

// TestMomentumAtZero (D8): the velocity's update at μ = 0, v ← 0·v + (g + λw)
// and w ← w − lr·v, is SGD's step without momentum to the bit, over 5 steps
// with gradients of their own: so NewSGD keeps no velocity at μ = 0, and the
// step of phase 4 (TestPhase4Logs of internal/trainer) is momentum's at μ = 0.
func TestMomentumAtZero(t *testing.T) {
	rng := tensor.NewRNG(1)
	plain := []*nn.Param{param(rng, 4, 5), param(rng, 5)}
	viaVelocity := clones(plain)
	a := NewSGD(plain, 0, 0.1)
	if a.velocity != nil {
		t.Errorf("NewSGD with μ = 0 keeps a velocity")
	}
	b := &SGD{params: viaVelocity, l2: 0.1, velocity: zeros(viaVelocity)}
	for step := 1; step <= 5; step++ {
		redraw(rng, plain)
		for i, p := range viaVelocity {
			copy(p.Grad.Data, plain[i].Grad.Data)
		}
		a.Step(0.3)
		b.Step(0.3)
		for i, p := range plain {
			if !slices.Equal(p.W.Data, viaVelocity[i].W.Data) {
				t.Errorf("step %d: param %d is %v without a velocity and %v with one at μ = 0", step, i, p.W.Data, viaVelocity[i].W.Data)
			}
		}
	}
}

// TestMomentumVelocity (derivation 8): for a constant gradient g the velocity
// after t steps is g·(1 − μᵗ)/(1 − μ), which tends to g/(1 − μ): twice g at
// μ = 0.5, ten times at 0.9. Stored in float32, it stalls within about
// 2⁻²⁴/(1 − μ) of that (6·10⁻⁷ relative at μ = 0.9), so the test asks 10⁻⁶
// relative, at every t = 1 … 300, and against the limit at t = 300 (μᵗ ≤ 2·10⁻¹⁴).
func TestMomentumVelocity(t *testing.T) {
	const steps = 300
	g := []float32{1, -3, 1e-4, 250}
	for _, mu := range []float32{0.5, 0.9} {
		p := nn.NewParam(tensor.New(len(g)))
		copy(p.Grad.Data, g)
		opt := NewSGD([]*nn.Param{p}, mu, 0)
		m := float64(mu)
		for step := 1; step <= steps; step++ {
			opt.Step(0.01)
			for i, gi := range g {
				want := float64(gi) * (1 - math.Pow(m, float64(step))) / (1 - m)
				if step == steps {
					want = float64(gi) / (1 - m)
				}
				if got := float64(opt.velocity[0][i]); !(math.Abs(got-want) <= 1e-6*math.Abs(want)) {
					t.Errorf("μ %v, g %v: the velocity after %d steps is %v, want %v", mu, gi, step, got, want)
				}
			}
		}
	}
}

// TestMomentumOnAQuadratic (derivation 8): on f = ½(x² + 100y²) from (1, 1),
// κ = 100. Gradient descent at its best rate 2/(λ_min + λ_max) = 2/101 shrinks
// the error ‖(x, y)‖ by 99/101 per step and needs 691 steps to shrink it 10⁶
// times; heavy-ball momentum at its best, η = 4/(√λ_max + √λ_min)² = 4/121 and
// μ = ((√κ − 1)/(√κ + 1))² = 81/121, needs 93 (Polyak 1964; the rate alone
// predicts 69, and the double root's factor 1 + c·t costs the rest). SGD
// steps the float32 point, the gradient (x, 100y) is set before every step,
// and the error is measured in float64; ±1 step.
func TestMomentumOnAQuadratic(t *testing.T) {
	for _, tt := range []struct {
		name         string
		lr, momentum float32
		want         int
	}{
		{"gradient descent", 2.0 / 101, 0, 691},
		{"heavy ball", 4.0 / 121, 81.0 / 121, 93},
	} {
		p := nn.NewParam(tensor.New(2))
		p.W.Data[0], p.W.Data[1] = 1, 1
		opt := NewSGD([]*nn.Param{p}, tt.momentum, 0)
		steps := 0
		for math.Hypot(float64(p.W.Data[0]), float64(p.W.Data[1])) > 1e-6*math.Sqrt2 && steps < 10000 {
			p.Grad.Data[0], p.Grad.Data[1] = p.W.Data[0], 100*p.W.Data[1]
			opt.Step(tt.lr)
			steps++
		}
		t.Logf("%s: %d steps", tt.name, steps)
		if !(steps >= tt.want-1 && steps <= tt.want+1) {
			t.Errorf("%s at η = %v, μ = %v: %d steps to shrink the error 10⁶ times, want %d ± 1", tt.name, tt.lr, tt.momentum, steps, tt.want)
		}
	}
}

// TestNewSGDPanics: a momentum outside [0, 1), and an l2 that is negative or
// not finite.
func TestNewSGDPanics(t *testing.T) {
	params := []*nn.Param{param(tensor.NewRNG(1), 2, 3)}
	nan, inf := float32(math.NaN()), float32(math.Inf(1))
	for _, tt := range []struct {
		name         string
		momentum, l2 float32
	}{
		{"momentum 1", 1, 0},
		{"momentum 1.5", 1.5, 0},
		{"momentum −0.9", -0.9, 0},
		{"momentum NaN", nan, 0},
		{"l2 −0.01", 0, -0.01},
		{"l2 NaN", 0, nan},
		{"l2 +Inf", 0, inf},
	} {
		testutil.MustPanic(t, "NewSGD with "+tt.name, func() { NewSGD(params, tt.momentum, tt.l2) })
	}
}
