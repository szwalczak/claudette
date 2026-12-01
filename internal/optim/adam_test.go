package optim

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"tolk/internal/nn"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// TestAdamStepByHand (D8; derivations 9 and 10): two steps of Adam with L2
// and of AdamW, each with gradients of its own, computed here in float64 from
// the weights before each step and moments of its own:
//
//	g ← g + l2·w (Adam, the matrix);  m ← β₁m + (1 − β₁)g;  v ← β₂v + (1 − β₂)g²
//	w ← w − lr·(m/(1 − β₁ᵗ) / (√(v/(1 − β₂ᵗ)) + ε) + decay·w)  (decay: AdamW, the matrix)
//
// They agree to float32 rounding. λ = 0.5 is large, so that a decayed vector
// would be off by about lr·λ·|b| ≈ 0.05 (AdamW) or by a step of another
// direction (Adam), and the second step's bias correction, 1 − β₁² = 0.19,
// is far from the first one's 0.1. Grad is left as it is.
func TestAdamStepByHand(t *testing.T) {
	const lr, b1, b2 = 0.1, 0.9, 0.999
	for _, tt := range []struct {
		name      string
		new       func(params []*nn.Param, beta1, beta2, lambda float64) *Adam
		lambda    float64
		decoupled bool // AdamW
	}{
		{"Adam", NewAdam, 0, false},
		{"Adam, l2 0.5", NewAdam, 0.5, false},
		{"AdamW, decay 0.5", NewAdamW, 0.5, true},
	} {
		rng := tensor.NewRNG(1)
		params := []*nn.Param{param(rng, 2, 3), param(rng, 3)}
		opt := tt.new(params, b1, b2, tt.lambda)
		m := [][]float64{make([]float64, 6), make([]float64, 3)}
		v := [][]float64{make([]float64, 6), make([]float64, 3)}
		for step := 1; step <= 2; step++ {
			if step == 2 {
				redraw(rng, params)
			}
			before, grads := copies(params)
			opt.Step(lr)
			for i, p := range params {
				var l2, decay float64
				if i == 0 && tt.decoupled { // the matrix
					decay = tt.lambda
				} else if i == 0 {
					l2 = tt.lambda
				}
				for j, got := range p.W.Data {
					w := float64(before[i][j])
					g := float64(grads[i][j]) + l2*w
					m[i][j] = b1*m[i][j] + (1-b1)*g
					v[i][j] = b2*v[i][j] + (1-b2)*g*g
					mh, vh := m[i][j]/(1-math.Pow(b1, float64(step))), v[i][j]/(1-math.Pow(b2, float64(step)))
					if want := w - lr*(mh/(math.Sqrt(vh)+AdamEps)+decay*w); !(math.Abs(float64(got)-want) <= 1e-6) {
						t.Errorf("%s, step %d: param %d (shape %v), [%d] = %v, want %v", tt.name, step, i, p.W.Shape, j, got, want)
					}
				}
				if !slices.Equal(p.Grad.Data, grads[i]) {
					t.Errorf("%s, step %d: Step changed the gradient of param %d", tt.name, step, i)
				}
			}
		}
	}
}

// TestAdamConstantGradient (derivation 9): for a constant gradient g,
// m_t = (1 − β₁ᵗ)·g, so the bias-corrected m̂ = m/(1 − β₁ᵗ) is g at every t,
// from the first step on. m is stored in float32, which it rounds at every
// step, so to 10⁻⁶ relative (it stalls within about 2⁻²⁴/(1 − β₁) of g), at
// every t = 1 … 1000.
func TestAdamConstantGradient(t *testing.T) {
	g := []float32{1, -3, 1e-4, 250, -1e-7}
	p := nn.NewParam(tensor.New(len(g)))
	copy(p.Grad.Data, g)
	opt := NewAdam([]*nn.Param{p}, AdamBeta1, AdamBeta2, 0)
	for step := 1; step <= 1000; step++ {
		opt.Step(1e-3)
		for i, gi := range g {
			mh := float64(opt.m[0][i]) / (1 - math.Pow(AdamBeta1, float64(opt.t)))
			if want := float64(gi); !(math.Abs(mh-want) <= 1e-6*math.Abs(want)) {
				t.Errorf("g %v: m̂ = %v after %d steps, want g", gi, mh, step)
			}
		}
	}
}

// TestAdamFirstStep (derivation 9): m̂₁ = g and v̂₁ = g², so the first step
// takes w to w − η·g/(|g| + ε): to w − η·sign(g) for |g| ≫ ε, whatever its
// size, to w − η/2 at |g| = ε, and nowhere at g = 0. The arithmetic runs in
// float64 and rounds w once, so the weight is the float32 rounding of that,
// to the bit; for |g| ≥ 1 also the rounding of w − η·sign(g), which differs
// by η·ε/|g| at most. ε is Kingma & Ba's 10⁻⁸ written out, not AdamEps, so
// that the gradients of 10⁻⁸ and 10⁻¹⁰ check the constant too.
func TestAdamFirstStep(t *testing.T) {
	const lr, eps = 0.01, 1e-8
	g := []float32{1e3, 1, -1, 1e-3, -1e-6, 1e-8, 1e-10, 0, -0}
	w0 := []float32{0.5, -2, 0.5, 0.5, 1e-3, 0.5, 0.5, 0.5, -1}
	p := nn.NewParam(tensor.FromSlice(slices.Clone(w0), len(w0)))
	copy(p.Grad.Data, g)
	NewAdam([]*nn.Param{p}, AdamBeta1, AdamBeta2, 0).Step(lr)
	eta := float64(float32(lr))
	for i, gi := range g {
		w, gf := float64(w0[i]), float64(gi)
		got := p.W.Data[i]
		if want := float32(w - eta*gf/(math.Abs(gf)+eps)); got != want {
			t.Errorf("w %v, g %v: %v after the first step, want %v", w0[i], gi, got, want)
		}
		if sign := float32(w - eta*float64(sgn(gi))); math.Abs(gf) >= 1 && got != sign {
			t.Errorf("w %v, g %v: %v after the first step, want w − η·sign(g) = %v", w0[i], gi, got, sign)
		}
		if gi == 0 && got != w0[i] {
			t.Errorf("w %v, g 0: %v after the first step, want w", w0[i], got)
		}
	}
}

// sgn returns the sign of x: −1, 0 or 1.
func sgn(x float32) float32 {
	switch {
	case x > 0:
		return 1
	case x < 0:
		return -1
	}
	return 0
}

// TestScaleInvariance (derivation 9): gradients scaled by c = 1,000 multiply
// g, m and √v by c, so Adam's steps are unchanged up to ε, while SGD's are
// multiplied by c. Five steps, each with gradients of its own, |g| from 0.1 to
// about 3 (so that ε/√v̂ ≤ 10⁻⁷), from w = 0, at lr = 10⁻³; after every step
// Adam's weights agree within 10⁻⁵·lr, and SGD's are c times as large within
// 10⁻⁵ of the scaled one's size (the roundings of w and of c·g in float32).
func TestScaleInvariance(t *testing.T) {
	const lr, c = 1e-3, 1000
	for _, tt := range []struct {
		name  string
		new   func([]*nn.Param) Optimizer
		ratio float64 // of the scaled run's weights to the other's
	}{
		{"Adam", func(ps []*nn.Param) Optimizer { return NewAdam(ps, AdamBeta1, AdamBeta2, 0) }, 1},
		{"SGD", func(ps []*nn.Param) Optimizer { return NewSGD(ps, 0, 0) }, c},
	} {
		rng := tensor.NewRNG(1)
		a, b := nn.NewParam(tensor.New(4, 5)), nn.NewParam(tensor.New(4, 5))
		optA, optB := tt.new([]*nn.Param{a}), tt.new([]*nn.Param{b})
		for step := 1; step <= 5; step++ {
			for i := range a.Grad.Data {
				g := 0.1 + math.Abs(rng.Normal())
				if rng.Float64() < 0.5 {
					g = -g
				}
				a.Grad.Data[i], b.Grad.Data[i] = float32(g), float32(c*g)
			}
			optA.Step(lr)
			optB.Step(lr)
			for i, wa := range a.W.Data {
				want := tt.ratio * float64(wa)
				if got := float64(b.W.Data[i]); !(math.Abs(got-want) <= 1e-5*tt.ratio*lr) {
					t.Errorf("%s, step %d, [%d]: %v with the gradients scaled by %v, want %v times %v", tt.name, step, i, got, c, tt.ratio, wa)
				}
			}
		}
	}
}

// TestAdamDecay (derivation 10): with a zero data gradient, AdamW multiplies a
// decayed weight by 1 − ηλ at every step, exactly to float32 (its m and v
// stay 0, and 0/(0 + ε) = 0): the time constant 1/(ηλ) of SGD. Adam with L2
// sees the gradient λ·w, whose m̂/√v̂ is about sign(w), and moves the weight
// toward 0 by about η per step (within 1%): at η = 10⁻³ and λ = 10⁻² a hundred
// times as far as AdamW. Ten steps, from w = 1, −0.5 and 2.
func TestAdamDecay(t *testing.T) {
	const lr, lambda = 1e-3, 1e-2
	eta := float64(float32(lr))
	w0 := []float32{1, -0.5, 2}
	adam := nn.NewParam(tensor.FromSlice(slices.Clone(w0), 1, 3))
	adamW := nn.NewParam(tensor.FromSlice(slices.Clone(w0), 1, 3))
	optL2, optW := NewAdam([]*nn.Param{adam}, AdamBeta1, AdamBeta2, lambda), NewAdamW([]*nn.Param{adamW}, AdamBeta1, AdamBeta2, lambda)
	for step := 1; step <= 10; step++ {
		before, beforeW := slices.Clone(adam.W.Data), slices.Clone(adamW.W.Data)
		optL2.Step(lr)
		optW.Step(lr)
		for i := range w0 {
			if want := float32(float64(beforeW[i]) * (1 - eta*lambda)); adamW.W.Data[i] != want {
				t.Errorf("AdamW, step %d: %v from %v, want %v·(1 − ηλ) = %v", step, adamW.W.Data[i], beforeW[i], beforeW[i], want)
			}
			moved := float64(before[i]) - float64(adam.W.Data[i])
			if want := eta * float64(sgn(before[i])); !(math.Abs(moved-want) <= 0.01*eta) {
				t.Errorf("Adam with L2, step %d: moved by %v from %v, want about η·sign(w) = %v", step, moved, before[i], want)
			}
		}
	}
}

// TestDecayOnlyMatrices (derivation 10): what decays is decided by Decayed
// alone, in every optimizer. With zero gradients and λ = 0.5, three steps
// leave a vector (a bias, a γ or a β) as it was, to the bit, and shrink every
// entry of a matrix.
func TestDecayOnlyMatrices(t *testing.T) {
	for _, tt := range []struct {
		name string
		new  func([]*nn.Param) Optimizer
	}{
		{"SGD", func(ps []*nn.Param) Optimizer { return NewSGD(ps, 0, 0.5) }},
		{"SGD with momentum", func(ps []*nn.Param) Optimizer { return NewSGD(ps, 0.9, 0.5) }},
		{"Adam", func(ps []*nn.Param) Optimizer { return NewAdam(ps, AdamBeta1, AdamBeta2, 0.5) }},
		{"AdamW", func(ps []*nn.Param) Optimizer { return NewAdamW(ps, AdamBeta1, AdamBeta2, 0.5) }},
	} {
		rng := tensor.NewRNG(1)
		params := []*nn.Param{param(rng, 2, 3), param(rng, 3)}
		for _, p := range params {
			clear(p.Grad.Data)
		}
		before, _ := copies(params)
		opt := tt.new(params)
		for range 3 {
			opt.Step(0.1)
		}
		if !slices.Equal(params[1].W.Data, before[1]) {
			t.Errorf("%s: the vector went from %v to %v, want it left as it was", tt.name, before[1], params[1].W.Data)
		}
		for j, w := range params[0].W.Data {
			if !(math.Abs(float64(w)) < math.Abs(float64(before[0][j]))) {
				t.Errorf("%s: the matrix's [%d] went from %v to %v, want it shrunk", tt.name, j, before[0][j], w)
			}
		}
	}
}

// TestNewAdamPanics: a β outside [0, 1), and a λ that is negative or not
// finite, in both constructors.
func TestNewAdamPanics(t *testing.T) {
	params := []*nn.Param{param(tensor.NewRNG(1), 2, 3)}
	nan, inf := math.NaN(), math.Inf(1)
	for _, tt := range []struct {
		beta1, beta2, lambda float64
	}{
		{1, 0.999, 0}, {-0.1, 0.999, 0}, {nan, 0.999, 0},
		{0.9, 1, 0}, {0.9, -0.1, 0}, {0.9, nan, 0},
		{0.9, 0.999, -0.01}, {0.9, 0.999, nan}, {0.9, 0.999, inf},
	} {
		args := fmt.Sprintf("(β₁ %v, β₂ %v, λ %v)", tt.beta1, tt.beta2, tt.lambda)
		testutil.MustPanic(t, "NewAdam"+args, func() { NewAdam(params, tt.beta1, tt.beta2, tt.lambda) })
		testutil.MustPanic(t, "NewAdamW"+args, func() { NewAdamW(params, tt.beta1, tt.beta2, tt.lambda) })
	}
}

// TestAdamParallel: D9 of tasks/08-tinystories.md. A matrix of three chunks of
// tensor.Chunk elements and a short one runs on every core, a vector of seven on
// the caller. Three steps of Adam with L2 and of AdamW, each with gradients of its
// own, give the serial loop's weights and moments to the bit at 1, 2, 3 and 8
// workers.
func TestAdamParallel(t *testing.T) {
	for _, tt := range []struct {
		name string
		new  func(params []*nn.Param, beta1, beta2, lambda float64) *Adam
	}{
		{"Adam", NewAdam},
		{"AdamW", NewAdamW},
	} {
		t.Run(tt.name, func(t *testing.T) {
			testutil.SameAtWorkers(t, func() []float64 {
				rng := tensor.NewRNG(1)
				params := []*nn.Param{param(rng, 3, tensor.Chunk+5), param(rng, 7)}
				opt := tt.new(params, AdamBeta1, AdamBeta2, 0.1)
				for range 3 {
					opt.Step(1e-2)
					redraw(rng, params)
				}
				xs := testutil.Float64s(params[0].W, params[1].W)
				for k := range params {
					xs = append(xs, testutil.Float64s(tensor.FromSlice(opt.m[k], len(opt.m[k])), tensor.FromSlice(opt.v[k], len(opt.v[k])))...)
				}
				return xs
			})
		})
	}
}
