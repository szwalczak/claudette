package micrograd

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"llm/internal/tensor"
)

// trainXOR trains m on XOR by full-batch gradient descent on the MSE with
// learning rate lr, the loop of D8 written out: forward on all four points,
// ZeroGrad, Backward, and θ ← θ − lr·∂L/∂θ for every parameter. It returns
// the loss of each step, taken before that step's update, and goes on while
// stopBelow ≤ loss < ∞, for at most steps steps: it stops at the first loss
// below stopBelow (0: never) or at the first NaN or infinite one. With
// zeroGrad false it leaves out ZeroGrad (experiment 7a).
func trainXOR(m *MLP, lr float64, steps int, stopBelow float64, zeroGrad bool) []float64 {
	xs, ys := XOR()
	params := m.Parameters()
	var losses []float64
	for range steps {
		loss := MSE(scoresOf(m, xs), ys)
		losses = append(losses, loss.Data)
		if !(stopBelow <= loss.Data && loss.Data < math.Inf(1)) {
			break
		}
		if zeroGrad {
			ZeroGrad(params)
		}
		loss.Backward()
		for _, p := range params {
			p.Data -= lr * p.Grad
		}
	}
	return losses
}

// xorMLP returns a new 2-w-1 MLP with w tanh hidden units, initialized from
// seed.
func xorMLP(seed uint64, w int) *MLP { return NewMLP(tensor.NewRNG(seed), 2, []int{w, 1}, Tanh) }

// xorTarget is the loss at which XOR counts as learned. MSE < 0.01 means
// Σ (sᵢ − yᵢ)² < 0.04, so every |sᵢ − yᵢ| < 0.2 and yᵢ·sᵢ > 0.8: all four
// points are classified correctly.
const xorTarget = 0.01

// stepsTo returns the number of updates before the loss first fell below
// target, or −1 if it never did.
func stepsTo(losses []float64, target float64) int {
	return slices.IndexFunc(losses, func(l float64) bool { return l < target })
}

// TestTrainXOR is the training test of step 7: a 2-4-1 tanh MLP, seed 1,
// learning rate 0.1, reaches a loss below 0.01 within 500 steps from about 1
// at the start, and then classifies all four points.
func TestTrainXOR(t *testing.T) {
	m := xorMLP(1, 4)
	losses := trainXOR(m, 0.1, 500, xorTarget, true)
	n := stepsTo(losses, xorTarget)
	t.Logf("loss %.3f at the start, below %v after %d steps", losses[0], xorTarget, n)
	if n < 0 {
		t.Fatalf("loss %v after %d steps, want < %v", losses[len(losses)-1], len(losses), xorTarget)
	}
	xs, ys := XOR()
	if acc := Accuracy(scoresOf(m, xs), ys); acc != 1 {
		t.Errorf("accuracy %v, want 1", acc)
	}
}

// TestXORNoZeroGrad is experiment 7a: the same training without ZeroGrad,
// so every step uses the sum of all gradients so far (derivation 4). With
// ZeroGrad the loss falls below 0.01 and stays there; without it, it keeps
// oscillating and comes back above 0.01 in the second half of 5000 steps.
// Run with -v for the range of the loss.
func TestXORNoZeroGrad(t *testing.T) {
	const lr, steps = 0.1, 5000
	for seed := range uint64(3) {
		with := trainXOR(xorMLP(seed, 4), lr, steps, 0, true)
		without := trainXOR(xorMLP(seed, 4), lr, steps, 0, false)
		late := without[steps/2:]
		t.Logf("seed %d: loss %.3f at the start; with ZeroGrad below %v after %d steps, %.1e at the end; without, between %.1e and %.2f in steps %d–%d",
			seed, with[0], xorTarget, stepsTo(with, xorTarget), with[len(with)-1], slices.Min(late), slices.Max(late), steps/2, steps)
		if !(with[len(with)-1] < xorTarget) || !(slices.Max(late) > xorTarget) {
			t.Errorf("seed %d: final loss with ZeroGrad %v, max loss without %v; want < %v and > %v",
				seed, with[len(with)-1], slices.Max(late), xorTarget, xorTarget)
		}
	}
}

// TestXORLearningRate is experiment 7b: 2-4-1 tanh MLPs trained for 3000
// steps at learning rates from 0.01 to 3, 10 seeds each. Below the
// divergence threshold the number of steps to a loss of 0.01 falls as 1/lr
// (lr·steps stays about the same); above it the loss becomes infinite or NaN
// (derivation 6). Every seed must learn XOR and stay finite at lr ≤ 0.3, and
// every seed must diverge at lr ≥ 1. Run with -v for the numbers.
func TestXORLearningRate(t *testing.T) {
	const seeds, steps = 10, 3000
	for _, lr := range []float64{0.01, 0.03, 0.1, 0.3, 0.5, 1, 3} {
		var reached []int // steps to xorTarget, for the seeds that got there
		var diverged int  // seeds whose loss became NaN or infinite
		for seed := range uint64(seeds) {
			losses := trainXOR(xorMLP(seed, 4), lr, steps, 0, true)
			if n := stepsTo(losses, xorTarget); n >= 0 {
				reached = append(reached, n)
			}
			if last := losses[len(losses)-1]; !(last < math.Inf(1)) {
				diverged++
			}
		}
		slices.Sort(reached)
		median := math.NaN()
		if n := len(reached); n > 0 {
			median = float64(reached[(n-1)/2]+reached[n/2]) / 2
		}
		t.Logf("lr %4v: %2d of %d below %v, median %4.0f steps (lr·steps %4.1f), steps %v; %2d diverged",
			lr, len(reached), seeds, xorTarget, median, lr*median, reached, diverged)
		if lr <= 0.3 && (len(reached) != seeds || diverged != 0) || lr >= 1 && diverged != seeds {
			t.Errorf("lr %v: %d of %d seeds learned XOR, %d diverged", lr, len(reached), seeds, diverged)
		}
	}
}

// TestXORWidth is experiment 7c: 2-w-1 tanh MLPs with w = 2, 3, 4, 8 hidden
// units, 20 seeds each, learning rate 0.1, at most 20000 steps. Two units are
// enough in principle (derivation 7), but gradient descent need not find
// them; with 4 and 8 units every seed must learn XOR. Run with -v for how many
// seeds learn it at each width and where the others stop.
func TestXORWidth(t *testing.T) {
	const seeds, steps = 20, 20000
	xs, ys := XOR()
	for _, w := range []int{2, 3, 4, 8} {
		var learned, slowest int
		for seed := range uint64(seeds) {
			m := xorMLP(seed, w)
			losses := trainXOR(m, 0.1, steps, xorTarget, true)
			if n := stepsTo(losses, xorTarget); n >= 0 {
				learned++
				slowest = max(slowest, n)
				continue
			}
			var s []float64
			for _, v := range scoresOf(m, xs) {
				s = append(s, v.Data)
			}
			t.Logf("width %d, seed %2d: stuck at loss %.4f, scores %.3f for labels %v", w, seed, losses[len(losses)-1], s, ys)
		}
		t.Logf("width %d: %2d of %d seeds learned XOR, the slowest in %d steps", w, learned, seeds, slowest)
		if w >= 4 && learned != seeds {
			t.Errorf("width %d: %d of %d seeds learned XOR, want all", w, learned, seeds)
		}
	}
}

// xorGrad returns ∇L, the gradient of the XOR MSE with respect to m's
// parameters, in the order of Parameters.
func xorGrad(m *MLP) []float64 {
	xs, ys := XOR()
	params := m.Parameters()
	ZeroGrad(params)
	MSE(scoresOf(m, xs), ys).Backward()
	g := make([]float64, len(params))
	for i, p := range params {
		g[i] = p.Grad
	}
	return g
}

// sharpness estimates λ_max, the largest eigenvalue of the Hessian H of the
// XOR MSE at m's parameters θ, by power iteration: v ← Hv/‖Hv‖ from a random
// start, where Hv is the central difference of gradients
//
//	Hv ≈ (∇L(θ + εv) − ∇L(θ − εv)) / 2ε,    ε = 10⁻⁵
//
// (derivation 5 applied to ∇L along v). It returns the Rayleigh quotient vᵀHv
// of the last iteration. Power iteration finds the eigenvalue of largest
// magnitude, which would be negative if H had a negative eigenvalue larger
// in magnitude than λ_max; the experiment checks that the result is positive.
// θ is restored exactly.
func sharpness(m *MLP) float64 {
	const eps, iters = 1e-5, 300
	params := m.Parameters()
	theta := make([]float64, len(params))
	for i, p := range params {
		theta[i] = p.Data
	}
	gradAt := func(v []float64, sign float64) []float64 {
		for i, p := range params {
			p.Data = theta[i] + sign*eps*v[i]
		}
		return xorGrad(m)
	}
	r := tensor.NewRNG(42)
	v := make([]float64, len(params))
	for i := range v {
		v[i] = r.Normal()
	}
	var lambda float64
	for range iters {
		norm := math.Sqrt(dot(v, v))
		for i := range v {
			v[i] /= norm
		}
		plus, minus := gradAt(v, 1), gradAt(v, -1)
		hv := make([]float64, len(v))
		for i := range hv {
			hv[i] = (plus[i] - minus[i]) / (2 * eps)
		}
		lambda, v = dot(v, hv), hv
	}
	for i, p := range params {
		p.Data = theta[i]
	}
	return lambda
}

// dot returns Σ aᵢbᵢ.
func dot(a, b []float64) float64 {
	var s float64
	for i := range a {
		s += a[i] * b[i]
	}
	return s
}

// TestSharpness checks sharpness where λ_max is known. A single Linear
// neuron s = w₁x₁ + w₂x₂ + b makes the MSE quadratic in θ = (w₁, w₂, b), with
// the constant Hessian H = (2/n)·Σᵢ x̃ᵢx̃ᵢᵀ, x̃ = (x₁, x₂, 1). On the XOR
// points H = ½·[[2 1 2] [1 2 2] [2 2 4]], with eigenvalues ½ and
// (7 ± √33)/4, so λ_max = (7 + √33)/4 ≈ 3.19. The gradient is linear in θ,
// so its central difference is exact up to rounding. θ must be unchanged.
func TestSharpness(t *testing.T) {
	m := NewMLP(tensor.NewRNG(1), 2, []int{1}, Tanh) // its only layer is Linear
	var theta []float64
	for _, p := range m.Parameters() {
		theta = append(theta, p.Data)
	}
	want := (7 + math.Sqrt(33)) / 4
	if got := sharpness(m); !(math.Abs(got-want) <= 1e-8*want) {
		t.Errorf("λ_max = %v, want %v", got, want)
	}
	for i, p := range m.Parameters() {
		if p.Data != theta[i] {
			t.Errorf("parameter %d is %v after sharpness, want %v", i, p.Data, theta[i])
		}
	}
}

// TestXORSharpness is the stretch experiment of step 7: λ_max of the Hessian
// at initialization and, after 3000 steps, at the minimum that gradient
// descent reached, for learning rates 0.1, 0.3 and 0.5 and 10 seeds of a
// 2-4-1 tanh MLP. Derivation 6 says a step size η is stable near a minimum
// only if η < 2/λ_max, so wherever training ended at a finite loss below
// 0.01, λ_max there must be below 2/η. Run with -v for 2/λ_max at the start,
// to compare with the divergence threshold of experiment 7b.
func TestXORSharpness(t *testing.T) {
	for seed := range uint64(10) {
		start := sharpness(xorMLP(seed, 4))
		if !(start > 0) {
			t.Errorf("seed %d: λ_max %v at initialization, want > 0", seed, start)
		}
		line := ""
		for _, lr := range []float64{0.1, 0.3, 0.5} {
			m := xorMLP(seed, 4)
			losses := trainXOR(m, lr, 3000, 0, true)
			if last := losses[len(losses)-1]; !(last < xorTarget) {
				line += fmt.Sprintf("; lr %v: diverged", lr)
				continue
			}
			end := sharpness(m)
			line += fmt.Sprintf("; lr %v: λ_max %.2f", lr, end)
			if !(end < 2/lr) {
				t.Errorf("seed %d, lr %v: λ_max %v at the minimum, want < 2/lr = %v", seed, lr, end, 2/lr)
			}
		}
		t.Logf("seed %d: λ_max %.2f at the start, 2/λ_max %.2f%s", seed, start, 2/start, line)
	}
}
