package symmetry

import (
	"fmt"
	"math"
)

// The predictions of step 1 of tasks/12c-symmetry.md, made from a run's
// schedule before its weights are read: what decay alone does to a balance
// (derivation 2), and the norm and the angle of a scale-invariant matrix
// under AdamW (derivation 5).

// Shrink returns ∏_t (1 − η_t·λ)² over the rates of a run's steps: the
// factor by which decoupled decay alone, at λ, multiplies a balance whose
// entries are all decayed, D_T = Shrink·D_0 (derivation 2). The product runs
// in float64 over the float32 rates as the steps take them.
//
// Panics unless λ ≥ 0 and every η_t·λ is in [0, 1].
func Shrink(rates []float32, lambda float64) float64 {
	f := 1.0
	for _, r := range rates {
		c := float64(r) * lambda
		if !(c >= 0 && c <= 1) {
			panic(fmt.Sprintf("symmetry: Shrink: ηλ = %v, want 0 ≤ ηλ ≤ 1", c))
		}
		f *= (1 - c) * (1 - c)
	}
	return f
}

// NoiseShare returns (1 − β₁)/(1 + β₁), the mean square of an entry of
// Adam's direction m̂/√v̂ when the gradients are white noise: m is an average
// of noise whose variance is that share of the gradient's, and √v̂ the
// gradient's RMS (derivation 5). 0.0526 at β₁ = 0.9, an RMS of 0.229.
func NoiseShare(beta1 float64) float64 { return (1 - beta1) / (1 + beta1) }

// AnglePath returns the norm r_t and the angle of each step of a matrix of c
// entries, scale-invariant and with noise-dominated gradients, under AdamW
// at the rates of a run's steps, the decay λ and β₁, from the norm r0
// (Kosson et al. 2024; derivation 5 of tasks/12c-symmetry.md):
//
//	r²_{t+1} = (1 − η_t·λ)²·r_t² + η_t²·c,   angle_t = η_t·√(c·k)/r_t,   k = NoiseShare(β₁)
//
// A step's direction has ‖u‖² = c·k, while over many steps the correlated
// directions add like the gradients, c a step. norms[t] is r_t, the norm
// before step t, and norms has one more entry, the norm after the last
// step. At a constant η the angle tends to √(2ηλ·k)·√(1 − ηλ/2).
//
// Panics unless r0 > 0, c ≥ 1, λ ≥ 0 and 0 ≤ β₁ < 1.
func AnglePath(r0 float64, c int, rates []float32, lambda, beta1 float64) (norms, angles []float64) {
	if !(r0 > 0) || c < 1 || !(lambda >= 0) || !(beta1 >= 0 && beta1 < 1) {
		panic(fmt.Sprintf("symmetry: AnglePath: r0 %v, c %d, λ %v, β₁ %v; want r0 > 0, c ≥ 1, λ ≥ 0, 0 ≤ β₁ < 1", r0, c, lambda, beta1))
	}
	u := math.Sqrt(float64(c) * NoiseShare(beta1))
	norms, angles = make([]float64, len(rates)+1), make([]float64, len(rates))
	norms[0] = r0
	for t, r := range rates {
		eta := float64(r)
		angles[t] = eta * u / norms[t]
		shrink := 1 - eta*lambda
		norms[t+1] = math.Sqrt(shrink*shrink*norms[t]*norms[t] + eta*eta*float64(c))
	}
	return norms, angles
}
