// Package scaling is the arithmetic of phase 11's experiments
// (tasks/11-modern.md), which compare recipes and sizes of the GPT by runs of
// phase 8's recipe on TinyStories. It knows no GPU.
//   - Two recipes over paired seeds (D9, derivation 5): the mean and the
//     standard deviation of a few final losses (MeanSD), Student's quantile
//     (TQuantile), and the interval of the paired differences with D9's rule
//     (Compare). The noise of a budget's runs, pooled over its sizes
//     (PooledSD, derivation 6).
//   - The cost of a GPT (derivation 4): the FLOPs of a token (Forward), and
//     the family of sizes of the isoFLOP runs (Family, FamilySize, D10), the
//     tokens that a budget trains a size on (Tokens), and the two counts of
//     its parameters, Chinchilla's and Kaplan's, with their inverse (Count).
//   - The fits of derivation 6: a parabola and a line of least squares
//     (Parabola, Line), an isoFLOP curve's vertex (IsoVertex), Chinchilla's
//     law L(N, D) over a grid of its exponents (FitLaw), and the law's best
//     size of the family at a budget (Optimum).
//
// Its tests run the experiments (D15), on the GPU through internal/gpu and
// with the recipes of internal/recipe, as cmd/train -gpu runs them. Each run
// writes its report, its log and its result into checkpoints/phase11/, in a
// directory of its experiment, and a test reads a run's result back rather
// than training it again: an interrupted test resumes at its first run
// without a result, and an analysis can be computed again without training.
// TestNoise (step 1) measures the noise of S's run by its source: the seed of
// the initialization and the seed of the order of the data. TestIsoFLOP
// (step 3) trains the family at three budgets of FLOPs and fits the scaling
// law on its runs. TestArchitectures (step 8) sets GPT-2's layout against
// RMSNorm, SwiGLU and RoPE, each alone and the three together, at S over
// paired seeds. Step 9's experiments train nothing and run on the CPU:
// TestBF16Inference scores GPT-2 and the wider M with their weights, their
// stream or both in bf16, and TestFP16Gradient counts what fp16's range
// keeps of a gradient of M and of S, by the scale of the loss.
//
// Phase 12's fine-tunes of GPT-2 on OASST1's conversations run on the same
// harness, their files in checkpoints/phase12/ (step 9 of
// tasks/12-finetune.md): each starts from GPT-2 grown, keeps the checkpoint of
// its best epoch and records the update ratios of its matrices.
// TestFineTuneRate trains at four rates and picks one by D11's rule;
// TestFineTuneMask sets the masked loss against the whole conversation's at
// that rate over paired seeds, with D9's rule, and draws each run's replies.
// TestLoRARate and TestLoRA run a fine-tune by LoRA on the same harness (step
// 12 there): four rates and D11's pick, then the pick at three seeds against
// the full fine-tune's runs, paired, with the move of the chat tokens' rows
// and the merge, checked on the GPU.
package scaling

import (
	"fmt"
	"math"
)

// MeanSD returns the mean of xs and their sample standard deviation:
//
//	x̄ = (1/n)·Σ xᵢ,   s = √( Σ (xᵢ − x̄)² / (n − 1) ),
//
// whose square estimates the variance σ² without bias (derivation 5). It
// takes the mean first and the squares of the deviations from it after, two
// passes in float64, so that the spread of a few close losses, 1.96 ± 0.04,
// loses nothing to the cancellation in Σxᵢ² − n·x̄². A NaN among xs gives
// NaN for both. Panics unless len(xs) ≥ 2: one number has no spread.
func MeanSD(xs []float64) (mean, sd float64) {
	n := len(xs)
	if n < 2 {
		panic(fmt.Sprintf("scaling: MeanSD of %d numbers, want at least 2", n))
	}
	mean, ss := deviations(xs)
	return mean, math.Sqrt(ss / float64(n-1))
}

// deviations returns the mean of xs, at least one number, and the sum of
// the squares of their deviations from it, Σ (xᵢ − x̄)², in two passes
// (MeanSD).
func deviations(xs []float64) (mean, ss float64) {
	for _, x := range xs {
		mean += x
	}
	mean /= float64(len(xs))
	for _, x := range xs {
		ss += (x - mean) * (x - mean)
	}
	return mean, ss
}

// PooledSD returns the pooled standard deviation of groups that share one
// variance σ² but not one mean, and its degrees of freedom:
//
//	s² = Σ_g Σᵢ (x_gi − x̄_g)² / Σ_g (n_g − 1),   dof = Σ_g (n_g − 1),
//
// the noise of a budget's runs from their seeds, whose sizes differ in
// their mean loss (derivation 6 of tasks/11-modern.md). A pair gives
// (x₁ − x₂)²/2 and one degree of freedom. Each group's squares are taken
// about its own mean, in MeanSD's two passes; a group of one number, or of
// none, has no spread and adds nothing to either sum. A NaN in a group of two or more
// gives NaN.
//
// Panics unless dof ≥ 1: no group has two numbers.
func PooledSD(groups [][]float64) (sd float64, dof int) {
	var ss float64 // Σ_g Σᵢ (x_gi − x̄_g)²
	for _, g := range groups {
		if len(g) < 2 {
			continue
		}
		_, s := deviations(g)
		ss += s
		dof += len(g) - 1
	}
	if dof < 1 {
		panic(fmt.Sprintf("scaling: PooledSD of %d groups, none of two numbers or more", len(groups)))
	}
	return math.Sqrt(ss / float64(dof)), dof
}

// TQuantile returns t_p, the quantile p of Student's t with dof = ν degrees
// of freedom: the t at which its distribution function F(t) is p
// (derivation 5 of tasks/11-modern.md). Its density is
//
//	f(t) = c·(1 + t²/ν)^(−(ν+1)/2),   c = Γ((ν+1)/2) / (√(νπ)·Γ(ν/2))
//
// and F(t) = ½ + ∫₀ᵗ f for t ≥ 0. Above p = ½ it inverts tHalf, F − ½, by
// bisection, in θ = atan(t/√ν) on [0, π/2), and returns t_p = √ν·tan θ_p.
// Below, t_p is −t_(1−p), since f is even.
//
// Panics unless 0 < p < 1 and dof ≥ 1.
func TQuantile(p float64, dof int) float64 {
	if !(p > 0 && p < 1) || dof < 1 {
		panic(fmt.Sprintf("scaling: TQuantile(%v, %d), want 0 < p < 1 and dof ≥ 1", p, dof))
	}
	if p < 0.5 {
		return -TQuantile(1-p, dof)
	}
	q := p - 0.5 // exact, for p ≥ ½
	// tHalf(lo) < q ≤ tHalf(hi), but at q = 0, where lo stays at 0.
	lo, hi := 0.0, math.Pi/2
	for {
		mid := lo + (hi-lo)/2
		if mid == lo || mid == hi { // no float64 between them
			return math.Sqrt(float64(dof)) * math.Tan(lo)
		}
		if tHalf(mid, dof) < q {
			lo = mid
		} else {
			hi = mid
		}
	}
}

// tHalf returns F(t) − ½ of Student's t with ν degrees of freedom at t ≥ 0,
// given as θ = atan(t/√ν) in [0, π/2]. The substitution t = √ν·tan φ, under
// which 1 + t²/ν = 1/cos²φ and dt = √ν·dφ/cos²φ, turns F's integral of a
// density with long tails into one of a bounded function on a finite
// interval:
//
//	F(t) − ½ = c·√ν·∫₀^θ cos^(ν−1)φ dφ,   c·√ν = Γ((ν+1)/2) / (√π·Γ(ν/2))
//
// Simpson's rule integrates it on n = 1,024 intervals of h = θ/n, its Γ by
// math.Lgamma. Its error is at most θ·h⁴·max|g⁗|/180 for g = cos^(ν−1): 0
// at ν = 1, Cauchy's, where g is 1 and F − ½ = θ/π, and 10⁻¹² at ν = 4,
// where g⁗ = (3cos φ + 81cos 3φ)/4 is at most 21. It is returned without
// the ½, so that near t = 0 it keeps the digits that ½ + it would round away.
func tHalf(theta float64, nu int) float64 {
	const n = 1024 // Simpson's intervals, an even number
	v := float64(nu)
	lnum, _ := math.Lgamma((v + 1) / 2)
	lden, _ := math.Lgamma(v / 2)
	g := func(phi float64) float64 { return math.Pow(math.Cos(phi), v-1) }
	h := theta / n
	s := g(0) + g(theta)
	for i := 1; i < n; i++ {
		w := 2.0 // the weights 1, 4, 2, 4, …, 2, 4, 1
		if i%2 == 1 {
			w = 4
		}
		s += w * g(float64(i)*h)
	}
	return math.Exp(lnum-lden) / math.SqrtPi * s * h / 3
}

// Paired is the paired comparison of a variant against a baseline over N
// seeds (D9, derivation 5): the mean Mean of the differences
// dₛ = variant(s) − base(s), its standard error SE = s_d/√N, and the 95%
// interval [Lo, Hi] = Mean ∓ t·SE, t being Student's quantile 0.975 at N − 1
// degrees of freedom: 2.776 at N = 5.
type Paired struct {
	N                int
	Mean, SE, Lo, Hi float64
}

// Compare returns the paired comparison of variant against base, the final
// losses of runs paired by seed: variant[s] and base[s] ran on the same
// seed s, which drew their batches, and for some variants their weights too
// (D8). Pairing takes out of dₛ what the two runs of a seed share, so s_d is
// below the spread of either (derivation 5).
//
// Panics unless len(base) = len(variant) ≥ 2.
func Compare(base, variant []float64) Paired {
	if len(base) != len(variant) || len(base) < 2 {
		panic(fmt.Sprintf("scaling: Compare of %d runs against %d, want as many, at least 2", len(variant), len(base)))
	}
	d := make([]float64, len(base))
	for s := range d {
		d[s] = variant[s] - base[s]
	}
	mean, sd := MeanSD(d)
	n := len(d)
	se := sd / math.Sqrt(float64(n))
	half := TQuantile(0.975, n-1) * se
	return Paired{N: n, Mean: mean, SE: se, Lo: mean - half, Hi: mean + half}
}

// Verdict returns D9's rule, written before any run. A lower loss is better,
// so the variant:
//   - "helps" if its interval lies below 0;
//   - "hurts" if its interval lies above 0;
//   - is "within the noise" if its interval holds 0.
//
// A NaN, a run that diverged, gives "no verdict".
func (p Paired) Verdict() string {
	switch {
	case p.Hi < 0:
		return "helps"
	case p.Lo > 0:
		return "hurts"
	case p.Lo <= 0 && p.Hi >= 0:
		return "within the noise"
	}
	return "no verdict"
}
