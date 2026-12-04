package symmetry

import (
	"fmt"
	"math"
	"slices"
)

// The law of an angle on a circle of length L, a period: step 3 of
// tasks/12c-symmetry.md, derivation 7. An angle is taken mod L, into K bins
// of width h = L/K; a law is its K masses, summing to 1.

// Unwrap returns the path φ continued across the cut at ±π: each difference
// of neighbours taken in [−π, π), which a path sampled finely enough never
// leaves.
func Unwrap(phi []float64) []float64 {
	out := slices.Clone(phi)
	for i := 1; i < len(out); i++ {
		d := phi[i] - phi[i-1]
		out[i] = out[i-1] + d - 2*math.Pi*math.Floor(d/(2*math.Pi)+0.5)
	}
	return out
}

// Smooth returns the angles of the means of e^{iφ} over sliding windows of
// w samples of the path φ, unwrapped: ψ_t = arg Σ_{j=t}^{t+w−1} e^{iφ_j}, one
// for each of the len(φ) − w + 1 windows. It averages away a fast jitter of
// the angle and keeps its slow motion, delayed by about (w − 1)/2 samples.
//
// Panics unless 1 ≤ w ≤ len(φ).
func Smooth(phi []float64, w int) []float64 {
	if w < 1 || w > len(phi) {
		panic(fmt.Sprintf("symmetry: Smooth: a window of %d of %d samples", w, len(phi)))
	}
	out := make([]float64, len(phi)-w+1)
	var c, s float64
	for j := range w - 1 {
		c, s = c+math.Cos(phi[j]), s+math.Sin(phi[j])
	}
	for t := range out {
		c, s = c+math.Cos(phi[t+w-1]), s+math.Sin(phi[t+w-1])
		out[t] = math.Atan2(s, c)
		c, s = c-math.Cos(phi[t]), s-math.Sin(phi[t])
	}
	return Unwrap(out)
}

// bin returns the bin of the angle a mod L among k bins of [0, L).
func bin(a, period float64, k int) int {
	a = math.Mod(a, period)
	if a < 0 {
		a += period
	}
	return min(int(a/period*float64(k)), k-1)
}

// Hist returns the law of the angles mod L as k masses, the fraction in
// each bin.
//
// Panics unless there are angles, L > 0 and k ≥ 1.
func Hist(angles []float64, period float64, k int) []float64 {
	if len(angles) == 0 || !(period > 0) || k < 1 {
		panic(fmt.Sprintf("symmetry: Hist: %d angles, L = %v, k = %d; want angles, L > 0 and k ≥ 1", len(angles), period, k))
	}
	p := make([]float64, k)
	for _, a := range angles {
		p[bin(a, period, k)]++
	}
	for i := range p {
		p[i] /= float64(len(angles))
	}
	return p
}

// W1 returns the Wasserstein-1 distance on the circle of length L between two
// laws of masses p and q at the centers of the same k bins: the least mean
// arc that mass travels to turn one into the other. With F_i = Σ_{j≤i}(p_j −
// q_j), the difference of the two distribution functions between centers i
// and i + 1, the transport may also send a constant mass c around the circle,
// and
//
//	W₁ = h·min_c Σ_i |F_i − c| = h·Σ_i |F_i − median(F)|
//
// (Cabrelli and Molter 1995; Rabin, Delon and Gousseau 2011, from memory). On
// a line c would be 0.
//
// Panics unless p and q have one length ≥ 1 and L > 0.
func W1(p, q []float64, period float64) float64 {
	if len(p) == 0 || len(p) != len(q) || !(period > 0) {
		panic(fmt.Sprintf("symmetry: W1: %d and %d masses, L = %v; want one length ≥ 1 and L > 0", len(p), len(q), period))
	}
	f := make([]float64, len(p))
	var s float64
	for i := range p {
		s += p[i] - q[i]
		f[i] = s
	}
	g := slices.Clone(f)
	slices.Sort(g)
	c := g[len(g)/2]
	var w float64
	for _, x := range f {
		w += math.Abs(x - c)
	}
	return w * period / float64(len(p))
}

// KM is Kramers and Moyal's estimate of an angle's drift and noise, per bin
// of the angle mod L where an increment starts:
//
//	b = E[Δ]/τ,   D = Var[Δ]/(2τ),   Δ = φ(t + τ) − φ(t)
//
// at the lag τ, in the paths' unit of time: the coefficients of dφ = b·dt +
// √(2D)·dW that give the increments' first two moments (derivation 7). N
// counts the increments of each bin.
type KM struct {
	B, D []float64
	N    []int
}

// KramersMoyal returns KM of unwrapped paths sampled every `every` steps, at
// the lag of `lag` samples, τ = lag·every steps, over k bins of the circle of
// length L. Every increment of every path is used, overlapping ones too. A
// bin without two increments has NaN.
//
// Panics unless every, lag, k ≥ 1 and L > 0.
func KramersMoyal(paths [][]float64, every, lag int, period float64, k int) KM {
	if every < 1 || lag < 1 || k < 1 || !(period > 0) {
		panic(fmt.Sprintf("symmetry: KramersMoyal: every = %d, lag = %d, k = %d, L = %v; want every, lag, k ≥ 1 and L > 0", every, lag, k, period))
	}
	s1, s2 := make([]float64, k), make([]float64, k)
	n := make([]int, k)
	for _, p := range paths {
		for t := 0; t+lag < len(p); t++ {
			i, d := bin(p[t], period, k), p[t+lag]-p[t]
			s1[i] += d
			s2[i] += d * d
			n[i]++
		}
	}
	tau := float64(lag * every)
	b, d := make([]float64, k), make([]float64, k)
	for i := range k {
		if n[i] < 2 {
			b[i], d[i] = math.NaN(), math.NaN()
			continue
		}
		m := s1[i] / float64(n[i])
		b[i] = m / tau
		d[i] = (s2[i]/float64(n[i]) - m*m) * float64(n[i]) / float64(n[i]-1) / (2 * tau)
	}
	return KM{B: b, D: d, N: n}
}

// Stationary returns the stationary law, as masses on the bins, of the
// diffusion dφ = b(φ)·dt + √(2D(φ))·dW on the circle of length L with b and
// D given at the bins' centers, and its flux J, the mass that passes a point
// per unit of time (derivation 7 of tasks/12c-symmetry.md). With Φ(φ) =
// ∫₀^φ b/D, continued by Φ(φ + L) = Φ(φ) + Φ(L),
//
//	p(φ) = (𝒩/D(φ))·e^{Φ(φ)}·∫_φ^{φ+L} e^{−Φ(ψ)} dψ,   J = (1 − e^{−Φ(L)})·D(0)p(0)/∫₀^L e^{−Φ},
//
// Φ by the trapezoid rule between centers and the integral by the trapezoid
// rule over the K + 1 centers from φ to φ + L: errors of order h². When
// Φ(L) = 0 (a drift with a potential), J = 0 and p ∝ e^Φ/D.
//
// A bin where b or D is not finite, or D ≤ 0 (no increments, or too few),
// cuts the circle: no mass passes it, so J = 0, the bin has no mass, and the
// others have e^Φ/D, Φ taken through the cut as if b/D were 0 there (a guess
// where arcs are apart, which the callers log). Every bin cut gives NaN.
//
// Panics unless b and D have one length k ≥ 2 and L > 0.
func Stationary(b, d []float64, period float64) (p []float64, flux float64) {
	k := len(b)
	if k < 2 || len(d) != k || !(period > 0) {
		panic(fmt.Sprintf("symmetry: Stationary: %d drifts and %d noises, L = %v; want one length ≥ 2 and L > 0", len(b), len(d), period))
	}
	h := period / float64(k)
	ratio := make([]float64, k) // b/D, 0 where a bin cuts
	cut := 0
	for i := range k {
		if valid(b[i], d[i]) {
			ratio[i] = b[i] / d[i]
		} else {
			cut++
		}
	}
	p = make([]float64, k)
	phi := make([]float64, k+1) // Φ at the centers 0 … k, the last one a period on
	for i := range k {
		phi[i+1] = phi[i] + h*(ratio[i]+ratio[(i+1)%k])/2
	}
	if cut > 0 {
		top := math.Inf(-1)
		for i := range k {
			if valid(b[i], d[i]) {
				top = max(top, phi[i])
			}
		}
		var sum float64
		for i := range k {
			if valid(b[i], d[i]) {
				p[i] = math.Exp(phi[i]-top) / d[i]
				sum += p[i]
			}
		}
		for i := range p {
			p[i] /= sum // 0/0, NaN, when every bin cuts
		}
		return p, 0
	}
	total := phi[k]
	ext := func(j int) float64 { return phi[j%k] + float64(j/k)*total } // Φ at center j ≥ 0
	var sum float64
	for i := range k {
		var in float64 // ∫_{φ_i}^{φ_i+L} e^{Φ(φ_i) − Φ(ψ)} dψ
		for j := 0; j <= k; j++ {
			w := 1.0
			if j == 0 || j == k {
				w = 0.5
			}
			in += w * math.Exp(phi[i]-ext(i+j))
		}
		p[i] = h * in / d[i]
		sum += p[i]
	}
	for i := range p {
		p[i] /= sum
	}
	var in float64 // ∫₀^L e^{−Φ}
	for j := 0; j <= k; j++ {
		w := 1.0
		if j == 0 || j == k {
			w = 0.5
		}
		in += w * h * math.Exp(-ext(j))
	}
	flux = (1 - math.Exp(-total)) * d[0] * p[0] / h / in
	return p, flux
}

// valid says whether a bin's drift b and noise d are finite, with d > 0.
func valid(b, d float64) bool {
	return !math.IsNaN(b) && !math.IsInf(b, 0) && d > 0 && !math.IsInf(d, 0)
}
