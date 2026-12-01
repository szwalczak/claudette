// Package diag looks inside a network while it trains: the statistics of a
// layer's activations and gradients (their mean, standard deviation and
// range, the share of saturated units, the spread across the units of a row,
// histograms), the ratio of two standard deviations (a gradient or an update
// to its weights), and the update-to-weight ratio of chosen matrices over a
// training run, which a wrapper around an optimizer records (updates.go). The
// plan and derivations are in tasks/05-deep.md (D4, derivation 13). Since
// phase 12 the wrapper keeps one copy of the matrices, reused at every
// record, which a model of 124M weights needs (step 9 of
// tasks/12-finetune.md).
//
// Conventions:
//   - Values are float32, as the model's; every statistic is computed in
//     float64. A standard deviation is the population's, √((1/N) Σ (x − m)²),
//     in two passes (the mean m, then the squares about it), so that equal
//     numbers give exactly 0.
//   - NaN propagates through Summarize, Spread and Ratio, so that a diverged
//     layer shows as one; Saturated and Histogram count it nowhere.
//   - An empty input, a shape that does not fit and a bad range are
//     programmer errors and panic.
package diag

import (
	"fmt"
	"math"

	"tolk/internal/tensor"
)

// Summary is the mean, the standard deviation and the range of a set of
// numbers.
type Summary struct{ Mean, Std, Min, Max float64 }

// Summarize returns the Summary of xs, in float64:
//
//	Mean = (1/N) Σ xᵢ,   Std = √((1/N) Σ (xᵢ − Mean)²),   Min = min xᵢ,   Max = max xᵢ
//
// A NaN among xs makes all four NaN, and an infinity makes Std NaN.
//
// Panics if xs is empty.
func Summarize(xs []float32) Summary {
	checkNotEmpty("Summarize", len(xs))
	s := Summary{Mean: mean(xs), Min: math.Inf(1), Max: math.Inf(-1)}
	for _, x := range xs {
		s.Min, s.Max = min(s.Min, float64(x)), max(s.Max, float64(x)) // NaN wins both
	}
	s.Std = std(xs, s.Mean)
	return s
}

// Saturated returns the share of xs with |x| > beyond. For the output of tanh
// and beyond = 0.99, phase 4's threshold, those are the units whose input is
// beyond ±2.65, which pass back less than 2% of their gradient (derivation 4
// of tasks/04-mlp.md). A NaN is not saturated, but counts in the share's
// denominator.
//
// Panics if xs is empty.
func Saturated(xs []float32, beyond float64) float64 {
	checkNotEmpty("Saturated", len(xs))
	var n int
	for _, x := range xs {
		if math.Abs(float64(x)) > beyond {
			n++
		}
	}
	return float64(n) / float64(len(xs))
}

// Spread returns the mean over the B rows of x (B×H) of the standard
// deviation across the H numbers of a row:
//
//	Spread = (1/B) Σ_r √((1/H) Σⱼ (x_rj − x̄_r)²),   x̄_r = (1/H) Σⱼ x_rj
//
// For a layer's activations a row is one example and its numbers are the
// units, so the spread is 0 exactly when, in every example, every unit
// computes the same number, however much the examples differ: the signature
// of a constant initialization, a network of width 1 (derivation 4). A view
// is read through Contiguous.
//
// Panics unless x is a matrix with B, H ≥ 1.
func Spread(x *tensor.Tensor) float64 {
	if len(x.Shape) != 2 || x.Shape[0] < 1 || x.Shape[1] < 1 {
		panic(fmt.Sprintf("diag: Spread: x has shape %v, want B×H with B, H ≥ 1", x.Shape))
	}
	b, h := x.Shape[0], x.Shape[1]
	data := x.Contiguous().Data
	var sum float64
	for r := range b {
		row := data[r*h : (r+1)*h]
		sum += std(row, mean(row))
	}
	return sum / float64(b)
}

// Histogram returns the density of xs over bins equal bins of [lo, hi]: the
// centre of bin i, lo + (i + ½)·w with w = (hi − lo)/bins, and its density,
// the share of the counted values that fall in it divided by w. So
// Σᵢ density[i]·w = 1, and the densities of sets of different sizes, drawn on
// one chart, compare. A value below lo counts in the first bin and a value
// above hi in the last, ±Inf included: the end bins show what lies beyond the
// range (the units of tanh at ±1, a gradient that explodes); hi itself is in
// the last bin. A NaN is counted nowhere, and nan is how many there were. With
// nothing to count, every value NaN, every density is 0.
//
// Panics unless lo < hi, both finite, bins ≥ 1 and xs is not empty.
func Histogram(xs []float32, lo, hi float64, bins int) (centres, density []float64, nan int) {
	if !(lo < hi) || math.IsInf(lo, 0) || math.IsInf(hi, 0) || bins < 1 {
		panic(fmt.Sprintf("diag: Histogram: [%v, %v] in %d bins, want finite lo < hi and bins ≥ 1", lo, hi, bins))
	}
	checkNotEmpty("Histogram", len(xs))
	counts := make([]int, bins)
	for _, x := range xs {
		v := float64(x)
		switch {
		case math.IsNaN(v):
			nan++
			continue
		case v <= lo:
			counts[0]++
		case v >= hi:
			counts[bins-1]++
		default: // the quotient may round up to bins just below hi
			counts[min(int((v-lo)/(hi-lo)*float64(bins)), bins-1)]++
		}
	}
	w := (hi - lo) / float64(bins)
	centres, density = make([]float64, bins), make([]float64, bins)
	n := len(xs) - nan
	for i, c := range counts {
		centres[i] = lo + (float64(i)+0.5)*w
		if n > 0 {
			density[i] = float64(c) / (float64(n) * w)
		}
	}
	return centres, density, nan
}

// Ratio returns std(num)/std(den), the ratio of the standard deviations of
// two sets of numbers of one size. With num the gradient of a weight matrix
// and den its weights, it is the gradient-to-weight ratio; with num an update
// ΔW, the update-to-weight ratio of derivation 13. A den of equal numbers, as
// W_out = 0 at the start (D3), gives +Inf, or NaN if num's are equal too.
//
// Panics unless num and den have the same length ≥ 1.
func Ratio(num, den []float32) float64 {
	if len(num) != len(den) {
		panic(fmt.Sprintf("diag: Ratio: %d numbers over %d, want the same number", len(num), len(den)))
	}
	checkNotEmpty("Ratio", len(num))
	return std(num, mean(num)) / std(den, mean(den))
}

// mean returns (1/N) Σ xᵢ, in float64.
func mean(xs []float32) float64 {
	var s float64
	for _, x := range xs {
		s += float64(x)
	}
	return s / float64(len(xs))
}

// std returns √((1/N) Σ (xᵢ − m)²), in float64, for the mean m of xs.
func std(xs []float32, m float64) float64 {
	var s float64
	for _, x := range xs {
		d := float64(x) - m
		s += d * d
	}
	return math.Sqrt(s / float64(len(xs)))
}

// checkNotEmpty panics unless n ≥ 1; what names the caller.
func checkNotEmpty(what string, n int) {
	if n < 1 {
		panic(fmt.Sprintf("diag: %s: no numbers, so the statistic is undefined", what))
	}
}
