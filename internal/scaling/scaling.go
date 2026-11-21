// Package scaling is the arithmetic of phase 11's experiments
// (tasks/11-modern.md), which compare recipes and sizes of the GPT by runs of
// phase 8's recipe on TinyStories: the mean and the standard deviation of the
// final losses of a few runs (MeanSD, derivation 5). It knows no GPU.
//
// Its tests run the experiments (D15), on the GPU through internal/gpu and
// with the recipes of internal/recipe, as cmd/train -gpu runs them. Each run
// writes its report, its log and its result into checkpoints/phase11/, in a
// directory of its experiment, and a test reads a run's result back rather
// than training it again: an interrupted test resumes at its first run
// without a result, and an analysis can be computed again without training.
// TestNoise (step 1) measures the noise of S's run by its source: the seed of
// the initialization and the seed of the order of the data.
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
	for _, x := range xs {
		mean += x
	}
	mean /= float64(n)
	var ss float64 // Σ (xᵢ − x̄)²
	for _, x := range xs {
		ss += (x - mean) * (x - mean)
	}
	return mean, math.Sqrt(ss / float64(n-1))
}
