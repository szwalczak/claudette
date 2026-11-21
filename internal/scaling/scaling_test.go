package scaling

import (
	"math"
	"testing"

	"llm/internal/testutil"
)

// TestMeanSD: MeanSD on numbers worked by hand.
//   - {1, 2, 3, 4}: x̄ = 2.5, s² = (2.25 + 0.25 + 0.25 + 2.25)/3 = 5/3;
//   - {2, 4}: x̄ = 3, s = √2, the divisor n − 1 = 1, where n would give 1;
//   - 10⁸ + {1, 2, 3}: x̄ = 10⁸ + 2 and s = 1, exactly, by two passes. One
//     pass, Σx² − n·x̄², subtracts two numbers near 3·10¹⁶, whose float64
//     spacing is 4, and keeps nothing of the 2 between them;
//   - equal numbers: s = 0;
//   - a NaN makes both NaN.
//
// Each number is exact in float64, and so is every step on it, so each
// result is compared to the bit. Fewer than two numbers panic.
func TestMeanSD(t *testing.T) {
	for _, tt := range []struct {
		name     string
		xs       []float64
		mean, sd float64
	}{
		{"one to four", []float64{1, 2, 3, 4}, 2.5, math.Sqrt(5.0 / 3)},
		{"two", []float64{2, 4}, 3, math.Sqrt2},
		{"near 1e8", []float64{1e8 + 1, 1e8 + 2, 1e8 + 3}, 1e8 + 2, 1},
		{"equal", []float64{0.75, 0.75, 0.75}, 0.75, 0},
		{"NaN", []float64{1, math.NaN(), 3}, math.NaN(), math.NaN()},
	} {
		mean, sd := MeanSD(tt.xs)
		if !testutil.Same(mean, tt.mean) || !testutil.Same(sd, tt.sd) {
			t.Errorf("%s: MeanSD(%v) = %v, %v, want %v, %v", tt.name, tt.xs, mean, sd, tt.mean, tt.sd)
		}
	}
	for _, xs := range [][]float64{nil, {1.96}} {
		testutil.MustPanicWith(t, "MeanSD of one number", "scaling: MeanSD of", func() { MeanSD(xs) })
	}
}
