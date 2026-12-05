package symmetry

import (
	"fmt"
	"math"
)

// Quantized is a matrix rounded to b bits with a scale per output column,
// derivation 9 of tasks/12c-symmetry.md: what int8 and int4 inference would
// store of a Linear's W (I×O, y = x·W), whose columns are its outputs.
//
// A column w of n entries, with its absmax a = max_i |w_i| and q = 2^{b−1} − 1
// levels on each side (127 for int8, 7 for int4), is rounded on the grid of
// step Δ = a/q:
//
//	ŵ_i = Δ·round(w_i/Δ),   |ŵ_i − w_i| ≤ Δ/2
//
// round to nearest, halves away from 0, so the absmax entry is on the grid
// and every level lies in [−q, q]. If the errors of the other n − 1 entries
// are uniform on [−Δ/2, Δ/2], their mean square is Δ²/12, and the column's
// relative error is
//
//	‖ŵ − w‖/‖w‖ ≈ √((n − 1)/n) · c/(q·√12),   c = a/rms(w)
//
// c the column's crest factor, rms(w) = ‖w‖/√n. Over the matrix,
//
//	Pred² = Σ_j (n − 1)·Δ_j²/12 / ‖W‖² = Σ_j ‖w_j‖²·c_j²·(n − 1)/n / (12q²) / ‖W‖²
//
// the columns' c_j² weighed by their squares. The uniform law needs Δ small against the spread of a column's
// entries; at int4 Δ is about 0.4 of a Gaussian's σ, and Quantize's test
// measures how far it holds. The factor √((n − 1)/n), the absmax entry's
// error being 0, is ours, beside the plan's formula.
type Quantized struct {
	W     []float64 // the rounded matrix, rows×cols, row-major as the input
	Crest []float64 // each column's crest factor a/rms, √rows at most; 0 for a column of zeros
	Err   float64   // ‖Ŵ − W‖/‖W‖, measured
	Pred  float64   // derivation 9's prediction of Err from the crest factors
}

// Quantize rounds w (rows×cols, row-major) to bits bits with one scale per
// column, as Quantized says, and measures and predicts its error. A column of
// zeros stays zeros, with crest 0 and no part in Pred. Err and Pred are NaN
// for a matrix of zeros.
//
// Panics unless rows, cols ≥ 1, len(w) = rows·cols, w is finite and
// 2 ≤ bits ≤ 16.
func Quantize(w []float64, rows, cols, bits int) Quantized {
	if rows < 1 || cols < 1 || len(w) != rows*cols || bits < 2 || bits > 16 {
		panic(fmt.Sprintf("symmetry: Quantize: %d numbers as %d×%d at %d bits, want rows·cols ≥ 1 and 2 ≤ bits ≤ 16", len(w), rows, cols, bits))
	}
	q := float64(int(1)<<(bits-1) - 1)
	out := Quantized{W: make([]float64, len(w)), Crest: make([]float64, cols)}
	var errSq, predSq, total float64
	for j := range cols {
		var a, sq float64
		for i := range rows {
			x := w[i*cols+j]
			if math.IsNaN(x) || math.IsInf(x, 0) {
				panic(fmt.Sprintf("symmetry: Quantize: entry (%d, %d) is %v, want a finite number", i, j, x))
			}
			a, sq = max(a, math.Abs(x)), sq+x*x
		}
		total += sq
		if a == 0 {
			continue // a column of zeros, on the grid at any scale
		}
		step := a / q
		for i := range rows {
			x := w[i*cols+j]
			r := step * max(-q, min(q, math.Round(x/step)))
			out.W[i*cols+j] = r
			errSq += (r - x) * (r - x)
		}
		out.Crest[j] = a / math.Sqrt(sq/float64(rows))
		predSq += float64(rows-1) * step * step / 12
	}
	out.Err, out.Pred = math.Sqrt(errSq/total), math.Sqrt(predSq/total)
	return out
}
