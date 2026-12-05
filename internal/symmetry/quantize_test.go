package symmetry

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// The tests of Quantize, derivation 9 of tasks/12c-symmetry.md, at the
// tolerances that step 5's Results fixed before the tests ran.

// TestQuantizeByHand: matrices whose rounding is exact in binary.
//   - At 2 bits (q = 1) the column (1, 0.4, −0.6) rounds to (1, 0, −1), and a
//     column of zeros stays zeros with crest 0: Err² = 0.32/1.52 and
//     Pred² = (n − 1)·Δ²/12/‖W‖² = 2/(12·1.52).
//   - At 4 bits (q = 7, Δ = 1) a column of midpoints, (7, 0.5, −1.5, 2.5, 3.5,
//     −6.5), rounds away from 0, each error exactly Δ/2, the bound attained:
//     Err² = 1.25/112.25.
//   - A column of one spike, (0, 0, 3, 0), has the largest crest of n = 4
//     entries, √n = 2, exactly, and no error but the rounding of Δ = 3/127:
//     every entry is on the grid.
//   - Scaling W by a power of 2 scales Ŵ by it, to the bit, and keeps the
//     crests, Err and Pred.
//   - At 16 bits, the most it takes (q = 32767), the column (1, −0.25) keeps
//     its absmax and rounds −8191.75 steps to −8192.
func TestQuantizeByHand(t *testing.T) {
	q := Quantize([]float64{1, 0, 0.4, 0, -0.6, 0}, 3, 2, 2)
	if !slices.Equal(q.W, []float64{1, 0, 0, 0, -1, 0}) || q.Crest[1] != 0 || q.Crest[0] != 1/math.Sqrt(1.52/3) {
		t.Errorf("2 bits: Ŵ %v, crests %v; want (1, 0, 0, 0, −1, 0) and (1/√(1.52/3), 0)", q.W, q.Crest)
	}
	if !close(q.Err, math.Sqrt(0.32/1.52), 1e-15) || !close(q.Pred, math.Sqrt(2/(12*1.52)), 1e-15) {
		t.Errorf("2 bits: Err %v and Pred %v, want √(0.32/1.52) and √(2/(12·1.52))", q.Err, q.Pred)
	}
	mid := []float64{7, 0.5, -1.5, 2.5, 3.5, -6.5}
	q = Quantize(mid, 6, 1, 4)
	if !slices.Equal(q.W, []float64{7, 1, -2, 3, 4, -7}) || q.Err != math.Sqrt(1.25/112.25) {
		t.Errorf("midpoints: Ŵ %v and Err %v, want (7, 1, −2, 3, 4, −7) and √(1.25/112.25)", q.W, q.Err)
	}
	q = Quantize([]float64{0, 0, 3, 0}, 4, 1, 8)
	if q.Crest[0] != 2 || !(q.Err <= u) || q.W[0] != 0 || q.W[1] != 0 || q.W[3] != 0 {
		t.Errorf("a spike: crest %v, Err %v, Ŵ %v; want 2, at most u (127·(3/127) rounds) and the zeros", q.Crest[0], q.Err, q.W)
	}
	q = Quantize([]float64{1, -0.25}, 2, 1, 16)
	if step := 1.0 / 32767; q.W[0] != 1 || q.W[1] != -8192*step {
		t.Errorf("16 bits: Ŵ %v, want (1, −8192/32767)", q.W)
	}
	w := gaussian(tensor.NewRNG(3), 12*5, 0.1)
	a, b := Quantize(w, 12, 5, 4), Quantize(scaled(w, 0.25), 12, 5, 4)
	if !slices.Equal(scaled(a.W, 0.25), b.W) || !slices.Equal(a.Crest, b.Crest) || a.Err != b.Err || a.Pred != b.Pred {
		t.Errorf("W/4: not Ŵ/4 with the same crests, Err %v %v and Pred %v %v", a.Err, b.Err, a.Pred, b.Pred)
	}
}

// close reports whether a is within tol of b, relative to |b|.
func close(a, b, tol float64) bool { return math.Abs(a-b) <= tol*math.Abs(b) }

// TestQuantizeGaussian (derivation 9): Gaussian matrices of 128 rows, a
// column of S's Proj and Out, and 64 columns, 400 of each, at int8 and
// int4. Every entry is within Δ/2 of its own (to 4·u of Δ), every level
// within [−a, a], and each crest within [1, √128]. The mean of Err/Pred is 1
// within 5 standard errors of the 400 draws: the uniform law of the errors,
// with the absmax entry's error 0, holds at int4 too, where Δ is about 0.4 of
// σ. It logs the mean crest against 2.9 of the plan, and each mean Err, the
// plan's 0.7% and 12% among them.
func TestQuantizeGaussian(t *testing.T) {
	const rows, cols, draws = 128, 64, 400
	rng := tensor.NewRNG(5)
	for _, bits := range []int{8, 4} {
		var ratios, errs, crests []float64
		q := float64(int(1)<<(bits-1) - 1)
		for range draws {
			w := gaussian(rng, rows*cols, 0.05)
			z := Quantize(w, rows, cols, bits)
			ratios, errs = append(ratios, z.Err/z.Pred), append(errs, z.Err)
			for j := range cols {
				var a float64
				for i := range rows {
					a = max(a, math.Abs(w[i*cols+j]))
				}
				step := a / q
				for i := range rows {
					x, r := w[i*cols+j], z.W[i*cols+j]
					if !(math.Abs(r-x) <= step/2*(1+4*u)) || !(math.Abs(r) <= a*(1+4*u)) {
						t.Fatalf("%d bits: entry (%d, %d) = %v rounds to %v, want within Δ/2 = %v and |ŵ| ≤ a = %v", bits, i, j, x, r, step/2, a)
					}
				}
				if c := z.Crest[j]; !(c >= 1 && c <= math.Sqrt(rows)) {
					t.Errorf("%d bits: column %d's crest %v, want in [1, √%d]", bits, j, c, rows)
				}
				crests = append(crests, z.Crest[j])
			}
		}
		mean, sd := meanSD(ratios)
		se := sd / math.Sqrt(draws)
		mc, _ := meanSD(crests)
		me, _ := meanSD(errs)
		t.Logf("%d bits: Err/Pred %.5f ± %.5f (sd %.4f a matrix); the mean crest %.3f; the mean Err %.4g", bits, mean, se, sd, mc, me)
		if !(math.Abs(mean-1) <= 5*se) {
			t.Errorf("%d bits: Err/Pred %.5f, want 1 within 5 standard errors, %.5f", bits, mean, 5*se)
		}
	}
}

// meanSD returns the mean and the sample standard deviation of xs.
func meanSD(xs []float64) (mean, sd float64) {
	for _, x := range xs {
		mean += x
	}
	mean /= float64(len(xs))
	for _, x := range xs {
		sd += (x - mean) * (x - mean)
	}
	return mean, math.Sqrt(sd / float64(len(xs)-1))
}

// TestQuantizePanics: Quantize refuses a matrix without rows or columns, a
// shape that is not its slice's, bits outside 2 to 16, and an entry that is
// not finite.
func TestQuantizePanics(t *testing.T) {
	for _, tt := range []struct {
		name             string
		w                []float64
		rows, cols, bits int
		msg              string
	}{
		{"no rows", nil, 0, 1, 8, "symmetry: Quantize: 0 numbers as 0×1"},
		{"no columns", nil, 1, 0, 8, "symmetry: Quantize: 0 numbers as 1×0"},
		{"too few", []float64{1, 2, 3}, 2, 2, 8, "symmetry: Quantize: 3 numbers"},
		{"1 bit", []float64{1}, 1, 1, 1, "symmetry: Quantize: 1 numbers as 1×1 at 1 bits"},
		{"17 bits", []float64{1}, 1, 1, 17, "symmetry: Quantize: 1 numbers as 1×1 at 17 bits"},
		{"NaN", []float64{1, math.NaN()}, 2, 1, 8, "symmetry: Quantize: entry (1, 0) is NaN"},
		{"∞", []float64{math.Inf(-1), 1}, 1, 2, 8, "symmetry: Quantize: entry (0, 0) is -Inf"},
	} {
		testutil.MustPanicWith(t, fmt.Sprint(tt.name), tt.msg, func() { Quantize(tt.w, tt.rows, tt.cols, tt.bits) })
	}
}
