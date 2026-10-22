package bigram

import (
	"fmt"
	"math"
	"slices"

	"llm/internal/tensor"
)

// softmaxCE is softmax followed by cross-entropy, fused into one function (D5,
// derivations 5 and 6). Row k of logits (B×V) holds the logits zₖ of example k,
// whose target is y[k] and whose weight is w[k]:
//
//	ℓₖ = LSE(zₖ) − zₖ,yₖ,        LSE(z) = m + ln Σⱼ e^(zⱼ−m),  m = maxⱼ zⱼ
//	L  = Σₖ wₖ ℓₖ / W,           W = Σₖ wₖ
//	∂L/∂zₖⱼ = (wₖ/W)(pₖⱼ − [j = yₖ]),   pₖⱼ = e^(zₖⱼ−m) / Σᵢ e^(zₖᵢ−m)
//
// It returns L and, if dz is not nil, writes ∂L/∂z into dz (B×V), overwriting
// what was there.
//
// Contract:
//   - computed in float64 from the float32 logits, with one rounding to float32
//     for each entry of dz; ln p is never formed from p, and every exponent is
//     ≤ 0, so finite logits of any size give a finite loss and gradient
//   - w = nil weighs every example 1; scaling every weight by the same c > 0
//     changes nothing; an example of weight 0 contributes nothing; a weight of
//     2 counts like the example twice (D7)
//   - every row of dz sums to 0 (up to float32 rounding): its target entry is
//     ≤ 0 and the others ≥ 0
//   - the sums run left to right, so two calls give the same bits
//   - a logit of ±Inf or NaN gives NaN
//
// A logits that is a view is read through Contiguous.
//
// Panics unless logits is a B×V matrix, y has B targets in [0, V), w is nil or
// has B weights, each finite and ≥ 0, with W > 0, and dz is nil or a
// contiguous B×V matrix. All of it is checked before anything is computed.
func softmaxCE(logits *tensor.Tensor, y []int, w []float32, dz *tensor.Tensor) float64 {
	if len(logits.Shape) != 2 {
		panic(fmt.Sprintf("bigram: softmaxCE: logits have shape %v, want B×V", logits.Shape))
	}
	b, v := logits.Shape[0], logits.Shape[1]
	if len(y) != b {
		panic(fmt.Sprintf("bigram: softmaxCE: %d targets for %d rows of logits", len(y), b))
	}
	if w != nil && len(w) != b {
		panic(fmt.Sprintf("bigram: softmaxCE: %d weights for %d rows of logits", len(w), b))
	}
	if dz != nil && !(slices.Equal(dz.Shape, logits.Shape) && dz.IsContiguous()) {
		panic(fmt.Sprintf("bigram: softmaxCE: dz has shape %v, want a contiguous %v", dz.Shape, logits.Shape))
	}
	weight := func(k int) float64 {
		if w == nil {
			return 1
		}
		return float64(w[k])
	}
	var total float64 // W
	for k, target := range y {
		if target < 0 || target >= v {
			panic(fmt.Sprintf("bigram: softmaxCE: target %d of row %d is outside [0, %d)", target, k, v))
		}
		wk := weight(k)
		if !(wk >= 0 && !math.IsInf(wk, 1)) { // NaN fails wk >= 0
			panic(fmt.Sprintf("bigram: softmaxCE: weight %v of row %d, want a finite weight ≥ 0", wk, k))
		}
		total += wk
	}
	if !(total > 0) {
		panic("bigram: softmaxCE: the weights sum to 0, so the mean loss is undefined")
	}

	z := logits.Contiguous().Data
	e := make([]float64, v) // e^(zⱼ−m) of the current row
	var sum float64         // Σₖ wₖ ℓₖ
	for k, target := range y {
		row := z[k*v : (k+1)*v]
		m, s := expShifted(row, e)
		sum += weight(k) * (m + math.Log(s) - float64(row[target]))
		if dz != nil {
			c := weight(k) / total
			out := dz.Data[k*v : (k+1)*v]
			for j := range out {
				g := e[j] / s
				if j == target {
					g--
				}
				out[j] = float32(c * g)
			}
		}
	}
	return sum / total
}

// expShifted computes the stable pieces of softmax and LSE for one row z
// (derivation 5): it fills e with e^(zⱼ−m), m = maxⱼ zⱼ, and returns m and
// s = Σⱼ e^(zⱼ−m), summed left to right. Then pⱼ = eⱼ/s and LSE(z) = m + ln s.
// Every exponent is ≤ 0 and the largest term is 1, so nothing overflows and
// s ≥ 1. len(e) must be len(z).
func expShifted(z []float32, e []float64) (m, s float64) {
	m = float64(slices.Max(z))
	for j, x := range z {
		e[j] = math.Exp(float64(x) - m)
		s += e[j]
	}
	return m, s
}
