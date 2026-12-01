package nn

import (
	"fmt"
	"math"
	"slices"

	"tolk/internal/tensor"
)

// SoftmaxCrossEntropy is softmax followed by cross-entropy, fused into one
// function (D5 and derivations 5 and 6 of tasks/03-bigram.md). Row k of logits
// (B×V) holds the logits zₖ of example k, whose target is y[k] and whose
// weight is w[k]:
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
//     2 counts like the example twice (D7 of tasks/03-bigram.md)
//   - every row of dz sums to 0 (up to float32 rounding): its target entry is
//     ≤ 0 and the others ≥ 0
//   - the sums run left to right, so two calls give the same bits. The rows run
//     in blocks of rowBlock, on every core for large logits (D9 of
//     tasks/08-tinystories.md), and each block keeps its rows' terms wₖℓₖ, which
//     are then summed in the order of the rows: the same bits at any number of
//     cores (D8)
//   - a logit of −Inf has p = 0: a loss of +Inf if it is the target, and no
//     effect on the row otherwise; a logit of NaN or +Inf, or a row of −Inf,
//     gives NaN
//
// A logits that is a view is read through Contiguous.
//
// Panics unless logits is a B×V matrix, y has B targets in [0, V), w is nil or
// has B weights, each finite and ≥ 0, with W > 0, and dz is nil or a
// contiguous B×V matrix. All of it is checked before anything is computed.
func SoftmaxCrossEntropy(logits *tensor.Tensor, y []int, w []float32, dz *tensor.Tensor) float64 {
	var c CrossEntropy
	return c.Loss(logits, y, w, dz)
}

// CrossEntropy is SoftmaxCrossEntropy with the buffers of its rows, which it
// keeps from one call to the next, so that a model's loss allocates nothing
// after its first (D10 of tasks/08-tinystories.md). The zero value is ready to
// use. A model keeps one, and calls it from one goroutine at a time.
type CrossEntropy struct {
	losses []float64 // ℓₖ of every row
	e      []float64 // e^(zⱼ−m) of the current row of every block of rows (byRowsScratch), for dz
}

// Loss is SoftmaxCrossEntropy: the same contract, bits and panics.
func (ce *CrossEntropy) Loss(logits *tensor.Tensor, y []int, w []float32, dz *tensor.Tensor) float64 {
	if len(logits.Shape) != 2 {
		panic(fmt.Sprintf("nn: SoftmaxCrossEntropy: logits have shape %v, want B×V", logits.Shape))
	}
	b, v := logits.Shape[0], logits.Shape[1]
	if len(y) != b {
		panic(fmt.Sprintf("nn: SoftmaxCrossEntropy: %d targets for %d rows of logits", len(y), b))
	}
	if w != nil && len(w) != b {
		panic(fmt.Sprintf("nn: SoftmaxCrossEntropy: %d weights for %d rows of logits", len(w), b))
	}
	if dz != nil && !(slices.Equal(dz.Shape, logits.Shape) && dz.IsContiguous()) {
		panic(fmt.Sprintf("nn: SoftmaxCrossEntropy: dz has shape %v, want a contiguous %v", dz.Shape, logits.Shape))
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
			panic(fmt.Sprintf("nn: SoftmaxCrossEntropy: target %d of row %d is outside [0, %d)", target, k, v))
		}
		wk := weight(k)
		if !(wk >= 0 && !math.IsInf(wk, 1)) { // NaN fails wk >= 0
			panic(fmt.Sprintf("nn: SoftmaxCrossEntropy: weight %v of row %d, want a finite weight ≥ 0", wk, k))
		}
		total += wk
	}
	if !(total > 0) {
		panic("nn: SoftmaxCrossEntropy: the weights sum to 0, so the mean loss is undefined")
	}

	z := logits.Contiguous().Data
	ce.losses = reuse(ce.losses, b)
	losses := ce.losses // ℓₖ
	// The scratch of a row is e^(zⱼ−m), which only dz needs.
	width := 0
	if dz != nil {
		width = v
	}
	ce.e = byRowsScratch(ce.e, b, v, width, func(lo, hi int, e []float64) {
		for k := lo; k < hi; k++ {
			row, target := z[k*v:(k+1)*v], y[k]
			m, s := expShifted(row, e)
			losses[k] = m + math.Log(s) - float64(row[target])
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
	})
	var sum float64 // Σₖ wₖ ℓₖ
	for k, l := range losses {
		sum += weight(k) * l
	}
	return sum / total
}

// AppendLosses appends to dst the loss of every row of logits (B×V) whose
// target is y[k], in the order of the rows, and returns the extended slice:
//
//	ℓₖ = LSE(zₖ) − zₖ,yₖ
//
// These are the terms that Loss averages, each of weight 1. Each ℓₖ is
// SoftmaxCrossEntropy of its row alone, to the bit: a row's loss reads its own
// logits alone, through the same sums, whichever block of rows and whichever
// core computes it. So a batch's losses take one call, on every core for
// large logits, not B calls on one (step 6c of tasks/10-gpt2.md).
//
// Contract: Loss's for each ℓₖ, logits that are not finite included. dst may
// be nil.
//
// Panics as Loss does, B = 0 included.
func (ce *CrossEntropy) AppendLosses(dst []float64, logits *tensor.Tensor, y []int) []float64 {
	ce.Loss(logits, y, nil, nil)
	return append(dst, ce.losses...)
}

// Softmax returns the softmax of every row of logits (B×V), a new B×V matrix
// computed in float64 and rounded once to float32 (derivation 5 of
// tasks/03-bigram.md):
//
//	pₖⱼ = e^(zₖⱼ−mₖ) / Σᵢ e^(zₖᵢ−mₖ),   mₖ = maxᵢ zₖᵢ
//
// Contract:
//   - pₖⱼ = e^(zₖⱼ − LSE(zₖ)), and every row sums to 1 up to the rounding of
//     its entries to float32
//   - adding a constant to a row changes nothing (exactly, when the shift moves
//     its logits exactly)
//   - every exponent is ≤ 0, so finite logits of any size give a finite,
//     row-stochastic matrix: (1000, 0, −1000) gives (1, 0, 0)
//   - the same pₖⱼ as SoftmaxCrossEntropy computes, rounded once
//   - a logit of −Inf has p = 0; a logit of NaN or +Inf, or a row of −Inf,
//     gives a row of NaN
//
// A logits that is a view is read through Contiguous.
//
// Panics unless logits is a B×V matrix with V ≥ 1: a distribution needs an
// outcome.
func Softmax(logits *tensor.Tensor) *tensor.Tensor {
	if len(logits.Shape) != 2 || logits.Shape[1] < 1 {
		panic(fmt.Sprintf("nn: Softmax: logits have shape %v, want B×V with V ≥ 1", logits.Shape))
	}
	b, v := logits.Shape[0], logits.Shape[1]
	z := logits.Contiguous().Data
	p := tensor.New(b, v)
	e := make([]float64, v)
	for k := range b {
		_, s := expShifted(z[k*v:(k+1)*v], e)
		for j, x := range e {
			p.Data[k*v+j] = float32(x / s)
		}
	}
	return p
}

// expShifted computes the stable pieces of softmax and LSE for one row z
// (derivation 5 of tasks/03-bigram.md): it fills e with e^(zⱼ−m), m = maxⱼ zⱼ,
// and returns m and s = Σⱼ e^(zⱼ−m), summed left to right. Then pⱼ = eⱼ/s and
// LSE(z) = m + ln s. Every exponent is ≤ 0 and the largest term is 1, so
// nothing overflows and s ≥ 1. len(e) must be len(z) ≥ 1, or 0 for a loss
// alone: the same m and s, with no term stored.
func expShifted(z []float32, e []float64) (m, s float64) {
	m = float64(slices.Max(z))
	for j, x := range z {
		t := math.Exp(float64(x) - m)
		if len(e) > 0 {
			e[j] = t
		}
		s += t
	}
	return m, s
}
