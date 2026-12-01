package nn

import (
	"fmt"

	"tolk/internal/tensor"
)

// Dropout is derivation 12 of tasks/07-gpt.md (D11), for a tensor of any shape.
// In training a mask M of independent entries, each 1 with probability 1 − p and
// 0 otherwise, gives
//
//	Y = X ⊙ M/(1 − p),   dX = dY ⊙ M/(1 − p)
//
// so E[Y] = X, and the next layer sees the same mean in training and in
// evaluation, where Y = X and dX = dY. The variance of an entry grows by
// X²·p/(1 − p). The layer stores no RNG: Forward takes one, and a nil one means
// evaluation, which is what lets a model tell the two apart without a flag. The
// masks are drawn on the calling goroutine, one stream in the order of the
// entries, and the scaling is tensor.Mul, which runs on every core for a large
// tensor: the same masks and bits at any number of cores (derivation 2 of
// tasks/08-tinystories.md).
type Dropout struct {
	p      float32
	x      *tensor.Tensor // the input of the last Forward, whose shape Backward checks
	masked bool           // whether the last Forward drew a mask, or returned x itself
	mask   *tensor.Tensor // M/(1 − p) of the last Forward that drew one

	y, dx *tensor.Tensor // the results of Forward and Backward, kept from call to call (D10 of tasks/08-tinystories.md)
}

// NewDropout returns the layer at the rate p. Panics unless p is in [0, 1): at
// p = 1 no entry survives, and 1/(1 − p) is not finite.
func NewDropout(p float32) *Dropout {
	if !(p >= 0 && p < 1) { // NaN is neither
		panic(fmt.Sprintf("nn: NewDropout: p = %v, want 0 ≤ p < 1", p))
	}
	return &Dropout{p: p}
}

// Forward returns Y for x, and keeps what Backward needs. With a nil rng or at
// p = 0 that is x itself, and nothing is drawn, so the layer is not there at all.
// Otherwise it is the layer's own tensor of x's shape until the next Forward,
// whose mask takes one rng.Float64 per entry in row-major order, and the entry
// survives if that is ≥ p. A view is read through tensor.MulInto.
func (d *Dropout) Forward(x *tensor.Tensor, rng *tensor.RNG) *tensor.Tensor {
	d.x, d.masked = x, false
	if rng == nil || d.p == 0 {
		return x
	}
	d.mask = tensor.Reuse(d.mask, x.Shape...)
	keep := 1 / (1 - d.p)
	for i := range d.mask.Data {
		d.mask.Data[i] = 0
		if rng.Float64() >= float64(d.p) {
			d.mask.Data[i] = keep
		}
	}
	d.masked = true
	d.y = tensor.MulInto(d.y, x, d.mask)
	return d.y
}

// Backward returns dX for the Y of the last Forward: dY ⊙ M/(1 − p) with that
// Forward's mask, the layer's own tensor until the next Backward, or dy itself
// if that Forward drew none.
//
// Panics if no Forward came before, or unless dy has the shape of Y.
func (d *Dropout) Backward(dy *tensor.Tensor) *tensor.Tensor {
	checkedDY("Dropout", d.x, dy)
	if !d.masked {
		return dy
	}
	d.dx = tensor.MulInto(d.dx, dy, d.mask)
	return d.dx
}
