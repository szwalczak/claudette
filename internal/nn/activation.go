package nn

import (
	"math"

	"llm/internal/tensor"
)

// Tanh is the activation of the main model, derivation 4 of tasks/04-mlp.md,
// applied to every element of a tensor of any shape:
//
//	Y = tanh(X),   dX = dY ⊙ (1 − Y²)
//
// The derivative is computed from the output, which Forward keeps (D3). A unit
// with |x| > 2.65 has |y| > 0.99 and passes back less than 2% of its gradient:
// it is saturated. Both passes compute in float64 and round once to float32,
// so 1 − y² is exact for the float32 y near |y| = 1, where it is small and
// float32 would cancel most of its digits. Both run in chunks, through
// tensor.ForChunks (D9 of tasks/08-tinystories.md).
type Tanh struct {
	y  *tensor.Tensor // the output of the last Forward, for Backward
	dx *tensor.Tensor // the result of Backward, kept from call to call (D10 of tasks/08-tinystories.md)
}

// Forward returns Y = tanh(X), the layer's own tensor of x's shape until the
// next Forward, and keeps it for Backward: the caller must not change Y until
// then. A view is read through Contiguous. ±Inf give ±1 and NaN gives NaN.
func (a *Tanh) Forward(x *tensor.Tensor) *tensor.Tensor {
	xs := x.Contiguous().Data
	a.y = tensor.Reuse(a.y, x.Shape...)
	y := a.y
	tensor.ForChunks(len(y.Data), func(lo, hi int) {
		for i := lo; i < hi; i++ {
			y.Data[i] = float32(math.Tanh(float64(xs[i])))
		}
	})
	return y
}

// Backward returns dX = dY ⊙ (1 − Y²) for the Y of the last Forward, the
// layer's own tensor until the next Backward. A view is read through
// Contiguous.
//
// Panics if no Forward came before, or unless dy has the shape of Y.
func (a *Tanh) Backward(dy *tensor.Tensor) *tensor.Tensor {
	g := checkedDY("Tanh", a.y, dy)
	a.dx = tensor.Reuse(a.dx, dy.Shape...)
	dx := a.dx
	tensor.ForChunks(len(dx.Data), func(lo, hi int) {
		for i := lo; i < hi; i++ {
			y := float64(a.y.Data[i])
			dx.Data[i] = float32(float64(g[i]) * (1 - y*y))
		}
	})
	return dx
}

// GELU is the activation of GPT-2 in its tanh approximation, derivation 4 of
// tasks/04-mlp.md, applied to every element of a tensor of any shape:
//
//	g(x)  = ½·x·(1 + t),   t = tanh(u),   u = s·(x + k·x³),   s = √(2/π),   k = 0.044715
//	g′(x) = ½·(1 + t) + ½·x·(1 − t²)·s·(1 + 3k·x²)
//	dX    = dY ⊙ g′(X)
//
// The derivative is computed from the input, which Forward keeps (D3). g(0) = 0
// and g′(0) = ½; g(x) → x for large x and → 0 for very negative x, through a
// minimum of about −0.17 near x = −0.75. Both passes compute in float64 and
// round once to float32, in chunks as Tanh does. For every finite x both are
// finite: x³ fits in float64, and where |x| is large, t is exactly ±1.
type GELU struct {
	x     *tensor.Tensor // the input of the last Forward, contiguous, for Backward
	y, dx *tensor.Tensor // the results of Forward and Backward, kept from call to call (D10 of tasks/08-tinystories.md)
}

// The constants of GELU's tanh form.
const (
	geluS = 0.7978845608028654 // √(2/π)
	geluK = 0.044715
)

// geluT returns t = tanh(s·(x + k·x³)).
func geluT(x float64) float64 {
	return math.Tanh(geluS * (x + geluK*x*x*x))
}

// Forward returns g(X), the layer's own tensor of x's shape until the next
// Forward, and keeps x for Backward, not a copy: x must not change until then.
// A view is read through Contiguous, and its copy is kept. NaN gives NaN, +Inf
// gives +Inf, and −Inf gives NaN (½·x·(1 + t) is then −∞·0).
func (a *GELU) Forward(x *tensor.Tensor) *tensor.Tensor {
	x = x.Contiguous()
	a.y = tensor.Reuse(a.y, x.Shape...)
	y := a.y
	tensor.ForChunks(len(y.Data), func(lo, hi int) {
		for i := lo; i < hi; i++ {
			v := float64(x.Data[i])
			y.Data[i] = float32(0.5 * v * (1 + geluT(v)))
		}
	})
	a.x = x
	return y
}

// Backward returns dX = dY ⊙ g′(X) for the X of the last Forward, the layer's
// own tensor until the next Backward. A view is read through Contiguous.
//
// Panics if no Forward came before, or unless dy has the shape of X.
func (a *GELU) Backward(dy *tensor.Tensor) *tensor.Tensor {
	g := checkedDY("GELU", a.x, dy)
	a.dx = tensor.Reuse(a.dx, dy.Shape...)
	dx := a.dx
	tensor.ForChunks(len(dx.Data), func(lo, hi int) {
		for i := lo; i < hi; i++ {
			v := float64(a.x.Data[i])
			t := geluT(v)
			d := 0.5*(1+t) + 0.5*v*(1-t*t)*geluS*(1+3*geluK*v*v)
			dx.Data[i] = float32(float64(g[i]) * d)
		}
	})
	return dx
}

// TanhGain and GELUGain are the gains of the two activations, D3 and
// derivation 2 of tasks/05-deep.md: g = 1/√E[φ(u)²] for u ~ N(0, 1). A layer
// of I inputs φ(z) with z ~ N(0, 1), drawn from W ~ N(0, g²/I), gives
// pre-activations of variance I·(g²/I)·E[φ(z)²] = 1 again, so a deep stack of
// such layers keeps unit variance from layer to layer. E[tanh(u)²] = 0.3943
// and E[GELU(u)²] = 0.4252, by quadrature (TestGains). PyTorch's 5/3 for tanh
// is the same rule rounded up; its fixed point is a standard deviation of 1.09.
const (
	TanhGain = 1.5925
	GELUGain = 1.5336
)
