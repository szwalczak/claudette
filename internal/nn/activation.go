package nn

import (
	"fmt"
	"math"
	"slices"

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
// float32 would cancel most of its digits.
type Tanh struct {
	y *tensor.Tensor // the output of the last Forward, for Backward
}

// Forward returns Y = tanh(X), a new tensor of x's shape, and keeps it for
// Backward: the caller must not change Y until then. A view is read through
// Contiguous. ±Inf give ±1 and NaN gives NaN.
func (a *Tanh) Forward(x *tensor.Tensor) *tensor.Tensor {
	y := tensor.New(x.Shape...)
	xs := x.Contiguous().Data
	for i := range y.Data {
		y.Data[i] = float32(math.Tanh(float64(xs[i])))
	}
	a.y = y
	return y
}

// Backward returns dX = dY ⊙ (1 − Y²) for the Y of the last Forward, a new
// tensor. A view is read through Contiguous.
//
// Panics if no Forward came before, or unless dy has the shape of Y.
func (a *Tanh) Backward(dy *tensor.Tensor) *tensor.Tensor {
	g := checkedDY("Tanh", a.y, dy)
	dx := tensor.New(dy.Shape...)
	for i := range dx.Data {
		y := float64(a.y.Data[i])
		dx.Data[i] = float32(float64(g[i]) * (1 - y*y))
	}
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
// round once to float32. For every finite x both are finite: x³ fits in
// float64, and where |x| is large, t is exactly ±1.
type GELU struct {
	x *tensor.Tensor // the input of the last Forward, contiguous, for Backward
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

// Forward returns g(X), a new tensor of x's shape, and keeps x for Backward,
// not a copy: x must not change until then. A view is read through
// Contiguous, and its copy is kept. NaN gives NaN, +Inf gives +Inf, and −Inf
// gives NaN (½·x·(1 + t) is then −∞·0).
func (a *GELU) Forward(x *tensor.Tensor) *tensor.Tensor {
	x = x.Contiguous()
	y := tensor.New(x.Shape...)
	for i := range y.Data {
		v := float64(x.Data[i])
		y.Data[i] = float32(0.5 * v * (1 + geluT(v)))
	}
	a.x = x
	return y
}

// Backward returns dX = dY ⊙ g′(X) for the X of the last Forward, a new
// tensor. A view is read through Contiguous.
//
// Panics if no Forward came before, or unless dy has the shape of X.
func (a *GELU) Backward(dy *tensor.Tensor) *tensor.Tensor {
	g := checkedDY("GELU", a.x, dy)
	dx := tensor.New(dy.Shape...)
	for i := range dx.Data {
		v := float64(a.x.Data[i])
		t := geluT(v)
		d := 0.5*(1+t) + 0.5*v*(1-t*t)*geluS*(1+3*geluK*v*v)
		dx.Data[i] = float32(float64(g[i]) * d)
	}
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

// checkedDY returns the data of dy, contiguous, for the Backward of the
// elementwise layer named layer, whose last Forward kept the tensor kept (nil
// if none came). Panics, naming the layer, if kept is nil or unless dy has the
// shape of kept.
//
// Only the check is shared; each pass writes out its own loop, with the
// formula in it. In step 5's review, a loop shared through a function value,
// and GELU's formulas as functions of their own, made the layers 20–25%
// slower: the compiler inlined neither. Tanh alone costs a quarter of the time
// of the main model's two Linear layers.
func checkedDY(layer string, kept, dy *tensor.Tensor) []float32 {
	if kept == nil {
		panic(fmt.Sprintf("nn: %s.Backward: no Forward before it", layer))
	}
	if !slices.Equal(dy.Shape, kept.Shape) {
		panic(fmt.Sprintf("nn: %s.Backward: dy has shape %v, want %v", layer, dy.Shape, kept.Shape))
	}
	return dy.Contiguous().Data
}
