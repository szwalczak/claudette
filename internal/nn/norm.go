package nn

import (
	"fmt"
	"math"

	"tolk/internal/tensor"
)

// NormEps is the ε of a normalization, GPT-2's (D5 of tasks/05-deep.md). It
// keeps r = 1/√(σ² + ε) finite for a row whose numbers are all equal, and
// below it a row is not scaled up all the way to unit variance. RMSNorm keeps
// it, so that ε is not a second change (D4 of tasks/11-modern.md).
const NormEps = 1e-5

// Norm is a normalization, the one kind of layer that a model's configuration
// chooses among several: LayerNorm, RMSNorm or BatchNorm, or mlp's identity
// (D4 of tasks/11-modern.md, moved here from mlp so that mlp and gpt share
// it). Forward takes the mode, training or evaluation, which only a BatchNorm
// tells apart. Params are its gain γ, and its bias β if it has one, in that
// order.
type Norm interface {
	Forward(x *tensor.Tensor, train bool) *tensor.Tensor
	Backward(dy *tensor.Tensor) *tensor.Tensor
	Params() []*Param
}

// LayerNorm normalizes each row of a batch, derivation 5 of tasks/05-deep.md.
// A row x of H numbers, the pre-activations of one example, gives
//
//	μ = (1/H) Σⱼ xⱼ,   σ² = (1/H) Σⱼ (xⱼ − μ)²,   r = 1/√(σ² + ε)
//	x̂ⱼ = (xⱼ − μ)·r,   yⱼ = γⱼ·x̂ⱼ + βⱼ
//
// with ε = NormEps and the gain γ and the bias β learned, one per column.
// Given dY = ∂L/∂Y, with dx̂ = dY ⊙ γ in each row,
//
//	dγⱼ = Σ_rows dyⱼ·x̂ⱼ,   dβⱼ = Σ_rows dyⱼ
//	dxⱼ = r·(dx̂ⱼ − mean(dx̂) − x̂ⱼ·mean(dx̂ ⊙ x̂))
//
// The three terms of dx are the gradient as if μ and r were constants, minus
// the part that would move the mean of the row, and minus the part that would
// change its scale: the normalization undoes both. So every row of dx sums to
// 0, and is orthogonal to x̂ up to ε, Σⱼ x̂ⱼ·dxⱼ = r·(Σⱼ x̂ⱼ·dx̂ⱼ)·ε/(σ² + ε).
//
// Both passes compute each row in float64 and round once to float32, as Tanh
// does: σ² is a sum of squares about the mean, whose cancellation float32
// would feel. An example is normalized by its own numbers, so a LayerNorm is
// the same in training and in evaluation, at any B. Y and dX run in blocks of
// rows, and the sums of dγ and dβ in blocks of columns, each column summed over
// the rows in order: on every core for a large batch, to the same bits (D8 and
// D9 of tasks/08-tinystories.md).
type LayerNorm struct {
	Gain, Bias *Param         // γ and β, H each
	xhat       *tensor.Tensor // x̂ of the last Forward, B×H, for Backward
	r          []float64      // r of every row of the last Forward

	// The buffers of D10 of tasks/08-tinystories.md, kept from call to call.
	y, dx  *tensor.Tensor // the results of Forward and Backward
	dxhat  []float64      // dx̂ of the current row of every block of rows (byRowsScratch)
	dg, db []float64      // the column sums of dγ and dβ
}

// NewLayerNorm returns a LayerNorm of rows of h numbers with γ = 1 and β = 0,
// so that it starts as the plain normalization (D3).
//
// Panics unless h ≥ 1.
func NewLayerNorm(h int) *LayerNorm {
	if h < 1 {
		panic(fmt.Sprintf("nn: NewLayerNorm: h = %d, want ≥ 1", h))
	}
	return &LayerNorm{Gain: unitGain(h), Bias: NewParam(tensor.New(h))}
}

// unitGain returns a norm's gain γ of h numbers, each 1, so that the norm
// starts as the plain normalization (D3 of tasks/05-deep.md): LayerNorm's,
// RMSNorm's and BatchNorm's.
func unitGain(h int) *Param {
	gain := tensor.New(h)
	for j := range gain.Data {
		gain.Data[j] = 1
	}
	return NewParam(gain)
}

// Params returns γ and β, in that order.
func (l *LayerNorm) Params() []*Param { return []*Param{l.Gain, l.Bias} }

// Forward returns Y (B×H) for x (B×H), each row normalized, the layer's own
// tensor until the next Forward, and keeps x̂ and r for Backward. train is the
// mode that BatchNorm needs; a LayerNorm ignores it (D5), so that the model
// calls both alike. A view is read through Contiguous. A row of equal numbers
// gives β, and a row with a NaN or an infinity gives NaN in every entry.
//
// Panics unless x is a B×H matrix.
func (l *LayerNorm) Forward(x *tensor.Tensor, train bool) *tensor.Tensor {
	h := l.Gain.W.Size()
	if len(x.Shape) != 2 || x.Shape[1] != h {
		panic(fmt.Sprintf("nn: LayerNorm.Forward: x has shape %v, want B×%d", x.Shape, h))
	}
	b := x.Shape[0]
	xs := x.Contiguous().Data
	l.y, l.xhat, l.r = tensor.Reuse(l.y, b, h), tensor.Reuse(l.xhat, b, h), reuse(l.r, b)
	y, xhat, r := l.y, l.xhat, l.r
	gamma, beta := l.Gain.W.Data, l.Bias.W.Data
	byRows(b, h, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			row := xs[i*h : (i+1)*h]
			var mean, variance float64
			for _, v := range row {
				mean += float64(v)
			}
			mean /= float64(h)
			for _, v := range row {
				d := float64(v) - mean
				variance += d * d
			}
			r[i] = 1 / math.Sqrt(variance/float64(h)+NormEps)
			for j, v := range row {
				n := (float64(v) - mean) * r[i]
				xhat.Data[i*h+j] = float32(n)
				y.Data[i*h+j] = float32(float64(gamma[j])*n + float64(beta[j]))
			}
		}
	})
	return y
}

// Backward takes dy = ∂L/∂Y (B×H) for the input of the last Forward, adds
// Σ_rows dY ⊙ x̂ into Gain.Grad and the column sums of dY into Bias.Grad, and
// returns dX (B×H), the layer's own tensor until the next Backward. The sums
// run in float64 and are rounded once before they are added; gradients
// accumulate (D3). A view is read through Contiguous.
//
// Panics if no Forward came before, or unless dy has the shape of that
// Forward's x; both are checked before anything is added.
func (l *LayerNorm) Backward(dy *tensor.Tensor) *tensor.Tensor {
	g := checkedDY("LayerNorm", l.xhat, dy)
	b, h := l.xhat.Shape[0], l.xhat.Shape[1]
	gamma := l.Gain.W.Data
	l.dx = tensor.Reuse(l.dx, b, h)
	dx := l.dx
	l.dxhat = byRowsScratch(l.dxhat, b, h, h, func(lo, hi int, dxhat []float64) {
		for i := lo; i < hi; i++ {
			var meanD, meanDX float64 // mean(dx̂) and mean(dx̂ ⊙ x̂)
			for j := range h {
				gy, xh := float64(g[i*h+j]), float64(l.xhat.Data[i*h+j])
				dxhat[j] = gy * float64(gamma[j])
				meanD += dxhat[j]
				meanDX += dxhat[j] * xh
			}
			meanD /= float64(h)
			meanDX /= float64(h)
			for j := range h {
				dx.Data[i*h+j] = float32(l.r[i] * (dxhat[j] - meanD - float64(l.xhat.Data[i*h+j])*meanDX))
			}
		}
	})
	l.dg, l.db = reuse(l.dg, h), reuse(l.db, h)
	byCols(b, h, func(lo, hi int) {
		dgamma, dbeta := l.dg[lo:hi], l.db[lo:hi] // of the columns [lo, hi)
		clear(dgamma)
		clear(dbeta)
		for i := range b {
			for j := lo; j < hi; j++ {
				gy, xh := float64(g[i*h+j]), float64(l.xhat.Data[i*h+j])
				dgamma[j-lo] += gy * xh
				dbeta[j-lo] += gy
			}
		}
		for j := lo; j < hi; j++ {
			l.Gain.Grad.Data[j] += float32(dgamma[j-lo])
			l.Bias.Grad.Data[j] += float32(dbeta[j-lo])
		}
	})
	return dx
}

// RMSNorm scales each row of a batch to a unit root mean square, without
// centering it (Zhang & Sennrich 2019), derivation 1 of tasks/11-modern.md. A
// row x of H numbers gives
//
//	ms = (1/H) Σⱼ xⱼ²,   r = 1/√(ms + ε),   x̂ⱼ = xⱼ·r,   yⱼ = γⱼ·x̂ⱼ
//
// with ε = NormEps and the gain γ learned, one per column, and no bias (D4).
// Given dY = ∂L/∂Y, with dx̂ = dY ⊙ γ in each row,
//
//	dγⱼ = Σ_rows dyⱼ·x̂ⱼ
//	dxⱼ = r·(dx̂ⱼ − x̂ⱼ·mean(dx̂ ⊙ x̂))
//
// LayerNorm's dx without its middle term, −mean(dx̂), which came from the mean
// that RMSNorm no longer takes away. So a row of dx does not sum to 0: RMSNorm
// is invariant to a scale of its row, up to ε, and not to a shift. dx is still
// orthogonal to x̂ up to ε, Σⱼ x̂ⱼ·dxⱼ = r·(Σⱼ x̂ⱼ·dx̂ⱼ)·ε/(ms + ε).
//
// It computes as LayerNorm does: each row in float64, rounded once to
// float32, ignoring the mode, so the same in training and in evaluation at
// any B. Y and dX run in blocks of rows, and the sums of dγ in blocks of
// columns, each column summed over the rows in order: on every core for a
// large batch, to the same bits (D8 and D9 of tasks/08-tinystories.md).
type RMSNorm struct {
	Gain *Param         // γ, H
	xhat *tensor.Tensor // x̂ of the last Forward, B×H, for Backward
	r    []float64      // r of every row of the last Forward

	// The buffers of D10 of tasks/08-tinystories.md, kept from call to call.
	y, dx *tensor.Tensor // the results of Forward and Backward
	dg    []float64      // the column sums of dγ
}

// NewRMSNorm returns an RMSNorm of rows of h numbers with γ = 1 (D4 of
// tasks/11-modern.md), so that it starts as the plain scaling to a unit root
// mean square.
//
// Panics unless h ≥ 1.
func NewRMSNorm(h int) *RMSNorm {
	if h < 1 {
		panic(fmt.Sprintf("nn: NewRMSNorm: h = %d, want ≥ 1", h))
	}
	return &RMSNorm{Gain: unitGain(h)}
}

// Params returns γ, its one parameter.
func (l *RMSNorm) Params() []*Param { return []*Param{l.Gain} }

// Forward returns Y (B×H) for x (B×H), each row scaled, the layer's own tensor
// until the next Forward, and keeps x̂ and r for Backward. train is ignored, as
// LayerNorm ignores it. A view is read through Contiguous. A row of zeros
// gives zeros. A row with a NaN gives NaN in every entry. A row with an
// infinity has ms = +Inf and r = 0, so it gives NaN at the infinity, ∞·0, and
// a signed 0 at every finite entry: the limit there as the entry grows. No
// finite float32 row overflows, since a square of one is below 2²⁵⁶.
//
// Panics unless x is a B×H matrix.
func (l *RMSNorm) Forward(x *tensor.Tensor, train bool) *tensor.Tensor {
	h := l.Gain.W.Size()
	if len(x.Shape) != 2 || x.Shape[1] != h {
		panic(fmt.Sprintf("nn: RMSNorm.Forward: x has shape %v, want B×%d", x.Shape, h))
	}
	b := x.Shape[0]
	xs := x.Contiguous().Data
	l.y, l.xhat, l.r = tensor.Reuse(l.y, b, h), tensor.Reuse(l.xhat, b, h), reuse(l.r, b)
	y, xhat, r := l.y, l.xhat, l.r
	gamma := l.Gain.W.Data
	byRows(b, h, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			row := xs[i*h : (i+1)*h]
			var ms float64
			for _, v := range row {
				ms += float64(v) * float64(v)
			}
			r[i] = 1 / math.Sqrt(ms/float64(h)+NormEps)
			for j, v := range row {
				n := float64(v) * r[i]
				xhat.Data[i*h+j] = float32(n)
				y.Data[i*h+j] = float32(float64(gamma[j]) * n)
			}
		}
	})
	return y
}

// Backward takes dy = ∂L/∂Y (B×H) for the input of the last Forward, adds
// Σ_rows dY ⊙ x̂ into Gain.Grad, and returns dX (B×H), the layer's own tensor
// until the next Backward. The sums run in float64 and are rounded once
// before they are added; gradients accumulate (D3 of tasks/04-mlp.md). dx̂ is
// computed twice in each row, for the mean and for dx, to the same float64,
// so that a row needs no scratch. A view is read through Contiguous.
//
// Panics if no Forward came before, or unless dy has the shape of that
// Forward's x; both are checked before anything is added.
func (l *RMSNorm) Backward(dy *tensor.Tensor) *tensor.Tensor {
	g := checkedDY("RMSNorm", l.xhat, dy)
	b, h := l.xhat.Shape[0], l.xhat.Shape[1]
	gamma, xhat := l.Gain.W.Data, l.xhat.Data
	l.dx = tensor.Reuse(l.dx, b, h)
	dx := l.dx
	byRows(b, h, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			var meanDX float64 // mean(dx̂ ⊙ x̂)
			for j := range h {
				meanDX += float64(g[i*h+j]) * float64(gamma[j]) * float64(xhat[i*h+j])
			}
			meanDX /= float64(h)
			for j := range h {
				k := i*h + j
				dx.Data[k] = float32(l.r[i] * (float64(g[k])*float64(gamma[j]) - float64(xhat[k])*meanDX))
			}
		}
	})
	l.dg = reuse(l.dg, h)
	byCols(b, h, func(lo, hi int) {
		dgamma := l.dg[lo:hi] // of the columns [lo, hi)
		clear(dgamma)
		for i := range b {
			for j := lo; j < hi; j++ {
				dgamma[j-lo] += float64(g[i*h+j]) * float64(xhat[i*h+j])
			}
		}
		for j := lo; j < hi; j++ {
			l.Gain.Grad.Data[j] += float32(dgamma[j-lo])
		}
	})
	return dx
}

// BatchNorm normalizes each column of a batch, derivation 6 of
// tasks/05-deep.md: LayerNorm's computation along the other axis. In
// training, a column x of the B rows of a batch, one unit over the examples of
// the batch, gives
//
//	μ = (1/B) Σᵣ xᵣ,   σ² = (1/B) Σᵣ (xᵣ − μ)²,   r = 1/√(σ² + ε)
//	x̂ᵣ = (xᵣ − μ)·r,   yᵣ = γ·x̂ᵣ + β
//
// with ε = NormEps and the gain γ and the bias β of the column learned. The
// backward is derivation 5's with B in place of H and a column in place of a
// row. γ is the same down a column, so there dx̂ = γ·dY, and the two means of
// dx are γ times the sums of the parameters' own gradients, over B:
//
//	dγ = Σᵣ dyᵣ·x̂ᵣ,   dβ = Σᵣ dyᵣ
//	dxᵣ = r·(dx̂ᵣ − mean(dx̂) − x̂ᵣ·mean(dx̂ ⊙ x̂)) = r·γ·(dyᵣ − dβ/B − x̂ᵣ·dγ/B)
//
// So every column of dx sums to 0, and is orthogonal to x̂ up to ε.
//
// The statistics are the batch's, so an example's output depends on the other
// examples of its batch, and evaluation needs statistics of its own, at any B
// and at B = 1 too. Training keeps running averages of them, with the
// momentum m (D6),
//
//	μ̄ ← (1 − m)·μ̄ + m·μ,   σ̄² ← (1 − m)·σ̄² + m·σ²·B/(B − 1)
//
// the unbiased variance, PyTorch's convention; evaluation normalizes with
// them, yᵣ = γ·(xᵣ − μ̄)/√(σ̄² + ε) + β, so that a row's output depends on that
// row alone. Both passes compute in float64 and round once to float32, as
// LayerNorm does.
type BatchNorm struct {
	Gain, Bias *Param         // γ and β, H each
	Mean, Var  []float64      // the running averages μ̄ and σ̄², H each
	Momentum   float64        // m, in (0, 1]
	trained    bool           // whether the last Forward trained, so that Backward may follow it
	xhat       *tensor.Tensor // x̂ of the last Forward that trained, B×H, for Backward
	r          []float64      // r of every column of the last Forward

	// The buffers of D10 of tasks/08-tinystories.md, kept from call to call.
	y, dx          *tensor.Tensor // the results of Forward and Backward
	mean, variance []float64      // the statistics of the batch, or the running ones in evaluation
	dgamma, dbeta  []float64      // the column sums of dγ and dβ
}

// NewBatchNorm returns a BatchNorm of rows of h numbers with γ = 1 and β = 0,
// so that it starts as the plain normalization (D3), the running mean 0 and
// variance 1, and the momentum 0.1 (D6).
//
// Panics unless h ≥ 1.
func NewBatchNorm(h int) *BatchNorm {
	if h < 1 {
		panic(fmt.Sprintf("nn: NewBatchNorm: h = %d, want ≥ 1", h))
	}
	variance := make([]float64, h)
	for j := range variance {
		variance[j] = 1
	}
	return &BatchNorm{Gain: unitGain(h), Bias: NewParam(tensor.New(h)), Mean: make([]float64, h), Var: variance, Momentum: 0.1}
}

// Params returns γ and β, in that order. The running averages are not
// parameters: no gradient moves them.
func (bn *BatchNorm) Params() []*Param { return []*Param{bn.Gain, bn.Bias} }

// Forward returns Y (B×H) for x (B×H), each column normalized, the layer's own
// tensor until the next Forward. In training (train) it normalizes with the
// statistics of the batch, moves the running averages towards them and keeps
// x̂ and r for Backward; a column of equal numbers gives β, and a column with a
// NaN or an infinity gives NaN in every entry of it, and its running averages
// stop being finite. In evaluation it normalizes with the running averages and
// keeps nothing for Backward, so that a Backward after it panics; a NaN gives
// NaN in its own entry alone. A view is read through Contiguous.
//
// Panics unless x is a B×H matrix, and in training unless B ≥ 2: a batch of
// one row has a variance of 0, and its unbiased variance divides by 0 (D6).
func (bn *BatchNorm) Forward(x *tensor.Tensor, train bool) *tensor.Tensor {
	h := bn.Gain.W.Size()
	if len(x.Shape) != 2 || x.Shape[1] != h {
		panic(fmt.Sprintf("nn: BatchNorm.Forward: x has shape %v, want B×%d", x.Shape, h))
	}
	b := x.Shape[0]
	if train && b < 2 {
		panic(fmt.Sprintf("nn: BatchNorm.Forward: a training batch of %d rows, want ≥ 2 for a variance", b))
	}
	xs := x.Contiguous().Data
	bn.y = tensor.Reuse(bn.y, b, h)
	y := bn.y
	gamma, beta := bn.Gain.W.Data, bn.Bias.W.Data
	bn.mean, bn.r = reuse(bn.mean, h), reuse(bn.r, h)
	mean, r := bn.mean, bn.r
	if train {
		bn.variance = reuse(bn.variance, h)
		variance := bn.variance
		clear(mean)
		clear(variance)
		for i := range b {
			for j, v := range xs[i*h : (i+1)*h] {
				mean[j] += float64(v)
			}
		}
		for j := range h {
			mean[j] /= float64(b)
		}
		for i := range b {
			for j, v := range xs[i*h : (i+1)*h] {
				d := float64(v) - mean[j]
				variance[j] += d * d
			}
		}
		m := bn.Momentum
		for j := range h {
			variance[j] /= float64(b)
			r[j] = 1 / math.Sqrt(variance[j]+NormEps)
			bn.Mean[j] = (1-m)*bn.Mean[j] + m*mean[j]
			bn.Var[j] = (1-m)*bn.Var[j] + m*variance[j]*float64(b)/float64(b-1)
		}
	} else {
		for j := range h {
			mean[j], r[j] = bn.Mean[j], 1/math.Sqrt(bn.Var[j]+NormEps)
		}
	}
	bn.trained = train // an evaluation keeps nothing for Backward
	if train {
		bn.xhat = tensor.Reuse(bn.xhat, b, h)
	}
	for i := range b {
		for j, v := range xs[i*h : (i+1)*h] {
			n := (float64(v) - mean[j]) * r[j]
			if train {
				bn.xhat.Data[i*h+j] = float32(n)
			}
			y.Data[i*h+j] = float32(float64(gamma[j])*n + float64(beta[j]))
		}
	}
	return y
}

// Backward takes dy = ∂L/∂Y (B×H) for the input of the last Forward, which
// trained, adds Σᵣ dY ⊙ x̂ into Gain.Grad and the column sums of dY into
// Bias.Grad, and returns dX (B×H), the layer's own tensor until the next
// Backward. The sums run in float64 and are rounded once before they are added;
// gradients accumulate (D3). A view is read through Contiguous.
//
// Panics if no Forward came before or the last one evaluated (D6), or unless
// dy has the shape of that Forward's x; both are checked before anything is
// added.
func (bn *BatchNorm) Backward(dy *tensor.Tensor) *tensor.Tensor {
	if !bn.trained {
		panic("nn: BatchNorm.Backward: no training Forward before it")
	}
	g := checkedDY("BatchNorm", bn.xhat, dy)
	b, h := bn.xhat.Shape[0], bn.xhat.Shape[1]
	bn.dgamma, bn.dbeta = reuse(bn.dgamma, h), reuse(bn.dbeta, h)
	dgamma, dbeta := bn.dgamma, bn.dbeta
	clear(dgamma)
	clear(dbeta)
	for i := range b {
		for j := range h {
			gy := float64(g[i*h+j])
			dgamma[j] += gy * float64(bn.xhat.Data[i*h+j])
			dbeta[j] += gy
		}
	}
	gamma := bn.Gain.W.Data
	bn.dx = tensor.Reuse(bn.dx, b, h)
	dx := bn.dx
	for i := range b {
		for j := range h {
			k := i*h + j
			dx.Data[k] = float32(bn.r[j] * float64(gamma[j]) * (float64(g[k]) - dbeta[j]/float64(b) - float64(bn.xhat.Data[k])*dgamma[j]/float64(b)))
		}
	}
	for j := range h {
		bn.Gain.Grad.Data[j] += float32(dgamma[j])
		bn.Bias.Grad.Data[j] += float32(dbeta[j])
	}
	return dx
}
