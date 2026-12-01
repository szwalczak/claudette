package nn

import (
	"fmt"
	"math"

	"tolk/internal/tensor"
)

// LoRA is a low-rank update beside a Linear's weights (Hu et al. 2021,
// derivation 7 of tasks/12-finetune.md), which a caller sets as Linear.LoRA.
// The Linear keeps W and b, and with A (I×r) and B (r×O) its batch X of B rows
// gives
//
//	U = X·A                  B×r
//	Y = X·W + 1·bᵀ + s·U·B   B×O,   s = Scale
//
// so its weights are W + ΔW, ΔW = s·A·B, of rank at most r. Given
// dY = ∂L/∂Y (B×O), the chain rule gives, beside the Linear's dW, db and
// dY·Wᵀ,
//
//	dB = s·Uᵀ·dY   (r×O)
//	dU = s·dY·Bᵀ   (B×r)
//	dA = Xᵀ·dU     (I×r)
//	dX = dY·Wᵀ + dU·Aᵀ
//
// A fine-tune trains A and B and leaves W and b to their bits, by giving its
// optimizer A and B and not W and b: the Linear computes dW and db as before.
//
// Each product goes through tensor.MatMulInto, a transposed operand as a copy
// made by tensor.TransposeInto, as Linear's own, and sums in float32. The
// scale multiplies each entry of a product, rounded to float32, before it is
// added: Y + fl(s·(U·B)), dU = fl(s·(dY·Bᵀ)) and B.Grad + fl(s·(Uᵀ·dY)), the
// order of the GPU's product, C = fl(β·C + fl(α·Σ)) (step 12 of
// tasks/12-finetune.md). A product of two bf16 numbers is not what LoRA
// rounds, so a Linear with BF16 refuses one. The layer keeps its results and
// copies from call to call (D10 of tasks/08-tinystories.md).
type LoRA struct {
	A, B  *Param  // I×r and r×O
	Scale float32 // s = α/r

	u, ub  *tensor.Tensor // U = X·A, and U·B before it is scaled and added into Y
	du, dx *tensor.Tensor // dU, and dU·Aᵀ before it is added into dX
	da, db *tensor.Tensor // Xᵀ·dU and Uᵀ·dY, before they are added into A.Grad and B.Grad
	uT     *tensor.Tensor // Uᵀ, the copy that dB reads
	aT, bT *tensor.Tensor // Aᵀ and Bᵀ, the copies that dX and dU read
}

// NewLoRA returns the update of a Linear of in inputs and out outputs at the
// rank r and the scale s: A (in×r) drawn from N(0, 1/in) with rng, the
// scale of a Linear's matrix, and B = 0 (r×out), so that ΔW = 0 and the
// Linear starts as it was, to the bit (derivation 7 of tasks/12-finetune.md).
//
// Panics unless in, out and r are ≥ 1 and s is finite and > 0.
func NewLoRA(in, out, r int, s float32, rng *tensor.RNG) *LoRA {
	if in < 1 || out < 1 || r < 1 || !(s > 0 && s <= math.MaxFloat32) {
		panic(fmt.Sprintf("nn: NewLoRA: in = %d, out = %d, r = %d, s = %v; want in, out, r ≥ 1 and a finite s > 0", in, out, r, s))
	}
	a := tensor.Randn(rng, in, r).Scale(float32(1 / math.Sqrt(float64(in))))
	return &LoRA{A: NewParam(a), B: NewParam(tensor.New(r, out)), Scale: s}
}

// Params returns A and B, in that order.
func (l *LoRA) Params() []*Param { return []*Param{l.A, l.B} }

// Rank returns r, the columns of A.
func (l *LoRA) Rank() int { return l.A.W.Shape[1] }

// forward adds fl(s·(U·B)) into y (rows×O), the Linear's X·W + 1·bᵀ, for
// its input x (rows×I), and keeps U for backward.
func (l *LoRA) forward(x, y *tensor.Tensor) {
	l.u = tensor.MatMulInto(l.u, x, l.A.W)
	l.ub = tensor.MatMulInto(l.ub, l.u, l.B.W)
	addScaled(y.Data, l.ub.Data, l.Scale, y.Shape[1])
}

// backward adds fl(s·(Uᵀ·dY)) into B.Grad and Xᵀ·dU into A.Grad, for dy and
// xT = Xᵀ, the Linear's copy of its input, and returns dU = fl(s·(dY·Bᵀ)),
// the layer's own tensor until its next backward. dy is contiguous.
func (l *LoRA) backward(xT, dy *tensor.Tensor) *tensor.Tensor {
	s := l.Scale
	l.bT = tensor.TransposeInto(l.bT, l.B.W)
	l.du = tensor.MatMulInto(l.du, dy, l.bT)
	for i, g := range l.du.Data {
		l.du.Data[i] = float32(s * g)
	}
	l.uT = tensor.TransposeInto(l.uT, l.u)
	l.db = tensor.MatMulInto(l.db, l.uT, dy)
	addScaled(l.B.Grad.Data, l.db.Data, s, l.db.Shape[1])
	l.da = tensor.MatMulInto(l.da, xT, l.du)
	for i, g := range l.da.Data {
		l.A.Grad.Data[i] += g
	}
	return l.du
}

// addDx adds dU·Aᵀ into dx, the Linear's dY·Wᵀ, for du, backward's dU.
func (l *LoRA) addDx(dx, du *tensor.Tensor) {
	l.aT = tensor.TransposeInto(l.aT, l.A.W)
	l.dx = tensor.MatMulInto(l.dx, du, l.aT)
	addScaled(dx.Data, l.dx.Data, 1, dx.Shape[1])
}

// addScaled adds fl(s·x_i) into each dst_i, in blocks of rows of w entries:
// the conversion rounds s·x_i to float32 before the add, so that no fused
// multiply-add skips that rounding, and at s = 1 it adds x itself.
func addScaled(dst, x []float32, s float32, w int) {
	byRows(len(dst)/w, w, func(lo, hi int) {
		for i := lo * w; i < hi*w; i++ {
			dst[i] += float32(s * x[i])
		}
	})
}

// merge returns w (I×O) with ΔW = s·A·B added: each entry summed in float64
// from the float32 numbers, w_io + s·Σ_k A_ik B_ko, and rounded once to
// float32 (derivation 7 of tasks/12-finetune.md). Each product of two
// float32 numbers is exact in float64. w is changed in place.
func (l *LoRA) merge(w *tensor.Tensor) {
	in, out, r := w.Shape[0], w.Shape[1], l.Rank()
	a, b, s := l.A.W.Data, l.B.W.Data, float64(l.Scale)
	byRows(in, out*r, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			for o := range out {
				var sum float64
				for k := range r {
					sum += float64(a[i*r+k]) * float64(b[k*out+o])
				}
				w.Data[i*out+o] = float32(float64(w.Data[i*out+o]) + s*sum)
			}
		}
	})
}
