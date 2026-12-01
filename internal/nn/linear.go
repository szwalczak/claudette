package nn

import (
	"fmt"
	"math"

	"tolk/internal/tensor"
)

// Linear is the affine layer of derivation 2 of tasks/04-mlp.md. A batch X of
// B rows of I inputs gives B rows of O outputs,
//
//	Y = X·W + 1·bᵀ,   Y_ro = Σᵢ X_ri W_io + b_o,   W: I×O, b: O
//
// and, given dY = ∂L/∂Y (B×O), the chain rule gives
//
//	dW = Xᵀ·dY   (I×O)
//	db = 1ᵀ·dY   (O: the column sums of dY)
//	dX = dY·Wᵀ   (B×I)
//
// The products go through tensor.MatMulInto, Xᵀ and Wᵀ as copies made by
// tensor.TransposeInto (D4 here, D10 of tasks/08-tinystories.md), and sum in
// float32. The bias add runs in blocks of rows, and the column sums in
// blocks of columns, each column summed over the rows in order: on every core
// for a large batch, to the same bits (D8 and D9 of tasks/08-tinystories.md).
// A forward and a backward pass cost 6 FLOPs per weight per example: 2·B·I·O
// for the product, and 4·B·I·O for the two of Backward.
//
// With BF16, each of the three products reads its two operands rounded to
// bf16, to nearest (tensor.RoundBF16), and sums in float32 as before, its
// result float32 (D12 and derivation 7 of tasks/11-modern.md):
//
//	Y  = bf(X)·bf(W) + 1·bᵀ,   dW = bf(X)ᵀ·bf(dY),   dX = bf(dY)·bf(W)ᵀ
//
// A product of two bf16 numbers is exact in float32, so each sum adds the
// exact products of the rounded operands, in the order of the float32 kernel.
// The bias and its column sums do not multiply, and stay as they are: db
// sums dY itself. The layer keeps its rounded copies as buffers. W is not
// changed: the master weights stay float32, as mixed precision keeps them.
//
// With a LoRA (lora.go, derivation 7 of tasks/12-finetune.md), Forward adds
// its s·(X·A)·B to Y, after the bias, and Backward adds its gradients into A
// and B and its dU·Aᵀ into dX, after dY·Wᵀ; dW and db are as without it.
// Merge folds it into W. A layer with both BF16 and a LoRA panics in
// Forward.
type Linear struct {
	W, B *Param
	BF16 bool           // round the operands of the three products to bf16 (D12 of tasks/11-modern.md)
	LoRA *LoRA          // nil: none; else a low-rank update beside W, which a caller sets (derivation 7 of tasks/12-finetune.md)
	x    *tensor.Tensor // the input of the last Forward, for Backward (D3)

	// The buffers of D10 of tasks/08-tinystories.md, kept from call to call.
	y, dx  *tensor.Tensor // the results of Forward and Backward
	xT, wT *tensor.Tensor // Xᵀ and Wᵀ, the copies that the products of Backward read, rounded with BF16
	dw     *tensor.Tensor // Xᵀ·dY, before it is added into W.Grad
	sums   []float64      // the column sums of dY
	xr, wr *tensor.Tensor // with BF16, X and W rounded for Forward's product
	dyr    *tensor.Tensor // with BF16, dY rounded for Backward's two
}

// NewLinear returns a layer with in inputs and out outputs: W (in×out) drawn
// from N(0, std²) with rng, and b = 0. std = 0 gives W = 0 and draws nothing,
// so rng may then be nil (the output layer of D5).
//
// Panics unless in ≥ 1, out ≥ 1 and std is finite and ≥ 0.
func NewLinear(in, out int, std float32, rng *tensor.RNG) *Linear {
	if in < 1 || out < 1 || !(std >= 0 && std <= math.MaxFloat32) {
		panic(fmt.Sprintf("nn: NewLinear: in = %d, out = %d, std = %v; want in, out ≥ 1 and a finite std ≥ 0", in, out, std))
	}
	w := tensor.New(in, out)
	if std > 0 {
		w = tensor.Randn(rng, in, out).Scale(std)
	}
	return &Linear{W: NewParam(w), B: NewParam(tensor.New(out))}
}

// Params returns W and b, in that order: a LoRA's A and B are its own
// (LoRA.Params), which a model lists apart, since a fine-tune trains them and
// not W and b.
func (l *Linear) Params() []*Param { return []*Param{l.W, l.B} }

// Merge adds a LoRA's ΔW = s·A·B into W, each entry summed in float64 and
// rounded once to float32, and removes the LoRA (derivation 7 of
// tasks/12-finetune.md): the same function, within the rounding of W and
// the order of the sums. It ends the last pass, so a Backward needs a
// Forward after it. A layer without a LoRA is left as it is.
func (l *Linear) Merge() {
	if l.LoRA == nil {
		return
	}
	l.LoRA.merge(l.W.W)
	l.LoRA, l.x = nil, nil
}

// Forward returns Y = X·W + 1·bᵀ (B×O) for x (B×I), the layer's own tensor
// until the next Forward, and keeps x, not a copy, for Backward: x must not
// change until then. A view is read through MatMul, which copies it, or with
// BF16 through its rounding. With BF16 the product reads bf(X) and bf(W).
// With a LoRA, Y gains fl(s·((X·A)·B)), added after the bias.
//
// Panics unless x is a B×I matrix, and for a layer with both BF16 and a
// LoRA.
func (l *Linear) Forward(x *tensor.Tensor) *tensor.Tensor {
	in, out := l.W.W.Shape[0], l.W.W.Shape[1]
	if len(x.Shape) != 2 || x.Shape[1] != in {
		panic(fmt.Sprintf("nn: Linear.Forward: x has shape %v, want B×%d", x.Shape, in))
	}
	if l.BF16 && l.LoRA != nil {
		panic("nn: Linear.Forward: a LoRA with BF16, whose products LoRA does not round")
	}
	l.y = tensor.MatMulInto(l.y, Operand(l.BF16, &l.xr, x), Operand(l.BF16, &l.wr, l.W.W))
	y, rows := l.y, x.Shape[0]
	byRows(rows, out, func(lo, hi int) {
		for r := lo; r < hi; r++ {
			row := y.Data[r*out : (r+1)*out]
			for o, b := range l.B.W.Data {
				row[o] += b
			}
		}
	})
	if l.LoRA != nil {
		l.LoRA.forward(x, y)
	}
	l.x = x
	return y
}

// Backward takes dy = ∂L/∂Y (B×O) for the input of the last Forward, adds
// Xᵀ·dY into W.Grad and the column sums of dY into B.Grad, and returns
// dX = dY·Wᵀ (B×I), the layer's own tensor until the next Backward. The column
// sums run in float64 and are rounded once before they are added. Gradients
// accumulate (D3): two calls with the same dy add twice, exactly. A view is read
// through Contiguous. With BF16 the products read bf(X)ᵀ, bf(dY) and bf(W)ᵀ, and
// the column sums dY itself. With a LoRA it adds fl(s·(Uᵀ·dY)) into B.Grad
// and Xᵀ·dU into A.Grad, dU = fl(s·(dY·Bᵀ)), and dX is dY·Wᵀ + dU·Aᵀ.
//
// Panics if no Forward came before, or unless dy is B×O for the B of that
// Forward; both are checked before anything is added.
func (l *Linear) Backward(dy *tensor.Tensor) *tensor.Tensor {
	if l.x == nil {
		panic("nn: Linear.Backward: no Forward before it")
	}
	b, out := l.x.Shape[0], l.W.W.Shape[1]
	if len(dy.Shape) != 2 || dy.Shape[0] != b || dy.Shape[1] != out {
		panic(fmt.Sprintf("nn: Linear.Backward: dy has shape %v, want %d×%d", dy.Shape, b, out))
	}
	dy = dy.Contiguous()

	l.xT = tensor.TransposeInto(l.xT, l.x)
	Operand(l.BF16, &l.xT, l.xT)
	dyr := Operand(l.BF16, &l.dyr, dy)
	l.dw = tensor.MatMulInto(l.dw, l.xT, dyr)
	for i, g := range l.dw.Data {
		l.W.Grad.Data[i] += g
	}
	l.sums = reuse(l.sums, out)
	byCols(b, out, func(lo, hi int) {
		sums := l.sums[lo:hi] // of the columns [lo, hi)
		clear(sums)
		for r := range b {
			for o, g := range dy.Data[r*out+lo : r*out+hi] {
				sums[o] += float64(g)
			}
		}
		for o, s := range sums {
			l.B.Grad.Data[lo+o] += float32(s)
		}
	})
	var du *tensor.Tensor
	if l.LoRA != nil {
		du = l.LoRA.backward(l.xT, dy)
	}
	l.wT = tensor.TransposeInto(l.wT, l.W.W)
	Operand(l.BF16, &l.wT, l.wT)
	l.dx = tensor.MatMulInto(l.dx, dyr, l.wT)
	if du != nil {
		l.LoRA.addDx(l.dx, du)
	}
	return l.dx
}

// Operand returns what a product reads of its operand x (D12 of
// tasks/11-modern.md): x itself, or with bf16 x rounded to bf16 to nearest, in
// *buf, a buffer that the caller keeps, which it sets to tensor.RoundBF16Into's
// result. *buf may be x itself, a contiguous copy that the caller owns, which
// is then rounded in place. Without bf16 *buf is left as it is. The rounding
// runs on every core above tensor.ParallelWork entries: it is for a product
// of tensor.MatMulInto, outside a parallel loop's unit, as Linear's three and
// a GPT's head's are (attention's heads round on their own goroutine).
func Operand(bf16 bool, buf **tensor.Tensor, x *tensor.Tensor) *tensor.Tensor {
	if !bf16 {
		return x
	}
	*buf = tensor.RoundBF16Into(*buf, x)
	return *buf
}
