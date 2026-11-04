package nn

import (
	"fmt"
	"math"

	"llm/internal/tensor"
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
// The products go through tensor.MatMul and transposed views (D4), and sum
// in float32. The bias add runs in blocks of rows, and the column sums in
// blocks of columns, each column summed over the rows in order: on every core
// for a large batch, to the same bits (D8 and D9 of tasks/08-tinystories.md).
// A forward and a backward pass cost 6 FLOPs per weight per example: 2·B·I·O
// for the product, and 4·B·I·O for the two of Backward.
type Linear struct {
	W, B *Param
	x    *tensor.Tensor // the input of the last Forward, for Backward (D3)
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

// Params returns W and b, in that order.
func (l *Linear) Params() []*Param { return []*Param{l.W, l.B} }

// Forward returns Y = X·W + 1·bᵀ (B×O) for x (B×I), a new tensor, and keeps
// x, not a copy, for Backward: x must not change until then. A view is read
// through MatMul, which copies it.
//
// Panics unless x is a B×I matrix.
func (l *Linear) Forward(x *tensor.Tensor) *tensor.Tensor {
	in, out := l.W.W.Shape[0], l.W.W.Shape[1]
	if len(x.Shape) != 2 || x.Shape[1] != in {
		panic(fmt.Sprintf("nn: Linear.Forward: x has shape %v, want B×%d", x.Shape, in))
	}
	y, rows := tensor.MatMul(x, l.W.W), x.Shape[0]
	byRows(rows, out, func(lo, hi int) {
		for r := lo; r < hi; r++ {
			row := y.Data[r*out : (r+1)*out]
			for o, b := range l.B.W.Data {
				row[o] += b
			}
		}
	})
	l.x = x
	return y
}

// Backward takes dy = ∂L/∂Y (B×O) for the input of the last Forward, adds
// Xᵀ·dY into W.Grad and the column sums of dY into B.Grad, and returns
// dX = dY·Wᵀ (B×I), a new tensor. The column sums run in float64 and are
// rounded once before they are added. Gradients accumulate (D3): two calls
// with the same dy add twice, exactly. A view is read through Contiguous.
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

	for i, g := range tensor.MatMul(l.x.Transpose(0, 1), dy).Data {
		l.W.Grad.Data[i] += g
	}
	byCols(b, out, func(lo, hi int) {
		sums := make([]float64, hi-lo) // of the columns [lo, hi)
		for r := range b {
			for o, g := range dy.Data[r*out+lo : r*out+hi] {
				sums[o] += float64(g)
			}
		}
		for o, s := range sums {
			l.B.Grad.Data[lo+o] += float32(s)
		}
	})
	return tensor.MatMul(dy, l.W.W.Transpose(0, 1))
}
