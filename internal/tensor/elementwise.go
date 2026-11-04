package tensor

import (
	"fmt"
	"slices"
)

// Elementwise ops with broadcasting (derivation 2). Each op reads its inputs
// and returns a new contiguous tensor (decision D3), or with Into, writes it
// into a buffer that a layer keeps (D10 of tasks/08-tinystories.md).

// Add returns a + b elementwise, with broadcasting:
//
//	out.Shape = broadcastShape(a.Shape, b.Shape), e.g. (2,3) + (3) → (2,3)
//	out[i₀, …, iₙ₋₁] = a'[i₀, …, iₙ₋₁] + b'[i₀, …, iₙ₋₁]
//
// where a' and b' are a and b broadcast to out.Shape.
//
// Panics if the shapes cannot be broadcast together.
func Add(a, b *Tensor) *Tensor { return AddInto(nil, a, b) }

// AddInto is Add into Reuse(dst, out.Shape...), which it returns: the same
// bits, in a buffer that a layer keeps, such as a skip of a GPT's block. Every
// entry is written. dst must not share memory with a or b. Panics as Add does.
func AddInto(dst, a, b *Tensor) *Tensor {
	return elementwise(dst, a, b, func(x, y float32) float32 { return x + y })
}

// Sub returns a − b elementwise. Shapes, broadcasting and panics as in Add.
func Sub(a, b *Tensor) *Tensor {
	return elementwise(nil, a, b, func(x, y float32) float32 { return x - y })
}

// Mul returns a · b elementwise (not the matrix product). Shapes, broadcasting
// and panics as in Add.
func Mul(a, b *Tensor) *Tensor { return MulInto(nil, a, b) }

// MulInto is Mul into Reuse(dst, out.Shape...), as AddInto is Add's: for the
// scaling of a dropout.
func MulInto(dst, a, b *Tensor) *Tensor {
	return elementwise(dst, a, b, func(x, y float32) float32 { return x * y })
}

// Div returns a / b elementwise. Shapes, broadcasting and panics as in Add.
// Division by zero follows IEEE 754 (±Inf, or NaN for 0/0) and does not panic.
func Div(a, b *Tensor) *Tensor {
	return elementwise(nil, a, b, func(x, y float32) float32 { return x / y })
}

// Scale returns s·t as a new contiguous tensor of t's shape. It is Mul by a
// scalar, the extreme case of broadcasting: every dimension is added, with
// stride 0.
func (t *Tensor) Scale(s float32) *Tensor {
	return Mul(t, FromSlice([]float32{s}))
}

// elementwise returns Reuse(dst, shape...), a contiguous tensor of shape
// broadcastShape(a.Shape, b.Shape), with out[idx] = f(a'[idx], b'[idx]), where
// a' and b' are a and b broadcast to that shape. With a nil dst it is a new
// tensor.
//
// When a and b are contiguous with the same shape, element i of each is
// Data[i], and a flat loop suffices. It runs in chunks, through ForChunks: on
// every core for a large tensor, such as the skips of a GPT (D9 of
// tasks/08-tinystories.md). Otherwise an odometer walks the indices
// in row-major order and keeps both offsets Σ iₖ·sₖ up to date (derivation 2).
//
// Panics if the shapes cannot be broadcast together.
func elementwise(dst, a, b *Tensor, f func(x, y float32) float32) *Tensor {
	shape := broadcastShape(a.Shape, b.Shape)
	out := Reuse(dst, shape...)
	if slices.Equal(a.Shape, b.Shape) && a.IsContiguous() && b.IsContiguous() {
		ForChunks(len(out.Data), func(lo, hi int) {
			for i := lo; i < hi; i++ {
				out.Data[i] = f(a.Data[i], b.Data[i])
			}
		})
		return out
	}

	a, b = a.BroadcastTo(shape...), b.BroadcastTo(shape...)
	idx := make([]int, len(shape)) // (i₀, …, iₙ₋₁), the odometer's digits
	offA, offB := 0, 0             // Σ iₖ·a.Strides[k] and Σ iₖ·b.Strides[k]
	for i := range out.Data {
		out.Data[i] = f(a.Data[offA], b.Data[offB])
		// Step to the next index: increment the last digit. A digit that
		// reaches its dimension goes back to 0, which undoes its shape[k]
		// steps of one stride, and carries into the digit on its left.
		for k := len(shape) - 1; k >= 0; k-- {
			idx[k]++
			offA += a.Strides[k]
			offB += b.Strides[k]
			if idx[k] < shape[k] {
				break
			}
			idx[k] = 0
			offA -= shape[k] * a.Strides[k]
			offB -= shape[k] * b.Strides[k]
		}
	}
	return out
}

// broadcastShape returns the shape of an elementwise op on shapes a and b
// (derivation 2). The shapes are aligned from the right, and a missing
// dimension counts as 1. In each pair the dimensions must be equal, or one of
// them must be 1, and the result takes the other one.
// Example: (2,1) and (3) → (2,3). A 1 paired with a 0 gives 0.
//
// Panics if a pair of dimensions differs and neither is 1.
func broadcastShape(a, b []int) []int {
	n := max(len(a), len(b))
	// dim returns dimension k of s padded on the left with 1s to n dimensions.
	dim := func(s []int, k int) int {
		if i := k - (n - len(s)); i >= 0 {
			return s[i]
		}
		return 1
	}
	shape := make([]int, n)
	for k := range shape {
		switch da, db := dim(a, k), dim(b, k); {
		case da == db || db == 1:
			shape[k] = da
		case da == 1:
			shape[k] = db
		default:
			panic(fmt.Sprintf("tensor: shapes %v and %v cannot be broadcast together", a, b))
		}
	}
	return shape
}
