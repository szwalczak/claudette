package tensor

import (
	"fmt"
	"slices"
)

// Views (derivation 2): Transpose, Reshape and BroadcastTo return a new Shape
// and Strides over the same Data. Making a view costs O(number of dimensions)
// and moves no data, and a write through any view is visible in every tensor
// that shares the buffer. Contiguous is the one function here that may copy.

// Transpose returns a view with axes p and q swapped (derivation 2):
//
//	Shape[p] ↔ Shape[q], Strides[p] ↔ Strides[q]
//	v.At(…, j, …, i, …) = t.At(…, i, …, j, …)   (i at axis p of t, j at axis q)
//
// Example: a (2,3) tensor with strides (3,1) becomes (3,2) with strides (1,3).
// Transpose(p, p) is a view identical to t.
//
// Panics unless 0 ≤ p, q < len(Shape).
func (t *Tensor) Transpose(p, q int) *Tensor {
	t.checkAxis(p)
	t.checkAxis(q)
	v := &Tensor{Data: t.Data, Shape: slices.Clone(t.Shape), Strides: slices.Clone(t.Strides)}
	v.Shape[p], v.Shape[q] = v.Shape[q], v.Shape[p]
	v.Strides[p], v.Strides[q] = v.Strides[q], v.Strides[p]
	return v
}

// IsContiguous reports whether every element (i₀, …, iₙ₋₁) is at the
// row-major offset Σ iₖ·rₖ, where r = rowMajorStrides(Shape) (derivation 2).
// Only then can Reshape reinterpret Data without copying.
//
// Strides[k] contributes to an offset only when iₖ ≥ 1, so it is not compared
// on a dimension of size 1, and not at all in an empty tensor, which has no
// elements to address.
func (t *Tensor) IsContiguous() bool {
	if t.Size() == 0 {
		return true
	}
	want := rowMajorStrides(t.Shape)
	for k, d := range t.Shape {
		if d > 1 && t.Strides[k] != want[k] {
			return false
		}
	}
	return true
}

// Contiguous returns t itself if it is contiguous, so the result may share
// Data with t. Otherwise it returns a new contiguous tensor c of the same
// shape: c.At(idx) = t.At(idx) for every index, with the elements copied in
// row-major order, CopyInto(nil, t).
func (t *Tensor) Contiguous() *Tensor {
	if t.IsContiguous() {
		return t
	}
	return CopyInto(nil, t)
}

// CopyInto returns a contiguous copy of t in dst's memory, Reuse(dst,
// t.Shape...), with c.At(idx) = t.At(idx) for every index, copied in row-major
// order (D10 of tasks/08-tinystories.md). It copies a contiguous t too, so the
// result is always dst's memory, never t's. CopyInto(nil, t) is a new copy.
// dst must not share memory with t.
//
// The rows along the last axis are copied by a plain loop, and only their
// starts are visited by forEachOffset, whose two closure calls per element
// made the transposed copies of a linear layer's backward pass cost 3 ns an
// element, 35% of the layer's time (step 3 of tasks/04-mlp.md).
//
// Panics as Reuse does.
func CopyInto(dst, t *Tensor) *Tensor {
	c := Reuse(dst, t.Shape...)
	if t.IsContiguous() {
		copy(c.Data, t.Data) // a contiguous tensor's elements are Data[:Size()]; Data itself may be longer
		return c
	}
	// A view that is not contiguous has a dimension of 2 or more, so it has a
	// last axis.
	last := len(t.Shape) - 1
	n, stride := t.Shape[last], t.Strides[last]
	starts := &Tensor{Data: t.Data, Shape: t.Shape[:last], Strides: t.Strides[:last]}
	out := c.Data
	starts.forEachOffset(func(off int) {
		for j := range out[:n] {
			out[j] = t.Data[off+j*stride]
		}
		out = out[n:]
	})
	return c
}

// TransposeInto returns Aᵀ for a matrix t = A (m×n), contiguous in dst's memory,
// Reuse(dst, n, m): CopyInto(dst, t.Transpose(0, 1)), the same copy, without
// the view. A layer copies the transposed operand of a product so into a buffer
// it keeps (D10 of tasks/08-tinystories.md). A view's header and its two slices
// were three allocations, and the heads of attention make four transposes each
// per pass, so the views alone were three quarters of what a step allocated.
// Row i of the result is column i of A, read down its rows. dst must not share
// memory with t.
//
// Panics unless t is 2-D.
func TransposeInto(dst, t *Tensor) *Tensor {
	if len(t.Shape) != 2 {
		panic(fmt.Sprintf("tensor: TransposeInto of shape %v, want a matrix", t.Shape))
	}
	m, n := t.Shape[0], t.Shape[1]
	c := Reuse(dst, n, m)
	rows, cols := t.Strides[0], t.Strides[1]
	for i := range n {
		out := c.Data[i*m : (i+1)*m]
		for j := range out {
			out[j] = t.Data[i*cols+j*rows]
		}
	}
	return c
}

// Reshape returns a view with a new shape over the same elements in the same
// row-major order: the n-th element of t (counting row-major) is the n-th
// element of the result. The result shares Data with t.
// Example: [[0 1 2] [3 4 5]] reshaped to (3,2) is [[0 1] [2 3] [4 5]], not
// the transpose [[0 3] [1 4] [2 5]].
//
// Panics if t is not contiguous (call Contiguous first), if any dimension is
// negative, or if the new shape has a different number of elements.
func (t *Tensor) Reshape(shape ...int) *Tensor {
	if !t.IsContiguous() {
		panic(fmt.Sprintf("tensor: Reshape of a non-contiguous view (shape %v, strides %v); call Contiguous first", t.Shape, t.Strides))
	}
	n := t.Size()
	if m := numel(shape); m != n {
		panic(fmt.Sprintf("tensor: cannot reshape %v (%d elements) to %v (%d elements)", t.Shape, n, shape, m))
	}
	// A contiguous tensor's elements are Data[:n]; Data itself may be longer.
	return FromSlice(t.Data[:n], shape...)
}

// BroadcastTo returns a view of t with the given shape, by the NumPy rules
// (derivation 2). The shapes are aligned from the right: shape may add
// dimensions on the left, and each dimension of t must equal its target or
// be 1. Added and stretched dimensions get stride 0, so every index along
// them reads the same element:
//
//	v.At(i₀, …, iₙ₋₁) = t.At(j₀, …, jₘ₋₁), jₖ = iₙ₋ₘ₊ₖ, or 0 where t.Shape[k] = 1
//
// Example: a (3) tensor with strides (1) broadcast to (2,3) has strides (0,1).
// One element of Data appears at many indices of the view, so the view must
// never be written through.
//
// Panics if any target dimension is negative, if shape has fewer dimensions
// than t, or if a dimension of t is neither 1 nor equal to its target.
func (t *Tensor) BroadcastTo(shape ...int) *Tensor {
	numel(shape) // panics on a negative dimension

	lead := len(shape) - len(t.Shape) // dimensions added on the left
	if lead < 0 {
		panic(fmt.Sprintf("tensor: cannot broadcast %v to %v: fewer dimensions", t.Shape, shape))
	}
	strides := make([]int, len(shape)) // stays 0 on added and stretched dimensions
	for k, d := range t.Shape {
		switch target := shape[lead+k]; {
		case d == target:
			strides[lead+k] = t.Strides[k]
		case d != 1:
			panic(fmt.Sprintf("tensor: cannot broadcast %v to %v: dimension %d is %d, not 1 or %d", t.Shape, shape, k, d, target))
		}
	}
	return &Tensor{Data: t.Data, Shape: slices.Clone(shape), Strides: strides}
}
