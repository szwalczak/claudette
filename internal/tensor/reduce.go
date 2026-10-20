package tensor

import (
	"fmt"
	"slices"
)

// Reductions along one axis. Each one removes the axis from the shape and
// returns a new contiguous tensor: a (2,3,4) tensor reduced along axis 1 has
// shape (2,4).

// Sum returns the sum along axis a, which is removed from the shape:
//
//	out[…, iₐ₋₁, iₐ₊₁, …] = Σⱼ t[…, iₐ₋₁, j, iₐ₊₁, …],  j = 0 … Shape[a]−1
//
// The sum is accumulated in float64 and rounded to float32 once (decision D4,
// derivation 4). Along an empty axis it is 0.
//
// Panics unless 0 ≤ axis < len(Shape); a scalar has no axis.
func (t *Tensor) Sum(axis int) *Tensor {
	return t.reduce(axis, func(lane []float32) float32 {
		return float32(sum64(lane))
	})
}

// Mean returns the mean along axis, which is removed from the shape: Sum
// divided by d = Shape[axis], computed in float64 and rounded once. Along an
// empty axis it is NaN (0/0), as in NumPy.
//
// Panics unless 0 ≤ axis < len(Shape).
func (t *Tensor) Mean(axis int) *Tensor {
	return t.reduce(axis, func(lane []float32) float32 {
		return float32(sum64(lane) / float64(len(lane)))
	})
}

// Max returns the maximum along axis, which is removed from the shape. It is
// one of the elements, so nothing is rounded. If a lane contains a NaN, its
// maximum is NaN.
//
// Panics unless 0 ≤ axis < len(Shape), and if the axis is empty while the
// result is not: the maximum of no elements is undefined.
func (t *Tensor) Max(axis int) *Tensor {
	return t.reduce(axis, func(lane []float32) float32 {
		if len(lane) == 0 {
			panic(fmt.Sprintf("tensor: Max along empty axis %d of shape %v", axis, t.Shape))
		}
		return slices.Max(lane)
	})
}

// reduce returns a new contiguous tensor of t's shape with axis a removed,
// where each element is fold applied to one lane of d = Shape[a] elements:
//
//	out[…, iₐ₋₁, iₐ₊₁, …] = fold(lane),  lane[j] = t[…, iₐ₋₁, j, iₐ₊₁, …]
//
// The offset Σ iₖ·Strides[k] splits into Σ over k ≠ a, which is an offset in
// the view of t without axis a, plus j·Strides[a]. So that view's offsets,
// in row-major order, are where the lanes start, in the order of out.Data.
// Each lane is copied into one reused buffer: fold sees a plain slice and
// must not keep it.
//
// Panics unless 0 ≤ axis < len(Shape).
func (t *Tensor) reduce(axis int, fold func(lane []float32) float32) *Tensor {
	t.checkAxis(axis)
	starts := &Tensor{
		Data:    t.Data,
		Shape:   slices.Concat(t.Shape[:axis], t.Shape[axis+1:]),
		Strides: slices.Concat(t.Strides[:axis], t.Strides[axis+1:]),
	}
	out := New(starts.Shape...)
	lane, stride := make([]float32, t.Shape[axis]), t.Strides[axis]
	i := 0
	starts.forEachOffset(func(off int) {
		for j := range lane {
			lane[j] = t.Data[off+j*stride]
		}
		out.Data[i] = fold(lane)
		i++
	})
	return out
}

// sum64 returns x₀ + … + xₙ₋₁, accumulated in float64 (derivation 4).
func sum64(xs []float32) float64 {
	var s float64
	for _, x := range xs {
		s += float64(x)
	}
	return s
}
