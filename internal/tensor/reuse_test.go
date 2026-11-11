package tensor

import (
	"math"
	"slices"
	"testing"
)

// sameMemory reports whether a and b start at the same element of one buffer.
func sameMemory(a, b []float32) bool { return cap(a) > 0 && cap(b) > 0 && &a[:1][0] == &b[:1][0] }

// nanFilled returns a contiguous tensor of the shape whose every element is NaN,
// the old contents of a buffer that an Into op must not read.
func nanFilled(shape ...int) *Tensor {
	t := New(shape...)
	for i := range t.Data {
		t.Data[i] = float32(math.NaN())
	}
	return t
}

// TestReuse (D10 of tasks/08-tinystories.md): a tensor whose capacity holds the
// shape is resliced and reshaped in place, its memory and its pointer kept; one
// that is too small, or nil, gives a new tensor of zeros and leaves the old one
// as it was. A buffer that shrinks keeps its capacity, so it grows back without
// allocating, and the rank may change.
func TestReuse(t *testing.T) {
	checkTensor(t, Reuse(nil, 2, 3), []int{2, 3}, make([]float32, 6))

	buf := FromSlice(seq(12), 3, 4)
	data := buf.Data
	for _, tt := range []struct {
		shape, strides []int
	}{
		{[]int{2, 3}, []int{3, 1}},
		{[]int{12}, []int{1}},
		{[]int{2, 3, 2}, []int{6, 2, 1}},
		{[]int{}, []int{}},
		{[]int{0, 5}, []int{5, 1}},
		{[]int{4, 3}, []int{3, 1}},
	} {
		got := Reuse(buf, tt.shape...)
		n := numel(tt.shape)
		if got != buf || !sameMemory(got.Data, data) || len(got.Data) != n || cap(got.Data) != 12 {
			t.Errorf("Reuse to %v: a new tensor or memory, or len %d, cap %d; want buf itself, len %d, cap 12",
				tt.shape, len(got.Data), cap(got.Data), n)
		}
		if !slices.Equal(got.Shape, tt.shape) || !slices.Equal(got.Strides, tt.strides) || !got.IsContiguous() {
			t.Errorf("Reuse to %v: shape %v, strides %v; want strides %v", tt.shape, got.Shape, got.Strides, tt.strides)
		}
	}
	if got := Reuse(buf, 2, 3); !slices.Equal(got.Data, seq(6)) {
		t.Errorf("Reuse changed the numbers: %v, want the old ones, %v", got.Data, seq(6))
	}

	small := FromSlice(seq(6), 2, 3)
	got := Reuse(small, 7) // one past the capacity
	if got == small || sameMemory(got.Data, small.Data) {
		t.Error("Reuse past the capacity kept the tensor")
	}
	checkTensor(t, got, []int{7}, make([]float32, 7))
	checkTensor(t, small, []int{2, 3}, seq(6))

	if n := testing.AllocsPerRun(100, func() { Reuse(buf, 3, 4) }); n != 0 {
		t.Errorf("Reuse within the capacity allocates %v times, want 0", n)
	}
	testPanics(t, []panicCase{
		{"a negative dimension", func() { Reuse(buf, 2, -1) }},
		{"a negative dimension of nil", func() { Reuse(nil, -1) }},
	})
}

// TestCopyInto: the copy holds t's elements in row-major order, Contiguous's
// numbers, for a contiguous t and for views; it is dst's memory when dst holds
// the shape, a new tensor otherwise, and never t's memory, so a write to it
// leaves t alone. dst's old numbers do not matter.
func TestCopyInto(t *testing.T) {
	broadcast := FromSlice([]float32{1, 2, 3}, 3).BroadcastTo(2, 3)
	cube := FromSlice(seq(24), 2, 3, 4).Transpose(0, 2)
	for _, tt := range []struct {
		name string
		t    *Tensor
	}{
		{"contiguous", FromSlice(seq(6), 2, 3)},
		{"a transposed matrix", transposedView()},
		{"a broadcast", broadcast},
		{"a transposed cube", cube},
		{"a scalar", FromSlice([]float32{7})},
		{"no elements", New(0, 3)},
	} {
		want := slices.Clone(tt.t.Contiguous().Data[:tt.t.Size()])
		for _, dst := range []*Tensor{nil, New(1), nanFilled(30)} {
			got := CopyInto(dst, tt.t)
			fits := dst != nil && cap(dst.Data) >= tt.t.Size()
			if !slices.Equal(got.Shape, tt.t.Shape) || !got.IsContiguous() || !slices.Equal(got.Data, want) {
				t.Errorf("%s into %v: %v, want %v of shape %v", tt.name, dst, got.Data, want, tt.t.Shape)
			}
			if fits && got != dst {
				t.Errorf("%s: a new tensor, though dst holds the shape", tt.name)
			}
			if len(got.Data) > 0 && sameMemory(got.Data, tt.t.Data) {
				t.Errorf("%s: the copy is t's memory", tt.name)
			}
		}
	}

	x := FromSlice(seq(6), 2, 3)
	dst := New(6)
	if n := testing.AllocsPerRun(100, func() { CopyInto(dst, x) }); n != 0 {
		t.Errorf("CopyInto of a contiguous tensor allocates %v times, want 0", n)
	}
}

// TestTransposeInto: Aᵀ in dst's memory, the numbers of CopyInto of the view
// t.Transpose(0, 1), for contiguous matrices and views, rows and columns of
// one, and no rows; without an allocation when dst holds it.
func TestTransposeInto(t *testing.T) {
	for _, tt := range []struct {
		name string
		t    *Tensor
	}{
		{"2×3", FromSlice(seq(6), 2, 3)},
		{"a view, 3×2", transposedView()},
		{"1×4", FromSlice(seq(4), 1, 4)},
		{"4×1", FromSlice(seq(4), 4, 1)},
		{"0×3", New(0, 3)},
		{"5×7", Randn(NewRNG(1), 5, 7)},
		{"a broadcast", FromSlice([]float32{1, 2, 3}, 3).BroadcastTo(2, 3)},
	} {
		want := CopyInto(nil, tt.t.Transpose(0, 1))
		dst := nanFilled(40)
		got := TransposeInto(dst, tt.t)
		if got != dst {
			t.Errorf("%s: a new tensor, though dst holds the shape", tt.name)
		}
		checkTensor(t, got, want.Shape, want.Data)
	}

	x, dst := Randn(NewRNG(2), 4, 6), New(24)
	if n := testing.AllocsPerRun(100, func() { TransposeInto(dst, x) }); n != 0 {
		t.Errorf("TransposeInto allocates %v times, want 0", n)
	}
	testPanics(t, []panicCase{
		{"a vector", func() { TransposeInto(nil, New(3)) }},
		{"a cube", func() { TransposeInto(nil, New(2, 2, 2)) }},
	})
}

// TestIntoOps: MatMulInto, MatMulSerialInto, AddInto and MulInto give the bits
// of MatMul, MatMulSerial, Add and Mul, in dst's memory when it holds the
// shape, whatever dst held before. The shapes run each op serially and, past
// parallelMin and ParallelWork, on every core; and with broadcasting for the
// elementwise ops.
func TestIntoOps(t *testing.T) {
	defer func(w int) { ParallelWork = w }(ParallelWork)
	rng := NewRNG(3)
	for _, n := range []int{5, 70} { // 70³ is above parallelMin
		a, b, bt := Randn(rng, n, n+1), Randn(rng, n+1, n-1), Randn(rng, n-1, n+1)
		for _, tt := range []struct {
			name string
			into func(dst *Tensor) *Tensor
			want *Tensor
		}{
			{"MatMulInto", func(dst *Tensor) *Tensor { return MatMulInto(dst, a, b) }, MatMul(a, b)},
			{"MatMulSerialInto", func(dst *Tensor) *Tensor { return MatMulSerialInto(dst, a, b) }, MatMulSerial(a, b)},
			{"MatMulInto, a view", func(dst *Tensor) *Tensor { return MatMulInto(dst, a, bt.Transpose(0, 1)) }, MatMul(a, bt.Transpose(0, 1))},
		} {
			dst := nanFilled(n * n * 2)
			got := tt.into(dst)
			if got != dst {
				t.Errorf("%s at %d: a new tensor, though dst holds the shape", tt.name, n)
			}
			checkTensor(t, got, tt.want.Shape, tt.want.Data)
		}
	}
	for _, work := range []int{math.MaxInt, 0} {
		ParallelWork = work
		x, y, row := Randn(rng, 37, 300), Randn(rng, 37, 300), Randn(rng, 300)
		for _, tt := range []struct {
			name string
			into func(dst *Tensor) *Tensor
			want *Tensor
		}{
			{"AddInto", func(dst *Tensor) *Tensor { return AddInto(dst, x, y) }, Add(x, y)},
			{"MulInto", func(dst *Tensor) *Tensor { return MulInto(dst, x, y) }, Mul(x, y)},
			{"AddInto, broadcast", func(dst *Tensor) *Tensor { return AddInto(dst, x, row) }, Add(x, row)},
			{"MulInto, broadcast", func(dst *Tensor) *Tensor { return MulInto(dst, row, x) }, Mul(row, x)},
		} {
			dst := nanFilled(40 * 300)
			got := tt.into(dst)
			if got != dst {
				t.Errorf("%s at ParallelWork %d: a new tensor, though dst holds the shape", tt.name, work)
			}
			checkTensor(t, got, tt.want.Shape, tt.want.Data)
		}
	}

	a, b, c := Randn(rng, 8, 8), Randn(rng, 8, 8), New(64)
	if n := testing.AllocsPerRun(100, func() { MatMulSerialInto(c, a, b) }); n != 0 {
		t.Errorf("MatMulSerialInto allocates %v times, want 0", n)
	}
	// The first 8 columns of an 8×12 matrix, as a cache keeps Kᵀ: read in
	// place, with no copy (step 7 of tasks/09-inference.md).
	cols := &Tensor{Data: Randn(rng, 8, 12).Data, Shape: []int{8, 8}, Strides: []int{12, 1}}
	if n := testing.AllocsPerRun(100, func() { MatMulSerialInto(c, a, cols) }); n != 0 {
		t.Errorf("MatMulSerialInto of the first columns of a wider B allocates %v times, want 0", n)
	}
}
