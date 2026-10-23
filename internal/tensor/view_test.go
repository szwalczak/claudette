package tensor

import (
	"fmt"
	"slices"
	"testing"
)

func TestTranspose(t *testing.T) {
	// The example from derivation 2: (2,3) with strides (3,1) becomes (3,2)
	// with strides (1,3), over the same buffer.
	x := FromSlice(seq(6), 2, 3)
	v := x.Transpose(0, 1)
	want := transposedView()
	if !slices.Equal(v.Shape, want.Shape) || !slices.Equal(v.Strides, want.Strides) {
		t.Errorf("shape %v, strides %v; want %v, %v", v.Shape, v.Strides, want.Shape, want.Strides)
	}
	if &v.Data[0] != &x.Data[0] {
		t.Error("Transpose copied Data")
	}
	if !slices.Equal(x.Shape, []int{2, 3}) || !slices.Equal(x.Strides, []int{3, 1}) {
		t.Errorf("Transpose changed its input: shape %v, strides %v", x.Shape, x.Strides)
	}

	// Swapping the outer axes of a (2,3,4) tensor: v.At(k, j, i) = x.At(i, j, k).
	x3 := FromSlice(seq(24), 2, 3, 4)
	v3 := x3.Transpose(0, 2)
	for i := range 2 {
		for j := range 3 {
			for k := range 4 {
				if got, want := v3.At(k, j, i), x3.At(i, j, k); got != want {
					t.Errorf("At(%d, %d, %d) = %v, want %v", k, j, i, got, want)
				}
			}
		}
	}
}

func TestTransposeTwice(t *testing.T) {
	tests := []struct {
		shape []int
		p, q  int
	}{
		{[]int{2, 3}, 0, 1},
		{[]int{2, 3}, 1, 0},
		{[]int{2, 3, 4}, 0, 2},
		{[]int{2, 3, 4}, 2, 1},
		{[]int{2, 3, 4}, 1, 1},
		{[]int{2, 0, 3}, 0, 1},
	}
	for _, tt := range tests {
		t.Run(fmt.Sprint(tt.shape, tt.p, tt.q), func(t *testing.T) {
			x := New(tt.shape...)
			y := x.Transpose(tt.p, tt.q).Transpose(tt.p, tt.q)
			if !slices.Equal(y.Shape, x.Shape) || !slices.Equal(y.Strides, x.Strides) {
				t.Errorf("shape %v, strides %v; want %v, %v", y.Shape, y.Strides, x.Shape, x.Strides)
			}
		})
	}
}

func TestIsContiguous(t *testing.T) {
	tests := []struct {
		name string
		x    *Tensor
		want bool
	}{
		{"new", New(2, 3), true},
		{"scalar", New(), true},
		{"transposed", New(2, 3).Transpose(0, 1), false},
		{"transposed 3-d", New(2, 3, 4).Transpose(0, 2), false},
		{"axis swapped with itself", New(2, 3, 4).Transpose(1, 1), true},
		// Shape (3,1), strides (1,3): the stride of the size-1 axis is never used.
		{"size-1 axis moved", New(1, 3).Transpose(0, 1), true},
		// Shape (0,3,2), strides (6,1,3): there are no elements to misplace.
		{"empty, transposed", New(0, 2, 3).Transpose(1, 2), true},
		// Shape (2,3), strides (0,1): both rows read the same three elements.
		{"broadcast", New(3).BroadcastTo(2, 3), false},
		{"broadcast to an added size-1 axis", New(3).BroadcastTo(1, 3), true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := tt.x.IsContiguous(); got != tt.want {
				t.Errorf("IsContiguous() = %v for shape %v, strides %v; want %v", got, tt.x.Shape, tt.x.Strides, tt.want)
			}
		})
	}
}

func TestContiguous(t *testing.T) {
	x := FromSlice(seq(6), 2, 3)
	if x.Contiguous() != x {
		t.Error("Contiguous of a contiguous tensor made a copy")
	}

	c := x.Transpose(0, 1).Contiguous()
	if !slices.Equal(c.Shape, []int{3, 2}) || !slices.Equal(c.Data, []float32{0, 3, 1, 4, 2, 5}) {
		t.Errorf("shape %v, data %v; want [3 2], [0 3 1 4 2 5]", c.Shape, c.Data)
	}
	if !c.IsContiguous() {
		t.Errorf("result is not contiguous: strides %v", c.Strides)
	}
	c.Set(-1, 0, 0)
	if x.Data[0] != 0 {
		t.Error("Contiguous of a view shares Data with it")
	}
}

// TestContiguousKeepsElements checks c.At(idx) = v.At(idx) at every index of
// several non-contiguous views of a (2,3,4) tensor.
func TestContiguousKeepsElements(t *testing.T) {
	x := FromSlice(seq(24), 2, 3, 4)
	tests := []struct {
		name string
		v    *Tensor
	}{
		{"T(0,2)", x.Transpose(0, 2)},
		{"T(1,2)", x.Transpose(1, 2)},
		{"T(0,1) then T(1,2)", x.Transpose(0, 1).Transpose(1, 2)},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c := tt.v.Contiguous()
			if !c.IsContiguous() || !slices.Equal(c.Shape, tt.v.Shape) {
				t.Fatalf("shape %v, strides %v; want shape %v, contiguous", c.Shape, c.Strides, tt.v.Shape)
			}
			s := c.Shape
			for i := range s[0] {
				for j := range s[1] {
					for k := range s[2] {
						if got, want := c.At(i, j, k), tt.v.At(i, j, k); got != want {
							t.Errorf("At(%d, %d, %d) = %v, want %v", i, j, k, got, want)
						}
					}
				}
			}
		})
	}
}

// TestReshape checks that Reshape keeps row-major order, by printing the
// result: the elements 0…5 must read in order whatever the new shape.
func TestReshape(t *testing.T) {
	x := FromSlice(seq(6), 2, 3)
	tests := []struct {
		name string
		got  *Tensor
		want string
	}{
		{"(3,2) is not the transpose", x.Reshape(3, 2), "[[0 1]\n [2 3]\n [4 5]]"},
		{"(6)", x.Reshape(6), "[0 1 2 3 4 5]"},
		{"(1,6)", x.Reshape(1, 6), "[[0 1 2 3 4 5]]"},
		{"(3,1,2)", x.Reshape(3, 1, 2), "[[[0 1]]\n\n [[2 3]]\n\n [[4 5]]]"},
		{"scalar to (1,1)", FromSlice([]float32{7}).Reshape(1, 1), "[[7]]"},
		{"(1,1) to scalar", FromSlice([]float32{7}, 1, 1).Reshape(), "7"},
		{"transposed size-1 axis", FromSlice(seq(3), 1, 3).Transpose(0, 1).Reshape(3), "[0 1 2]"},
		{"transposed, then Contiguous", x.Transpose(0, 1).Contiguous().Reshape(6), "[0 3 1 4 2 5]"},
		// Shape (2,0) over the one element of New(1): Data is longer than the
		// view, so Reshape must take Data[:0], or FromSlice rejects its length.
		{"empty broadcast view", New(1).BroadcastTo(2, 0).Reshape(0, 5), "[]"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := tt.got.String(); got != tt.want {
				t.Errorf("got\n%s\nwant\n%s", got, tt.want)
			}
		})
	}
}

func TestReshapeSharesData(t *testing.T) {
	x := FromSlice(seq(6), 2, 3)
	r := x.Reshape(3, 2)
	r.Set(-1, 2, 1) // flat position 5, which is (1, 2) in x
	if got := x.At(1, 2); got != -1 {
		t.Errorf("x.At(1, 2) = %v after writing through the reshaped view, want -1", got)
	}
	if !slices.Equal(x.Shape, []int{2, 3}) {
		t.Errorf("Reshape changed its input's shape to %v", x.Shape)
	}
}

// TestBroadcastTo checks the strides of each view, and the elements it shows
// through them: Contiguous copies them out in row-major order.
func TestBroadcastTo(t *testing.T) {
	tests := []struct {
		name        string
		x           *Tensor
		shape       []int
		wantStrides []int
		wantData    []float32 // the view's elements in row-major order
	}{
		{"bias (3) to (2,3)", FromSlice(seq(3), 3), []int{2, 3}, []int{0, 1}, []float32{0, 1, 2, 0, 1, 2}},
		{"column (2,1) to (2,3)", FromSlice(seq(2), 2, 1), []int{2, 3}, []int{1, 0}, []float32{0, 0, 0, 1, 1, 1}},
		{"scalar to (2,2)", FromSlice([]float32{7}), []int{2, 2}, []int{0, 0}, []float32{7, 7, 7, 7}},
		{"scalar to (3)", FromSlice([]float32{7}), []int{3}, []int{0}, []float32{7, 7, 7}}, // a 1-D view: one row
		{"same shape", FromSlice(seq(3), 3), []int{3}, []int{1}, seq(3)},
		{"(1,3) to (2,1,3)", FromSlice(seq(3), 1, 3), []int{2, 1, 3}, []int{0, 3, 1}, []float32{0, 1, 2, 0, 1, 2}},
		{"strided (3,2) to (4,3,2)", transposedView(), []int{4, 3, 2}, []int{0, 1, 3}, slices.Repeat([]float32{0, 3, 1, 4, 2, 5}, 4)},
		{"(1) to (0)", FromSlice(seq(1), 1), []int{0}, []int{0}, nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			v := tt.x.BroadcastTo(tt.shape...)
			if !slices.Equal(v.Shape, tt.shape) || !slices.Equal(v.Strides, tt.wantStrides) {
				t.Errorf("shape %v, strides %v; want %v, %v", v.Shape, v.Strides, tt.shape, tt.wantStrides)
			}
			if &v.Data[0] != &tt.x.Data[0] {
				t.Error("BroadcastTo copied Data")
			}
			// A contiguous tensor's elements are Data[:Size()]; for the empty
			// view, Contiguous returns v itself, with its 1-element Data.
			c := v.Contiguous()
			if got := c.Data[:c.Size()]; !slices.Equal(got, tt.wantData) {
				t.Errorf("elements %v, want %v", got, tt.wantData)
			}
		})
	}
}

func TestViewPanics(t *testing.T) {
	x := New(2, 3)
	testPanics(t, []panicCase{
		{"Transpose axis too large", func() { x.Transpose(0, 2) }},
		{"Transpose negative axis", func() { x.Transpose(-1, 0) }},
		{"Transpose of a scalar", func() { New().Transpose(0, 0) }},
		{"Reshape to a different size", func() { x.Reshape(4, 2) }},
		{"Reshape to negative dimensions", func() { x.Reshape(-2, -3) }}, // their product is 6
		{"Reshape of a non-contiguous view", func() { x.Transpose(0, 1).Reshape(6) }},
		{"BroadcastTo fewer dimensions", func() { x.BroadcastTo(3) }},
		{"BroadcastTo a dimension that is not 1", func() { x.BroadcastTo(4, 3) }},
		{"BroadcastTo a negative dimension", func() { New(1).BroadcastTo(-1) }}, // 1 would stretch to it
	})
}
