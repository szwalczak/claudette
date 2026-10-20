package tensor

import (
	"fmt"
	"slices"
	"strings"
	"testing"
)

// seq returns 0, 1, …, n−1 as float32, so a tensor built on it shows each
// element's flat offset as its value.
func seq(n int) []float32 {
	s := make([]float32, n)
	for i := range s {
		s[i] = float32(i)
	}
	return s
}

// transposedView is the transpose of [[0 1 2] [3 4 5]] built by hand from
// derivation 2, independently of Transpose: the same buffer seen as shape
// (3,2) with strides (1,3), so (i, j) reads offset i + 3j.
func transposedView() *Tensor {
	return &Tensor{Data: seq(6), Shape: []int{3, 2}, Strides: []int{1, 3}}
}

// checkTensor fails the test unless got has shape wantShape and holds exactly
// wantData in Data, as a tensor fresh from an op does.
func checkTensor(t *testing.T, got *Tensor, wantShape []int, wantData []float32) {
	t.Helper()
	if !slices.Equal(got.Shape, wantShape) || !slices.Equal(got.Data, wantData) {
		t.Errorf("shape %v, data %v; want %v, %v", got.Shape, got.Data, wantShape, wantData)
	}
}

// panicCase is a call that must panic with one of our own messages.
type panicCase struct {
	name string
	f    func()
}

// testPanics runs every case as a subtest. Our own checks panic with a
// "tensor: " message. Anything else, no panic or a runtime error such as an
// index out of range in Data, means one of those checks is missing.
func testPanics(t *testing.T, cases []panicCase) {
	t.Helper()
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			defer func() {
				v := recover()
				if msg, ok := v.(string); !ok || !strings.HasPrefix(msg, "tensor: ") {
					t.Errorf("panic value = %v, want a message starting with \"tensor: \"", v)
				}
			}()
			c.f()
		})
	}
}

func TestNew(t *testing.T) {
	tests := []struct {
		shape       []int
		wantStrides []int
		wantSize    int
	}{
		{nil, nil, 1}, // scalar
		{[]int{5}, []int{1}, 5},
		{[]int{2, 3}, []int{3, 1}, 6},
		{[]int{2, 3, 4}, []int{12, 4, 1}, 24},
		{[]int{4, 1, 3}, []int{3, 3, 1}, 12},
		{[]int{2, 3, 4, 5}, []int{60, 20, 5, 1}, 120},
		{[]int{0}, []int{1}, 0},
		{[]int{2, 0, 3}, []int{3, 3, 1}, 0}, // a size-0 dimension counts as 1
	}
	for _, tt := range tests {
		t.Run(fmt.Sprint(tt.shape), func(t *testing.T) {
			x := New(tt.shape...)
			if !slices.Equal(x.Shape, tt.shape) {
				t.Errorf("Shape = %v, want %v", x.Shape, tt.shape)
			}
			if !slices.Equal(x.Strides, tt.wantStrides) {
				t.Errorf("Strides = %v, want %v", x.Strides, tt.wantStrides)
			}
			if x.Size() != tt.wantSize || len(x.Data) != tt.wantSize {
				t.Errorf("Size() = %d, len(Data) = %d, want both %d", x.Size(), len(x.Data), tt.wantSize)
			}
			for i, v := range x.Data {
				if v != 0 {
					t.Fatalf("Data[%d] = %v, want 0", i, v)
				}
			}
		})
	}
}

func TestShapeIsCopied(t *testing.T) {
	shape := []int{2, 3}
	x := New(shape...)
	y := FromSlice(seq(6), shape...)
	z := FromSlice(seq(3), 3).BroadcastTo(shape...)
	shape[0] = 99
	if x.Shape[0] != 2 || y.Shape[0] != 2 || z.Shape[0] != 2 {
		t.Errorf("tensor shapes changed with the caller's slice: %v, %v, %v", x.Shape, y.Shape, z.Shape)
	}
}

func TestFromSliceSharesData(t *testing.T) {
	data := seq(6)
	x := FromSlice(data, 2, 3)
	data[4] = 40
	if got := x.At(1, 1); got != 40 {
		t.Errorf("after data[4] = 40: At(1, 1) = %v, want 40", got)
	}
	x.Set(-1, 0, 2)
	if data[2] != -1 {
		t.Errorf("after Set(-1, 0, 2): data[2] = %v, want -1", data[2])
	}
}

// TestAtOffset checks derivation 1 on every element of a (2,3,4) tensor whose
// values are their own flat offsets: (i, j, k) must read 12i + 4j + k.
func TestAtOffset(t *testing.T) {
	x := FromSlice(seq(24), 2, 3, 4)
	for i := range 2 {
		for j := range 3 {
			for k := range 4 {
				if got, want := x.At(i, j, k), float32(12*i+4*j+k); got != want {
					t.Errorf("At(%d, %d, %d) = %v, want %v", i, j, k, got, want)
				}
			}
		}
	}

	x.Set(100, 1, 2, 3)
	if x.Data[23] != 100 {
		t.Errorf("after Set(100, 1, 2, 3): Data[23] = %v, want 100", x.Data[23])
	}

	s := FromSlice([]float32{3.5})
	if got := s.At(); got != 3.5 {
		t.Errorf("scalar At() = %v, want 3.5", got)
	}
}

// TestAtFollowsStrides checks that At uses Strides instead of assuming a
// contiguous layout.
func TestAtFollowsStrides(t *testing.T) {
	v := transposedView()
	for i := range 3 {
		for j := range 2 {
			if got, want := v.At(i, j), float32(i+3*j); got != want {
				t.Errorf("At(%d, %d) = %v, want %v", i, j, got, want)
			}
		}
	}
}

func TestPanics(t *testing.T) {
	x := New(2, 3)
	testPanics(t, []panicCase{
		{"New negative dimension", func() { New(2, -1) }},
		{"FromSlice negative dimension", func() { FromSlice(nil, 0, -1) }},
		{"FromSlice data too short", func() { FromSlice(seq(5), 2, 3) }},
		{"FromSlice data too long", func() { FromSlice(seq(7), 2, 3) }},
		{"At too few indices", func() { x.At(1) }},
		{"At too many indices", func() { x.At(1, 2, 0) }},
		{"At index equal to dimension", func() { x.At(0, 3) }}, // offset 3 is inside Data
		{"At negative index", func() { x.At(1, -1) }},          // offset 2 is inside Data
		{"At on a scalar with an index", func() { New().At(0) }},
		{"At on an empty dimension", func() { New(2, 0, 3).At(0, 0, 0) }},
		{"Set out of range", func() { x.Set(1, 2, 0) }},
	})
}

func TestString(t *testing.T) {
	tests := []struct {
		name string
		x    *Tensor
		want string
	}{
		{"scalar", FromSlice([]float32{3.5}), "3.5"},
		{"vector", FromSlice([]float32{1, 2, 3}, 3), "[1 2 3]"},
		{"matrix, right-aligned", FromSlice([]float32{1, 2, 3, -4, 5, 60}, 2, 3), "[[ 1  2  3]\n [-4  5 60]]"},
		{"3-d, blank line between blocks", FromSlice(seq(8), 2, 2, 2), "[[[0 1]\n  [2 3]]\n\n [[4 5]\n  [6 7]]]"},
		{"shortest float32 form", FromSlice([]float32{0.1, 1e-8, -2.5}, 3), "[  0.1 1e-08  -2.5]"},
		{"empty", New(0), "[]"},
		{"empty rows", New(2, 0), "[[]\n []]"},
		{"strided view", transposedView(), "[[0 3]\n [1 4]\n [2 5]]"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := tt.x.String(); got != tt.want {
				t.Errorf("got\n%s\nwant\n%s", got, tt.want)
			}
		})
	}
}
