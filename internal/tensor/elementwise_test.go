package tensor

import (
	"fmt"
	"math"
	"slices"
	"testing"
)

func TestBroadcastShape(t *testing.T) {
	tests := []struct {
		a, b, want []int
	}{
		{[]int{2, 3}, []int{2, 3}, []int{2, 3}},
		{[]int{2, 3}, []int{3}, []int{2, 3}},
		{[]int{3}, []int{2, 3}, []int{2, 3}},
		{[]int{2, 1}, []int{1, 3}, []int{2, 3}},
		{[]int{2, 1, 4}, []int{3, 1}, []int{2, 3, 4}},
		{nil, []int{2, 3}, []int{2, 3}},
		{nil, nil, nil},
		{[]int{1}, []int{0}, []int{0}},
		{[]int{0, 3}, []int{3}, []int{0, 3}},
	}
	for _, tt := range tests {
		t.Run(fmt.Sprint(tt.a, tt.b), func(t *testing.T) {
			if got := broadcastShape(tt.a, tt.b); !slices.Equal(got, tt.want) {
				t.Errorf("got %v, want %v", got, tt.want)
			}
		})
	}
}

// TestAdd checks broadcasting and both loops in elementwise. Contiguous
// inputs of the same shape take the flat loop; every other case takes the
// odometer.
func TestAdd(t *testing.T) {
	bias := FromSlice([]float32{10, 20, 30}, 3)
	tests := []struct {
		name      string
		a, b      *Tensor
		wantShape []int
		wantData  []float32
	}{
		{"(2,3)+(2,3)", FromSlice(seq(6), 2, 3), FromSlice([]float32{0, 10, 20, 30, 40, 50}, 2, 3), []int{2, 3}, []float32{0, 11, 22, 33, 44, 55}},
		{"(2,3)+(3)", FromSlice(seq(6), 2, 3), bias, []int{2, 3}, []float32{10, 21, 32, 13, 24, 35}},
		{"(3)+(2,3)", bias, FromSlice(seq(6), 2, 3), []int{2, 3}, []float32{10, 21, 32, 13, 24, 35}},
		{"(2,1)+(1,3)", FromSlice([]float32{0, 10}, 2, 1), FromSlice([]float32{1, 2, 3}, 1, 3), []int{2, 3}, []float32{1, 2, 3, 11, 12, 13}},
		{"scalar+scalar", FromSlice([]float32{1}), FromSlice([]float32{2}), nil, []float32{3}},
		{"scalar+(2,3)", FromSlice([]float32{100}), FromSlice(seq(6), 2, 3), []int{2, 3}, []float32{100, 101, 102, 103, 104, 105}},
		// out[i,j,k] = a[i,0,k] + b[j,0]: both operands have a stride-0 axis, in different places.
		{"(2,1,2)+(3,1)", FromSlice(seq(4), 2, 1, 2), FromSlice([]float32{10, 20, 30}, 3, 1), []int{2, 3, 2},
			[]float32{10, 11, 20, 21, 30, 31, 12, 13, 22, 23, 32, 33}},
		// [[0 3] [1 4] [2 5]] plus a row: the strided view is read through its strides.
		{"strided (3,2)+(2)", transposedView(), FromSlice([]float32{10, 20}, 2), []int{3, 2}, []float32{10, 23, 11, 24, 12, 25}},
		// Same shapes, but one is not contiguous: the flat loop would be wrong here.
		{"strided (3,2)+(3,2)", transposedView(), FromSlice(seq(6), 3, 2), []int{3, 2}, []float32{0, 4, 3, 7, 6, 10}},
		{"(3,2)+strided (3,2)", FromSlice(seq(6), 3, 2), transposedView(), []int{3, 2}, []float32{0, 4, 3, 7, 6, 10}},
		{"(0,3)+(3)", New(0, 3), bias, []int{0, 3}, nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			checkTensor(t, Add(tt.a, tt.b), tt.wantShape, tt.wantData)
		})
	}
}

// TestOps checks that each op applies its own operator, in the right order,
// and only reads its inputs (decision D3).
func TestOps(t *testing.T) {
	a := FromSlice([]float32{6, -4, 1}, 3)
	b := FromSlice([]float32{3, 2, 0}, 3)
	tests := []struct {
		name string
		op   func(a, b *Tensor) *Tensor
		want []float32
	}{
		{"Add", Add, []float32{9, -2, 1}},
		{"Sub", Sub, []float32{3, -6, 1}},
		{"Mul", Mul, []float32{18, -8, 0}},
		{"Div", Div, []float32{2, -2, float32(math.Inf(1))}}, // 1/0 = +Inf, no panic
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := tt.op(a, b); !slices.Equal(got.Data, tt.want) {
				t.Errorf("got %v, want %v", got.Data, tt.want)
			}
		})
	}
	if !slices.Equal(a.Data, []float32{6, -4, 1}) || !slices.Equal(b.Data, []float32{3, 2, 0}) {
		t.Errorf("inputs changed to %v and %v", a.Data, b.Data)
	}
}

func TestScale(t *testing.T) {
	tests := []struct {
		name     string
		x        *Tensor
		s        float32
		wantData []float32
	}{
		{"matrix", FromSlice(seq(6), 2, 3), 2, []float32{0, 2, 4, 6, 8, 10}},
		{"strided view", transposedView(), 10, []float32{0, 30, 10, 40, 20, 50}},
		{"scalar", FromSlice([]float32{1.5}), 4, []float32{6}},
		{"empty", New(0, 2), 3, nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			checkTensor(t, tt.x.Scale(tt.s), tt.x.Shape, tt.wantData)
		})
	}
}

// TestBroadcastPanics calls broadcastShape directly as well as through Add.
// Through Add alone, a missing check in broadcastShape would go unnoticed:
// BroadcastTo panics on the same shapes a moment later.
func TestBroadcastPanics(t *testing.T) {
	testPanics(t, []panicCase{
		{"(2,3) and (2)", func() { broadcastShape([]int{2, 3}, []int{2}) }},
		{"(2,3) and (3,3)", func() { broadcastShape([]int{2, 3}, []int{3, 3}) }},
		{"(2,3) and (3,2)", func() { broadcastShape([]int{2, 3}, []int{3, 2}) }}, // same size
		{"Add (2,3)+(2)", func() { Add(New(2, 3), New(2)) }},
	})
}

// BenchmarkAdd measures Add in GB/s, counting 12 bytes per element: two loads
// and one store (derivation 5). Each operand grows by 4 from 16 KB, where a,
// b and the result take 48 KB together and fit in L1, through L2, to 64 MB,
// far beyond it (step 11). Beside Add, "loop" runs addLoop on preallocated
// slices: the same additions without Add's call per element and allocation.
func BenchmarkAdd(b *testing.B) {
	for kb := 16; kb <= 64<<10; kb *= 4 { // KB per operand
		n := kb * 256 // float32 elements
		r := NewRNG(1)
		x, y := Randn(r, n), Randn(r, n)
		c := make([]float32, n)
		size := fmt.Sprintf("%dKB", kb)
		if kb >= 1<<10 {
			size = fmt.Sprintf("%dMB", kb>>10)
		}
		bench := func(name string, f func()) {
			b.Run(size+"/"+name, func(b *testing.B) {
				b.SetBytes(12 * int64(n))
				for b.Loop() {
					f()
				}
			})
		}
		bench("Add", func() { Add(x, y) })
		bench("loop", func() { addLoop(c, x.Data, y.Data) })
	}
}

// addLoop sets c[i] = a[i] + b[i] for i < len(c): the flat loop of
// elementwise, with the addition written out instead of called through f.
// len(a) and len(b) must be at least len(c).
func addLoop(c, a, b []float32) {
	a, b = a[:len(c)], b[:len(c)] // no bounds checks on a[i] and b[i]
	for i := range c {
		c[i] = a[i] + b[i]
	}
}
