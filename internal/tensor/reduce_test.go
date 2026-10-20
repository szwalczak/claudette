package tensor

import (
	"math"
	"testing"
)

// TestReductions checks every reduction along every axis of a (2,3,4) tensor
// with x[i,j,k] = 12i + 4j + k, against results computed by hand.
func TestReductions(t *testing.T) {
	x := FromSlice(seq(24), 2, 3, 4)
	tests := []struct {
		name      string
		got       *Tensor
		wantShape []int
		wantData  []float32
	}{
		// x[0,j,k] + x[1,j,k] = 12 + 8j + 2k
		{"Sum(0)", x.Sum(0), []int{3, 4}, []float32{12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34}},
		// Σⱼ = 36i + 12 + 3k
		{"Sum(1)", x.Sum(1), []int{2, 4}, []float32{12, 15, 18, 21, 48, 51, 54, 57}},
		// Σₖ = 48i + 16j + 6
		{"Sum(2)", x.Sum(2), []int{2, 3}, []float32{6, 22, 38, 54, 70, 86}},
		{"Mean(0)", x.Mean(0), []int{3, 4}, []float32{6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17}},
		{"Mean(1)", x.Mean(1), []int{2, 4}, []float32{4, 5, 6, 7, 16, 17, 18, 19}},
		{"Mean(2)", x.Mean(2), []int{2, 3}, []float32{1.5, 5.5, 9.5, 13.5, 17.5, 21.5}},
		// x grows along every axis, so the maximum sits at the last index.
		{"Max(0)", x.Max(0), []int{3, 4}, []float32{12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23}},
		{"Max(1)", x.Max(1), []int{2, 4}, []float32{8, 9, 10, 11, 20, 21, 22, 23}},
		{"Max(2)", x.Max(2), []int{2, 3}, []float32{3, 7, 11, 15, 19, 23}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			checkTensor(t, tt.got, tt.wantShape, tt.wantData)
		})
	}
}

// TestReduceShapes covers inputs that are views, 1-D inputs that reduce to a
// scalar, and empty axes and results.
func TestReduceShapes(t *testing.T) {
	// [[0 3] [1 4] [2 5]] seen through strides (1,3), and [[1 2 3] [1 2 3]]
	// seen through strides (0,1).
	strided := transposedView()
	broadcast := FromSlice([]float32{1, 2, 3}, 3).BroadcastTo(2, 3)
	tests := []struct {
		name      string
		got       *Tensor
		wantShape []int
		wantData  []float32
	}{
		{"strided Sum(0)", strided.Sum(0), []int{2}, []float32{3, 12}},
		{"strided Sum(1)", strided.Sum(1), []int{3}, []float32{3, 5, 7}},
		{"broadcast Sum(0)", broadcast.Sum(0), []int{3}, []float32{2, 4, 6}},
		{"broadcast Max(1)", broadcast.Max(1), []int{2}, []float32{3, 3}},
		{"1-d Sum to a scalar", FromSlice(seq(4), 4).Sum(0), nil, []float32{6}},
		{"1-d Mean to a scalar", FromSlice(seq(4), 4).Mean(0), nil, []float32{1.5}},
		{"Sum along an empty axis", New(2, 0).Sum(1), []int{2}, []float32{0, 0}},
		{"Sum with an empty result", New(0, 3).Sum(1), []int{0}, nil},
		{"Max with an empty result", New(3, 0).Max(0), []int{0}, nil},
		{"Max along an empty axis, empty result", New(0, 0).Max(0), []int{0}, nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			checkTensor(t, tt.got, tt.wantShape, tt.wantData)
		})
	}
}

// TestMax uses values whose maximum is not at the last index, a row that is
// all negative (a maximum started from 0 would return 0), and a NaN.
func TestMax(t *testing.T) {
	x := FromSlice([]float32{1, -5, 3, -2, -1, -7}, 2, 3)
	checkTensor(t, x.Max(0), []int{3}, []float32{1, -1, 3})
	checkTensor(t, x.Max(1), []int{2}, []float32{3, -1})

	nan := float32(math.NaN())
	if got := FromSlice([]float32{1, nan, 3}, 3).Max(0).At(); !math.IsNaN(float64(got)) {
		t.Errorf("Max of [1 NaN 3] = %v, want NaN", got)
	}
}

// TestMeanAlongEmptyAxis checks that the mean of no elements is 0/0 = NaN.
// NaN is not equal to itself, so checkTensor cannot compare it.
func TestMeanAlongEmptyAxis(t *testing.T) {
	got := New(2, 0).Mean(1)
	if len(got.Data) != 2 || !math.IsNaN(float64(got.Data[0])) || !math.IsNaN(float64(got.Data[1])) {
		t.Errorf("Mean of (2,0) along axis 1 = %v, want [NaN NaN]", got.Data)
	}
}

// TestSumAccumulatesInFloat64 is the experiment from derivation 4. A float32
// running sum of ones stops at 2²⁴ = 16,777,216: from there on, neighbouring
// float32 values are 2 apart, and 2²⁴ + 1 rounds to even, back to 2²⁴. Sum
// accumulates in float64 and reaches 2·10⁷, which float32 holds exactly
// (2·10⁷ = 2⁸·78125, and 78125 < 2²⁴).
func TestSumAccumulatesInFloat64(t *testing.T) {
	const n = 20_000_000
	var naive float32
	for range n {
		naive++
	}
	if naive != 1<<24 {
		t.Errorf("float32 running sum = %v, want 2²⁴ = %v", naive, 1<<24)
	}

	ones := FromSlice([]float32{1}).BroadcastTo(n) // n ones, through stride 0
	if got := ones.Sum(0).At(); got != n {
		t.Errorf("Sum = %v, want %v", got, n)
	}
}

func TestReducePanics(t *testing.T) {
	x := New(2, 3, 4)
	testPanics(t, []panicCase{
		{"Sum negative axis", func() { x.Sum(-1) }},
		{"Sum axis too large", func() { x.Sum(3) }},
		{"Mean axis too large", func() { x.Mean(3) }},
		{"Max axis too large", func() { x.Max(3) }},
		{"Sum of a scalar", func() { New().Sum(0) }},
		{"Max along an empty last axis", func() { New(2, 0).Max(1) }},
		{"Max along an empty first axis", func() { New(0, 3).Max(0) }},
	})
}
