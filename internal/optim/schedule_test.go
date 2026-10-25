package optim

import (
	"fmt"
	"math"
	"testing"

	"llm/internal/testutil"
)

// TestConstant: the same rate at every step.
func TestConstant(t *testing.T) {
	const lr = float32(0.3)
	sched := Constant(lr)
	for _, s := range []int{0, 1, 4, 1000000} {
		if got := sched(s); got != lr {
			t.Errorf("Constant(%v)(%d) = %v, want %v", lr, s, got, lr)
		}
	}
}

// TestDrop (D7 of tasks/04-mlp.md): lr before the step at, lr/10 from it on,
// and lr throughout if at = 0.
func TestDrop(t *testing.T) {
	const lr = float32(0.3)
	tests := []struct {
		at, step int
		want     float32
	}{
		{0, 0, lr}, {0, 1000, lr},
		{4, 0, lr}, {4, 3, lr}, {4, 4, lr / 10}, {4, 1000, lr / 10},
		{1, 0, lr}, {1, 1, lr / 10},
	}
	for _, tt := range tests {
		if got := Drop(lr, tt.at)(tt.step); got != tt.want {
			t.Errorf("Drop(%v, %d)(%d) = %v, want %v", lr, tt.at, tt.step, got, tt.want)
		}
	}
}

// TestSchedulePanics: a rate that is not positive and finite, and a drop at a
// negative step.
func TestSchedulePanics(t *testing.T) {
	nan, inf := float32(math.NaN()), float32(math.Inf(1))
	for _, lr := range []float32{0, -0.3, nan, inf} {
		testutil.MustPanic(t, fmt.Sprintf("Constant(%v)", lr), func() { Constant(lr) })
		testutil.MustPanic(t, fmt.Sprintf("Drop(%v, 5)", lr), func() { Drop(lr, 5) })
	}
	testutil.MustPanic(t, "Drop(0.3, −1)", func() { Drop(0.3, -1) })
}

// TestValidRate: positive and finite, the smallest float32 above 0 and the
// largest included.
func TestValidRate(t *testing.T) {
	tests := []struct {
		lr   float32
		want bool
	}{
		{0.3, true}, {math.SmallestNonzeroFloat32, true}, {math.MaxFloat32, true},
		{0, false}, {float32(math.Copysign(0, -1)), false}, {-0.3, false},
		{float32(math.NaN()), false}, {float32(math.Inf(1)), false}, {float32(math.Inf(-1)), false},
	}
	for _, tt := range tests {
		if got := ValidRate(tt.lr); got != tt.want {
			t.Errorf("ValidRate(%v) = %v, want %v", tt.lr, got, tt.want)
		}
	}
}
