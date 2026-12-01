package optim

import (
	"fmt"
	"math"
	"testing"

	"tolk/internal/testutil"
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

// TestWarmupCosine (derivation 11): every rate of four short schedules, by
// hand. W = 2 and T = 6 has two steps of warmup and a cosine of four, at the
// phases 0, π/4, π/2 and 3π/4, whose cosines are 1, √2/2, 0 and −√2/2, so the
// rates are written with √2 and not computed with cos: η(W) = lr, then
// high, mid = (lr + floor)/2 at (W + T)/2, low at T − 1, and the floor from
// T on. W = 0 has no warmup, W = T only warmup, and W = T = 0 is the floor
// throughout. A rate that is lr or the floor is so to the bit; the others are
// the float32 rounding of the formula, within 10⁻⁷ relative.
func TestWarmupCosine(t *testing.T) {
	const lr, floor = float32(3e-3), float32(3e-4)
	top, bottom := float64(lr), float64(floor)
	high := bottom + (top-bottom)*(1+math.Sqrt2/2)/2 // at the phase π/4
	mid := (top + bottom) / 2
	low := bottom + (top-bottom)*(1-math.Sqrt2/2)/2 // at 3π/4
	tests := []struct {
		warmup, steps int
		want          []float64 // η(0), η(1), …, up to a step past T
	}{
		{2, 6, []float64{top / 2, top, top, high, mid, low, bottom, bottom}},
		{0, 4, []float64{top, high, mid, low, bottom, bottom}},
		{3, 3, []float64{top / 3, 2 * top / 3, top, bottom, bottom}},
		{0, 0, []float64{bottom, bottom}},
	}
	for _, tt := range tests {
		sched := WarmupCosine(lr, floor, tt.warmup, tt.steps)
		for s, want := range tt.want {
			got := sched(s)
			if want == top || want == bottom {
				if got != float32(want) {
					t.Errorf("WarmupCosine(%v, %v, %d, %d)(%d) = %v, want %v to the bit", lr, floor, tt.warmup, tt.steps, s, got, float32(want))
				}
			} else if !(math.Abs(float64(got)-want) <= 1e-7*want) {
				t.Errorf("WarmupCosine(%v, %v, %d, %d)(%d) = %v, want %v", lr, floor, tt.warmup, tt.steps, s, got, want)
			}
		}
	}
}

// TestWarmupCosineShape: D9's schedule, a warmup of 500 steps and a cosine to
// lr/10 at step 20,000, rises at every step of the warmup, from lr/500, and
// then never rises, staying within [floor, lr] (rounding to float32 keeps the
// order of the float64 rates).
func TestWarmupCosineShape(t *testing.T) {
	const lr, floor, warmup, steps = float32(3e-3), float32(3e-4), 500, 20000
	sched := WarmupCosine(lr, floor, warmup, steps)
	if got, want := sched(0), float32(float64(lr)/warmup); got != want {
		t.Errorf("η(0) = %v, want lr/500 = %v", got, want)
	}
	for s := 1; s <= steps; s++ {
		prev, got := sched(s-1), sched(s)
		if s < warmup && !(got > prev) {
			t.Errorf("η(%d) = %v after %v: want a rise during the warmup", s, got, prev)
		}
		if s >= warmup && !(got <= prev && got >= floor && got <= lr) {
			t.Errorf("η(%d) = %v after %v: want no rise after the warmup, within [%v, %v]", s, got, prev, floor, lr)
		}
	}
}

// TestSchedulePanics: a rate that is not positive and finite, a drop at a
// negative step, and a cosine whose floor is not a rate or is above lr, or
// whose warmup is negative or longer than its steps.
func TestSchedulePanics(t *testing.T) {
	nan, inf := float32(math.NaN()), float32(math.Inf(1))
	for _, lr := range []float32{0, -0.3, nan, inf} {
		testutil.MustPanic(t, fmt.Sprintf("Constant(%v)", lr), func() { Constant(lr) })
		testutil.MustPanic(t, fmt.Sprintf("Drop(%v, 5)", lr), func() { Drop(lr, 5) })
		testutil.MustPanic(t, fmt.Sprintf("WarmupCosine(%v, 3e-4, 0, 10)", lr), func() { WarmupCosine(lr, 3e-4, 0, 10) })
		testutil.MustPanic(t, fmt.Sprintf("WarmupCosine(0.3, %v, 0, 10)", lr), func() { WarmupCosine(0.3, lr, 0, 10) })
	}
	testutil.MustPanic(t, "Drop(0.3, −1)", func() { Drop(0.3, -1) })
	testutil.MustPanic(t, "WarmupCosine(0.3, 0.4, 0, 10)", func() { WarmupCosine(0.3, 0.4, 0, 10) })
	testutil.MustPanic(t, "WarmupCosine(0.3, 0.03, −1, 10)", func() { WarmupCosine(0.3, 0.03, -1, 10) })
	testutil.MustPanic(t, "WarmupCosine(0.3, 0.03, 11, 10)", func() { WarmupCosine(0.3, 0.03, 11, 10) })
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
