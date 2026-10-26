package optim

import (
	"fmt"
	"math"
)

// Schedule is the learning rate of every step (D9): Schedule(s) is the rate
// of step s, counted from 0. A function, because a training loop only ever
// asks for the rate of the step it is at, and a test can tabulate one.
type Schedule func(step int) float32

// Constant returns the schedule of the rate lr at every step. Panics unless
// lr is positive and finite.
func Constant(lr float32) Schedule {
	checkRate("Constant", lr)
	return func(int) float32 { return lr }
}

// Drop returns phase 4's schedule (D7 of tasks/04-mlp.md): lr before step at,
// lr/10 (in float32) from it on, and lr throughout if at = 0.
//
// Panics unless lr is positive and finite and at ≥ 0.
func Drop(lr float32, at int) Schedule {
	checkRate("Drop", lr)
	if at < 0 {
		panic(fmt.Sprintf("optim: Drop: at step %d, want ≥ 0 (0: never)", at))
	}
	low := lr / 10
	return func(s int) float32 {
		if at > 0 && s >= at {
			return low
		}
		return lr
	}
}

// WarmupCosine returns the schedule of derivation 11 (D9): a linear warmup
// over the first warmup steps, then a cosine decay from lr to floor that ends
// at step steps, and floor from there on. With W = warmup and T = steps,
//
//	η(s) = lr·(s + 1)/W                                          s < W
//	η(s) = floor + ½·(lr − floor)·(1 + cos(π·(s − W)/(T − W)))    W ≤ s < T
//	η(s) = floor                                                 s ≥ T
//
// each computed in float64 from the float32 lr and floor, and rounded once to
// float32. So η(W − 1) = η(W) = lr and η(T) = floor exactly, the middle of
// the cosine, η((W + T)/2) for an even T − W, is (lr + floor)/2 to the
// rounding, and warmup = 0 is no warmup: η(0) = lr. It is nanoGPT's
// schedule, whose floor is lr/10.
//
// Panics unless lr and floor are positive and finite with floor ≤ lr, and
// 0 ≤ warmup ≤ steps.
func WarmupCosine(lr, floor float32, warmup, steps int) Schedule {
	checkRate("WarmupCosine", lr)
	checkRate("WarmupCosine's floor", floor)
	if floor > lr {
		panic(fmt.Sprintf("optim: WarmupCosine: floor %v above the rate %v", floor, lr))
	}
	if warmup < 0 || warmup > steps {
		panic(fmt.Sprintf("optim: WarmupCosine: warmup %d of %d steps, want 0 ≤ warmup ≤ steps", warmup, steps))
	}
	top, bottom := float64(lr), float64(floor)
	return func(s int) float32 {
		switch {
		case s < warmup:
			return float32(top * float64(s+1) / float64(warmup))
		case s < steps:
			phase := math.Pi * float64(s-warmup) / float64(steps-warmup)
			return float32(bottom + 0.5*(top-bottom)*(1+math.Cos(phase)))
		}
		return floor
	}
}
