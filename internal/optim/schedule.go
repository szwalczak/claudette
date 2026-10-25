package optim

import "fmt"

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
