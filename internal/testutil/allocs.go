package testutil

import (
	"fmt"
	"math"
	"runtime"
)

// Allocated returns what f allocates on the heap, the means over runs calls:
// the number of allocations and their bytes, as runtime.MemStats counts them
// (D10 of tasks/08-tinystories.md). One call of f before them is not counted,
// so the buffers that f grows at its first call do not count. Unlike
// testing.AllocsPerRun it counts the bytes too, and it runs at the caller's
// GOMAXPROCS, so the goroutines and closures of a parallel op count as well.
// So does anything else that runs meanwhile: the test that calls it must not
// run in parallel with others (no t.Parallel).
//
// Panics unless runs ≥ 1.
func Allocated(runs int, f func()) (allocs, bytes float64) {
	if runs < 1 {
		panic(fmt.Sprintf("testutil: Allocated: %d runs, want at least 1", runs))
	}
	f()
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	for range runs {
		f()
	}
	runtime.ReadMemStats(&after)
	n := float64(runs)
	return float64(after.Mallocs-before.Mallocs) / n, float64(after.TotalAlloc-before.TotalAlloc) / n
}

// LeastAllocated is Allocated(runs, f) measured reps times, with each count the
// least of its measurements: what f itself allocates. The runtime allocates
// now and then on its own for the goroutines of a parallel loop, more often on
// a machine under load: with go test ./... running beside it, an Extend of one
// row allocated once more, about 112 bytes, in some measurements of 10 calls
// (step 13 of tasks/09-inference.md). Such an allocation only adds to a
// measurement, so the least of a few is f's own, and a test that compares two
// measurements, or one with a count, compares those. f is called
// reps·(runs + 1) times.
//
// Panics unless reps ≥ 1 and runs ≥ 1.
func LeastAllocated(reps, runs int, f func()) (allocs, bytes float64) {
	if reps < 1 {
		panic(fmt.Sprintf("testutil: LeastAllocated: %d measurements, want at least 1", reps))
	}
	allocs, bytes = math.Inf(1), math.Inf(1)
	for range reps {
		a, b := Allocated(runs, f)
		allocs, bytes = min(allocs, a), min(bytes, b)
	}
	return allocs, bytes
}
