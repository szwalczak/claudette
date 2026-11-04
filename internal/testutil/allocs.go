package testutil

import (
	"fmt"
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
