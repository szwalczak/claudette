package tensor

import (
	"fmt"
	"runtime"
	"sync"
	"sync/atomic"
)

// Parallel work outside MatMul (D7 and D8 of tasks/08-tinystories.md). An op
// cuts its work into units fixed by the data, such as rows, columns, (window,
// head) pairs or chunks of a fixed size, never by the number of workers. Each
// unit runs the serial loop's arithmetic restricted to it, and writes only what
// is its own. So the result is the serial loop's, whether one goroutine runs
// the loop whole or many run its units, and whichever runs which (derivation
// 2).

// ParallelWork is the work, in entries, from which ForBlocks runs on every
// core: 2¹⁵ entries, which Add computes in 47 µs on one core and in 28 µs on
// eight. Below it the op runs its serial loop on the calling goroutine. A call
// that wakes the other threads costs about 4 µs, and Add gains from 2¹⁴
// entries, GELU from 2¹³; a training step takes the same time at any threshold
// from 2¹³ to 2¹⁵ (step 2 of tasks/08-tinystories.md). It is a variable so that
// a test can set it to 0, and a tiny model takes every parallel path, or to
// math.MaxInt, and every op runs its serial loop. MatMul has its own
// threshold, parallelMin.
var ParallelWork = 1 << 15

// Chunk is the number of entries in a unit of an elementwise op: 16 KB of
// float32, which stays in a core's L1 cache with its inputs, and takes from
// 6 µs (Add) to 24 µs (GELU) on one core.
const Chunk = 1 << 12

// ParallelFor runs fn(0), fn(1), …, fn(n−1), each once, on up to
// runtime.GOMAXPROCS(0) goroutines at once, and returns when every call has
// returned (D7). The goroutines take the next i from a shared counter, so
// faster cores take more, and the caller is one of them. The calls may run in
// any order and at the same time, so fn(i) must write nothing that another
// fn(j) reads or writes. fn must not panic: a panic on another goroutine ends
// the program, and no caller can recover it, so an op checks its inputs before.
// A unit that calls MatMul would only start goroutines for products too short
// to pay for them; it calls MatMulSerial. For n ≤ 0 it calls nothing.
func ParallelFor(n int, fn func(i int)) { parallelForBy(n, runtime.GOMAXPROCS(0), fn) }

// parallelForBy is ParallelFor on up to w goroutines, the caller included. No
// more goroutines start than there are units: the others would only start and
// find nothing left to take. With w = 1 or n = 1 the caller runs every unit in
// order.
//
// Panics if w < 1: the caller would do all the work alone.
func parallelForBy(n, w int, fn func(i int)) {
	if w < 1 {
		panic(fmt.Sprintf("tensor: %d workers, want at least 1", w))
	}
	var next atomic.Int64 // the next unit to take
	work := func() {
		for {
			i := int(next.Add(1)) - 1 // Add returns the new value
			if i >= n {
				return
			}
			fn(i)
		}
	}
	var wg sync.WaitGroup
	for range min(w, n) - 1 {
		wg.Go(work)
	}
	work()
	wg.Wait()
}

// ForBlocks runs fn over [0, n). If work ≥ ParallelWork it runs fn(lo, hi)
// for the blocks [0, size), [size, 2·size), … that cover [0, n), the last one
// cut at n, through ParallelFor, whose rule fn must keep: a block writes only
// what is its own. Otherwise it calls fn(0, n) once, on the calling goroutine:
// the serial loop. So fn(lo, hi) must be the serial loop restricted to
// [lo, hi), which gives the same bits on any blocks (derivation 2). work is the
// size of the whole op, in entries: of its output, or of its input for a sum.
// For n ≤ 0 it calls nothing.
//
// Panics unless size ≥ 1.
func ForBlocks(n, size, work int, fn func(lo, hi int)) {
	if size < 1 {
		panic(fmt.Sprintf("tensor: ForBlocks: blocks of %d, want at least 1", size))
	}
	if work < ParallelWork {
		if n > 0 {
			fn(0, n)
		}
		return
	}
	ParallelFor((n+size-1)/size, func(i int) {
		lo := i * size
		fn(lo, min(lo+size, n))
	})
}

// ForChunks is ForBlocks over the n entries of an elementwise op, in chunks of
// Chunk entries: on every core once n ≥ ParallelWork.
func ForChunks(n int, fn func(lo, hi int)) { ForBlocks(n, Chunk, n, fn) }
