package tensor

import (
	"fmt"
	"runtime"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// workers are the numbers of goroutines at which the parallel paths are
// checked: testutil.Workers, which this package's tests cannot import, since
// testutil imports tensor.
var workers = []int{1, 2, 3, 8}

// atWorkers runs f at GOMAXPROCS w for each w of workers, with ParallelWork at
// 0, so that ForBlocks takes its parallel path at any size, and restores both.
func atWorkers(t *testing.T, f func(t *testing.T, w int)) {
	t.Helper()
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(0))
	defer func(w int) { ParallelWork = w }(ParallelWork)
	ParallelWork = 0
	for _, w := range workers {
		runtime.GOMAXPROCS(w)
		t.Run(fmt.Sprintf("%d workers", w), func(t *testing.T) { f(t, w) })
	}
}

// The waits of together. Where two units must meet, the wait is far beyond a
// goroutine's start, even on a loaded machine. Where they must not, it always
// runs out, so it is short.
const (
	meetWait  = 5 * time.Second
	apartWait = 50 * time.Millisecond
)

// together reports whether run, given a function of the unit, runs its units 0
// and 1 at the same time: each waits up to wait for the other to start. Units
// after 1 return at once.
func together(wait time.Duration, run func(fn func(i int))) bool {
	started := [2]chan struct{}{make(chan struct{}), make(chan struct{})}
	var met atomic.Int32
	run(func(i int) {
		if i > 1 {
			return
		}
		close(started[i])
		select {
		case <-started[1-i]:
			met.Add(1)
		case <-time.After(wait):
		}
	})
	return met.Load() == 2
}

// TestParallelFor: every unit runs exactly once, with fewer units than workers,
// as many, and more, and none for n ≤ 0. On one worker, or for one unit, the
// caller runs them in order, one after the other; on two or more, two units
// run at the same time. ParallelFor runs on GOMAXPROCS workers.
func TestParallelFor(t *testing.T) {
	for _, w := range workers {
		wait := apartWait
		if w > 1 {
			wait = meetWait
		}
		if got, want := together(wait, func(fn func(int)) { parallelForBy(2, w, fn) }), w > 1; got != want {
			t.Errorf("w = %d: units 0 and 1 ran at the same time: %v, want %v", w, got, want)
		}
		for _, n := range []int{-1, 0, 1, 2, 3, 8, 100} {
			counts := make([]atomic.Int32, max(n, 0))
			var (
				mu    sync.Mutex
				order []int
			)
			parallelForBy(n, w, func(i int) {
				counts[i].Add(1)
				mu.Lock()
				order = append(order, i)
				mu.Unlock()
			})
			for i := range counts {
				if c := counts[i].Load(); c != 1 {
					t.Errorf("w = %d, n = %d: unit %d ran %d times, want once", w, n, i, c)
				}
			}
			if (w == 1 || n == 1) && !slices.IsSorted(order) {
				t.Errorf("w = %d, n = %d: the units ran in the order %v, want ascending", w, n, order)
			}
		}
	}
	atWorkers(t, func(t *testing.T, w int) {
		counts := make([]atomic.Int32, 20)
		ParallelFor(len(counts), func(i int) { counts[i].Add(1) })
		for i := range counts {
			if c := counts[i].Load(); c != 1 {
				t.Errorf("ParallelFor: unit %d ran %d times, want once", i, c)
			}
		}
		if w > 1 && !together(meetWait, func(fn func(int)) { ParallelFor(2, fn) }) {
			t.Error("ParallelFor: units 0 and 1 did not run at the same time")
		}
	})
}

// TestForBlocks: on the parallel path the blocks cover [0, n) without overlap,
// each once, all of size size but the last, which is cut at n. On the serial
// path [0, n) is one block, and n = 0 none. The parallel path starts at work =
// ParallelWork, where two blocks run at the same time, and below it they are
// one.
func TestForBlocks(t *testing.T) {
	func() {
		defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(2))
		blocks := func(work int) func(fn func(int)) {
			return func(fn func(int)) { ForBlocks(2, 1, work, func(lo, _ int) { fn(lo) }) }
		}
		if !together(meetWait, blocks(ParallelWork)) {
			t.Error("ForBlocks at work = ParallelWork: blocks 0 and 1 did not run at the same time")
		}
		if together(apartWait, blocks(ParallelWork-1)) {
			t.Error("ForBlocks at work = ParallelWork − 1: blocks 0 and 1 ran at the same time")
		}
	}()
	for _, tt := range []struct {
		n, size int
		want    [][2]int
	}{
		{0, 3, nil},
		{1, 3, [][2]int{{0, 1}}},
		{3, 3, [][2]int{{0, 3}}},
		{7, 3, [][2]int{{0, 3}, {3, 6}, {6, 7}}},
		{4, 1, [][2]int{{0, 1}, {1, 2}, {2, 3}, {3, 4}}},
	} {
		var serial, whole [][2]int
		if tt.n > 0 {
			whole = [][2]int{{0, tt.n}}
		}
		ForBlocks(tt.n, tt.size, ParallelWork-1, func(lo, hi int) { serial = append(serial, [2]int{lo, hi}) })
		if !slices.Equal(serial, whole) {
			t.Errorf("ForBlocks(%d, %d), serial: blocks %v, want %v", tt.n, tt.size, serial, whole)
		}
		atWorkers(t, func(t *testing.T, w int) {
			var (
				mu  sync.Mutex
				got [][2]int
			)
			ForBlocks(tt.n, tt.size, 0, func(lo, hi int) {
				mu.Lock()
				got = append(got, [2]int{lo, hi})
				mu.Unlock()
			})
			slices.SortFunc(got, func(a, b [2]int) int { return a[0] - b[0] })
			if !slices.Equal(got, tt.want) {
				t.Errorf("ForBlocks(%d, %d), parallel: blocks %v, want %v", tt.n, tt.size, got, tt.want)
			}
		})
	}
	testPanics(t, []panicCase{
		{"blocks of 0", func() { ForBlocks(3, 0, 0, func(int, int) {}) }},
		{"0 workers", func() { parallelForBy(3, 0, func(int) {}) }},
	})
}

// TestForChunks: from n = ParallelWork, chunks of Chunk entries, the last cut
// at n, two of them at the same time; below it, one block of all.
func TestForChunks(t *testing.T) {
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(2))
	defer func(w int) { ParallelWork = w }(ParallelWork)
	ParallelWork = 2 * Chunk
	var (
		mu  sync.Mutex
		got [][2]int
	)
	ForChunks(2*Chunk+1, func(lo, hi int) {
		mu.Lock()
		got = append(got, [2]int{lo, hi})
		mu.Unlock()
	})
	slices.SortFunc(got, func(a, b [2]int) int { return a[0] - b[0] })
	if want := [][2]int{{0, Chunk}, {Chunk, 2 * Chunk}, {2 * Chunk, 2*Chunk + 1}}; !slices.Equal(got, want) {
		t.Errorf("ForChunks(%d): chunks %v, want %v", 2*Chunk+1, got, want)
	}
	got = nil
	ForChunks(2*Chunk-1, func(lo, hi int) { got = append(got, [2]int{lo, hi}) })
	if want := [][2]int{{0, 2*Chunk - 1}}; !slices.Equal(got, want) {
		t.Errorf("ForChunks(%d): chunks %v, want %v", 2*Chunk-1, got, want)
	}
	chunks := func(n int) func(fn func(int)) {
		return func(fn func(int)) { ForChunks(n, func(lo, _ int) { fn(lo / Chunk) }) }
	}
	if !together(meetWait, chunks(2*Chunk)) {
		t.Errorf("ForChunks(%d) at ParallelWork %[1]d: chunks 0 and 1 did not run at the same time", 2*Chunk)
	}
	if together(apartWait, chunks(2*Chunk-1)) {
		t.Errorf("ForChunks(%d) at ParallelWork %d: chunks 0 and 1 ran at the same time", 2*Chunk-1, 2*Chunk)
	}
}

// TestElementwiseParallel: D9 of tasks/08-tinystories.md. The flat loop of two
// contiguous tensors of one shape runs in chunks, on every core above
// ParallelWork. At three chunks and a short one, each op gives the bits of a
// plain loop at every number of workers.
func TestElementwiseParallel(t *testing.T) {
	r := NewRNG(1)
	n := 3*Chunk + 17
	a, b := Randn(r, n), Randn(r, n)
	for _, op := range []struct {
		name string
		f    func(a, b *Tensor) *Tensor
		x    func(x, y float32) float32
	}{
		{"Add", Add, func(x, y float32) float32 { return x + y }},
		{"Sub", Sub, func(x, y float32) float32 { return x - y }},
		{"Mul", Mul, func(x, y float32) float32 { return x * y }},
		{"Div", Div, func(x, y float32) float32 { return x / y }},
	} {
		want := make([]float32, n)
		for i := range want {
			want[i] = op.x(a.Data[i], b.Data[i])
		}
		atWorkers(t, func(t *testing.T, w int) {
			if differ := bitDiffs(op.f(a, b).Data, want); differ > 0 {
				t.Errorf("%s: %d of %d elements differ from a plain loop", op.name, differ, n)
			}
		})
	}
}

// TestMatMulSerial: MatMulSerial gives MatMul's bits on both sides of
// parallelMin, where MatMul itself runs on every core, and views as inputs are
// copied as MatMul copies them. It panics as MatMul does.
func TestMatMulSerial(t *testing.T) {
	for _, s := range []matmulShape{{3, 5, 2}, {67, 64, 65}} {
		a, b := s.inputs()
		x, y := FromSlice(a, s.m, s.k), FromSlice(b, s.k, s.n)
		if differ := bitDiffs(MatMulSerial(x, y).Data, MatMul(x, y).Data); differ > 0 {
			t.Errorf("%v: %d of %d elements differ from MatMul", s, differ, s.m*s.n)
		}
		yt := FromSlice(b, s.n, s.k).Transpose(0, 1) // a k×n view
		if differ := bitDiffs(MatMulSerial(x, yt).Data, MatMul(x, yt).Data); differ > 0 {
			t.Errorf("%v with a view: %d of %d elements differ from MatMul", s, differ, s.m*s.n)
		}
	}
	testPanics(t, []panicCase{
		{"inner dimensions differ", func() { MatMulSerial(New(2, 3), New(2, 3)) }},
		{"a is 1-D", func() { MatMulSerial(New(3), New(3, 2)) }},
	})
}

// BenchmarkParallelFor measures what a call of ParallelFor costs beyond its
// work, D7's choice of goroutines started per call over a pool. "empty/n" runs
// n units that do nothing, on GOMAXPROCS goroutines: the caller may run them
// all before the others start, so it measures little more than starting them.
// At n = 1 the caller runs the unit alone. "wake" runs one unit per goroutine,
// each waiting until all have started, so every thread must wake and run, as
// in a call with work.
func BenchmarkParallelFor(b *testing.B) {
	for _, n := range []int{1, 8, 128} {
		b.Run(fmt.Sprintf("empty/%d", n), func(b *testing.B) {
			for b.Loop() {
				ParallelFor(n, func(int) {})
			}
		})
	}
	b.Run("wake", func(b *testing.B) {
		n := runtime.GOMAXPROCS(0)
		for b.Loop() {
			var started atomic.Int32
			ParallelFor(n, func(int) {
				started.Add(1)
				for started.Load() < int32(n) {
					runtime.Gosched()
				}
			})
		}
	})
}
