package testutil

import (
	"math"
	"runtime"
	"testing"

	"tolk/internal/tensor"
)

// Workers are the numbers of goroutines at which a parallel op must give the
// bits of its serial loop (D8 of tasks/08-tinystories.md): the caller alone,
// two, an odd number that divides few counts of units, and the M3's eight
// cores.
var Workers = []int{1, 2, 3, 8}

// SameAtWorkers fails t unless f gives the same bits at every number of
// workers as on the serial loops. It runs f first at GOMAXPROCS 1 with
// tensor.ParallelWork above any op, so that every op runs its serial loop
// whole, as one block: the reference. Then it sets ParallelWork to 0, so that
// every op with more than one unit runs its units through tensor.ParallelFor,
// however small, and runs f at GOMAXPROCS w for each w of Workers. A unit that
// reads or writes outside its own part then shows, as well as a race. f
// returns the numbers to compare; a float32 converts to a float64
// exactly. They are compared by their bits, so a NaN equals the same NaN, and
// −0 differs from +0. f must start from the same state at each call, such as a
// model made from a seed. Both settings are restored at the end. They are the
// process's, so the test that calls SameAtWorkers must not run in parallel
// with others (no t.Parallel).
func SameAtWorkers(t testing.TB, f func() []float64) {
	t.Helper()
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(1))
	defer func(w int) { tensor.ParallelWork = w }(tensor.ParallelWork)
	tensor.ParallelWork = math.MaxInt
	want := f()
	tensor.ParallelWork = 0
	for _, w := range Workers {
		runtime.GOMAXPROCS(w)
		got := f()
		if len(got) != len(want) {
			t.Errorf("%d workers: %d numbers, the serial loops %d", w, len(got), len(want))
			continue
		}
		for i := range got {
			if math.Float64bits(got[i]) != math.Float64bits(want[i]) {
				t.Errorf("%d workers: number %d of %d is %v, the serial loops give %v", w, i, len(got), got[i], want[i])
				break
			}
		}
	}
}

// Float64s returns the entries of every tensor, one after the other, as
// float64: what SameAtWorkers compares.
func Float64s(ts ...*tensor.Tensor) []float64 {
	var xs []float64
	for _, t := range ts {
		for _, x := range t.Contiguous().Data {
			xs = append(xs, float64(x))
		}
	}
	return xs
}
