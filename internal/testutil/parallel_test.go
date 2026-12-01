package testutil

import (
	"math"
	"runtime"
	"slices"
	"testing"

	"tolk/internal/tensor"
)

// TestSameAtWorkers: f runs first on the serial loops at GOMAXPROCS 1, then
// with every parallel path at each count of Workers, and both settings are put
// back. Numbers of the same bits pass, a NaN among them; a number that
// differs, a zero that changes its sign, or a count that differs, fails.
func TestSameAtWorkers(t *testing.T) {
	procs, work := runtime.GOMAXPROCS(0), tensor.ParallelWork
	type setting struct{ procs, work int }
	var got []setting
	var r recorder
	SameAtWorkers(&r, func() []float64 {
		got = append(got, setting{runtime.GOMAXPROCS(0), tensor.ParallelWork})
		return []float64{1, math.NaN(), -2}
	})
	if r.failed {
		t.Error("SameAtWorkers failed an f that gives the same numbers")
	}
	want := []setting{{1, math.MaxInt}}
	for _, w := range Workers {
		want = append(want, setting{w, 0})
	}
	if !slices.Equal(got, want) {
		t.Errorf("f ran at (GOMAXPROCS, ParallelWork) %v, want %v", got, want)
	}
	if runtime.GOMAXPROCS(0) != procs || tensor.ParallelWork != work {
		t.Errorf("after SameAtWorkers: GOMAXPROCS %d and ParallelWork %d, want %d and %d",
			runtime.GOMAXPROCS(0), tensor.ParallelWork, procs, work)
	}

	for _, tt := range []struct {
		name string
		f    func() []float64
	}{
		{"a number that depends on the workers", func() []float64 {
			return []float64{1, float64(runtime.GOMAXPROCS(0))}
		}},
		{"a zero that changes its sign", func() []float64 {
			if tensor.ParallelWork == 0 {
				return []float64{math.Copysign(0, -1)}
			}
			return []float64{0}
		}},
		{"a count that depends on the workers", func() []float64 {
			return make([]float64, runtime.GOMAXPROCS(0))
		}},
	} {
		var r recorder
		SameAtWorkers(&r, tt.f)
		if !r.failed {
			t.Errorf("SameAtWorkers passed %s", tt.name)
		}
	}
}

// TestFloat64s: the entries of every tensor in turn, each exact, a view's in
// its row-major order, and none for no tensors.
func TestFloat64s(t *testing.T) {
	a := tensor.FromSlice([]float32{0.1}, 1)
	b := tensor.FromSlice([]float32{1, 2, 3, 4, 5, 6}, 2, 3)
	got := Float64s(a, b.Transpose(0, 1))
	if want := []float64{float64(float32(0.1)), 1, 4, 2, 5, 3, 6}; !slices.Equal(got, want) {
		t.Errorf("Float64s = %v, want %v", got, want)
	}
	if got := Float64s(); len(got) != 0 {
		t.Errorf("Float64s() = %v, want none", got)
	}
}
