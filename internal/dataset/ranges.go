package dataset

import (
	"fmt"
	"slices"
	"sort"
)

// Range is the positions [Lo, Hi) of a text, none if Hi ≤ Lo.
type Range struct{ Lo, Hi int }

// Ranges is a set of positions of a text, held as its runs (D6 of
// tasks/08-tinystories.md): sorted, disjoint, non-empty ranges with a gap
// between any two, so that every run is as long as it can be, and the number of
// positions before each run. A part of 550 million positions is then a few runs,
// not 4.4 GB of ints, and At finds its i-th position by a binary search over the
// counts. The zero value holds no position. Nothing changes a Ranges once it is
// made, so copies share its memory.
type Ranges struct {
	runs   []Range
	before []int // before[k]: the positions of runs[:k]
	n      int   // the positions of all the runs
}

// NewRanges returns the positions of runs, which come in order: each starts at
// or after the end of the one before. A run that is empty holds nothing and is
// dropped, and runs that touch are joined into one.
//
// Panics unless 0 ≤ Lo ≤ Hi for every run, and each starts at or after the
// end of the one before.
func NewRanges(runs ...Range) Ranges {
	var r Ranges
	end := 0 // the end of the run before, where the next may start
	for k, run := range runs {
		if run.Lo < end || run.Hi < run.Lo {
			panic(fmt.Sprintf("dataset: NewRanges: run %d is [%d, %d) after the end %d, want 0 ≤ Lo ≤ Hi and runs in order",
				k, run.Lo, run.Hi, end))
		}
		r.add(run)
		end = run.Hi
	}
	return r
}

// RangesOf returns the runs of pos, which is strictly ascending and
// non-negative, as every part of a Positions was before phase 8.
//
// Panics unless pos is so.
func RangesOf(pos []int) Ranges {
	var r Ranges
	for i, p := range pos {
		if p < 0 || i > 0 && p <= pos[i-1] {
			panic(fmt.Sprintf("dataset: RangesOf: position %d at index %d, want non-negative and strictly ascending positions", p, i))
		}
		r.add(Range{p, p + 1})
	}
	return r
}

// add appends the positions of run to r: nothing if run is empty, the last run
// made longer if run starts where it ends, and a new run otherwise. run starts
// at or after the end of r's last run, which the callers check or know.
func (r *Ranges) add(run Range) {
	if run.Hi <= run.Lo {
		return
	}
	if k := len(r.runs) - 1; k >= 0 && r.runs[k].Hi == run.Lo {
		r.runs[k].Hi = run.Hi
	} else {
		r.runs, r.before = append(r.runs, run), append(r.before, r.n)
	}
	r.n += run.Hi - run.Lo
}

// Len returns the number of positions.
func (r Ranges) Len() int { return r.n }

// At returns the i-th position in ascending order, List()[i], without the
// list: the run k that holds it is the last with before[k] ≤ i, by a binary
// search over the counts. So a uniform i is a uniform position, and
// r.At(rng.IntN(r.Len())) draws what list[rng.IntN(len(list))] drew.
//
// Panics unless 0 ≤ i < Len().
func (r Ranges) At(i int) int {
	if i < 0 || i >= r.n {
		panic(fmt.Sprintf("dataset: Ranges.At(%d) of %d positions", i, r.n))
	}
	k, found := slices.BinarySearch(r.before, i)
	if !found {
		k--
	}
	return r.runs[k].Lo + i - r.before[k]
}

// Contains reports whether p is one of the positions.
func (r Ranges) Contains(p int) bool {
	k := sort.Search(len(r.runs), func(k int) bool { return r.runs[k].Lo > p }) - 1 // the last run that starts at or before p
	return k >= 0 && p < r.runs[k].Hi
}

// Runs returns the runs, ascending, with a gap between any two: a copy, the
// caller's own.
func (r Ranges) Runs() []Range { return slices.Clone(r.runs) }

// List returns every position, ascending: Len() ints, so for a small part only,
// such as the val of the corpora of phases 4 to 7.
func (r Ranges) List() []int {
	pos := make([]int, 0, r.n)
	for _, run := range r.runs {
		for p := run.Lo; p < run.Hi; p++ {
			pos = append(pos, p)
		}
	}
	return pos
}

// From returns the positions of r from t0 on: those with at least t0 ids before
// them.
func (r Ranges) From(t0 int) Ranges {
	var out Ranges
	for _, run := range r.runs {
		out.add(Range{max(run.Lo, t0), run.Hi})
	}
	return out
}
