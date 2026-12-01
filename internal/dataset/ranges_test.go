package dataset_test

import (
	"fmt"
	"math"
	"reflect"
	"slices"
	"strings"
	"testing"

	"tolk/internal/dataset"
	"tolk/internal/tensor"
)

type r = dataset.Range

// randomPositions returns an ascending list of positions of [0, n), in runs of
// random lengths with gaps of random lengths: a chain that stays in or out of the
// list with probability stay at each position.
func randomPositions(rng *tensor.RNG, n int, stay float64) []int {
	var pos []int
	in := rng.Float64() < 0.5
	for p := range n {
		if rng.Float64() >= stay {
			in = !in
		}
		if in {
			pos = append(pos, p)
		}
	}
	return pos
}

// checkRanges checks every method of got against the list of positions want: Len,
// List, At at every index, Contains at every position around them, and that the
// runs are want's maximal runs, in order, with a gap between any two.
func checkRanges(t *testing.T, got dataset.Ranges, want []int) {
	t.Helper()
	if got.Len() != len(want) {
		t.Fatalf("Len() = %d, want %d", got.Len(), len(want))
	}
	if list := got.List(); !slices.Equal(list, want) {
		t.Fatalf("List() = %v, want %v", list, want)
	}
	for i, p := range want {
		if at := got.At(i); at != p {
			t.Fatalf("At(%d) = %d, want %d", i, at, p)
		}
	}
	end := 0
	if len(want) > 0 {
		end = want[len(want)-1] + 3
	}
	for p := -2; p < end; p++ {
		if in, want := got.Contains(p), slices.Contains(want, p); in != want {
			t.Fatalf("Contains(%d) = %v, want %v", p, in, want)
		}
	}
	var runs []dataset.Range // want's maximal runs
	for i, p := range want {
		if i > 0 && p == want[i-1]+1 {
			runs[len(runs)-1].Hi++
		} else {
			runs = append(runs, r{Lo: p, Hi: p + 1})
		}
	}
	if got := got.Runs(); !slices.Equal(got, runs) {
		t.Fatalf("Runs() = %v, want %v", got, runs)
	}
}

func TestRanges(t *testing.T) {
	tests := []struct {
		name string
		runs []dataset.Range
		want []int
	}{
		{"none", nil, nil},
		{"one position at 0", []dataset.Range{{0, 1}}, []int{0}},
		{"one position", []dataset.Range{{7, 8}}, []int{7}},
		{"runs with gaps", []dataset.Range{{0, 3}, {5, 6}, {9, 12}}, []int{0, 1, 2, 5, 9, 10, 11}},
		{"empty runs are dropped", []dataset.Range{{0, 0}, {2, 4}, {4, 4}, {6, 6}, {8, 9}}, []int{2, 3, 8}},
		{"runs that touch are joined", []dataset.Range{{1, 3}, {3, 5}, {5, 6}, {8, 9}, {9, 10}}, []int{1, 2, 3, 4, 5, 8, 9}},
		{"touching across an empty run", []dataset.Range{{1, 3}, {3, 3}, {3, 4}}, []int{1, 2, 3}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			checkRanges(t, dataset.NewRanges(tt.runs...), tt.want)
			checkRanges(t, dataset.RangesOf(tt.want), tt.want)
		})
	}
	var zero dataset.Ranges
	checkRanges(t, zero, nil)
}

// TestRangesOfRandomLists: a list and its runs hold the same positions, and the
// runs of a list are built only from it: RangesOf of a Ranges' list is the Ranges.
func TestRangesOfRandomLists(t *testing.T) {
	for seed := range uint64(50) {
		rng := tensor.NewRNG(seed)
		pos := randomPositions(rng, 1+rng.IntN(500), []float64{0.5, 0.9, 0.99}[seed%3])
		got := dataset.RangesOf(pos)
		checkRanges(t, got, pos)
		if again := dataset.RangesOf(got.List()); !reflect.DeepEqual(again, got) {
			t.Fatalf("seed %d: RangesOf of the list is %v, not %v", seed, again, got)
		}
		if again := dataset.NewRanges(got.Runs()...); !reflect.DeepEqual(again, got) {
			t.Fatalf("seed %d: NewRanges of the runs is %v, not %v", seed, again, got)
		}
	}
}

// TestRangesDrawAsTheList: trainer.Run draws train.At(rng.IntN(train.Len())), where
// it drew train[rng.IntN(len(train))] from a list. The two pick the same position
// for 10⁵ draws of one seed, on positions with gaps.
func TestRangesDrawAsTheList(t *testing.T) {
	pos := randomPositions(tensor.NewRNG(1), 100_000, 0.999)
	r := dataset.RangesOf(pos)
	t.Logf("%d positions in %d runs", r.Len(), len(r.Runs()))
	fromList, fromRanges := tensor.NewRNG(2), tensor.NewRNG(2)
	for k := range 100_000 {
		if a, b := pos[fromList.IntN(len(pos))], r.At(fromRanges.IntN(r.Len())); a != b {
			t.Fatalf("draw %d: %d from the list, %d from the runs", k, a, b)
		}
	}
}

func TestRangesFrom(t *testing.T) {
	s := dataset.NewRanges(r{0, 3}, r{5, 6}, r{9, 12})
	tests := []struct {
		t0   int
		want []int
	}{
		{-5, []int{0, 1, 2, 5, 9, 10, 11}},
		{0, []int{0, 1, 2, 5, 9, 10, 11}},
		{1, []int{1, 2, 5, 9, 10, 11}},
		{3, []int{5, 9, 10, 11}},
		{6, []int{9, 10, 11}},
		{11, []int{11}},
		{12, nil},
	}
	for _, tt := range tests {
		t.Run(fmt.Sprint(tt.t0), func(t *testing.T) { checkRanges(t, s.From(tt.t0), tt.want) })
	}
}

// TestRangesRunsIsACopy: nothing changes a Ranges once it is made, not even a
// change to what Runs returned.
func TestRangesRunsIsACopy(t *testing.T) {
	s := dataset.NewRanges(r{0, 3}, r{5, 6})
	s.Runs()[0].Hi = 100
	checkRanges(t, s, []int{0, 1, 2, 5})
}

// TestRangesPanics: every bad argument panics in the check of its own function,
// with dataset's message, and not further on, in an index out of range.
func TestRangesPanics(t *testing.T) {
	s := dataset.NewRanges(r{2, 5})
	for name, f := range map[string]func(){
		"NewRanges: a negative position":       func() { dataset.NewRanges(r{-1, 3}) },
		"NewRanges: Lo > Hi":                   func() { dataset.NewRanges(r{5, 3}) },
		"NewRanges: an empty run with Lo > Hi": func() { dataset.NewRanges(r{0, 2}, r{4, 3}) },
		"NewRanges: overlapping runs":          func() { dataset.NewRanges(r{0, 5}, r{4, 8}) },
		"NewRanges: runs out of order":         func() { dataset.NewRanges(r{6, 8}, r{0, 2}) },
		"NewRanges: an empty run inside":       func() { dataset.NewRanges(r{0, 5}, r{3, 3}) },
		"RangesOf: a negative position":        func() { dataset.RangesOf([]int{-1, 0}) },
		"RangesOf: a repeat":                   func() { dataset.RangesOf([]int{1, 2, 2}) },
		"RangesOf: descending":                 func() { dataset.RangesOf([]int{3, 2}) },
		"At(−1)":                               func() { s.At(-1) },
		"At(Len())":                            func() { s.At(s.Len()) },
		"At(0) of none":                        func() { dataset.Ranges{}.At(0) },
	} {
		func() {
			defer func() {
				if r := recover(); !strings.HasPrefix(fmt.Sprint(r), "dataset: ") {
					t.Errorf("%s: panic %v, want dataset's own", name, r)
				}
			}()
			f()
		}()
	}
}

// keepList is KeepChunks and KeepSegments before phase 8, which walked a list of
// positions (step 10 of tasks/04-mlp.md, D10 of tasks/07-gpt.md): the reference
// that the walk over runs has to keep, position for position.
func keepList(pos []int, frac float64, seed uint64, segment func(t int) int) []int {
	var segs []int
	for _, t := range pos {
		if c := segment(t); len(segs) == 0 || segs[len(segs)-1] != c {
			segs = append(segs, c)
		}
	}
	rng := tensor.NewRNG(seed) // the shuffle of Parts
	for i := len(segs) - 1; i > 0; i-- {
		j := rng.IntN(i + 1)
		segs[i], segs[j] = segs[j], segs[i]
	}
	kept := map[int]bool{}
	for _, c := range segs[:int(math.Floor(float64(len(segs))*frac*(1+1e-12)))] {
		kept[c] = true
	}
	var out []int
	for _, t := range pos {
		if kept[segment(t)] {
			out = append(out, t)
		}
	}
	return out
}

// TestKeepAsTheList: KeepChunks and KeepSegments walk the runs of pos, and keep
// what the walk over its list kept, on random positions with runs that start and
// end inside a segment, two runs in one segment, and segments that are empty or
// that pos does not touch.
func TestKeepAsTheList(t *testing.T) {
	for seed := range uint64(60) {
		rng := tensor.NewRNG(seed)
		total := 1 + rng.IntN(3000)
		pos := randomPositions(rng, total, []float64{0.5, 0.95, 0.995}[seed%3])
		chunk := 1 + rng.IntN(100)
		var starts []int // segments of 0 to 2·chunk positions, empty ones among them
		for s := 0; s < total; s += rng.IntN(2 * chunk) {
			starts = append(starts, s)
		}
		segment := func(t int) int { c, _ := slices.BinarySearch(starts, t+1); return c - 1 }
		for _, frac := range []float64{0, 0.1, 0.5, 0.7, 1} {
			got := dataset.KeepChunks(dataset.RangesOf(pos), chunk, frac, seed).List()
			if want := keepList(pos, frac, seed, func(t int) int { return t / chunk }); !slices.Equal(got, want) {
				t.Fatalf("seed %d, chunk %d, frac %v: KeepChunks keeps %d positions, the list's walk %d, or others",
					seed, chunk, frac, len(got), len(want))
			}
			got = dataset.KeepSegments(dataset.RangesOf(pos), starts, frac, seed).List()
			if want := keepList(pos, frac, seed, segment); !slices.Equal(got, want) {
				t.Fatalf("seed %d, starts %v, frac %v: KeepSegments keeps %d positions, the list's walk %d, or others",
					seed, starts, frac, len(got), len(want))
			}
		}
	}
}
