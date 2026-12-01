package dataset_test

import (
	"fmt"
	"maps"
	"math"
	"reflect"
	"slices"
	"strings"
	"testing"
	"unicode/utf8"

	"tolk/internal/dataset"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// numChunks returns how many chunks of the given size the ascending positions
// pos touch.
func numChunks(pos []int, chunk int) int {
	n := 0
	for i, x := range pos {
		if i == 0 || x/chunk != pos[i-1]/chunk {
			n++
		}
	}
	return n
}

// partOf returns the part of every position of [0, total) in s (0: Train,
// 1: Val, 2: Test), after checking that each part is strictly ascending and
// that together they hold every position of [0, total) once.
func partOf(t *testing.T, s dataset.Positions, total int) []int {
	t.Helper()
	part := make([]int, total) // 1 + the index of the part of every position; 0: in none
	for p, r := range []dataset.Ranges{s.Train, s.Val, s.Test} {
		pos := r.List()
		for i, x := range pos {
			switch {
			case x < 0 || x >= total:
				t.Fatalf("part %d: position %d is outside [0, %d)", p, x, total)
			case i > 0 && x <= pos[i-1]:
				t.Fatalf("part %d is not strictly ascending at index %d", p, i)
			case part[x] != 0:
				t.Fatalf("position %d is in parts %d and %d", x, part[x]-1, p)
			}
			part[x] = p + 1
		}
	}
	for x := range part {
		if part[x] == 0 {
			t.Fatalf("position %d is in no part", x)
		}
		part[x]--
	}
	return part
}

// checkChunks checks the contract of ChunkSplit on s: each part is strictly
// ascending, together they hold every position of [0, total) once, every chunk
// lies whole in one part, and Val and Test touch nVal and nTest chunks.
func checkChunks(t *testing.T, s dataset.Positions, total, chunk, nVal, nTest int) {
	t.Helper()
	part := partOf(t, s, total)
	for x, p := range part {
		if x%chunk != 0 && p != part[x-1] {
			t.Fatalf("chunk %d is cut at position %d", x/chunk, x)
		}
	}
	if gotVal, gotTest := numChunks(s.Val.List(), chunk), numChunks(s.Test.List(), chunk); gotVal != nVal || gotTest != nTest {
		t.Errorf("val and test hold %d and %d chunks, want %d and %d", gotVal, gotTest, nVal, nTest)
	}
}

func TestChunkSplit(t *testing.T) {
	tests := []struct {
		name              string
		total, chunk      int
		valFrac, testFrac float64
		nVal, nTest       int // chunks
	}{
		{"Tiny Shakespeare size", 1115394, 1000, 0.1, 0.1, 111, 111},
		{"Pan Tadeusz size", 445642, 1000, 0.1, 0.1, 44, 44},
		{"a short last chunk", 2500, 1000, 0.34, 0.34, 1, 1},
		{"a text shorter than a chunk is one train chunk", 10, 1000, 0.1, 0.1, 0, 0},
		{"fractions of 0: all train", 100, 10, 0, 0, 0, 0},
		{"valFrac 1: all val", 100, 10, 1, 0, 10, 0},
		{"chunks of one position", 50, 1, 0.2, 0.3, 10, 15},
		// In float64, 90·0.7 is 62.99999999999999: without the nudge, 62.
		{"floors exact for decimal fractions", 90, 1, 0.3, 0.7, 27, 63},
		{"empty text", 0, 1000, 0.1, 0.1, 0, 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s := dataset.ChunkSplit(tt.total, tt.chunk, tt.valFrac, tt.testFrac, 1)
			checkChunks(t, s, tt.total, tt.chunk, tt.nVal, tt.nTest)
		})
	}
}

func TestChunkSplitSeeds(t *testing.T) {
	split := func(seed uint64) dataset.Positions { return dataset.ChunkSplit(1115394, 1000, 0.1, 0.1, seed) }
	if !reflect.DeepEqual(split(1), split(1)) {
		t.Error("the same seed gives two different splits")
	}
	if a, b := split(1), split(2); slices.Equal(a.Val.List(), b.Val.List()) || slices.Equal(a.Test.List(), b.Test.List()) {
		t.Error("seeds 1 and 2 give the same val or test part")
	}
}

// TestChunkSplitShuffleIsUniform: with 3 chunks, one each in val and test, a
// split is an order of the shuffle, and each of the 3! = 6 orders must come up
// about equally often over 6,000 seeds: 1,000 ± 29 times (binomial, p = 1/6),
// so ±150 is 5 standard deviations. A shuffle with j = ⌊u·i⌋ (Sattolo's, which
// makes only cycles) would give 2 of the 6 orders.
func TestChunkSplitShuffleIsUniform(t *testing.T) {
	counts := map[[2]int]int{} // (the val chunk, the test chunk) → how often
	for seed := range uint64(6000) {
		s := dataset.ChunkSplit(3, 1, 1.0/3, 1.0/3, seed)
		counts[[2]int{s.Val.At(0), s.Test.At(0)}]++
	}
	if len(counts) != 6 {
		t.Errorf("%d of the 6 orders come up: %v", len(counts), counts)
	}
	for order, n := range counts {
		if !(math.Abs(float64(n)-1000) <= 150) {
			t.Errorf("val, test = %v comes up %d times in 6,000, want 1,000 ± 150", order, n)
		}
	}
}

func TestChunkSplitBadArgumentsPanic(t *testing.T) {
	tests := []struct {
		total, chunk      int
		valFrac, testFrac float64
	}{
		{100, 0, 0.1, 0.1},
		{100, -1, 0.1, 0.1},
		{-1, 10, 0.1, 0.1},
		{100, 10, -0.1, 0.1},
		{100, 10, 0.1, -0.1},
		{100, 10, math.NaN(), 0.1},
		{100, 10, 0.1, math.NaN()},
		{100, 10, math.Inf(1), 0},
		{100, 10, 0.6, 0.5}, // a sum above 1
	}
	for _, tt := range tests {
		testutil.MustPanic(t, fmt.Sprintf("ChunkSplit%v", tt), func() {
			dataset.ChunkSplit(tt.total, tt.chunk, tt.valFrac, tt.testFrac, 1)
		})
	}
}

// TestChunkSplitReferenceSizes reproduces the split of the planning simulation
// (the reference values of tasks/04-mlp.md). It depends on the corpora only
// through their lengths, so it reads none. The sizes after From(16) say which
// part holds the first chunk (Shakespeare: test; Pan Tadeusz: train) and the
// sizes before it which part holds the short last one (train in both), so they
// check the shuffle too.
func TestChunkSplitReferenceSizes(t *testing.T) {
	tests := []struct {
		name           string
		total          int
		chunks         [3]int // train, val, test
		sizes, sizes16 [3]int // positions, before and after From(16)
	}{
		{"shakespeare", 1115394, [3]int{894, 111, 111}, [3]int{893394, 111000, 111000}, [3]int{893394, 111000, 110984}},
		{"pan-tadeusz", 445642, [3]int{358, 44, 44}, [3]int{357642, 44000, 44000}, [3]int{357626, 44000, 44000}},
	}
	lens := func(s dataset.Positions) [3]int { return [3]int{s.Train.Len(), s.Val.Len(), s.Test.Len()} }
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s := dataset.ChunkSplit(tt.total, 1000, 0.1, 0.1, 1)
			if got := [3]int{numChunks(s.Train.List(), 1000), numChunks(s.Val.List(), 1000), numChunks(s.Test.List(), 1000)}; got != tt.chunks {
				t.Errorf("chunks: train / val / test %v, want %v", got, tt.chunks)
			}
			if got := lens(s); got != tt.sizes {
				t.Errorf("positions: train / val / test %v, want %v", got, tt.sizes)
			}
			if got := lens(s.From(16)); got != tt.sizes16 {
				t.Errorf("positions after From(16): train / val / test %v, want %v", got, tt.sizes16)
			}
		})
	}
}

// TestChunkSplitContextsAcrossParts checks a claim of D1: with n = 8, under 1%
// of the targets of each part have a context that reaches into a chunk of
// another part. Only the first 8 positions of a chunk can, and only when the
// chunk before is in another part: about 0.8% · 0.9 for val and test, and
// 0.8% · 0.2 for train. The context ids[t−8 : t] spans at most two chunks, so
// it reaches into another part exactly when position t−8 is in one.
func TestChunkSplitContextsAcrossParts(t *testing.T) {
	const total, n = 1115394, 8
	s := dataset.ChunkSplit(total, 1000, 0.1, 0.1, 1)
	part := make([]int, total)
	for p, r := range []dataset.Ranges{s.Train, s.Val, s.Test} {
		for _, x := range r.List() {
			part[x] = p
		}
	}
	s16 := s.From(16)
	for p, r := range []dataset.Ranges{s16.Train, s16.Val, s16.Test} {
		pos := r.List()
		across := 0
		for _, x := range pos {
			if part[x-n] != p {
				across++
			}
		}
		share := float64(across) / float64(len(pos))
		t.Logf("part %d: %d of %d targets (%.2f%%) have a context reaching into another part", p, across, len(pos), 100*share)
		if !(share < 0.01) {
			t.Errorf("part %d: %.2f%% of the contexts reach into another part, want under 1%%", p, 100*share)
		}
	}
}

func TestPositionsFrom(t *testing.T) {
	positions := func(train, val, test []int) dataset.Positions {
		return dataset.Positions{Train: dataset.RangesOf(train), Val: dataset.RangesOf(val), Test: dataset.RangesOf(test)}
	}
	s := positions([]int{0, 3, 5, 9}, []int{1, 2, 7}, []int{4, 6, 8})
	tests := []struct {
		t0   int
		want dataset.Positions
	}{
		{-5, s},
		{0, s},
		{3, positions([]int{3, 5, 9}, []int{7}, []int{4, 6, 8})},
		{8, positions([]int{9}, nil, []int{8})},
		{10, dataset.Positions{}},
	}
	for _, tt := range tests {
		if got := s.From(tt.t0); !reflect.DeepEqual(got, tt.want) {
			t.Errorf("From(%d) = %v, want %v", tt.t0, got, tt.want)
		}
	}
}

// TestKeepChunks keeps chunks of 1,000 from the odd positions of [17, 80000):
// 80 chunks, the first of them partial, none of them whole in pos.
func TestKeepChunks(t *testing.T) {
	var pos []int
	for x := 17; x < 80000; x += 2 {
		pos = append(pos, x)
	}
	tests := []struct {
		frac  float64
		wantK int // ⌊frac·80⌋
	}{{0, 0}, {0.03, 2}, {0.1, 8}, {0.5, 40}, {0.7, 56}, {1, 80}}
	for _, tt := range tests {
		t.Run(fmt.Sprint(tt.frac), func(t *testing.T) {
			kept := dataset.KeepChunks(dataset.RangesOf(pos), 1000, tt.frac, 5).List()
			if got := numChunks(kept, 1000); got != tt.wantK {
				t.Errorf("%d chunks kept, want %d", got, tt.wantK)
			}
			if !slices.IsSorted(kept) {
				t.Error("the result is not ascending")
			}
			chunks := map[int]bool{}
			for _, x := range kept {
				chunks[x/1000] = true
			}
			// The result is pos restricted to the kept chunks, so whole chunks and nothing else.
			var want []int
			for _, x := range pos {
				if chunks[x/1000] {
					want = append(want, x)
				}
			}
			if !slices.Equal(kept, want) {
				t.Error("the result is not the positions of pos in the kept chunks")
			}
		})
	}

	odd := dataset.RangesOf(pos)
	if a, b := dataset.KeepChunks(odd, 1000, 0.5, 5), dataset.KeepChunks(odd, 1000, 0.5, 5); !reflect.DeepEqual(a, b) {
		t.Error("the same seed keeps different chunks")
	}
	if a, b := dataset.KeepChunks(odd, 1000, 0.5, 5), dataset.KeepChunks(odd, 1000, 0.5, 6); reflect.DeepEqual(a, b) {
		t.Error("seeds 5 and 6 keep the same chunks")
	}
	// One seed: each share holds the one before it.
	var smaller []int
	for _, tt := range tests {
		kept := dataset.KeepChunks(odd, 1000, tt.frac, 5)
		for _, x := range smaller {
			if !kept.Contains(x) {
				t.Fatalf("frac %v drops position %d, which a smaller frac keeps", tt.frac, x)
			}
		}
		smaller = kept.List()
	}
}

func TestKeepChunksBadArgumentsPanic(t *testing.T) {
	tests := []struct {
		pos   []int
		chunk int
		frac  float64
	}{
		{[]int{1, 2}, 0, 0.5},
		{[]int{1, 2}, -10, 0.5},
		{nil, 0, 0.5},
		{[]int{1, 2}, 10, -0.1},
		{[]int{1, 2}, 10, 1.1},
		{[]int{1, 2}, 10, math.NaN()},
	}
	for _, tt := range tests {
		testutil.MustPanic(t, fmt.Sprintf("KeepChunks%v", tt), func() { dataset.KeepChunks(dataset.RangesOf(tt.pos), tt.chunk, tt.frac, 1) })
	}
}

// TestKeepSegments: on equal segments KeepSegments is KeepChunks, position for
// position, so a corpus cut by chunks keeps the same text on tokens as on
// characters; on unequal ones it keeps ⌊frac·K⌋ whole segments, and the K are those
// that pos touches, so neither an empty segment nor one outside pos counts.
func TestKeepSegments(t *testing.T) {
	var pos []int
	for x := 17; x < 80000; x += 2 {
		pos = append(pos, x)
	}
	starts := make([]int, 90)
	for c := range starts {
		starts[c] = c * 1000
	}
	odd := dataset.RangesOf(pos)
	for _, frac := range []float64{0, 0.03, 0.1, 0.5, 0.7, 1} {
		if a, b := dataset.KeepSegments(odd, starts, frac, 5), dataset.KeepChunks(odd, 1000, frac, 5); !reflect.DeepEqual(a, b) {
			t.Errorf("frac %v: KeepSegments keeps %d positions, KeepChunks %d, or others", frac, a.Len(), b.Len())
		}
	}

	// Ten segments of 1, 2, … 10 positions, an empty one after the fifth, and a last
	// one that pos does not touch.
	unequal := []int{0}
	for n := 1; n <= 10; n++ {
		unequal = append(unequal, unequal[n-1]+n)
	}
	unequal = slices.Insert(unequal, 5, unequal[5])
	touched := dataset.NewRanges(dataset.Range{Lo: 0, Hi: unequal[len(unequal)-1]})
	segment := func(p int) int { i, _ := slices.BinarySearch(unequal, p+1); return i - 1 }
	for _, tt := range []struct {
		frac  float64
		wantK int // ⌊frac·10⌋
	}{{0, 0}, {0.1, 1}, {0.35, 3}, {0.5, 5}, {1, 10}} {
		kept := dataset.KeepSegments(touched, unequal, tt.frac, 5).List()
		count := map[int]int{}
		for _, p := range kept {
			count[segment(p)]++
		}
		if len(count) != tt.wantK {
			t.Errorf("frac %v: %d segments kept, want %d", tt.frac, len(count), tt.wantK)
		}
		for c, n := range count {
			end := unequal[c+1]
			if n != end-unequal[c] {
				t.Errorf("frac %v: %d of the %d positions of segment %d, want it whole", tt.frac, n, end-unequal[c], c)
			}
		}
		if !slices.IsSorted(kept) {
			t.Errorf("frac %v: the result is not ascending", tt.frac)
		}
	}
	if a, b := dataset.KeepSegments(touched, unequal, 0.5, 5), dataset.KeepSegments(touched, unequal, 0.5, 6); reflect.DeepEqual(a, b) {
		t.Error("seeds 5 and 6 keep the same segments")
	}
}

func TestKeepSegmentsBadArgumentsPanic(t *testing.T) {
	tests := []struct {
		pos, starts []int
		frac        float64
	}{
		{[]int{1, 2}, nil, 0.5},
		{[]int{1, 2}, []int{1}, 0.5},
		{[]int{1, 2}, []int{0, 5, 4}, 0.5},
		{[]int{1, 2}, []int{0}, -0.1},
		{[]int{1, 2}, []int{0}, math.NaN()},
	}
	for _, tt := range tests {
		testutil.MustPanic(t, fmt.Sprintf("KeepSegments%v", tt), func() {
			dataset.KeepSegments(dataset.RangesOf(tt.pos), tt.starts, tt.frac, 1)
		})
	}
	defer func() { // the panic names the function that was called, not the one they share
		if p := recover(); !strings.HasPrefix(fmt.Sprint(p), "dataset: KeepSegments: frac = 2") {
			t.Errorf("KeepSegments panicked with %v", p)
		}
	}()
	dataset.KeepSegments(dataset.RangesOf([]int{1}), []int{0}, 2, 1)
}

// tenSegments returns the starts of ten segments of 1 … 10 positions, an empty
// one after the fifth and one that pos does not touch, with pos missing the first
// two positions, so the first segment is not touched and the second only in
// part, and a position inside segment 8, whose positions in pos are then two
// runs; the segment of a position, and how many positions of pos each holds.
func tenSegments() (starts []int, pos dataset.Ranges, segment func(p int) int, inPos map[int]int) {
	starts = []int{0}
	for n := 1; n <= 10; n++ {
		starts = append(starts, starts[n-1]+n)
	}
	starts = slices.Insert(starts, 5, starts[5]) // an empty segment
	last := starts[len(starts)-1]                // the start of a segment that pos does not touch
	hole := starts[8] + 2                        // a position of segment 8, not in pos
	pos = dataset.NewRanges(dataset.Range{Lo: 2, Hi: hole}, dataset.Range{Lo: hole + 1, Hi: last})
	segment = func(p int) int { i, _ := slices.BinarySearch(starts, p+1); return i - 1 }
	inPos = map[int]int{}
	for _, p := range pos.List() {
		inPos[segment(p)]++
	}
	return starts, pos, segment, inPos
}

// TestShuffledSegments: over tenSegments, the order holds each segment that pos
// touches once, and no other: not the empty one, nor the one past pos. It is
// not ascending. SampleSegments takes a prefix of it at every n, and
// KeepSegments at every share. The same seed gives the same order, another seed
// another, and no positions none. Starts that KeepSegments refuses panic under
// its own name.
func TestShuffledSegments(t *testing.T) {
	starts, pos, segment, inPos := tenSegments()
	order := dataset.ShuffledSegments(pos, starts, 5)
	if got, want := slices.Sorted(slices.Values(order)), slices.Sorted(maps.Keys(inPos)); !slices.Equal(got, want) {
		t.Fatalf("the order holds the segments %v, want %v once each", got, want)
	}
	if slices.IsSorted(order) {
		t.Errorf("the order %v is ascending", order)
	}
	prefix := func(k int) []int { // the positions of pos in the first k segments of order
		first := order[:k]
		return slices.DeleteFunc(pos.List(), func(p int) bool { return !slices.Contains(first, segment(p)) })
	}
	taken := func(sample []int) bool { // whether sample is the positions of pos in a prefix of order
		for k := range len(order) + 1 {
			if slices.Equal(sample, prefix(k)) {
				return true
			}
		}
		return false
	}
	for n := -1; n <= pos.Len()+1; n++ {
		if got := dataset.SampleSegments(pos, starts, n, 5).List(); !taken(got) {
			t.Errorf("SampleSegments at n = %d: %v, not a prefix of the order %v", n, got, order)
		}
	}
	for m := range 11 {
		frac := float64(m) / 10
		if got, want := dataset.KeepSegments(pos, starts, frac, 5).List(), prefix(int(frac*float64(len(order)))); !slices.Equal(got, want) {
			t.Errorf("KeepSegments at %v: %v, want %v", frac, got, want)
		}
	}
	if again := dataset.ShuffledSegments(pos, starts, 5); !slices.Equal(again, order) {
		t.Errorf("the same seed: %v, then %v", order, again)
	}
	if other := dataset.ShuffledSegments(pos, starts, 6); slices.Equal(other, order) {
		t.Errorf("seeds 5 and 6 give the same order %v", order)
	}
	if got := dataset.ShuffledSegments(dataset.Ranges{}, nil, 5); len(got) != 0 {
		t.Errorf("no positions: %v", got)
	}
	for _, starts := range [][]int{nil, {1}, {0, 5, 4}} {
		func() {
			defer func() {
				if p := recover(); !strings.HasPrefix(fmt.Sprint(p), "dataset: ShuffledSegments: ") {
					t.Errorf("ShuffledSegments with starts %v panicked with %v", starts, p)
				}
			}()
			dataset.ShuffledSegments(dataset.RangesOf([]int{1, 2}), starts, 1)
		}()
	}
}

// TestSampleSegments (D13 of tasks/08-tinystories.md): over tenSegments. For
// every n, the sample holds whole segments
// of pos: each segment's positions in pos all or none, and nothing outside pos.
// It holds at least n positions, all of pos past its size and none at n ≤ 0, and
// fewer than n plus its largest segment. Its segments are the first of the order
// of KeepSegments: those that KeepSegments keeps at the smallest share m/10 that
// reaches n. A larger n takes every segment that a smaller one takes, the same
// seed takes the same, and another seed others.
func TestSampleSegments(t *testing.T) {
	starts, pos, segment, inPos := tenSegments()
	largest := slices.Max(slices.Collect(maps.Values(inPos)))

	var before map[int]bool // the segments of the sample of the n before
	for _, n := range []int{-1, 0, 1, 5, 6, 20, 30, 45, pos.Len() - 1, pos.Len(), pos.Len() + 10} {
		got := dataset.SampleSegments(pos, starts, n, 5)
		count := map[int]int{}
		for _, p := range got.List() {
			if !pos.Contains(p) {
				t.Errorf("n %d: position %d is not in pos", n, p)
			}
			count[segment(p)]++
		}
		for c, k := range count {
			if k != inPos[c] {
				t.Errorf("n %d: %d of the %d positions of segment %d in pos, want them all", n, k, inPos[c], c)
			}
		}
		switch want := min(max(n, 0), pos.Len()); {
		case got.Len() < want:
			t.Errorf("n %d: %d positions, want at least %d", n, got.Len(), want)
		case n > 0 && got.Len() >= n+largest:
			t.Errorf("n %d: %d positions, want fewer than n and a segment of %d", n, got.Len(), largest)
		}
		m := 0 // the first share m/10 of KeepSegments that reaches n
		for m < 10 && dataset.KeepSegments(pos, starts, float64(m)/10, 5).Len() < n {
			m++
		}
		if want := dataset.KeepSegments(pos, starts, float64(m)/10, 5); !reflect.DeepEqual(got, want) {
			t.Errorf("n %d: %v, want the first %d segments of KeepSegments's order, %v", n, got.List(), m, want.List())
		}
		for c := range before {
			if count[c] == 0 {
				t.Errorf("n %d: segment %d of a smaller n is not taken", n, c)
			}
		}
		before = map[int]bool{}
		for c := range count {
			before[c] = true
		}
		if again := dataset.SampleSegments(pos, starts, n, 5); !reflect.DeepEqual(again, got) {
			t.Errorf("n %d: the same seed takes other segments", n)
		}
	}
	if a, b := dataset.SampleSegments(pos, starts, 20, 5), dataset.SampleSegments(pos, starts, 20, 6); reflect.DeepEqual(a, b) {
		t.Error("seeds 5 and 6 take the same segments")
	}
	if got := dataset.SampleSegments(dataset.Ranges{}, nil, 5, 1); got.Len() != 0 {
		t.Errorf("no positions sample %v", got.List())
	}
}

// TestSampleSegmentsPanics: starts that KeepSegments refuses, under
// SampleSegments's own name.
func TestSampleSegmentsPanics(t *testing.T) {
	for _, starts := range [][]int{nil, {1}, {0, 5, 4}} {
		func() {
			defer func() {
				if p := recover(); !strings.HasPrefix(fmt.Sprint(p), "dataset: SampleSegments: ") {
					t.Errorf("SampleSegments with starts %v panicked with %v", starts, p)
				}
			}()
			dataset.SampleSegments(dataset.RangesOf([]int{1, 2}), starts, 1, 1)
		}()
	}
}

// TestChunkStarts: c·chunk for each of ⌈total/chunk⌉ chunks, the starts that
// make SegmentSplit ChunkSplit; bad arguments panic.
func TestChunkStarts(t *testing.T) {
	for _, tt := range []struct {
		total, chunk int
		want         []int
	}{{0, 5, []int{}}, {4, 5, []int{0}}, {10, 5, []int{0, 5}}, {11, 5, []int{0, 5, 10}}} {
		if got := dataset.ChunkStarts(tt.total, tt.chunk); !slices.Equal(got, tt.want) {
			t.Errorf("ChunkStarts(%d, %d) = %v, want %v", tt.total, tt.chunk, got, tt.want)
		}
	}
	for _, args := range [][2]int{{-1, 5}, {10, 0}, {10, -5}} {
		testutil.MustPanic(t, fmt.Sprintf("ChunkStarts%v", args), func() { dataset.ChunkStarts(args[0], args[1]) })
	}
}

func TestParts(t *testing.T) {
	tests := []struct {
		k                 int
		valFrac, testFrac float64
		nVal, nTest       int
	}{
		{1116, 0.1, 0.1, 111, 111}, // Tiny Shakespeare's chunks
		{446, 0.1, 0.1, 44, 44},    // Pan Tadeusz's
		{10, 0, 0, 0, 0},
		{10, 1, 0, 10, 0},
		{10, 0, 1, 0, 10},
		{90, 0.3, 0.7, 27, 63}, // floors exact for decimal fractions
		{1, 0.1, 0.1, 0, 0},
		{0, 0.1, 0.1, 0, 0},
	}
	for _, tt := range tests {
		t.Run(fmt.Sprint(tt.k, tt.valFrac, tt.testFrac), func(t *testing.T) {
			train, val, test := dataset.Parts(tt.k, tt.valFrac, tt.testFrac, 1)
			if len(val) != tt.nVal || len(test) != tt.nTest {
				t.Errorf("%d chunks in val and %d in test, want %d and %d", len(val), len(test), tt.nVal, tt.nTest)
			}
			// The chunks of [0, k) are positions too: each part ascends, and holds each chunk once.
			partOf(t, dataset.Positions{Train: dataset.RangesOf(train), Val: dataset.RangesOf(val), Test: dataset.RangesOf(test)}, tt.k)
		})
	}
}

func TestPartsSeeds(t *testing.T) {
	parts := func(seed uint64) [3][]int {
		train, val, test := dataset.Parts(1116, 0.1, 0.1, seed)
		return [3][]int{train, val, test}
	}
	if !reflect.DeepEqual(parts(1), parts(1)) {
		t.Error("the same seed gives two different deals")
	}
	if a, b := parts(1), parts(2); slices.Equal(a[1], b[1]) || slices.Equal(a[2], b[2]) {
		t.Error("seeds 1 and 2 give the same val or test part")
	}
}

// TestPartsPinned pins the deal of seed 1, on which phase 4's split, and so
// every number measured on it since, depend: a whole deal of 10 chunks, and
// the first val and test chunks of both corpora (Tiny Shakespeare's chunk 0 in
// test, as tasks/04-mlp.md found).
func TestPartsPinned(t *testing.T) {
	tests := []struct {
		name      string
		k         int
		frac      float64 // valFrac and testFrac
		val, test []int   // the first chunks of each
	}{
		{"10 chunks", 10, 0.2, []int{2, 5}, []int{1, 3}},
		{"Tiny Shakespeare", 1116, 0.1, []int{4, 11, 13, 15, 18, 23}, []int{0, 25, 35, 48, 52, 63}},
		{"Pan Tadeusz", 446, 0.1, []int{13, 14, 17, 18, 19, 20}, []int{28, 39, 46, 51, 53, 56}},
	}
	for _, tt := range tests {
		_, val, test := dataset.Parts(tt.k, tt.frac, tt.frac, 1)
		if !slices.Equal(val[:len(tt.val)], tt.val) || !slices.Equal(test[:len(tt.test)], tt.test) {
			t.Errorf("%s: val begins %v and test %v, want %v and %v",
				tt.name, val[:len(tt.val)], test[:len(tt.test)], tt.val, tt.test)
		}
	}
}

// TestPartsAppend: the parts share one array, val first, then test, then
// train, so without a capacity at their ends, appending to val would
// overwrite the first chunk of test, and appending to test that of train.
func TestPartsAppend(t *testing.T) {
	train, val, test := dataset.Parts(20, 0.25, 0.25, 1)
	wantTrain, wantTest := slices.Clone(train), slices.Clone(test)
	_ = append(val, -1)
	_ = append(test, -1)
	if !slices.Equal(train, wantTrain) || !slices.Equal(test, wantTest) {
		t.Errorf("appending to val and test changed test to %v and train to %v", test, train)
	}
}

func TestPartsBadArgumentsPanic(t *testing.T) {
	tests := []struct {
		k                 int
		valFrac, testFrac float64
	}{
		{-1, 0.1, 0.1},
		{10, -0.1, 0.1},
		{10, 0.1, -0.1},
		{10, math.NaN(), 0.1},
		{10, 0.1, math.NaN()},
		{10, math.Inf(1), 0},
		{10, 0.6, 0.5},  // a sum above 1
		{10, 0.55, 0.5}, // a sum above 1 whose floors, 5 + 5, still fit 10 chunks
	}
	for _, tt := range tests {
		testutil.MustPanic(t, fmt.Sprintf("Parts%v", tt), func() { dataset.Parts(tt.k, tt.valFrac, tt.testFrac, 1) })
	}
}

// TestSegmentSpan: each segment runs to the next start, an empty one included,
// and the last to the total.
func TestSegmentSpan(t *testing.T) {
	starts := []int{0, 3, 3, 7}
	want := []dataset.Range{{Lo: 0, Hi: 3}, {Lo: 3, Hi: 3}, {Lo: 3, Hi: 7}, {Lo: 7, Hi: 10}}
	for c, w := range want {
		if got := dataset.SegmentSpan(starts, 10, c); got != w {
			t.Errorf("SegmentSpan(%v, 10, %d) = %v, want %v", starts, c, got, w)
		}
	}
}

// TestSegmentSplit splits random segments of 0 to 5 positions, so that some
// are empty, the last one included. Each part must hold whole segments: the
// segment of position x, the last one that starts at or before x, is in the
// part to which Parts deals it.
func TestSegmentSplit(t *testing.T) {
	for seed := range uint64(100) {
		rng := tensor.NewRNG(seed)
		starts := make([]int, rng.IntN(30))
		total := 0
		for c := range starts {
			starts[c] = total
			total += rng.IntN(6)
		}
		s := dataset.SegmentSplit(starts, total, 0.2, 0.3, seed)
		train, val, test := dataset.Parts(len(starts), 0.2, 0.3, seed)
		dealt := make([]int, len(starts)) // the part of each segment
		for p, segs := range [][]int{train, val, test} {
			for _, c := range segs {
				dealt[c] = p
			}
		}
		for x, p := range partOf(t, s, total) {
			c, _ := slices.BinarySearch(starts, x+1) // the first segment that starts after x
			c--
			if p != dealt[c] {
				t.Fatalf("seed %d, starts %v: position %d of segment %d is in part %d, and Parts deals the segment to part %d",
					seed, starts, x, c, p, dealt[c])
			}
		}
	}
}

// TestSegmentSplitOverChunks: over chunks of equal length, SegmentSplit is
// ChunkSplit (D12 of tasks/06-bpe.md).
func TestSegmentSplitOverChunks(t *testing.T) {
	tests := []struct{ total, chunk int }{{1115394, 1000}, {445642, 1000}, {2500, 1000}, {10, 1000}, {50, 1}, {0, 1000}}
	for _, tt := range tests {
		var starts []int
		for s := 0; s < tt.total; s += tt.chunk {
			starts = append(starts, s)
		}
		for seed := range uint64(3) {
			got := dataset.SegmentSplit(starts, tt.total, 0.1, 0.1, seed)
			if want := dataset.ChunkSplit(tt.total, tt.chunk, 0.1, 0.1, seed); !reflect.DeepEqual(got, want) {
				t.Errorf("total %d, chunk %d, seed %d: SegmentSplit is not ChunkSplit", tt.total, tt.chunk, seed)
			}
		}
	}
}

func TestSegmentSplitBadArgumentsPanic(t *testing.T) {
	tests := []struct {
		name              string
		starts            []int
		total             int
		valFrac, testFrac float64
	}{
		{"not from 0", []int{1, 5}, 10, 0.1, 0.1},
		{"decreasing", []int{0, 5, 3}, 10, 0.1, 0.1},
		{"beyond the total", []int{0, 11}, 10, 0.1, 0.1},
		{"positions without a segment", nil, 10, 0.1, 0.1},
		{"a negative total", []int{0}, -1, 0.1, 0.1},
		{"a negative total without a segment", nil, -1, 0.1, 0.1},
		{"fractions with a sum above 1", []int{0, 5}, 10, 0.6, 0.5},
	}
	for _, tt := range tests {
		testutil.MustPanic(t, "SegmentSplit: "+tt.name, func() {
			dataset.SegmentSplit(tt.starts, tt.total, tt.valFrac, tt.testFrac, 1)
		})
	}
}

// checkSegments checks the contract of Segments(text, chunk) on segs: they
// concatenate to text, there are ⌈n/chunk⌉ of them for n characters, every
// one has chunk characters but the last, which has 1 to chunk, and none cuts
// a character of a valid text.
func checkSegments(t *testing.T, segs []string, text string, chunk int) {
	t.Helper()
	if got := strings.Join(segs, ""); got != text {
		t.Errorf("the segments concatenate to %d bytes, not to the text's %d", len(got), len(text))
	}
	n := utf8.RuneCountInString(text)
	if want := (n + chunk - 1) / chunk; len(segs) != want {
		t.Errorf("%d segments of %d characters, want %d", len(segs), n, want)
	}
	for i, s := range segs {
		if got := utf8.RuneCountInString(s); got > chunk || got < 1 || i < len(segs)-1 && got != chunk {
			t.Errorf("segment %d of %d has %d characters", i, len(segs), got)
		}
		if utf8.ValidString(text) && !utf8.ValidString(s) {
			t.Errorf("segment %d cuts a character: %q", i, s)
		}
	}
}

func TestSegments(t *testing.T) {
	tests := []struct {
		name  string
		text  string
		chunk int
		want  []string
	}{
		{"empty text: no segments", "", 3, nil},
		{"a short last segment", "abcdefg", 3, []string{"abc", "def", "g"}},
		{"no empty last segment", "abcdef", 3, []string{"abc", "def"}},
		{"a text shorter than a chunk", "ab", 5, []string{"ab"}},
		{"chunks of one character", "abc", 1, []string{"a", "b", "c"}},
		// Cut by bytes, chunks of 2 would cut ż (C5 BC) and ł (C5 82).
		{"Polish letters, 2 bytes each", "zażółć", 2, []string{"za", "żó", "łć"}},
		{"4-byte characters", "a🙂b🙂", 3, []string{"a🙂b", "🙂"}},
		{"an invalid byte is one character", "a\xffb\xc5", 2, []string{"a\xff", "b\xc5"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := dataset.Segments(tt.text, tt.chunk)
			if !slices.Equal(got, tt.want) {
				t.Errorf("Segments(%q, %d) = %q, want %q", tt.text, tt.chunk, got, tt.want)
			}
			checkSegments(t, got, tt.text, tt.chunk)
		})
	}
	for _, chunk := range []int{0, -1} {
		testutil.MustPanic(t, fmt.Sprintf("Segments with a chunk of %d", chunk), func() { dataset.Segments("abc", chunk) })
	}
}
