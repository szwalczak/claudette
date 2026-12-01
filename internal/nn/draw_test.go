package nn

import (
	"math"
	"slices"
	"testing"

	"tolk/internal/testutil"
)

// TestDraw inverts the cumulative sum by hand: for the row (¼, ¼, ½) the sums
// are ¼, ½, 1, so u in [0, ¼) gives 0, [¼, ½) gives 1 and [½, 1) gives 2; the
// ends of the intervals belong to the cell on the right (the sum must exceed u).
func TestDraw(t *testing.T) {
	tests := []struct {
		name string
		row  []float32
		u    float64
		want int
	}{
		{"start", []float32{0.25, 0.25, 0.5}, 0, 0},
		{"just below the first sum", []float32{0.25, 0.25, 0.5}, 0.2499, 0},
		{"at the first sum", []float32{0.25, 0.25, 0.5}, 0.25, 1},
		{"inside the middle", []float32{0.25, 0.25, 0.5}, 0.4, 1},
		{"at the second sum", []float32{0.25, 0.25, 0.5}, 0.5, 2},
		{"largest u", []float32{0.25, 0.25, 0.5}, math.Nextafter(1, 0), 2},
		// Zero cells are skipped, also at the start and at the end.
		{"zero first cell, u = 0", []float32{0, 0.5, 0, 0.5, 0}, 0, 1},
		{"zero cell in the middle", []float32{0, 0.5, 0, 0.5, 0}, 0.5, 3},
		{"zero last cell, largest u", []float32{0, 0.5, 0, 0.5, 0}, math.Nextafter(1, 0), 3},
		{"deterministic row", []float32{0, 0, 1, 0}, 0.999, 2},
		{"single cell", []float32{1}, 0, 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := Draw(tt.row, tt.u); got != tt.want {
				t.Errorf("Draw(%v, %v) = %d, want %d", tt.row, tt.u, got, tt.want)
			}
		})
	}
}

// TestDrawRowSumsBelowOne: float32(0.9) and float32(0.1) round down and up to
// 0.89999997615… and 0.10000000149…, which add up to 0.99999997765…, so a u in
// [that sum, 1) finds no cell. The answer must be the last cell with P > 0, not
// the last cell of the row, which has probability 0. The largest float32
// below 1 is the same case with a single positive cell, the first one.
func TestDrawRowSumsBelowOne(t *testing.T) {
	tests := []struct {
		row  []float32
		want int
	}{
		{[]float32{0.9, 0.1, 0, 0}, 1},
		{[]float32{math.Nextafter32(1, 0), 0, 0}, 0},
	}
	for _, tt := range tests {
		var sum float64
		for _, x := range tt.row {
			sum += float64(x)
		}
		if !(sum < 0.99999999) {
			t.Fatalf("the row %v sums to %v, the test needs a sum below 0.99999999", tt.row, sum)
		}
		for _, u := range []float64{0.99999999, math.Nextafter(1, 0)} {
			if got := Draw(tt.row, u); got != tt.want {
				t.Errorf("Draw(%v, %v) = %d, want %d", tt.row, u, got, tt.want)
			}
		}
	}
}

func TestDrawRowWithoutProbabilityPanics(t *testing.T) {
	for _, row := range [][]float32{{}, {0}, {0, 0, 0}} {
		testutil.MustPanic(t, "draw from a row with no positive entry", func() { Draw(row, 0.5) })
	}
}

// counting yields 0, 1, 2, … up to limit ids (no limit if limit < 0), and
// counts in *drawn the ids it has made, each before it yields it, as a model's
// generator draws a uniform number before it yields the id.
func counting(drawn *int, limit int) func(yield func(uint16) bool) {
	return func(yield func(uint16) bool) {
		for id := 0; limit < 0 || id < limit; id++ {
			*drawn++
			if !yield(uint16(id)) {
				return
			}
		}
	}
}

// TestTake: the first n ids, made n times and no more; n = 0 does not start
// the sequence, and a sequence that ends early gives what it yielded.
func TestTake(t *testing.T) {
	for _, tt := range []struct {
		name     string
		limit, n int
		want     []uint16
	}{
		{"n = 0", -1, 0, []uint16{}},
		{"one", -1, 1, []uint16{0}},
		{"five", -1, 5, []uint16{0, 1, 2, 3, 4}},
		{"all of a short sequence", 3, 3, []uint16{0, 1, 2}},
		{"more than a short sequence", 3, 5, []uint16{0, 1, 2}},
		{"an empty sequence", 0, 2, []uint16{}},
	} {
		drawn := 0
		got := Take(counting(&drawn, tt.limit), tt.n)
		if !slices.Equal(got, tt.want) || got == nil {
			t.Errorf("%s: Take = %#v, want %v", tt.name, got, tt.want)
		}
		if drawn != len(tt.want) {
			t.Errorf("%s: the sequence made %d ids, want %d", tt.name, drawn, len(tt.want))
		}
	}
	testutil.MustPanicWith(t, "Take(n = -1)", "nn: TakeUntil: n = -1", func() { Take(counting(new(int), -1), -1) })
}

// TestTakeUntil: the ids up to the first after which done stops, that one
// included, made that many times and no more; done sees every prefix, in
// order; n caps the ids whether done stops or not; n = 0 starts nothing.
func TestTakeUntil(t *testing.T) {
	for _, tt := range []struct {
		name     string
		limit, n int
		stop     uint16 // done stops after this id
		want     []uint16
	}{
		{"a stop within n", -1, 10, 3, []uint16{0, 1, 2, 3}},
		{"a stop at the first id", -1, 10, 0, []uint16{0}},
		{"a stop as the nth id", -1, 4, 3, []uint16{0, 1, 2, 3}},
		{"a stop after n", -1, 3, 3, []uint16{0, 1, 2}},
		{"a sequence that ends first", 2, 10, 3, []uint16{0, 1}},
		{"n = 0", -1, 0, 0, []uint16{}},
	} {
		drawn := 0
		var seen [][]uint16
		got := TakeUntil(counting(&drawn, tt.limit), tt.n, func(ids []uint16) bool {
			seen = append(seen, slices.Clone(ids))
			return ids[len(ids)-1] == tt.stop
		})
		if !slices.Equal(got, tt.want) || got == nil || drawn != len(tt.want) {
			t.Errorf("%s: TakeUntil = %#v after %d ids made, want %v after %d", tt.name, got, drawn, tt.want, len(tt.want))
		}
		if len(seen) != len(tt.want) {
			t.Errorf("%s: done called %d times, want once an id, %d", tt.name, len(seen), len(tt.want))
		}
		for i, ids := range seen {
			if !slices.Equal(ids, tt.want[:i+1]) {
				t.Errorf("%s: call %d of done saw %v, want %v", tt.name, i, ids, tt.want[:i+1])
			}
		}
	}
	testutil.MustPanicWith(t, "TakeUntil(n = -1)", "nn: TakeUntil: n = -1", func() {
		TakeUntil(counting(new(int), -1), -1, func([]uint16) bool { return true })
	})
}
