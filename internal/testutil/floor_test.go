package testutil

import (
	"math"
	"slices"
	"testing"
)

// TestNudged: every entry moves by exactly one ulp, up or down, about half of
// them each way; ±0 to a subnormal of either sign, the largest float32 up to
// +Inf or down, and a NaN stays. A seed fixes the directions, another changes
// them, and the slices are left as they are, the same slices.
func TestNudged(t *testing.T) {
	max32 := float32(math.MaxFloat32)
	edges := []float32{0, float32(math.Copysign(0, -1)), max32, -max32, float32(math.NaN()), 0x1p-149}
	normal := make([]float32, 4096)
	for i := range normal {
		normal[i] = float32(i-2048) / 7
	}
	empty := []float32{}
	ws := []*[]float32{&normal, &edges, &empty}
	before := [][]float32{slices.Clone(normal), slices.Clone(edges), {}}
	first := &normal[0]
	got := Nudged(ws, 1)
	for i, w := range ws {
		if !SameBits(*w, before[i]) {
			t.Errorf("slice %d changed", i)
		}
	}
	if &normal[0] != first {
		t.Error("Nudged replaced a slice")
	}
	ups := 0
	for i, x := range normal {
		y := got[0][i]
		switch y {
		case math.Nextafter32(x, float32(math.Inf(1))):
			ups++
		case math.Nextafter32(x, float32(math.Inf(-1))):
		default:
			t.Errorf("%v nudged to %v, not one ulp away", x, y)
		}
	}
	if !(ups > 1900 && ups < 2200) {
		t.Errorf("%d of %d moved up, want about half", ups, len(normal))
	}
	for i, x := range edges {
		y := got[1][i]
		ok := false
		switch {
		case x == 0:
			ok = math.Abs(float64(y)) == 0x1p-149
		case x == max32:
			ok = math.IsInf(float64(y), 1) || y == math.Nextafter32(max32, 0)
		case x == -max32:
			ok = math.IsInf(float64(y), -1) || y == math.Nextafter32(-max32, 0)
		case x != x:
			ok = y != y
		default:
			ok = y == 0 || y == 0x1p-148
		}
		if !ok {
			t.Errorf("%v nudged to %v", x, y)
		}
	}
	if len(got[2]) != 0 {
		t.Errorf("an empty slice nudged to %v", got[2])
	}
	if again := Nudged(ws, 1); !SameBits(again[0], got[0]) || !SameBits(again[1], got[1]) {
		t.Error("the same seed moved them otherwise")
	}
	if other := Nudged(ws, 2); SameBits(other[0], got[0]) {
		t.Error("another seed moved them the same way")
	}
}

// TestFloor: Δ of a sum of the weights is the largest change of an output,
// which run gives in a buffer of its own; the outputs are those of the
// weights as they were, a copy; and the weights end as the same slices, also
// when run panics. Mismatched weights panic.
func TestFloor(t *testing.T) {
	a, b := []float32{1, 2, 3}, []float32{1 << 20}
	ws := []*[]float32{&a, &b}
	nudged := [][]float32{{1, 2, 3.5}, {1<<20 + 1}}
	buf := make([]float64, 2)
	run := func() []float64 {
		buf[0], buf[1] = float64(a[0]+a[1]+a[2]), float64(b[0])
		return buf
	}
	outputs, delta := Floor(ws, nudged, run)
	if !slices.Equal(outputs, []float64{6, 1 << 20}) || delta != 1 {
		t.Errorf("Floor = %v, %v, want [6 %v] and 1", outputs, delta, 1<<20)
	}
	if &a[0] != &(*ws[0])[0] || a[2] != 3 || b[0] != 1<<20 || nudged[0][2] != 3.5 {
		t.Errorf("after Floor the weights are %v and %v, the nudged %v", a, b, nudged)
	}
	first := &a[0]
	MustPanic(t, "run panics", func() {
		Floor(ws, nudged, func() []float32 {
			if a[2] == 3.5 {
				panic("nudged")
			}
			return a
		})
	})
	if &a[0] != first || a[2] != 3 {
		t.Errorf("after a panic the weights are %v, not the same slice", a)
	}
	MustPanicWith(t, "one nudged too few", "testutil: Floor: ", func() { Floor(ws, nudged[:1], run) })
	MustPanicWith(t, "a nudged copy too short", "testutil: Floor: ", func() { Floor(ws, [][]float32{{1}, {2}}, run) })
}

// TestMaxDiff: the largest difference, exact in float64 for float32s, NaN on
// either side or between two infinities, and 0 for no pair; slices of two
// lengths panic.
func TestMaxDiff(t *testing.T) {
	nan, inf := float32(math.NaN()), float32(math.Inf(1))
	for _, tt := range []struct {
		a, b []float32
		want float64
	}{
		{nil, nil, 0},
		{[]float32{1, 2, 3}, []float32{1, 2.5, 2}, 1},
		{[]float32{1 << 24}, []float32{1<<24 + 2}, 2},
		{[]float32{0x1p-149}, []float32{0}, 0x1p-149},
		{[]float32{1, nan}, []float32{1, 1}, math.NaN()},
		{[]float32{nan, 5}, []float32{1, 1}, math.NaN()},
		{[]float32{inf}, []float32{inf}, math.NaN()},
	} {
		if got := MaxDiff(tt.a, tt.b); !Same(got, tt.want) {
			t.Errorf("MaxDiff(%v, %v) = %v, want %v", tt.a, tt.b, got, tt.want)
		}
	}
	MustPanicWith(t, "two lengths", "testutil: MaxDiff", func() { MaxDiff([]float64{1}, nil) })
}
