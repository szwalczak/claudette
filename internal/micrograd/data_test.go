package micrograd

import (
	"slices"
	"testing"
)

// TestXORData checks the four points and their labels: −1 where the
// coordinates are equal, +1 where they differ. Changing the returned slices
// must not change the next call's.
func TestXORData(t *testing.T) {
	xs, ys := XOR()
	want := [][]float64{{0, 0}, {0, 1}, {1, 0}, {1, 1}}
	if !slices.EqualFunc(xs, want, slices.Equal) || !slices.Equal(ys, []float64{-1, 1, 1, -1}) {
		t.Fatalf("XOR() = %v, %v; want %v, [-1 1 1 -1]", xs, ys, want)
	}
	xs[0][0], ys[0] = 7, 7
	if xs, ys := XOR(); xs[0][0] != 0 || ys[0] != -1 {
		t.Errorf("after changing the first result, XOR() starts with %v → %v", xs[0], ys[0])
	}
}
