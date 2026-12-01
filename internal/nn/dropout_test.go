package nn

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// TestDropoutOff: a nil rng and p = 0 return x itself, and draw nothing: the next
// draw of the rng is the one it would have been, and Backward returns dy itself.
func TestDropoutOff(t *testing.T) {
	x := tensor.Randn(tensor.NewRNG(1), 4, 3)
	dy := tensor.Randn(tensor.NewRNG(2), 4, 3)
	for _, tt := range []struct {
		name string
		p    float32
		rng  *tensor.RNG
	}{
		{"evaluation", 0.5, nil},
		{"p = 0", 0, tensor.NewRNG(3)},
		{"p = 0, evaluation", 0, nil},
	} {
		d := NewDropout(tt.p)
		if y := d.Forward(x, tt.rng); y != x {
			t.Errorf("%s: Forward returned a new tensor", tt.name)
		}
		if got := d.Backward(dy); got != dy {
			t.Errorf("%s: Backward returned a new tensor", tt.name)
		}
		if tt.rng != nil && tt.rng.Float64() != tensor.NewRNG(3).Float64() {
			t.Errorf("%s: Forward drew from the rng", tt.name)
		}
	}
}

// TestDropoutMask: a share 1 − p of the entries survive, within 3 sigma of the
// binomial, each at exactly its value divided by 1 − p, the others at 0. The
// input is left as it was.
func TestDropoutMask(t *testing.T) {
	const n, k = 300, 100
	for _, p := range []float32{0.1, 0.2, 0.5, 0.9} {
		x := tensor.Randn(tensor.NewRNG(1), n, k)
		before := slices.Clone(x.Data)
		y := NewDropout(p).Forward(x, tensor.NewRNG(2))
		if !slices.Equal(y.Shape, x.Shape) {
			t.Fatalf("p = %v: shape %v", p, y.Shape)
		}
		keep := 1 / (1 - p)
		var kept int
		for i, v := range y.Data {
			switch v {
			case 0:
			case before[i] * keep:
				kept++
			default:
				t.Fatalf("p = %v: entry %d is %v, want 0 or %v", p, i, v, before[i]*keep)
			}
		}
		size, q := float64(n*k), 1-float64(p)
		if got, sigma := float64(kept), math.Sqrt(size*q*(1-q)); !(math.Abs(got-size*q) <= 3*sigma) {
			t.Errorf("p = %v: %d entries survive, want %.0f ± %.0f", p, kept, size*q, 3*sigma)
		}
		if !slices.Equal(x.Data, before) {
			t.Errorf("p = %v: Forward changed its input", p)
		}
	}
}

// TestDropoutMean: E[Y] = X, entry by entry: over K masks the mean of Y stays
// within 4 sigma of X for every entry, where the variance of an entry's mean is
// X²·p/((1 − p)·K). It is 4 and not 3, as 50 entries are tested at once.
func TestDropoutMean(t *testing.T) {
	const k = 20000
	for _, p := range []float32{0.1, 0.2, 0.5} {
		x := tensor.Randn(tensor.NewRNG(1), 5, 10)
		d, rng := NewDropout(p), tensor.NewRNG(2)
		sum := make([]float64, x.Size())
		for range k {
			for i, v := range d.Forward(x, rng).Data {
				sum[i] += float64(v)
			}
		}
		for i, s := range sum {
			want := float64(x.Data[i])
			sigma := math.Abs(want) * math.Sqrt(float64(p)/(1-float64(p))/k)
			if got := s / k; !(math.Abs(got-want) <= 4*sigma) {
				t.Errorf("p = %v: entry %d has the mean %v, want %v ± %v", p, i, got, want, 4*sigma)
			}
		}
	}
}

// TestDropoutBackward: dX = dY ⊙ M/(1 − p) with the mask of the last Forward. So
// it is 0 where that pass dropped an entry and dY/(1 − p) where it kept one, a
// later pass with another mask moves it, and an evaluation takes the mask away.
func TestDropoutBackward(t *testing.T) {
	const p = 0.5
	x, dy := tensor.Randn(tensor.NewRNG(1), 6, 8), tensor.Randn(tensor.NewRNG(2), 6, 8)
	d, rng := NewDropout(p), tensor.NewRNG(3)
	check := func() {
		y := d.Forward(x, rng)
		dx := d.Backward(dy)
		for i := range dx.Data {
			want := dy.Data[i] / (1 - p)
			if y.Data[i] == 0 {
				want = 0
			}
			if dx.Data[i] != want {
				t.Fatalf("dX[%d] = %v with Y = %v, want %v", i, dx.Data[i], y.Data[i], want)
			}
		}
	}
	check()
	first := slices.Clone(d.Backward(dy).Data) // the layer's own, until its next Backward
	check()
	if slices.Equal(first, d.Backward(dy).Data) {
		t.Error("two passes gave the same dX, so no second mask reached it")
	}
	d.Forward(x, nil)
	if got := d.Backward(dy); got != dy {
		t.Error("an evaluation kept the mask of the training pass before it")
	}
}

// TestDropoutSeed: one seed gives one mask, and two draws of one rng give two.
func TestDropoutSeed(t *testing.T) {
	x := tensor.Randn(tensor.NewRNG(1), 20, 20)
	d, rng := NewDropout(0.5), tensor.NewRNG(2)
	first := slices.Clone(d.Forward(x, rng).Data) // the layer's own, until its next Forward
	if !slices.Equal(first, d.Forward(x, tensor.NewRNG(2)).Data) {
		t.Error("one seed gave two masks")
	}
	if slices.Equal(first, d.Forward(x, rng).Data) {
		t.Error("the next draw of the rng gave the same mask")
	}
}

// TestDropoutGradCheck: for a fixed mask the layer is linear in X, so the check
// holds at h = 1, with a fresh rng of one seed for each pass.
func TestDropoutGradCheck(t *testing.T) {
	for _, shape := range [][]int{{4, 3}, {12}, {2, 3, 2}} {
		x, r := tensor.Randn(tensor.NewRNG(1), shape...), tensor.Randn(tensor.NewRNG(2), shape...)
		d := NewDropout(0.3)
		forward := func() *tensor.Tensor { return d.Forward(x, tensor.NewRNG(3)) }
		forward()
		dx := d.Backward(r)
		if testutil.IsZero(dx.Data) {
			t.Fatalf("%v: dX = 0", shape)
		}
		f := func() float64 { return testutil.Probe(r, forward()) }
		if err := testutil.GradCheck(f, x.Data, dx.Data, 1); !(err <= testutil.GradTol) {
			t.Errorf("%v: largest error %v, want ≤ %v", shape, err, testutil.GradTol)
		}
	}
}

// TestDropoutView: a view reads as its contiguous copy, in both passes, and one
// seed gives both the same mask.
func TestDropoutView(t *testing.T) {
	view := tensor.Randn(tensor.NewRNG(1), 3, 4).Transpose(0, 1)
	dy := tensor.Randn(tensor.NewRNG(2), 3, 4).Transpose(0, 1)
	a, b := NewDropout(0.5), NewDropout(0.5)
	y := a.Forward(view, tensor.NewRNG(3))
	if want := b.Forward(view.Contiguous(), tensor.NewRNG(3)); !slices.Equal(y.Data, want.Data) {
		t.Errorf("Y = %v, want %v", y.Data, want.Data)
	}
	if got, want := a.Backward(dy), b.Backward(dy.Contiguous()); !slices.Equal(got.Data, want.Data) {
		t.Errorf("dX = %v, want %v", got.Data, want.Data)
	}
}

// TestDropoutPanics: p outside [0, 1], Backward before a Forward, and a dy of
// another shape, in training and in evaluation.
func TestDropoutPanics(t *testing.T) {
	for _, p := range []float32{-0.1, 1, 1.5, float32(math.NaN()), float32(math.Inf(1))} {
		testutil.MustPanic(t, fmt.Sprintf("p = %v", p), func() { NewDropout(p) })
	}
	testutil.MustPanic(t, "Backward before Forward", func() { NewDropout(0.5).Backward(tensor.New(2, 2)) })
	for _, rng := range []*tensor.RNG{nil, tensor.NewRNG(1)} {
		d := NewDropout(0.5)
		d.Forward(tensor.New(2, 2), rng)
		testutil.MustPanic(t, "another shape", func() { d.Backward(tensor.New(2, 3)) })
	}
}
