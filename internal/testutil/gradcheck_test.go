package testutil

import (
	"math"
	"slices"
	"testing"

	"tolk/internal/tensor"
)

// linear returns f(x) = Σᵢ cᵢxᵢ, summed in float64. For the values of these
// tests every product and sum is exact, and so is every central difference,
// in any step: a linear function has no truncation error.
func linear(c, x []float32) func() float64 {
	return func() float64 {
		var s float64
		for i := range x {
			s += float64(c[i]) * float64(x[i])
		}
		return s
	}
}

// TestProbe: the sum of the products, whatever the shape.
func TestProbe(t *testing.T) {
	r := tensor.FromSlice([]float32{1, -2, 3, 0.5}, 2, 2)
	y := tensor.FromSlice([]float32{4, 5, -6, 8}, 2, 2)
	if got, want := Probe(r, y), 4.0-10-18+4; got != want {
		t.Errorf("Probe = %v, want %v", got, want)
	}
}

// TestCentralDiff32: x ± 10⁻³ rounds to float32, so the steps taken are
// multiples of the spacing of float32 near x. Above 1 that is 2⁻²³ and below
// it 2⁻²⁴, so at x = 1 the steps are h₊ = 8389·2⁻²³ = 16778·2⁻²⁴ and
// h₋ = 16777·2⁻²⁴; at x = 0.5 (spacing 2⁻²⁴ above, 2⁻²⁵ below) both are
// 16777·2⁻²⁴. The realized difference of a linear f is its slope exactly; the
// nominal one is the slope times (h₊ + h₋)/2h. x is put back to the bit.
func TestCentralDiff32(t *testing.T) {
	const h = 1e-3
	c := []float32{3, -2}
	tests := []struct {
		i     int
		steps float64 // h₊ + h₋, in units of 2⁻²⁴
	}{
		{0, 33555},
		{1, 33554},
	}
	for _, tt := range tests {
		x := []float32{1, 0.5}
		realized, nominal := CentralDiff32(linear(c, x), x, tt.i, h)
		slope := float64(c[tt.i])
		if realized != slope {
			t.Errorf("x[%d]: realized difference %v, want %v", tt.i, realized, slope)
		}
		if want := slope * tt.steps * 0x1p-24 / (2 * h); !(math.Abs(nominal-want) <= 1e-12) {
			t.Errorf("x[%d]: nominal difference %.15f, want %.15f", tt.i, nominal, want)
		}
		if !slices.Equal(x, []float32{1, 0.5}) {
			t.Errorf("x[%d]: x is %v after the difference, want [1 0.5]", tt.i, x)
		}
	}
}

// TestGradCheck: for a linear f the right gradient has an error of 0. A wrong
// entry shows up as its own error: absolute while every |gᵢ| ≤ 1, divided by
// ‖g‖∞ above that. x is left as it was, and a NaN in g or in f gives NaN.
func TestGradCheck(t *testing.T) {
	tests := []struct {
		name string
		c, g []float32 // f's slopes, and the gradient to check
		want float64
	}{
		{"right, small", []float32{0.5, -0.25, 0.75}, []float32{0.5, -0.25, 0.75}, 0},
		{"right, large", []float32{-4, 2, 1}, []float32{-4, 2, 1}, 0},
		{"one entry off, small: absolute", []float32{0.5, -0.25, 0.75}, []float32{0.5, -0.125, 0.75}, 0.125},
		{"one entry off, large: relative to ‖g‖∞ = |−4|", []float32{-4, 2, 1}, []float32{-4, 1, 1}, 0.25},
	}
	for _, tt := range tests {
		x := []float32{1, -2, 0.3}
		saved := slices.Clone(x)
		if got := GradCheck(linear(tt.c, x), x, tt.g, GradStep); !(math.Abs(got-tt.want) <= 1e-12) {
			t.Errorf("%s: error %v, want %v", tt.name, got, tt.want)
		}
		if !slices.Equal(x, saved) {
			t.Errorf("%s: x is %v after the check, want %v", tt.name, x, saved)
		}
	}

	x := []float32{1, 2}
	if got := GradCheck(linear([]float32{1, 1}, x), x, []float32{1, float32(math.NaN())}, GradStep); !math.IsNaN(got) {
		t.Errorf("a NaN in g gives the error %v, want NaN", got)
	}
	if got := GradCheck(func() float64 { return math.NaN() }, x, []float32{0, 0}, GradStep); !math.IsNaN(got) {
		t.Errorf("an f that returns NaN gives the error %v, want NaN", got)
	}
}

// TestGradCheckSteps: the first error is GradCheck's, the second is against
// the nominal difference, with the same normalization. On TestCentralDiff32's
// f, slopes (3, −2) at x = (1, 0.5), the right gradient has a realized error
// of 0. Its nominal error is largest at x[0]: the slope 3 times
// (h₊ + h₋)/2h − 1 = 33555·2⁻²⁴/2h − 1 = 2.9·10⁻⁵, divided by ‖g‖∞ = 3.
func TestGradCheckSteps(t *testing.T) {
	const h = 1e-3
	x, g := []float32{1, 0.5}, []float32{3, -2}
	realized, nominal := GradCheckSteps(linear(g, x), x, g, h)
	if want := 33555*0x1p-24/(2*h) - 1; realized != 0 || !(math.Abs(nominal-want) <= 1e-12) {
		t.Errorf("errors %v (realized) and %v (nominal), want 0 and %v", realized, nominal, want)
	}
}
