package optim

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"tolk/internal/nn"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// withGrad returns a Param of the shape with W = 0 and the gradient g.
func withGrad(g []float32, shape ...int) *nn.Param {
	p := nn.NewParam(tensor.New(shape...))
	copy(p.Grad.Data, g)
	return p
}

// TestGradNorm (derivation 12): the norm of hand-made gradients, in float64.
// 3 and 4 in a vector and 12 in a 1×1 matrix are one vector of norm
// √169 = 13; no parameters, or gradients of 0, have the norm 0; two
// gradients of 3·10³⁸ have the norm 3√2·10³⁸, though their squares overflow
// a float32; an infinite gradient makes the norm +Inf, a NaN one NaN.
func TestGradNorm(t *testing.T) {
	const big = float32(3e38)
	inf, nan := float32(math.Inf(-1)), float32(math.NaN())
	tests := []struct {
		name   string
		params []*nn.Param
		want   float64
	}{
		{"3, 4 and 12", []*nn.Param{withGrad([]float32{3, 4}, 2), withGrad([]float32{12}, 1, 1)}, 13},
		{"none", nil, 0},
		{"zeros", []*nn.Param{withGrad(nil, 2, 3)}, 0},
		{"near the largest float32", []*nn.Param{withGrad([]float32{big, -big}, 2)}, math.Sqrt2 * float64(big)},
		{"−Inf", []*nn.Param{withGrad([]float32{3, inf}, 2)}, math.Inf(1)},
		{"NaN", []*nn.Param{withGrad([]float32{3, 4}, 2), withGrad([]float32{nan}, 1)}, math.NaN()},
	}
	for _, tt := range tests {
		got := GradNorm(tt.params)
		if !testutil.Same(got, tt.want) && !(math.Abs(got-tt.want) <= 1e-15*tt.want) {
			t.Errorf("GradNorm(%s) = %v, want %v", tt.name, got, tt.want)
		}
	}
}

// TestClipGradNorm (derivation 12): gradients of a matrix and two vectors
// drawn N(0, 1), of norm about √34. Below c, or at c itself, they are left as
// they are, to the bit; above it they get the norm c within 10⁻⁶ relative, in
// the same direction (the cosine with the gradient before is 1 within 10⁻⁶),
// each element rounded once from float64: float32(g·c/n), to the bit. Either
// way ClipGradNorm returns the norm before.
func TestClipGradNorm(t *testing.T) {
	rng := tensor.NewRNG(1)
	params := []*nn.Param{param(rng, 5, 3), param(rng, 3), param(rng, 16)}
	norm := GradNorm(params)
	_, before := copies(params)
	for _, c := range []float64{100, norm, 1, 1e-3} {
		t.Run(fmt.Sprint(c), func(t *testing.T) {
			for i, p := range params {
				copy(p.Grad.Data, before[i])
			}
			if got := ClipGradNorm(params, c); got != norm {
				t.Errorf("ClipGradNorm returned %v, want the norm before, %v", got, norm)
			}
			_, after := copies(params)
			if !(norm > c) {
				if !slices.EqualFunc(after, before, slices.Equal) {
					t.Errorf("the norm %v is not above c = %v, and the gradients changed", norm, c)
				}
				return
			}
			var dot, na, nb float64
			for i := range before {
				for j, b := range before[i] {
					a := float64(after[i][j])
					dot, na, nb = dot+a*float64(b), na+a*a, nb+float64(b)*float64(b)
				}
			}
			if got := math.Sqrt(na); !(math.Abs(got-c) <= 1e-6*c) {
				t.Errorf("the norm after clipping is %v, want c = %v", got, c)
			}
			if cos := dot / math.Sqrt(na*nb); !(math.Abs(cos-1) <= 1e-6) {
				t.Errorf("the cosine of the gradients before and after clipping is %v, want 1", cos)
			}
			for i := range before {
				for j, b := range before[i] {
					if want := float32(float64(b) * c / norm); after[i][j] != want {
						t.Errorf("gradient %d, element %d: %v clipped to %v, want float32(g·c/n) = %v", i, j, b, after[i][j], want)
					}
				}
			}
		})
	}
}

// TestClipGradNormNotFinite: a NaN gradient makes the norm NaN, which is not
// above c, so nothing is clipped and the gradients stay to the bit; an
// infinite one makes it +Inf, which scales every gradient by 0: the finite
// ones become 0 and the infinite one NaN.
func TestClipGradNormNotFinite(t *testing.T) {
	nan, inf := float32(math.NaN()), float32(math.Inf(1))
	p := withGrad([]float32{3, nan, -4}, 3)
	if n := ClipGradNorm([]*nn.Param{p}, 1); !math.IsNaN(n) {
		t.Errorf("a NaN gradient: ClipGradNorm = %v, want NaN", n)
	}
	bits := func(xs []float32) []uint32 {
		var b []uint32
		for _, x := range xs {
			b = append(b, math.Float32bits(x))
		}
		return b
	}
	if want := []float32{3, nan, -4}; !slices.Equal(bits(p.Grad.Data), bits(want)) {
		t.Errorf("a NaN gradient: the gradients became %v, want %v", p.Grad.Data, want)
	}

	p = withGrad([]float32{3, inf, -4}, 3)
	if n := ClipGradNorm([]*nn.Param{p}, 1); !math.IsInf(n, 1) {
		t.Errorf("an infinite gradient: ClipGradNorm = %v, want +Inf", n)
	}
	if g := p.Grad.Data; g[0] != 0 || !math.IsNaN(float64(g[1])) || g[2] != 0 {
		t.Errorf("an infinite gradient: the gradients became %v, want 0, NaN, 0", g)
	}
}

// TestClipGradNormPanics: c must be a positive finite norm.
func TestClipGradNormPanics(t *testing.T) {
	params := []*nn.Param{withGrad([]float32{3, 4}, 2)}
	for _, c := range []float64{0, -1, math.NaN(), math.Inf(1)} {
		testutil.MustPanic(t, fmt.Sprintf("ClipGradNorm(c = %v)", c), func() { ClipGradNorm(params, c) })
	}
}

// BenchmarkGradNorm: the global norm of the gradients of the main deep
// network (deepParams), which trainer.Run computes at every step.
func BenchmarkGradNorm(b *testing.B) {
	params := deepParams()
	for b.Loop() {
		GradNorm(params)
	}
}
