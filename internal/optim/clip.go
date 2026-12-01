package optim

import (
	"fmt"
	"math"

	"tolk/internal/nn"
)

// GradNorm returns the global norm of the gradients of params (derivation
// 12): all of them as one vector g, ‖g‖ = √(Σ g²), summed in float64 in the
// order of params and of their elements. A square of a float32 cannot
// overflow a float64 sum, so the norm is +Inf only for an infinite gradient,
// and NaN for a NaN one.
func GradNorm(params []*nn.Param) float64 {
	var sum float64
	for _, p := range params {
		for _, g := range p.Grad.Data {
			sum += float64(g) * float64(g)
		}
	}
	return math.Sqrt(sum)
}

// ClipGradNorm clips the gradients of params at the global norm c
// (derivation 12, D10): if their norm n = GradNorm(params) is above c, it
// scales every gradient by c/n, g ← float32(g·c/n), which keeps the direction
// and gives the norm c up to the rounding of each element; otherwise it
// leaves them as they are, to the bit. It returns n, the norm before
// clipping, so that n > c tells the caller that it clipped.
//
// A NaN norm clips nothing, and +Inf scales every gradient by 0, which makes
// an infinite one NaN: either way the step that follows is not finite, as it
// would be without clipping.
//
// Panics unless c is positive and finite.
func ClipGradNorm(params []*nn.Param, c float64) float64 {
	if !(c > 0 && c <= math.MaxFloat64) {
		panic(fmt.Sprintf("optim: ClipGradNorm: c = %v, want a positive finite norm", c))
	}
	n := GradNorm(params)
	if n > c {
		scale := c / n
		for _, p := range params {
			for i, g := range p.Grad.Data {
				p.Grad.Data[i] = float32(float64(g) * scale)
			}
		}
	}
	return n
}
