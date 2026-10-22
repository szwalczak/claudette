package testutil

import "math"

// GradStep and GradTol are the step and the tolerance of GradCheck for a
// function f that is computed in float64 from float32 parameters (derivation 9
// of tasks/03-bigram.md; TestGradCheckStep in internal/nn measures the error
// against the step). A forward pass that rounds to float32 has a higher error
// floor and needs a step and a tolerance of its own (D8 and derivation 11 of
// tasks/04-mlp.md).
const (
	GradStep = 1e-3
	GradTol  = 1e-5
)

// CentralDiff32 is the central difference of f in the float32 parameter x[i]
// (derivation 9 of tasks/03-bigram.md). x[i] is set to float32(x[i] ± h), so
// the steps taken are h₊ = float32(xᵢ+h) − xᵢ and h₋ = xᵢ − float32(xᵢ−h),
// not h:
//
//	realized = (f(x+h₊) − f(x−h₋)) / (h₊ + h₋)
//	nominal  = (f(x+h₊) − f(x−h₋)) / 2h
//
// nominal is the naive recipe, kept to measure what it costs. f must read x;
// x[i] is put back to its saved value.
func CentralDiff32(f func() float64, x []float32, i int, h float64) (realized, nominal float64) {
	xi := x[i]
	x[i] = float32(float64(xi) + h)
	hPlus := float64(x[i]) - float64(xi)
	fPlus := f()
	x[i] = float32(float64(xi) - h)
	hMinus := float64(xi) - float64(x[i])
	fMinus := f()
	x[i] = xi
	return (fPlus - fMinus) / (hPlus + hMinus), (fPlus - fMinus) / (2 * h)
}

// GradCheck compares the analytic gradient g of f with the realized central
// difference (CentralDiff32) in every element of x, and returns the largest
// error
//
//	err = |gᵢ − numericᵢ| / max(1, ‖g‖∞)
//
// which is absolute for gradients smaller than 1 and relative to the largest
// one otherwise. A NaN anywhere makes the error NaN, so callers compare with
// !(err <= tol). x is left as it was.
func GradCheck(f func() float64, x, g []float32, h float64) float64 {
	scale := 1.0
	for _, gi := range g {
		scale = max(scale, math.Abs(float64(gi)))
	}
	var maxErr float64
	for i := range x {
		numeric, _ := CentralDiff32(f, x, i, h)
		maxErr = max(maxErr, math.Abs(float64(g[i])-numeric)/scale)
	}
	return maxErr
}
