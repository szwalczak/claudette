package micrograd

import (
	"math"
	"slices"
	"testing"
)

// unitRoundoff is u = 2⁻⁵³, the unit roundoff of float64: a correctly rounded
// result is within a factor 1 ± u of the exact one.
const unitRoundoff = 0x1p-53

// Gradcheck settings (derivation 5). With h = 10⁻⁶ a correct gradient is off
// by about 10⁻¹⁰·max(1, |L|) (step 1), and a real bug, such as a missing
// factor or a wrong sign, by order 1; the tolerance lies between the two.
const (
	gradStep = 1e-6
	gradTol  = 1e-6
)

// diffFunc approximates f′(x) from values of f near x, with step h.
type diffFunc func(f func(float64) float64, x, h float64) float64

// centralDiff approximates f′(x) by the central difference (derivation 5):
//
//	(f(x+h) − f(x−h)) / 2h = f′(x) + h²/6·f‴(ξ),  ξ ∈ [x−h, x+h]
//
// The truncation error falls as h²; rounding adds about u·|f|/h, which grows
// as h shrinks. The total is smallest near h = (3u)^{1/3} ≈ 7·10⁻⁶ when
// |f| ≈ |f‴|.
func centralDiff(f func(float64) float64, x, h float64) float64 {
	return (f(x+h) - f(x-h)) / (2 * h)
}

// forwardDiff approximates f′(x) by the one-sided difference
//
//	(f(x+h) − f(x)) / h = f′(x) + h/2·f″(ξ),  ξ ∈ [x, x+h]
//
// Its truncation error falls only as h, so its best error, near h = 2√u ≈
// 2·10⁻⁸, is about a thousand times worse than centralDiff's. It is here for
// comparison only (TestDiffErrorVsStep).
func forwardDiff(f func(float64) float64, x, h float64) float64 {
	return (f(x+h) - f(x)) / h
}

// gradCheck compares the gradient that Backward computes for each parameter
// with a central difference of the loss (derivation 5) and returns the
// largest error
//
//	err = |analytic − numeric| / max(1, |analytic|, |numeric|)
//
// which is relative for large gradients and absolute for small ones. A NaN or
// infinite gradient gives a NaN error, and the max keeps it, so callers must
// compare with !(err <= tol), which a NaN fails, not with err > tol.
// params must be leaves, and loss must build a new graph from their current
// Data every time it is called. gradCheck zeroes the params' Grad before its
// Backward, so on return each Grad holds the analytic gradient, and it puts
// each perturbed Data back to its saved value rather than stepping back by h,
// which need not give back x exactly.
func gradCheck(loss func() *Value, params []*Value) float64 {
	ZeroGrad(params)
	loss().Backward()
	var maxErr float64
	for _, p := range params {
		x := p.Data
		numeric := centralDiff(func(xp float64) float64 {
			p.Data = xp
			return loss().Data
		}, x, gradStep)
		p.Data = x
		maxErr = max(maxErr, math.Abs(p.Grad-numeric)/max(1, math.Abs(p.Grad), math.Abs(numeric)))
	}
	return maxErr
}

// TestCentralDiff checks centralDiff against exact derivatives. The error must
// stay within twice the leading terms of derivation 5:
//
//	h²/6·|f‴(x)|  +  u·(2|f(x)| + |x·f′(x)|)/h
//
// truncation, rounding of the two evaluations of f (each within 1 ulp ≤ 2u),
// and rounding of x ± h. The factor 2 covers what the leading terms leave out:
// f‴ at ξ instead of x, and terms of relative size h or u. For x³ the central
// difference is 3x² + h² exactly, so at h = 10⁻³ the truncation term alone
// is the whole error.
func TestCentralDiff(t *testing.T) {
	cube := func(x float64) float64 { return x * x * x }
	tests := []struct {
		name       string
		f, df, d3f func(float64) float64 // f, f′ and f‴
		xs         []float64
	}{
		{"exp", math.Exp, math.Exp, math.Exp, []float64{-1, 0, 1, 3}},
		{"sin", math.Sin, math.Cos, func(x float64) float64 { return -math.Cos(x) }, []float64{-1, 0.5, 2}},
		{"x³", cube, func(x float64) float64 { return 3 * x * x }, func(float64) float64 { return 6 }, []float64{-2, 0.5, 1.5}},
	}
	for _, tt := range tests {
		for _, x := range tt.xs {
			for _, h := range []float64{1e-3, 1e-6} {
				got, want := centralDiff(tt.f, x, h), tt.df(x)
				lead := h*h/6*math.Abs(tt.d3f(x)) + unitRoundoff*(2*math.Abs(tt.f(x))+math.Abs(x*want))/h
				if err := math.Abs(got - want); !(err <= 2*lead) { // a NaN fails
					t.Errorf("%s′(%v), h = %g: got %.17g, want %.17g; error %.2e > bound %.2e",
						tt.name, x, h, got, want, err, 2*lead)
				}
			}
		}
	}
}

// TestDiffErrorVsStep is the experiment of step 1: the relative error of
// centralDiff and forwardDiff for f = exp against the step h, averaged over
// 1000 points x ∈ [0.5, 1.5). At a single point the rounding errors sometimes
// cancel by luck, so one point gives a noisy curve; the average is smooth.
// For exp, f = f′ = f″ = f‴, and derivation 5 predicts the relative errors
//
//	central: h²/6 + u/h, smallest at h* = (3u)^{1/3} ≈ 6.9·10⁻⁶, where it is ≈ 2.4·10⁻¹¹
//	forward: h/2 + 2u/h, smallest at h* = 2√u ≈ 2.1·10⁻⁸, where it is ≈ 2.1·10⁻⁸
//
// The rounding term is an estimate of a typical error, not a bound. The test
// checks that the measured minimum over a grid of 5 steps per decade lies
// within a factor of 4 of each predicted step and error. Run with -v for the
// whole curve.
func TestDiffErrorVsStep(t *testing.T) {
	const points = 1000
	meanRelErr := func(diff diffFunc, h float64) float64 {
		var sum float64
		for i := range points {
			x := 0.5 + float64(i)/points
			exact := math.Exp(x)
			sum += math.Abs(diff(math.Exp, x, h)-exact) / exact
		}
		return sum / points
	}

	var steps []float64 // 10⁻² … 10⁻¹², 5 per decade
	for k := 10; k <= 60; k++ {
		steps = append(steps, math.Pow(10, -float64(k)/5))
	}

	curves := []struct {
		name    string
		diff    diffFunc
		predict func(h float64) float64 // predicted relative error
		hStar   float64                 // predicted best step
	}{
		{"central", centralDiff,
			func(h float64) float64 { return h*h/6 + unitRoundoff/h }, math.Cbrt(3 * unitRoundoff)},
		{"forward", forwardDiff,
			func(h float64) float64 { return h/2 + 2*unitRoundoff/h }, 2 * math.Sqrt(unitRoundoff)},
	}
	errs := make([][]float64, len(curves)) // errs[i][j]: curve i at steps[j]
	for i, c := range curves {
		for _, h := range steps {
			errs[i] = append(errs[i], meanRelErr(c.diff, h))
		}
	}

	t.Logf("%-9s  %-9s %-9s  %-9s %s", "h", "central", "predicted", "forward", "predicted")
	for j, h := range steps {
		t.Logf("%-9.2e  %-9.2e %-9.2e  %-9.2e %.2e", h,
			errs[0][j], curves[0].predict(h), errs[1][j], curves[1].predict(h))
	}

	within4 := func(got, want float64) bool { return got >= want/4 && got <= want*4 }
	for i, c := range curves {
		bestErr := slices.Min(errs[i])
		bestH := steps[slices.Index(errs[i], bestErr)]
		errStar := c.predict(c.hStar)
		t.Logf("%s: best h %.2e (predicted %.2e), error %.2e (predicted %.2e)",
			c.name, bestH, c.hStar, bestErr, errStar)
		if !within4(bestH, c.hStar) || !within4(bestErr, errStar) {
			t.Errorf("%s: best h %.2e with error %.2e, want within 4× of h* = %.2e and %.2e",
				c.name, bestH, bestErr, c.hStar, errStar)
		}
	}
}
