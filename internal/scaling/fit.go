package scaling

import (
	"cmp"
	"fmt"
	"math"
	"slices"
)

// Parabola returns the parabola y = a·x² + b·x + c of least squares through
// the points (xᵢ, yᵢ) (derivation 6 of tasks/11-modern.md): an isoFLOP
// curve, a budget's loss against x = ln N, whose vertex x* = −b/(2a) is the
// budget's best size when a > 0.
//
// It centres x first, u = x − x̄, for the conditioning: at x near 14, x and
// x² rise together and their columns are nearly parallel, while u and u²
// are not. It fits y = a·u² + b'·u + c' by regress and returns the same
// parabola in x, b = b' − 2a·x̄ and c = a·x̄² − b'·x̄ + c'.
//
// Three distinct u make u² and u independent, but rounding can still leave
// them without a single answer, as where x lie so close together that u²
// underflows to 0: then it returns NaNs, not a parabola.
//
// Panics unless len(x) = len(y) and x holds at least three distinct
// numbers, which a parabola needs.
func Parabola(x, y []float64) (a, b, c float64) {
	if len(x) != len(y) || distinct(x) < 3 {
		panic(fmt.Sprintf("scaling: Parabola of %d x and %d y, want as many y as x and three distinct x", len(x), len(y)))
	}
	mean, u := centre(x)
	u2 := make([]float64, len(u))
	for i, v := range u {
		u2[i] = v * v
	}
	a, b, c, ok := regress(u2, u, y)
	if !ok {
		return math.NaN(), math.NaN(), math.NaN()
	}
	return a, b - 2*a*mean, a*mean*mean - b*mean + c
}

// Line returns the line y = slope·x + intercept of least squares through the
// points (xᵢ, yᵢ) (derivation 6): between logarithms, a power law, as ln N_opt
// against ln C.
//
//	slope = Σ(x − x̄)(y − ȳ) / Σ(x − x̄)²,   intercept = ȳ − slope·x̄
//
// Panics unless len(x) = len(y) and x holds at least two distinct numbers.
func Line(x, y []float64) (slope, intercept float64) {
	if len(x) != len(y) || distinct(x) < 2 {
		panic(fmt.Sprintf("scaling: Line of %d x and %d y, want as many y as x and two distinct x", len(x), len(y)))
	}
	mx, u := centre(x)
	my, v := centre(y)
	slope = dot(u, v) / dot(u, u)
	return slope, my - slope*mx
}

// Point is a run's final loss Val, in nats, at N parameters and D tokens of
// training: a point of a Law.
type Point struct{ N, D, Val float64 }

// Law is Chinchilla's law of the loss (derivation 6):
//
//	L(N, D) = E + A/N^α + B/D^β
//
// E is the loss of an infinite model trained on infinite data, A/N^α what a
// model of N parameters falls short by, and B/D^β what D tokens of training
// fall short by.
type Law struct{ E, A, B, Alpha, Beta float64 }

// Loss returns L(n, d).
func (l Law) Loss(n, d float64) float64 {
	return l.E + l.A*math.Pow(n, -l.Alpha) + l.B*math.Pow(d, -l.Beta)
}

// Fit is a Law fitted to points, and its residual sum of squares,
// RSS = Σ(Valᵢ − L(Nᵢ, Dᵢ))².
type Fit struct {
	Law
	RSS float64
}

// FitLaw's grid: α and β from 0.05 to 1.50 by 0.01, each n/100, so that a
// value of the grid is the float64 of its literal: 34/100 is 0.34.
const gridLo, gridHi = 5, 150

// FitLaw fits Chinchilla's law to the points ps by least squares on L
// (derivation 6). It is their approach 3, without its Huber loss on ln L.
//
// For fixed α and β, L is linear in E, A and B, with the features 1, N^(−α)
// and D^(−β). So a grid over α and β, from 0.05 to 1.50 by 0.01, 146² =
// 21,316 pairs, solves for E, A and B at each pair by regress, with no
// optimizer.
//
// It returns the fit of every pair whose E, A and B are all ≥ 0, least RSS
// first, and in the grid's order, α and then β, among equal RSS. It skips a
// pair:
//   - whose E, A or B comes out negative. A negative A or B would have the
//     loss fall as the model or its data shrinks, and a negative E would put
//     the loss of an infinite model below 0;
//   - where regress has no single answer, as when every point has the same D.
//
// The first fit is the law. The fits near it in RSS are the flat valley
// along which E trades against A and α, and B against β, which derivation 6
// reports beside it. No fit at all means that no pair has a law of this form.
//
// Panics unless there are at least four points, more than the three numbers
// that a pair fits, so that the RSS of a pair is not 0 at every pair; and
// unless every point has a finite N ≥ 1 and D ≥ 1, counts of parameters and
// tokens, and a finite Val.
func FitLaw(ps []Point) []Fit {
	if len(ps) < 4 {
		panic(fmt.Sprintf("scaling: FitLaw of %d points, want at least 4", len(ps)))
	}
	y := make([]float64, len(ps))
	for i, p := range ps {
		if !(p.N >= 1 && p.N <= math.MaxFloat64 && p.D >= 1 && p.D <= math.MaxFloat64 && math.Abs(p.Val) <= math.MaxFloat64) {
			panic(fmt.Sprintf("scaling: FitLaw: point %d has N = %v, D = %v, Val = %v; want finite N, D ≥ 1 and a finite Val", i, p.N, p.D, p.Val))
		}
		y[i] = p.Val
	}
	// powers returns x^(−e) of every point's x, at each exponent e of the grid.
	powers := func(x func(Point) float64) [][]float64 {
		f := make([][]float64, gridHi-gridLo+1)
		for i := range f {
			f[i] = make([]float64, len(ps))
			for j, p := range ps {
				f[i][j] = math.Pow(x(p), -exponent(gridLo+i))
			}
		}
		return f
	}
	fn := powers(func(p Point) float64 { return p.N })
	fd := powers(func(p Point) float64 { return p.D })
	var fits []Fit
	for i := range fn {
		for j := range fd {
			a, b, e, ok := regress(fn[i], fd[j], y)
			if !ok || !(e >= 0 && a >= 0 && b >= 0) {
				continue
			}
			l := Law{E: e, A: a, B: b, Alpha: exponent(gridLo + i), Beta: exponent(gridLo + j)}
			var rss float64
			for _, p := range ps {
				r := p.Val - l.Loss(p.N, p.D)
				rss += r * r
			}
			fits = append(fits, Fit{l, rss})
		}
	}
	slices.SortStableFunc(fits, func(p, q Fit) int { return cmp.Compare(p.RSS, q.RSS) })
	return fits
}

// exponent returns the value n of FitLaw's grid, n/100.
func exponent(n int) float64 { return float64(n) / 100 }

// regress returns the a, b and c of least squares for y ≈ a·f + b·g + c over
// the points (fᵢ, gᵢ, yᵢ): Parabola's fit, f = u² and g = u, and FitLaw's,
// f = N^(−α) and g = D^(−β).
//
// Its normal equations are 3×3 (derivation 6). The last, c's, says that the
// residuals sum to 0, so the fit passes through the means:
// c = ȳ − a·f̄ − b·ḡ. Put into the other two, it leaves the 2×2 equations of
// the centred columns f̃ = f − f̄, g̃ = g − ḡ and ỹ = y − ȳ,
//
//	| Σf̃²   Σf̃g̃ | |a|   | Σf̃ỹ |
//	| Σf̃g̃   Σg̃² | |b| = | Σg̃ỹ |
//
// solved by Cramer's rule. Centring is for the conditioning: at a small α,
// N^(−α) varies by little beside its mean, by 16% across the family at
// α = 0.05, so uncentred its column would be nearly parallel to the ones.
//
// ok is false, and a and b have no single answer, where f̃ and g̃ are
// parallel or one of them is 0. Then the determinant det = Σf̃²·Σg̃² −
// (Σf̃g̃)² is 0 in exact arithmetic (Cauchy–Schwarz), but in float64 it is a
// residue of rounding, of either sign: at g = 0.1·f, 4·10⁻¹⁶ of Σf̃²·Σg̃²
// (TestRegress). So ok is false unless det is above 10⁻¹² of Σf̃²·Σg̃², the
// squared sine of the angle between f̃ and g̃. The columns of a fit are far
// from that: across FitLaw's grid on D10's points their squared sine is at
// least 0.86, and Parabola's u and u² at the family's sizes 0.94.
func regress(f, g, y []float64) (a, b, c float64, ok bool) {
	mf, fc := centre(f)
	mg, gc := centre(g)
	my, yc := centre(y)
	sff, sgg, sfg := dot(fc, fc), dot(gc, gc), dot(fc, gc)
	sfy, sgy := dot(fc, yc), dot(gc, yc)
	det := sff*sgg - sfg*sfg
	if !(det > 1e-12*sff*sgg) {
		return 0, 0, 0, false
	}
	a = (sfy*sgg - sgy*sfg) / det
	b = (sgy*sff - sfy*sfg) / det
	return a, b, my - a*mf - b*mg, true
}

// centre returns the mean of xs, and xs less it, in a new slice. It takes
// the mean as x₀ + Σ(xᵢ − x₀)/n, so that xs of one number centre to zeros,
// exactly, where Σxᵢ/n may round to a neighbour of that number and leave
// residues of rounding: regress would fit those as if they were a column.
func centre(xs []float64) (mean float64, centred []float64) {
	for _, x := range xs {
		mean += x - xs[0]
	}
	mean = xs[0] + mean/float64(len(xs))
	centred = make([]float64, len(xs))
	for i, x := range xs {
		centred[i] = x - mean
	}
	return mean, centred
}

// dot returns Σ aᵢ·bᵢ over a and b of one length.
func dot(a, b []float64) float64 {
	var s float64
	for i := range a {
		s += a[i] * b[i]
	}
	return s
}

// distinct returns the number of distinct numbers in xs.
func distinct(xs []float64) int {
	return len(slices.Compact(slices.Sorted(slices.Values(xs))))
}
