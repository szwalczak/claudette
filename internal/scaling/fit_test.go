package scaling

import (
	"cmp"
	"fmt"
	"math"
	"slices"
	"testing"

	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// near reports whether got is within tol of want, relative to |want|: at
// want = 0 only 0 is near. A NaN is never near.
func near(got, want, tol float64) bool {
	return math.Abs(got-want) <= tol*math.Abs(want)
}

// isoX returns ln N of the family at k = 2 to 6, the sizes of D10's
// smallest budget: 12.84 to 15.07.
func isoX() []float64 {
	var x []float64
	for k := 2; k <= 6; k++ {
		x = append(x, math.Log(Chinchilla.N(float64(k))))
	}
	return x
}

// residuals returns yᵢ − (a·xᵢ² + b·xᵢ + c).
func residuals(x, y []float64, a, b, c float64) []float64 {
	r := make([]float64, len(x))
	for i := range x {
		r[i] = y[i] - (a*x[i]*x[i] + b*x[i] + c)
	}
	return r
}

// TestParabola: Parabola's least squares.
//   - Through three points it is the one parabola through them: 2x² − 3x + 1
//     through (0, 1), (1, 0) and (3, 10).
//   - On points of a known parabola, an isoFLOP curve of vertex 14.2 and
//     loss 2.05 at ln N of the family at k = 2 to 6, it gives that parabola
//     and its vertex. Uncentred, x and x² of these points are nearly
//     parallel, which centring is for.
//   - On the same points with noise, its residuals satisfy the normal
//     equations, Σr = Σx·r = Σx²·r = 0, up to rounding: no other parabola
//     is closer to the points.
//   - Where its x lie so close, 10⁻²⁰⁰ apart, that u² underflows to 0, it
//     returns NaNs.
//   - It panics on fewer than three distinct x, or on x and y of other
//     lengths.
func TestParabola(t *testing.T) {
	a, b, c := Parabola([]float64{0, 1, 3}, []float64{1, 0, 10})
	if !near(a, 2, 1e-14) || !near(b, -3, 1e-14) || !near(c, 1, 1e-14) {
		t.Errorf("through three points: %v, %v, %v, want 2, −3, 1", a, b, c)
	}

	const curve, vertex, floor = 0.08, 14.2, 2.05 // y = curve·(x − vertex)² + floor
	x := isoX()
	y := make([]float64, len(x))
	for i, v := range x {
		y[i] = curve*(v-vertex)*(v-vertex) + floor
	}
	a, b, c = Parabola(x, y)
	if !near(a, curve, 1e-10) || !near(b, -2*curve*vertex, 1e-10) || !near(c, curve*vertex*vertex+floor, 1e-10) {
		t.Errorf("a known parabola: %v, %v, %v, want %v, %v, %v", a, b, c, curve, -2*curve*vertex, curve*vertex*vertex+floor)
	}
	if v := -b / (2 * a); !near(v, vertex, 1e-12) {
		t.Errorf("a known parabola: vertex %v, want %v", v, vertex)
	}

	rng := tensor.NewRNG(1)
	for i := range y {
		y[i] += 0.01 * rng.Normal()
	}
	a, b, c = Parabola(x, y)
	r := residuals(x, y, a, b, c)
	for j := range 3 { // the normal equation of the power x^j
		var s, scale float64
		for i := range x {
			p := math.Pow(x[i], float64(j))
			s += p * r[i]
			scale += math.Abs(p * y[i])
		}
		if !(math.Abs(s) <= 1e-12*scale) {
			t.Errorf("noisy points: Σx^%d·r = %v, want 0 up to %v", j, s, 1e-12*scale)
		}
	}
	if rss := dot(r, r); !(rss > 0) {
		t.Errorf("noisy points: RSS = %v, want above 0", rss)
	}

	if a, b, c := Parabola([]float64{0, 1e-200, 2e-200}, []float64{1, 2, 3}); !math.IsNaN(a) || !math.IsNaN(b) || !math.IsNaN(c) {
		t.Errorf("x 10⁻²⁰⁰ apart: %v, %v, %v, want NaNs", a, b, c)
	}

	for _, tt := range []struct {
		name string
		x, y []float64
	}{
		{"two points", []float64{1, 2}, []float64{1, 2}},
		{"two distinct x", []float64{1, 1, 2, 2}, []float64{1, 2, 3, 4}},
		{"lengths", []float64{1, 2, 3}, []float64{1, 2}},
	} {
		testutil.MustPanicWith(t, tt.name, "scaling: Parabola", func() { Parabola(tt.x, tt.y) })
	}
}

// TestLine: Line's least squares.
//   - On points of a known line, y = −0.5x + 3 at x = 1, 2, 4 and 8, it
//     gives that line.
//   - On three points off a line, (0, 0), (1, 1) and (2, 1), it gives the
//     line worked by hand: x̄ = 1, ȳ = 2/3, slope = Σ(x − x̄)(y − ȳ)/Σ(x − x̄)²
//     = (2/3 + 0 + 1/3)/2 = 1/2, and intercept 2/3 − 1/2 = 1/6.
//   - It panics on one distinct x, or on x and y of other lengths.
func TestLine(t *testing.T) {
	for _, tt := range []struct {
		name             string
		x, y             []float64
		slope, intercept float64
	}{
		{"a known line", []float64{1, 2, 4, 8}, []float64{2.5, 2, 1, -1}, -0.5, 3},
		{"by hand", []float64{0, 1, 2}, []float64{0, 1, 1}, 0.5, 1.0 / 6},
	} {
		slope, intercept := Line(tt.x, tt.y)
		if !near(slope, tt.slope, 1e-15) || !near(intercept, tt.intercept, 1e-15) {
			t.Errorf("%s: Line = %v, %v, want %v, %v", tt.name, slope, intercept, tt.slope, tt.intercept)
		}
	}
	for _, tt := range []struct {
		name string
		x, y []float64
	}{
		{"one point", []float64{1}, []float64{1}},
		{"one distinct x", []float64{2, 2, 2}, []float64{1, 2, 3}},
		{"lengths", []float64{1, 2}, []float64{1}},
	} {
		testutil.MustPanicWith(t, tt.name, "scaling: Line", func() { Line(tt.x, tt.y) })
	}
}

// TestRegress: regress on cases worked by hand.
//   - y = 2f + 3g + 1 exactly, at f = 0, 1, 2, 3 and g = 1, 0, 2, 5: a = 2,
//     b = 3 and c = 1.
//   - g = 2f: the centred columns are parallel, and there is no answer.
//   - g = 0.1·f, rounded: parallel too, though rounding leaves the
//     determinant at 1.1·10⁻¹⁶ above 0, 4·10⁻¹⁶ of Σf̃²·Σg̃². No answer.
//   - g constant: its centred column is 0, and there is no answer.
func TestRegress(t *testing.T) {
	f, g := []float64{0, 1, 2, 3}, []float64{1, 0, 2, 5}
	y := make([]float64, len(f))
	tenth := make([]float64, len(f))
	for i := range f {
		y[i] = 2*f[i] + 3*g[i] + 1
		tenth[i] = 0.1 * f[i]
	}
	if a, b, c, ok := regress(f, g, y); !ok || !near(a, 2, 1e-14) || !near(b, 3, 1e-14) || !near(c, 1, 1e-14) {
		t.Errorf("exact: regress = %v, %v, %v, %v, want 2, 3, 1, true", a, b, c, ok)
	}
	for _, tt := range []struct {
		name string
		g    []float64
	}{
		{"parallel", []float64{0, 2, 4, 6}},
		{"parallel but for rounding", tenth},
		{"constant", []float64{7, 7, 7, 7}},
	} {
		if a, b, c, ok := regress(f, tt.g, y); ok {
			t.Errorf("%s: regress = %v, %v, %v, true, want no answer", tt.name, a, b, c)
		}
	}
}

// isoBudgets are D10's budgets, in FLOPs, each with the first k of the five
// sizes that it trains, k = 2–6, 3–7 and 4–8, and its name in a chart's
// legend.
var isoBudgets = []struct {
	c     float64
	k0    int
	label string
}{{1e14, 2, "10¹⁴ FLOPs"}, {3e14, 3, "3·10¹⁴ FLOPs"}, {1e15, 4, "10¹⁵ FLOPs"}}

// isoSize returns the size k of the budget c: N, FamilySize(k)'s n, and D =
// Tokens(c, k), the tokens that c trains it on.
func isoSize(c float64, k int) (n, d float64) {
	return Chinchilla.N(float64(k)), Tokens(c, float64(k))
}

// isoPoints returns the points of D10's isoFLOP grid made by the law l: each
// budget's five sizes, of loss l.Loss(N, D).
func isoPoints(l Law) []Point {
	var ps []Point
	for _, b := range isoBudgets {
		for k := b.k0; k < b.k0+5; k++ {
			n, d := isoSize(b.c, k)
			ps = append(ps, Point{N: n, D: d, Val: l.Loss(n, d)})
		}
	}
	return ps
}

// gridLaw is a law at a pair of FitLaw's grid, whose losses on D10's grid,
// 1.8 to 2.2, are near our runs'.
var gridLaw = Law{E: 1.2, A: 40, B: 60, Alpha: 0.34, Beta: 0.28}

// isLaw reports whether got is the law want, as FitLaw finds a law at a pair
// of its grid: its exponents exactly, and its E, A and B to 10⁻⁸.
func isLaw(got, want Law) bool {
	return got.Alpha == want.Alpha && got.Beta == want.Beta &&
		near(got.E, want.E, 1e-8) && near(got.A, want.A, 1e-8) && near(got.B, want.B, 1e-8)
}

// factorial returns the points of a law l, or of any loss of N and D, on
// a grid of N = 10⁵, 10⁶, 10⁷ by D = 10⁶, 10⁷, 10⁸, every N with every D.
// Centred, a feature of N and a feature of D are then orthogonal:
// Σᵢⱼ (fᵢ − f̄)(gⱼ − ḡ) = Σᵢ(fᵢ − f̄)·Σⱼ(gⱼ − ḡ) = 0, so regress's a is
// Σf̃ỹ/Σf̃², whose sign is that of the loss's change with N, and its b that
// of its change with D.
func factorial(loss func(n, d float64) float64) []Point {
	var ps []Point
	for _, n := range []float64{1e5, 1e6, 1e7} {
		for _, d := range []float64{1e6, 1e7, 1e8} {
			ps = append(ps, Point{N: n, D: d, Val: loss(n, d)})
		}
	}
	return ps
}

// checkFits checks what FitLaw promises of every list: at most one fit for
// each pair of the grid, E, A and B ≥ 0, the least RSS first, and each RSS
// that of its law, Σ(Val − L(N, D))².
func checkFits(t *testing.T, name string, ps []Point, fits []Fit) {
	t.Helper()
	if len(fits) > 146*146 {
		t.Errorf("%s: %d fits, want at most 146² = 21,316", name, len(fits))
	}
	if !slices.IsSortedFunc(fits, func(p, q Fit) int { return cmp.Compare(p.RSS, q.RSS) }) {
		t.Errorf("%s: fits not sorted by RSS", name)
	}
	for _, f := range fits {
		if !(f.E >= 0 && f.A >= 0 && f.B >= 0) {
			t.Errorf("%s: a fit at α = %v, β = %v has E, A, B = %v, %v, %v, want all ≥ 0", name, f.Alpha, f.Beta, f.E, f.A, f.B)
			return
		}
	}
	if len(fits) > 0 {
		var rss float64
		for _, p := range ps {
			r := p.Val - fits[0].Loss(p.N, p.D)
			rss += r * r
		}
		if !testutil.Same(fits[0].RSS, rss) {
			t.Errorf("%s: the first fit's RSS = %v, want %v", name, fits[0].RSS, rss)
		}
	}
}

// TestFitLaw: FitLaw on points made by a law.
//   - On D10's isoFLOP grid, a law at a pair of the grid, α = 0.34 and
//     β = 0.28, is the first fit, its E, A and B to rounding, and its RSS
//     near 0.
//   - Off the grid, α = 0.3437 and β = 0.2851, the first fit is within the
//     grid's step of the law, and predicts every point within 10⁻³, a tenth
//     of the noise of a run that step 1 measured, 0.0094: the grid's step
//     costs the law less than its points' own noise.
//   - It skips a pair whose E, A or B is negative. On a factorial design
//     (factorial), a law of E = −0.5 has no fit at its own pair, though its
//     points are exact there; a loss that rises with N, or with D, has no
//     fit at all. Points that share one D have none either: regress has no
//     single answer at any pair.
//   - A flat loss, 2 at every point of the factorial design, has a fit at
//     every pair: E = 2 and A = B = 0, which it admits, at an RSS of exactly
//     0. All 146² tie, and stay in the grid's order.
//   - Every list is sorted, its fits have E, A, B ≥ 0, and an RSS is its
//     law's (checkFits).
//   - It panics on fewer than four points, and on a point of N < 1, D < 1,
//     or a Val not finite.
func TestFitLaw(t *testing.T) {
	ps := isoPoints(gridLaw)
	fits := FitLaw(ps)
	checkFits(t, "on the grid", ps, fits)
	if len(fits) < 2 {
		t.Fatalf("on the grid: %d fits", len(fits))
	}
	f := fits[0]
	if !isLaw(f.Law, gridLaw) || !(f.RSS < 1e-24) {
		t.Errorf("on the grid: first fit %+v, want %+v and an RSS near 0", f, gridLaw)
	}
	t.Logf("on the grid: %d fits, the first %+v, the second at α = %v, β = %v with RSS %.3g",
		len(fits), f, fits[1].Alpha, fits[1].Beta, fits[1].RSS)

	off := gridLaw
	off.Alpha, off.Beta = 0.3437, 0.2851
	ps = isoPoints(off)
	fits = FitLaw(ps)
	checkFits(t, "off the grid", ps, fits)
	if len(fits) == 0 {
		t.Fatal("off the grid: no fit")
	}
	f = fits[0]
	if !(math.Abs(f.Alpha-off.Alpha) <= 0.01 && math.Abs(f.Beta-off.Beta) <= 0.01) {
		t.Errorf("off the grid: first fit at α = %v, β = %v, want within 0.01 of %v, %v", f.Alpha, f.Beta, off.Alpha, off.Beta)
	}
	var worst float64
	for _, p := range ps {
		worst = max(worst, math.Abs(f.Loss(p.N, p.D)-p.Val))
	}
	if !(worst <= 1e-3) {
		t.Errorf("off the grid: the first fit misses a point by %v, want at most 10⁻³", worst)
	}
	t.Logf("off the grid: %d fits, the first %+v, which misses a point by %.2g at most", len(fits), f, worst)

	negative := Law{E: -0.5, A: 40, B: 60, Alpha: 0.3, Beta: 0.3}
	ps = factorial(negative.Loss)
	if _, _, e, ok := regress(features(ps, 0.3, 0.3)); !ok || !near(e, -0.5, 1e-9) {
		t.Fatalf("negative E: regress at its pair gives E = %v, %v, want −0.5", e, ok)
	}
	fits = FitLaw(ps)
	checkFits(t, "negative E", ps, fits)
	for _, f := range fits {
		if f.Alpha == 0.3 && f.Beta == 0.3 {
			t.Errorf("negative E: a fit at its own pair, %+v", f)
		}
	}
	for _, tt := range []struct {
		name string
		loss func(n, d float64) float64
	}{
		{"rises with N", func(n, d float64) float64 { return 2 + 0.1*math.Log(n) + 60*math.Pow(d, -0.3) }},
		{"rises with D", func(n, d float64) float64 { return 2 + 40*math.Pow(n, -0.3) + 0.1*math.Log(d) }},
	} {
		if fits := FitLaw(factorial(tt.loss)); len(fits) != 0 {
			t.Errorf("%s: %d fits, the first %+v, want none", tt.name, len(fits), fits[0])
		}
	}
	var oneD []Point
	for k := 2; k <= 6; k++ {
		n, _, _ := FamilySize(float64(k))
		oneD = append(oneD, Point{N: n, D: 1e7, Val: gridLaw.Loss(n, 1e7)})
	}
	if fits := FitLaw(oneD); len(fits) != 0 {
		t.Errorf("one D: %d fits, want none", len(fits))
	}

	ps = factorial(func(n, d float64) float64 { return 2 })
	fits = FitLaw(ps)
	checkFits(t, "flat", ps, fits)
	if len(fits) != 146*146 {
		t.Errorf("flat: %d fits, want 146² = 21,316", len(fits))
	}
	for i, f := range fits {
		want := Fit{Law: Law{E: 2, Alpha: float64(5+i/146) / 100, Beta: float64(5+i%146) / 100}}
		if f != want {
			t.Errorf("flat: fit %d is %+v, want %+v", i, f, want)
			break
		}
	}

	testutil.MustPanicWith(t, "three points", "scaling: FitLaw of 3 points", func() { FitLaw(ps[:3]) })
	for _, p := range []Point{
		{N: 0.5, D: 1e7, Val: 2},
		{N: 1e6, D: 0, Val: 2},
		{N: math.Inf(1), D: 1e7, Val: 2},
		{N: 1e6, D: math.NaN(), Val: 2},
		{N: 1e6, D: math.Inf(1), Val: 2},
		{N: 1e6, D: 1e7, Val: math.NaN()},
		{N: 1e6, D: 1e7, Val: math.Inf(-1)},
	} {
		testutil.MustPanicWith(t, "a bad point", "scaling: FitLaw: point 1", func() {
			FitLaw([]Point{{N: 1e6, D: 1e7, Val: 2}, p, {N: 2e6, D: 1e7, Val: 2}, {N: 3e6, D: 1e7, Val: 2}})
		})
	}
}

// features returns FitLaw's columns at α and β, N^(−α) and D^(−β), and the
// losses, regress's arguments.
func features(ps []Point, alpha, beta float64) (f, g, y []float64) {
	for _, p := range ps {
		f = append(f, math.Pow(p.N, -alpha))
		g = append(g, math.Pow(p.D, -beta))
		y = append(y, p.Val)
	}
	return f, g, y
}

// optimumSlope returns the slope of ln N_opt against ln C across D10's
// budgets, where N_opt is the law l's own optimum over the family, in
// Chinchilla's count (Optimum): the a_N that the vertices of l's isoFLOP
// curves should give.
func optimumSlope(l Law) float64 {
	var lnC, lnN []float64
	for _, b := range isoBudgets {
		k, _ := Optimum(l, Chinchilla, b.c)
		lnC, lnN = append(lnC, math.Log(b.c)), append(lnN, math.Log(Chinchilla.N(k)))
	}
	a, _ := Line(lnC, lnN)
	return a
}

// TestFitNoise rehearses step 3's fits (derivation 6) on points of a known
// law before any run: D10's grid of 3 budgets × 5 sizes × 2 seeds, made by
// gridLaw, L = 1.2 + 40/N^0.34 + 60/D^0.28, whose losses, 1.8 to 2.2, are
// near our runs'. Each point has noise of standard deviation σ: 0 for the
// reference, step 1's σ of a run at 27M tokens, 0.0094, and phase 8's at
// 10M, 0.039. At each σ and each of 10 seeds of the noise, it fits:
//   - each budget's parabola in ln N, on its 10 points, and its vertex
//     N_opt (IsoVertex), when the parabola opens upward;
//   - the line of ln N_opt against ln C, whose slope is a_N;
//   - the law, whose own exponent of N_opt is β/(α + β).
//
// It logs each σ's mean and standard deviation of a_N, α, β and β/(α + β)
// over the seeds, and how many of the 30 parabolas opened downward, against
// the reference. It checks that the reference finds the law, and that its
// three parabolas open upward. Without noise, the vertices' a_N is 0.480,
// not the law's 0.452: it checks that the law's own optimum over the family
// (Optimum) gives the same slope to 0.005. So the parabola finds the
// optimum, and the gap is the exact C, which is not 6ND (derivation 4).
func TestFitNoise(t *testing.T) {
	testutil.Experiment(t)
	// fit returns a_N, the law, and how many parabolas open downward.
	fit := func(sigma float64, rng *tensor.RNG) (aN float64, l Law, down int) {
		var ps []Point
		var lnC, lnN []float64
		for _, b := range isoBudgets {
			var ks []int
			var vals []float64
			for k := b.k0; k < b.k0+5; k++ {
				n, d := isoSize(b.c, k)
				for range 2 {
					p := Point{N: n, D: d, Val: gridLaw.Loss(n, d) + sigma*rng.Normal()}
					ps = append(ps, p)
					ks, vals = append(ks, k), append(vals, p.Val)
				}
			}
			v, ok := IsoVertex(b.c, Chinchilla, ks, vals)
			if !ok {
				down++
				continue
			}
			lnC, lnN = append(lnC, math.Log(b.c)), append(lnN, math.Log(v.N))
		}
		aN = math.NaN()
		if len(lnC) >= 2 {
			aN, _ = Line(lnC, lnN)
		}
		return aN, FitLaw(ps)[0].Law, down
	}
	ref, refLaw, refDown := fit(0, tensor.NewRNG(0))
	if !isLaw(refLaw, gridLaw) || refDown != 0 {
		t.Errorf("without noise: the law %+v and %d parabolas downward, want %+v and none", refLaw, refDown, gridLaw)
	}
	own := optimumSlope(gridLaw)
	if !(math.Abs(ref-own) <= 0.005) {
		t.Errorf("without noise: the vertices' a_N %.4f, the law's optimum's over the family %.4f; want them within 0.005", ref, own)
	}
	t.Logf("without noise: a_N %.3f, and %.3f by the law's optimum over the family (Optimum); law α %.2f, β %.2f, β/(α+β) %.3f",
		ref, own, refLaw.Alpha, refLaw.Beta, refLaw.Beta/(refLaw.Alpha+refLaw.Beta))
	for _, sigma := range []float64{0.0094, 0.039} {
		var aNs, alphas, betas, exps []float64
		down := 0
		for seed := uint64(1); seed <= 10; seed++ {
			aN, l, d := fit(sigma, tensor.NewRNG(seed))
			down += d
			if !math.IsNaN(aN) {
				aNs = append(aNs, aN)
			}
			alphas, betas = append(alphas, l.Alpha), append(betas, l.Beta)
			exps = append(exps, l.Beta/(l.Alpha+l.Beta))
		}
		ms := func(xs []float64) string {
			if len(xs) < 2 {
				return fmt.Sprintf("%v", xs)
			}
			m, s := MeanSD(xs)
			return fmt.Sprintf("%.3f ± %.3f", m, s)
		}
		t.Logf("σ = %v: a_N %s over %d seeds; α %s, β %s, β/(α+β) %s; %d of 30 parabolas downward",
			sigma, ms(aNs), len(aNs), ms(alphas), ms(betas), ms(exps), down)
	}
}
