package symmetry

import (
	"math"
	"slices"
	"testing"

	"tolk/internal/scaling"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// The tests of the circle's statistics (derivation 7 of
// tasks/12c-symmetry.md): W₁, the stationary law of a diffusion, and Kramers
// and Moyal's estimate on diffusions whose law is known (step 3's second
// known answer).

// TestW1 by closed forms: two point masses i and j bins apart are
// h·min(|i − j|, K − |i − j|) apart; a law from itself 0; symmetric within
// 10⁻¹⁵ (with K even, −F's median is the other of F's two middle values,
// which gives the same sum but for rounding); a law
// turned by m bins is at most h·m from itself; and the triangle inequality,
// on random laws.
func TestW1(t *testing.T) {
	const k, period = 16, 2.0
	h := period / k
	point := func(i int) []float64 { p := make([]float64, k); p[i] = 1; return p }
	for _, c := range [][2]int{{0, 0}, {0, 3}, {2, 15}, {5, 13}, {0, 8}} {
		d := abs(c[0] - c[1])
		want := h * float64(min(d, k-d))
		if got := W1(point(c[0]), point(c[1]), period); !(math.Abs(got-want) <= 1e-15) {
			t.Errorf("points %d and %d: W₁ = %v, want %v", c[0], c[1], got, want)
		}
	}
	rng := tensor.NewRNG(8)
	law := func() []float64 {
		p := make([]float64, k)
		var s float64
		for i := range p {
			p[i] = rng.Float64()
			s += p[i]
		}
		for i := range p {
			p[i] /= s
		}
		return p
	}
	for range 100 {
		p, q, r := law(), law(), law()
		if W1(p, p, period) != 0 || !(math.Abs(W1(p, q, period)-W1(q, p, period)) <= 1e-15) {
			t.Fatalf("W₁ not 0 on one law, or not symmetric")
		}
		if W1(p, r, period) > W1(p, q, period)+W1(q, r, period)+1e-15 {
			t.Fatalf("triangle inequality fails")
		}
		m := 1 + rng.IntN(k-1)
		turned := append(slices.Clone(p[k-m:]), p[:k-m]...)
		if W1(p, turned, period) > h*float64(min(m, k-m))+1e-15 {
			t.Fatalf("a law turned by %d bins moved by %v", m, W1(p, turned, period))
		}
	}
	testutil.MustPanicWith(t, "lengths", "symmetry: W1: 2 and 3 masses", func() { W1(make([]float64, 2), make([]float64, 3), 1) })
	testutil.MustPanicWith(t, "empty", "symmetry: W1: 0 and 0 masses", func() { W1(nil, nil, 1) })
	testutil.MustPanicWith(t, "period", "symmetry: W1: 2 and 2 masses, L = 0", func() { W1(make([]float64, 2), make([]float64, 2), 0) })
}

// total returns Σ xs.
func total(xs []float64) float64 {
	var s float64
	for _, x := range xs {
		s += x
	}
	return s
}

// abs returns |x| of an int.
func abs(x int) int { return max(x, -x) }

// sde is a diffusion dφ = b(φ)dt + √(2D(φ))dW on a circle of length L, ω = 2π/L:
//   - "von Mises": p ∝ e^{κ cos ωφ}, D = D₀(1 + ½ sin ωφ) and b = D′ + D·(ln p)′,
//     whose flux is 0;
//   - "tilted": D = D₀ and b = D₀(−κω sin ωφ + F), Φ(L) = F·L, a constant flux.
type sde struct {
	name           string
	period, kappa  float64
	d0, force      float64
	varying, tilts bool
}

func (s sde) omega() float64 { return 2 * math.Pi / s.period }

// coefficients returns b and D at φ.
func (s sde) coefficients(phi float64) (b, d float64) {
	w := s.omega()
	if s.tilts {
		return s.d0 * (-s.kappa*w*math.Sin(w*phi) + s.force), s.d0
	}
	d = s.d0 * (1 + 0.5*math.Sin(w*phi))
	return s.d0*0.5*w*math.Cos(w*phi) - d*s.kappa*w*math.Sin(w*phi), d
}

// atCenters returns b and D at the centers of k bins.
func (s sde) atCenters(k int) (b, d []float64) {
	b, d = make([]float64, k), make([]float64, k)
	for i := range k {
		b[i], d[i] = s.coefficients((float64(i) + 0.5) * s.period / float64(k))
	}
	return b, d
}

// TestStationaryExact (derivation 7): with b = 0 and D constant the law is
// uniform; the von Mises diffusion's law at the centers converges to
// e^{κ cos ωφ}, its error falling 4 times as h halves (3 to 5), with flux 0
// within 10⁻¹²; the tilted one's flux J is positive and solves J = b·p −
// (D·p)′ by central differences, the residual falling 4 times as h halves
// and within 10⁻² of J at k = 256; and a bin with no estimate cuts the
// circle, as does a bin with D = 0, its law e^Φ/D, finite where Φ passes e's
// range. (Fixed first, and failed: the von Mises error below 10⁻⁴ at
// k = 256, measured 1.1·10⁻⁴, and the residual within 10⁻³, measured
// 2.5·10⁻³; both are the h² of the formula and of the differences, which the
// ratios now test.)
func TestStationaryExact(t *testing.T) {
	flat, j := Stationary(make([]float64, 8), []float64{1, 1, 1, 1, 1, 1, 1, 1}, 3)
	if d := W1(flat, uniform(8), 3); !(d <= 1e-15) || !(math.Abs(j) <= 1e-15) {
		t.Errorf("no drift: law %v, flux %v; want uniform and 0", flat, j)
	}
	vm := sde{name: "von Mises", period: math.Pi / 2, kappa: 1.5, d0: 1e-3, varying: true}
	var errs []float64
	for _, k := range []int{32, 64, 128, 256} {
		b, d := vm.atCenters(k)
		p, flux := Stationary(b, d, vm.period)
		want := make([]float64, k)
		var s float64
		for i := range want {
			want[i] = math.Exp(vm.kappa * math.Cos(vm.omega()*(float64(i)+0.5)*vm.period/float64(k)))
			s += want[i]
		}
		var e float64
		for i := range want {
			e = max(e, math.Abs(p[i]-want[i]/s)*float64(k))
		}
		errs = append(errs, e)
		if !(math.Abs(flux) <= 1e-12) {
			t.Errorf("von Mises at k = %d: flux %v, want 0", k, flux)
		}
	}
	for i := 1; i < len(errs); i++ {
		if r := errs[i-1] / errs[i]; !(r >= 3 && r <= 5) {
			t.Errorf("von Mises: the error falls by %.2f from k = %d to %d (errors %v), want 3 to 5", r, 16<<i, 32<<i, errs)
		}
	}
	tl := sde{name: "tilted", period: math.Pi / 2, kappa: 1.5, d0: 1e-3, force: 2 / (math.Pi / 2), tilts: true}
	var fluxErrs []float64
	var b, d []float64
	for _, k := range []int{128, 256, 512} {
		b, d = tl.atCenters(k)
		p, flux := Stationary(b, d, tl.period)
		if !(flux > 0) {
			t.Errorf("tilted at k = %d: flux %v, want > 0", k, flux)
		}
		h := tl.period / float64(k)
		var e float64
		for i := range k {
			next, prev := (i+1)%k, (i+k-1)%k
			ji := b[i]*p[i]/h - (d[next]*p[next]-d[prev]*p[prev])/(2*h)/h
			e = max(e, math.Abs(ji-flux)/flux)
		}
		fluxErrs = append(fluxErrs, e)
	}
	for i := 1; i < len(fluxErrs); i++ {
		if r := fluxErrs[i-1] / fluxErrs[i]; !(r >= 3 && r <= 5) {
			t.Errorf("tilted: J − b·p + (D·p)′ falls by %.2f as h halves (errors %v), want 3 to 5", r, fluxErrs)
		}
	}
	if !(fluxErrs[1] <= 1e-2) {
		t.Errorf("tilted at k = 256: J − b·p + (D·p)′ up to %.3g of J, want ≤ 10⁻²", fluxErrs[1])
	}
	bc, dc := slices.Clone(b[:8]), slices.Clone(d[:8])
	bc[3] = math.NaN()
	pc, jc := Stationary(bc, dc, tl.period)
	if pc[3] != 0 || jc != 0 || !(math.Abs(total(pc)-1) <= 1e-12) {
		t.Errorf("a cut bin: mass %v there, flux %v, total %v; want 0, 0 and 1", pc[3], jc, total(pc))
	}
	if steep, _ := Stationary([]float64{1000, 1000, math.NaN()}, []float64{1, 1, 1}, 3); !slices.Equal(steep, []float64{0, 1, 0}) {
		t.Errorf("a cut circle where Φ reaches 1500: %v, want 0, 1, 0", steep)
	}
	if flat, _ := Stationary([]float64{0, 0, 0}, []float64{1, 3, 0}, 3); !(math.Abs(flat[0]-0.75) <= 1e-15) || !(math.Abs(flat[1]-0.25) <= 1e-15) || flat[2] != 0 {
		t.Errorf("b = 0 and D = 1, 3, 0, which cuts: %v, want 0.75, 0.25, 0", flat)
	}
	if all, _ := Stationary([]float64{math.NaN(), 0}, []float64{1, 0}, 1); !math.IsNaN(all[0]) {
		t.Errorf("every bin cut: %v, want NaN", all)
	}
	testutil.MustPanicWith(t, "one bin", "symmetry: Stationary: 1 drifts", func() { Stationary([]float64{0}, []float64{1}, 1) })
	testutil.MustPanicWith(t, "lengths", "symmetry: Stationary: 2 drifts and 3 noises", func() { Stationary(make([]float64, 2), make([]float64, 3), 1) })
}

// simulate returns n paths of the diffusion s by Euler–Maruyama at dt = 1,
// each `steps` long from a uniform start, sampled every `every` steps, and
// unwrapped (in parallel, path i from seed 100 + i).
func simulate(s sde, n, steps, every int) [][]float64 {
	paths := make([][]float64, n)
	tensor.ParallelFor(n, func(i int) {
		rng := tensor.NewRNG(uint64(100 + i))
		phi := s.period * rng.Float64()
		p := make([]float64, 0, steps/every)
		for t := range steps {
			b, d := s.coefficients(phi)
			phi += b + math.Sqrt(2*d)*rng.Normal()
			if t%every == 0 {
				p = append(p, phi)
			}
		}
		paths[i] = p
	})
	return paths
}

// TestKramersMoyalSDE (step 3's second known answer): 20 paths of 2·10⁶
// steps of each diffusion at D₀ = 5·10⁻⁵ on the circle of π/2 (ω = 4,
// κ = 1.5; the tilted one at F·L = 2), sampled every 10 steps; Kramers–Moyal
// at the lag of 10 steps into 32 bins, then Stationary. The law is within the
// 99th percentile of halvesSpread (50 halvings of the paths) of Stationary of
// the exact b and D at the same centers, the same discretization; the flux is
// the paths' mean turns per unit of time, within 3 standard errors over the
// paths. Biases fixed before: Euler's, of the order (√(2D₀)·ω)² = 1.6·10⁻³;
// the lag's, the drift's relaxation over 10 steps, D₀κω²·10 = 1.2%; against
// a noise of about 1/√(paths × steps/mixing) = 1/√(20·2·10⁶·5·10⁻⁵/2.5) ≈ 3.5%.
func TestKramersMoyalSDE(t *testing.T) {
	testutil.Experiment(t)
	const k, every, lag = 32, 10, 1
	for _, s := range []sde{
		{name: "von Mises", period: math.Pi / 2, kappa: 1.5, d0: 5e-5, varying: true},
		{name: "tilted", period: math.Pi / 2, kappa: 1.5, d0: 5e-5, force: 2 / (math.Pi / 2), tilts: true},
	} {
		const n, steps = 20, 2000000
		paths := simulate(s, n, steps, every)
		est := func(idx []int) []float64 {
			km := KramersMoyal(pick(paths, idx), every, lag, s.period, k)
			p, _ := Stationary(km.B, km.D, s.period)
			return p
		}
		all := make([]int, n)
		for i := range all {
			all[i] = i
		}
		km := KramersMoyal(paths, every, lag, s.period, k)
		pred, flux := Stationary(km.B, km.D, s.period)
		b, d := s.atCenters(k)
		exact, exactFlux := Stationary(b, d, s.period)
		spread := halvesSpread(n, 50, 0.99, 9, s.period, est)
		var hist []float64
		for _, p := range paths {
			hist = append(hist, p...)
		}
		w, wh := W1(pred, exact, s.period), W1(Hist(hist, s.period, k), exact, s.period)
		turns := make([]float64, n)
		for i, p := range paths {
			turns[i] = (p[len(p)-1] - p[0]) / (float64((len(p)-1)*every) * s.period)
		}
		mean, sd := scaling.MeanSD(turns)
		t.Logf("%s: W₁(KM, exact) %.4f, W₁(histogram, exact) %.4f, the halves' 99th percentile %.4f rad; flux %.4g (exact %.4g), the paths' turns %.4g ± %.2g a step",
			s.name, w, wh, spread, flux, exactFlux, mean, sd/math.Sqrt(n))
		if !(w <= spread) {
			t.Errorf("%s: W₁(KM, exact) = %.4f, want ≤ %.4f", s.name, w, spread)
		}
		if !(math.Abs(flux-mean) <= 3*sd/math.Sqrt(n)) {
			t.Errorf("%s: flux %.4g, the paths' %.4g ± %.2g", s.name, flux, mean, sd/math.Sqrt(n))
		}
	}
}

// TestKramersMoyalByHand: a path 0, 1, 3, 6 sampled every 2 steps, one bin
// of a long circle: at lag 1 the increments 1, 2, 3 give b = 2/2 and D =
// Var/(2·2) = 1/4; a bin with one increment is NaN. Unwrap and Hist by hand:
// an angle a hair below 0, which mod L rounds to L, lands in the last bin.
func TestKramersMoyalByHand(t *testing.T) {
	km := KramersMoyal([][]float64{{0, 1, 3, 6}}, 2, 1, 100, 1)
	if km.B[0] != 1 || !(math.Abs(km.D[0]-0.25) <= 1e-15) || km.N[0] != 3 {
		t.Errorf("b, D, n = %v, %v, %v; want 1, 0.25, 3", km.B[0], km.D[0], km.N[0])
	}
	one := KramersMoyal([][]float64{{0, 1}}, 1, 1, 100, 1)
	if !math.IsNaN(one.B[0]) || !math.IsNaN(one.D[0]) {
		t.Errorf("one increment: b, D = %v, %v; want NaN", one.B[0], one.D[0])
	}
	if u := Unwrap([]float64{3, -3, 3}); !(math.Abs(u[1]-(2*math.Pi-3)) <= 1e-15) || !(math.Abs(u[2]-3) <= 1e-15) {
		t.Errorf("Unwrap: %v", u)
	}
	if h := Hist([]float64{-0.1, 0.3, 1.35, 2.05, -1e-20}, 1, 4); !slices.Equal(h, []float64{0.2, 0.4, 0, 0.4}) {
		t.Errorf("Hist: %v", h)
	}
	testutil.MustPanicWith(t, "lag", "symmetry: KramersMoyal: every = 1, lag = 0", func() { KramersMoyal(nil, 1, 0, 1, 1) })
	testutil.MustPanicWith(t, "Hist", "symmetry: Hist: 0 angles", func() { Hist(nil, 1, 1) })
}

// TestSmooth: a path turning at a constant rate a is smoothed to itself
// delayed by (w − 1)/2 samples, within 10⁻¹², across the cut at ±π; a window
// of one is the path itself; and the refusals.
func TestSmooth(t *testing.T) {
	const a, w = 0.07, 5
	path := make([]float64, 200)
	for i := range path {
		path[i] = math.Remainder(a*float64(i)+3, 2*math.Pi)
	}
	got := Smooth(path, w)
	if len(got) != len(path)-w+1 {
		t.Fatalf("%d smoothed angles, want %d", len(got), len(path)-w+1)
	}
	for i, g := range got {
		if want := a*(float64(i)+float64(w-1)/2) + 3; !(math.Abs(g-want) <= 1e-12) {
			t.Fatalf("ψ_%d = %v, want %v", i, g, want)
		}
	}
	if one := Smooth(Unwrap(path), 1); !(math.Abs(one[150]-(a*150+3)) <= 1e-12) {
		t.Errorf("a window of one: %v, want %v", one[150], a*150+3)
	}
	testutil.MustPanicWith(t, "w = 0", "symmetry: Smooth: a window of 0 of 3", func() { Smooth(make([]float64, 3), 0) })
	testutil.MustPanicWith(t, "w > n", "symmetry: Smooth: a window of 4 of 3", func() { Smooth(make([]float64, 3), 4) })
}
