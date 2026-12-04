package symmetry

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"tolk/internal/nn"
	"tolk/internal/optim"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// Step 3's known answers on the toy (tasks/12c-symmetry.md, step 3's
// Results, fixed before the tests ran): its gradient, its moment map, its
// angle, Adam's symmetry to the bit, and SGD's uniform law.

// toyOf returns step 3's toy: V 4×2, O 2×4, s = (2, 1), σ = 1, batch b,
// the target's singular vectors drawn from seed 1.
func toyOf(b int) *Toy { return NewToy(tensor.NewRNG(1), 4, 4, [2]float64{2, 1}, 1, b) }

// adamW is step 3's AdamW: λ = 0.1, β₁ = 0.9, β₂ = 0.95.
var adamW = ToyOpt{Adam: true, Lambda: 0.1, Beta1: 0.9, Beta2: 0.95}

// TestCircleGradCheck: Grad on a batch of 8 and FullGrad against central
// differences of Loss and of ½‖V·O − M*‖², at testutil.GradStep within
// GradTol. The loss is quadratic in each single weight, so the differences
// are exact but for rounding.
func TestCircleGradCheck(t *testing.T) {
	toy := toyOf(8)
	rng := tensor.NewRNG(2)
	theta := toy.Init(rng, 0.7)
	xs, ys := make([]float64, 8*toy.M), make([]float64, 8*toy.N)
	toy.Sample(rng, xs, ys)
	x32 := make([]float32, len(theta))
	for i, v := range theta {
		x32[i] = float32(v)
	}
	at := func() []float64 { return float64s(x32) }
	full := func(th []float64) float64 {
		v, o := toy.split(th)
		var l float64
		for i := range toy.N {
			for j := range toy.M {
				e := v[2*i]*o[j] + v[2*i+1]*o[toy.M+j] - toy.Target[i*toy.M+j]
				l += e * e
			}
		}
		return l / 2
	}
	for _, c := range []struct {
		name string
		f    func([]float64) float64
		g    func([]float64, []float64)
	}{
		{"batch", func(th []float64) float64 { return toy.Loss(th, xs, ys) }, func(th, g []float64) { toy.Grad(th, xs, ys, g) }},
		{"full", full, toy.FullGrad},
	} {
		g := make([]float64, len(theta))
		c.g(at(), g)
		g32 := make([]float32, len(g))
		for i, v := range g {
			g32[i] = float32(v)
		}
		if err := testutil.GradCheck(func() float64 { return c.f(at()) }, x32, g32, testutil.GradStep); !(err <= testutil.GradTol) {
			t.Errorf("%s: gradient check %.3g, want ≤ %.3g", c.name, err, testutil.GradTol)
		}
	}
}

// TestCircleMoment (derivation 1): N(G) = VᵀG_V − G_O·Oᵀ of a batch's
// gradient and of the population's is 0 within 100·u·s, s = ‖V‖‖G_V‖ +
// ‖G_O‖‖O‖: four entries, each a sum of 4 to 8 products of float64 sums of 8.
func TestCircleMoment(t *testing.T) {
	toy := toyOf(8)
	rng := tensor.NewRNG(3)
	xs, ys := make([]float64, 8*toy.M), make([]float64, 8*toy.N)
	for trial := range 20 {
		theta := toy.Init(rng, 0.7)
		toy.Sample(rng, xs, ys)
		g := make([]float64, len(theta))
		for _, full := range []bool{false, true} {
			if full {
				toy.FullGrad(theta, g)
			} else {
				toy.Grad(theta, xs, ys, g)
			}
			p, gp := toy.Pair(theta), toy.Pair(g)
			s := norm(p.X)*norm(gp.X) + norm(gp.Y)*norm(p.Y)
			if n := norm(p.Moment(gp.X, gp.Y)); !(n <= 100*u*s) {
				t.Errorf("trial %d (full %v): ‖N(G)‖ = %.3g, want ≤ %.3g", trial, full, n, 100*u*s)
			}
		}
	}
}

// turnOf returns R(α)·diag(1, c), the element of O(2) at the angle α on the
// circle c.
func turnOf(alpha float64, c int) []float64 {
	cs, sn := math.Cos(alpha), math.Sin(alpha)
	return []float64{cs, -sn * float64(c), sn, cs * float64(c)}
}

// actOn returns θ moved by q ∈ O(2): (V·q, qᵀ·O), by Pair.Act.
func actOn(toy *Toy, theta, q []float64) []float64 {
	p := toy.Pair(theta)
	p.Act(q, transpose(q, 2, 2))
	return append(p.X, p.Y...)
}

// balanced returns the target's balanced factorization moved by q:
// (U·Σ^{1/2}·q, qᵀ·Σ^{1/2}·Wᵀ).
func balanced(toy *Toy, q []float64) []float64 {
	theta := make([]float64, toy.Size())
	v, o := toy.split(theta)
	for i := range toy.N {
		for c := range 2 {
			v[2*i+c] = toy.U[2*i+c] * math.Sqrt(toy.S[c])
		}
	}
	for c := range 2 {
		for j := range toy.M {
			o[c*toy.M+j] = math.Sqrt(toy.S[c]) * toy.W[2*j+c]
		}
	}
	return actOn(toy, theta, q)
}

// gap returns the distance of two angles on the circle of 2π.
func gap(a, b float64) float64 {
	d := math.Mod(math.Abs(a-b), 2*math.Pi)
	return min(d, 2*math.Pi-d)
}

// angleTol is the tolerance of an angle computed by Angle: its products,
// Gram–Schmidt, SVD and atan2 err by a few u each on weights of order 1,
// and 2u/σ₂ for the frame; 10⁻¹² is a thousand times that.
const angleTol = 1e-12

// TestCircleAngle (derivation 7): at the target's balanced factorization
// moved by R(α)·diag(1, c), Angle gives (α, c); at random weights a turn by
// β adds β to φ on the circle +1 and subtracts it on −1, and diag(1, −1)
// keeps φ and changes the circle; and the angle by the core's SVD is the
// angle by the 4×4 product's SVD, U_t's signs fixed against the target's.
func TestCircleAngle(t *testing.T) {
	toy := toyOf(8)
	for _, c := range []int{1, -1} {
		for _, alpha := range []float64{0, 0.3, math.Pi / 4, 2, -2.5, math.Pi} {
			phi, circle := toy.Angle(balanced(toy, turnOf(alpha, c)))
			if circle != c || !(gap(phi, alpha) <= angleTol) {
				t.Errorf("balanced at α = %v on %+d: φ = %v on %+d", alpha, c, phi, circle)
			}
		}
	}
	rng := tensor.NewRNG(4)
	for trial := range 50 {
		theta := toy.Init(rng, 0.7)
		phi, c := toy.Angle(theta)
		if d := gap(phi, directAngle(toy, theta)); !(d <= angleTol) {
			t.Errorf("trial %d: φ by the core %v, by the product %v", trial, phi, directAngle(toy, theta))
		}
		beta := 4*rng.Float64() - 2
		turned, tc := toy.Angle(actOn(toy, theta, turnOf(beta, 1)))
		if tc != c || !(gap(turned, phi+float64(c)*beta) <= angleTol) {
			t.Errorf("trial %d: φ = %v on %+d turned by %v gives %v on %+d", trial, phi, c, beta, turned, tc)
		}
		mirrored, mc := toy.Angle(actOn(toy, theta, []float64{1, 0, 0, -1}))
		if mc != -c || !(gap(mirrored, phi) <= angleTol) {
			t.Errorf("trial %d: φ = %v on %+d mirrored gives %v on %+d", trial, phi, c, mirrored, mc)
		}
	}
}

// directAngle is Angle by its definition, without the core: the SVD of the
// n×m product V·O, its first two left singular vectors with the target's
// signs, A = Σ^{1/2}·U_tᵀ·V, and A's polar factor's angle.
func directAngle(toy *Toy, theta []float64) float64 {
	v, o := toy.split(theta)
	uu, s, _ := SVD(mul(v, o, toy.N, 2, toy.M), toy.N, toy.M)
	n := min(toy.N, toy.M)
	a := make([]float64, 4)
	for c := range 2 {
		sign := 1.0
		var d float64
		for i := range toy.N {
			d += uu[i*n+c] * toy.U[2*i+c]
		}
		if d < 0 {
			sign = -1
		}
		for l := range 2 {
			for i := range toy.N {
				a[2*c+l] += sign * math.Sqrt(s[c]) * uu[i*n+c] * v[2*i+l]
			}
		}
	}
	if a[0]*a[3]-a[1]*a[2] > 0 {
		return math.Atan2(a[2]-a[1], a[0]+a[3])
	}
	return math.Atan2(a[2]+a[1], a[0]-a[3])
}

// signedPermutations returns the eight signed permutations of two
// coordinates, the group under which Adam's step commutes (derivation 7).
func signedPermutations() [][]float64 {
	var ps [][]float64
	for _, swap := range []bool{false, true} {
		for _, s0 := range []float64{1, -1} {
			for _, s1 := range []float64{1, -1} {
				if swap {
					ps = append(ps, []float64{0, s1, s0, 0})
				} else {
					ps = append(ps, []float64{s0, 0, 0, s1})
				}
			}
		}
	}
	return ps
}

// TestCircleEquivariant (derivation 7): for each signed permutation P of the
// hidden coordinates, AdamW from (V₀·P, Pᵀ·O₀) on the same batches is at
// (V_t·P, Pᵀ·O_t) after 300 steps, to the bit; and its angle is Q·P's:
// R(φ)·diag(1, c)·P read back as an angle and a circle. So the law of φ over
// seeds has period π/2 on each circle and is the same on both.
func TestCircleEquivariant(t *testing.T) {
	toy := toyOf(8)
	theta0 := toy.Init(tensor.NewRNG(5), 0.5)
	base := toy.NewRun(adamW, theta0, tensor.NewRNG(6))
	for range 300 {
		base.Step(0.03)
	}
	phi, c := toy.Angle(base.Theta)
	for _, p := range signedPermutations() {
		run := toy.NewRun(adamW, actOn(toy, theta0, p), tensor.NewRNG(6))
		for range 300 {
			run.Step(0.03)
		}
		if want := actOn(toy, base.Theta, p); !slices.Equal(run.Theta, want) {
			t.Errorf("P = %v: θ_t not (V_t·P, Pᵀ·O_t) to the bit", p)
		}
		q := mul(turnOf(phi, c), p, 2, 2, 2)
		wantC := 1
		if q[0]*q[3]-q[1]*q[2] < 0 {
			wantC = -1
		}
		got, gc := toy.Angle(run.Theta)
		if gc != wantC || !(gap(got, math.Atan2(q[2], q[0])) <= angleTol) {
			t.Errorf("P = %v: φ = %v on %+d, want %v on %+d", p, got, gc, math.Atan2(q[2], q[0]), wantC)
		}
	}
}

// finalAngles runs the toy from n seeds' inits, seed s drawing its init from
// seed 2s + 1000 and its batches from 2s + 1001, for steps at the rate η, and
// returns each one's angle and circle (in parallel, the same at any number
// of workers).
func finalAngles(toy *Toy, opt ToyOpt, eta float64, n, steps int) (phis []float64, circles []int) {
	phis, circles = make([]float64, n), make([]int, n)
	tensor.ParallelFor(n, func(s int) {
		run := toy.NewRun(opt, toy.Init(tensor.NewRNG(uint64(2*s+1000)), 0.5), tensor.NewRNG(uint64(2*s+1001)))
		for range steps {
			run.Step(eta)
		}
		phis[s], circles[s] = toy.Angle(run.Theta)
	})
	return phis, circles
}

// halvesSpread returns the q-quantile of W₁(est(A), est(B))/2 over `draws`
// random halvings (A, B) of n items: the spread of est on all n under the
// null that it estimates one law (D8 of tasks/12c-symmetry.md). A halving
// has half the items, so its error is √2 that of all n, and the difference
// of two independent ones 2 times.
func halvesSpread(n, draws int, q float64, seed uint64, period float64, est func(idx []int) []float64) float64 {
	rng := tensor.NewRNG(seed)
	ws := make([]float64, draws)
	idx := make([]int, n)
	for d := range draws {
		for i := range idx {
			idx[i] = i
		}
		shuffle(rng, idx)
		ws[d] = W1(est(slices.Clone(idx[:n/2])), est(slices.Clone(idx[n/2:2*(n/2)])), period) / 2
	}
	slices.Sort(ws)
	return ws[min(draws-1, int(q*float64(draws)))]
}

// shuffle permutes idx in place by Fisher–Yates, drawing from rng.
func shuffle(rng *tensor.RNG, idx []int) {
	for i := len(idx) - 1; i > 0; i-- {
		j := rng.IntN(i + 1)
		idx[i], idx[j] = idx[j], idx[i]
	}
}

// pick returns xs at the indices idx.
func pick[T any](xs []T, idx []int) []T {
	out := make([]T, len(idx))
	for i, j := range idx {
		out[i] = xs[j]
	}
	return out
}

// uniform returns k equal masses.
func uniform(k int) []float64 {
	p := make([]float64, k)
	for i := range p {
		p[i] = 1 / float64(k)
	}
	return p
}

// TestCircleSGDUniform (step 3's first known answer): SGD with decoupled
// decay commutes with every rotation of the hidden coordinates, and the init
// of iid entries is invariant under them, so φ is uniform on each circle at
// every step and the circles have equal mass. After 3,000 steps at η = 0.03
// (the loss has converged: transverse relaxation at about 0.06 a step), 2,000
// seeds: W₁ of their law to the uniform within the 99th percentile of
// halvesSpread (200 halvings, 64 bins of 2π), and the circle +1's count
// within 3 standard errors of 1,000.
func TestCircleSGDUniform(t *testing.T) {
	testutil.Experiment(t)
	toy := toyOf(8)
	const n = 2000
	phis, circles := finalAngles(toy, ToyOpt{Lambda: 0.1}, 0.03, n, 3000)
	est := func(idx []int) []float64 { return Hist(pick(phis, idx), 2*math.Pi, 64) }
	all := make([]int, n)
	for i := range all {
		all[i] = i
	}
	w := W1(est(all), uniform(64), 2*math.Pi)
	spread := halvesSpread(n, 200, 0.99, 7, 2*math.Pi, est)
	plus := 0
	for _, c := range circles {
		if c == 1 {
			plus++
		}
	}
	t.Logf("SGD, %d seeds: W₁ to the uniform %.4f rad, the halves' 99th percentile %.4f; circle +1: %d", n, w, spread, plus)
	if !(w <= spread) {
		t.Errorf("W₁ to the uniform %.4f, want ≤ %.4f", w, spread)
	}
	if d := math.Abs(float64(plus) - n/2); !(d <= 3*math.Sqrt(n)/2) {
		t.Errorf("circle +1 holds %d of %d, want within %.0f of %d", plus, n, 3*math.Sqrt(n)/2, n/2)
	}
}

// TestToyPanics: NewToy's and NewRun's refusals.
func TestToyPanics(t *testing.T) {
	for _, c := range []struct {
		name   string
		n, m   int
		s      [2]float64
		sigma  float64
		batch  int
		prefix string
	}{
		{"n", 1, 4, [2]float64{2, 1}, 1, 8, "symmetry: NewToy: n, m = 1, 4"},
		{"m", 4, 1, [2]float64{2, 1}, 1, 8, "symmetry: NewToy: n, m = 4, 1"},
		{"s order", 4, 4, [2]float64{1, 2}, 1, 8, "symmetry: NewToy"},
		{"s equal", 4, 4, [2]float64{1, 1}, 1, 8, "symmetry: NewToy"},
		{"s zero", 4, 4, [2]float64{1, 0}, 1, 8, "symmetry: NewToy"},
		{"σ", 4, 4, [2]float64{2, 1}, -1, 8, "symmetry: NewToy"},
		{"σ NaN", 4, 4, [2]float64{2, 1}, math.NaN(), 8, "symmetry: NewToy"},
		{"batch", 4, 4, [2]float64{2, 1}, 1, -1, "symmetry: NewToy"},
	} {
		testutil.MustPanicWith(t, c.name, c.prefix, func() { NewToy(tensor.NewRNG(1), c.n, c.m, c.s, c.sigma, c.batch) })
	}
	toy := toyOf(8)
	testutil.MustPanicWith(t, "θ₀", "symmetry: NewRun: θ₀ of 3 numbers, want 16", func() { toy.NewRun(adamW, make([]float64, 3), tensor.NewRNG(1)) })
}

// TestToyShape: NewToy's target is U·diag(s)·Wᵀ with U and W of orthonormal
// columns, M*·W = U·diag(s), within 10·u; at another shape too. twoColumns
// keeps the first two columns, by hand.
func TestToyShape(t *testing.T) {
	if c := twoColumns([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8}, 3); !slices.Equal(c, []float64{0, 1, 3, 4, 6, 7}) {
		t.Errorf("twoColumns: %v", c)
	}
	for _, sh := range [][2]int{{4, 4}, {3, 5}} {
		toy := NewToy(tensor.NewRNG(2), sh[0], sh[1], [2]float64{3, 0.5}, 0, 0)
		name := fmt.Sprintf("%d×%d", sh[0], sh[1])
		if d := orthogonality(toy.U, toy.N, 2); !(d <= 10*u) {
			t.Errorf("%s: ‖UᵀU − I‖ = %.3g", name, d)
		}
		if d := orthogonality(toy.W, toy.M, 2); !(d <= 10*u) {
			t.Errorf("%s: ‖WᵀW − I‖ = %.3g", name, d)
		}
		_, s, _ := SVD(toy.Target, toy.N, toy.M)
		if !(math.Abs(s[0]-3) <= 10*u*3) || !(math.Abs(s[1]-0.5) <= 10*u*3) {
			t.Errorf("%s: singular values %v, want 3 and 0.5", name, s[:2])
		}
		us := slices.Clone(toy.U)
		for i := range toy.N {
			us[2*i] *= 3
			us[2*i+1] *= 0.5
		}
		if d := distance(mul(toy.Target, toy.W, toy.N, toy.M, 2), us); !(d <= 10*u*3) {
			t.Errorf("%s: ‖M*·W − U·diag(s)‖ = %.3g", name, d)
		}
	}
}

// TestToySample: Sample by hand, at σ = 0.5 and a shape whose n and m differ:
// each sample's m normals of x and then n of ξ, y = M*·x + σ·ξ, within 10·u.
func TestToySample(t *testing.T) {
	toy := NewToy(tensor.NewRNG(2), 4, 3, [2]float64{3, 0.5}, 0.5, 2)
	xs, ys := make([]float64, 2*3), make([]float64, 2*4)
	toy.Sample(tensor.NewRNG(5), xs, ys)
	rng := tensor.NewRNG(5)
	for b := range 2 {
		x := make([]float64, 3)
		for j := range x {
			x[j] = rng.Normal()
		}
		if !slices.Equal(x, xs[3*b:3*b+3]) {
			t.Errorf("sample %d: x = %v, want %v", b, xs[3*b:3*b+3], x)
		}
		for i := range 4 {
			want := toy.Target[3*i]*x[0] + toy.Target[3*i+1]*x[1] + toy.Target[3*i+2]*x[2] + 0.5*rng.Normal()
			if d := math.Abs(ys[4*b+i] - want); !(d <= 10*u*(1+math.Abs(want))) {
				t.Errorf("sample %d: y[%d] = %v, want %v", b, i, ys[4*b+i], want)
			}
		}
	}
}

// TestToyStep: from the same gradients, a toy run's AdamW takes optim's
// AdamW's steps within 10⁻⁶, the float32 that optim rounds its weights and
// moments to; its SGD takes θ − η·(g + λθ), within 10·u; Init's scale
// multiplies the same draws.
func TestToyStep(t *testing.T) {
	toy := toyOf(0)
	theta0 := toy.Init(tensor.NewRNG(3), 1)
	if half := toy.Init(tensor.NewRNG(3), 0.5); !slices.EqualFunc(half, theta0, func(a, b float64) bool { return a == 0.5*b }) {
		t.Errorf("Init at scale 0.5 is not half of Init at 1")
	}
	const eta = 0.01
	g := make([]float64, toy.Size())

	run := toy.NewRun(adamW, theta0, nil)
	w := tensor.New(4, 4)
	for i, x := range theta0 {
		w.Data[i] = float32(x)
	}
	p := nn.NewParam(w)
	opt := optim.NewAdamW([]*nn.Param{p}, adamW.Beta1, adamW.Beta2, adamW.Lambda)
	for step := range 5 {
		toy.FullGrad(run.Theta, g)
		for i, x := range g {
			p.Grad.Data[i] = float32(x)
		}
		run.Step(eta)
		opt.Step(eta)
		for i, x := range run.Theta {
			if d := math.Abs(x - float64(w.Data[i])); !(d <= 1e-6) {
				t.Fatalf("AdamW step %d, θ[%d] = %v; optim's %v", step+1, i, x, w.Data[i])
			}
		}
	}

	sgd := ToyOpt{Lambda: adamW.Lambda}
	run = toy.NewRun(sgd, theta0, nil)
	toy.FullGrad(theta0, g)
	run.Step(eta)
	for i, x := range run.Theta {
		if want := theta0[i] - eta*(g[i]+sgd.Lambda*theta0[i]); !(math.Abs(x-want) <= 10*u*(1+math.Abs(want))) {
			t.Errorf("SGD: θ[%d] = %v, want %v", i, x, want)
		}
	}
}

// TestQR2: q·r = a within 10·u, q's columns orthonormal within 10·u, and r
// upper triangular with a positive diagonal, on a random 5×2 matrix and on
// one whose columns differ by 10⁻⁸ of their length, where one pass of
// Gram–Schmidt would leave q's columns about u·κ ≈ 10⁻⁸ from orthogonal.
func TestQR2(t *testing.T) {
	rng := tensor.NewRNG(4)
	random := gaussian(rng, 10, 1)
	near := slices.Clone(random)
	for i := range 5 {
		near[2*i+1] = near[2*i] + 1e-8*near[2*i+1]
	}
	for _, c := range []struct {
		name string
		a    []float64
	}{{"random", random}, {"near parallel", near}} {
		q, r := qr2(c.a, 5)
		if d := distance(mul(q, r, 5, 2, 2), c.a); !(d <= 10*u*norm(c.a)) {
			t.Errorf("%s: ‖q·r − a‖ = %.3g", c.name, d)
		}
		if d := orthogonality(q, 5, 2); !(d <= 10*u) {
			t.Errorf("%s: ‖qᵀq − I‖ = %.3g", c.name, d)
		}
		if r[2] != 0 || !(r[0] > 0) || !(r[3] > 0) {
			t.Errorf("%s: r = %v, want upper triangular with a positive diagonal", c.name, r)
		}
	}
}
