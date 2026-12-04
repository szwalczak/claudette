package symmetry

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"tolk/internal/gpt"
	"tolk/internal/optim"
	"tolk/internal/tensor"
)

// The tests of Drift and Null, and step 2's known answers on the small GPT:
// SGD's step has no share along the leaf, a turn along it has all of it, and
// a velocity without structure has Null's (tasks/12c-symmetry.md, step 2's
// Results, fixed before the tests ran).

// TestNull: Null and NullVariance by their closed forms, r/D and
// 2r(D − r)/(D²(D + 2)), on step 0's shapes and on the plan's reference
// values: S's values 496/8224 and scores 496/8256, M's values 496/16416,
// GPT-2's 2016/98368, M's scores on RoPE's torus 16/16448, and a LoRA of
// r = 8 beside GPT-2's Proj, 28/24576, and Out, 28/12288.
func TestNull(t *testing.T) {
	for _, tt := range []struct {
		n, k, m int
		torus   bool
		r, d    float64
	}{
		{9, 4, 7, false, 6, 64}, {33, 8, 33, true, 4, 528}, {17, 2, 5, true, 1, 44},
		{129, 32, 128, false, 496, 8224}, {129, 32, 129, false, 496, 8256},
		{257, 32, 256, false, 496, 16416}, {769, 64, 768, false, 2016, 98368},
		{257, 32, 257, true, 16, 16448}, {768, 8, 2304, false, 28, 24576}, {768, 8, 768, false, 28, 12288},
	} {
		p := Pair{X: make([]float64, tt.n*tt.k), Y: make([]float64, tt.k*tt.m), N: tt.n, K: tt.k, M: tt.m, Torus: tt.torus}
		if got := p.Null(); got != tt.r/tt.d {
			t.Errorf("%d×%d·%d×%d (Torus %v): Null %v, want %v/%v", tt.n, tt.k, tt.k, tt.m, tt.torus, got, tt.r, tt.d)
		}
		if got, want := p.NullVariance(), 2*tt.r*(tt.d-tt.r)/(tt.d*tt.d*(tt.d+2)); got != want {
			t.Errorf("%d×%d·%d×%d: NullVariance %v, want %v", tt.n, tt.k, tt.k, tt.m, got, want)
		}
	}
}

// TestDriftIdentities: on step 0's random shapes, a direction equal to its
// first moment has Sin2 0 exactly and Share = First; a direction orthogonal
// to it has Sin2 1 within 10·D·u; the first moment's scale changes nothing,
// within 10·D·u of each ratio; and Share is the orbit's ‖T(Ω)‖²/‖U‖². A zero
// direction or first moment gives NaN.
func TestDriftIdentities(t *testing.T) {
	rng := tensor.NewRNG(11)
	for _, s := range shapes {
		p := randomPair(rng, s.n, s.k, s.m, s.torus)
		ux, uy := gaussian(rng, len(p.X), 1), gaussian(rng, len(p.Y), 1)
		mx, my := gaussian(rng, len(p.X), 1), gaussian(rng, len(p.Y), 1)
		tol := 10 * float64(len(p.X)+len(p.Y)) * u
		name := fmt.Sprintf("%d×%d·%d×%d (Torus %v)", s.n, s.k, s.k, s.m, s.torus)

		same := p.Drift(ux, uy, ux, uy)
		if same.Sin2 != 0 || same.Share != same.First {
			t.Errorf("%s: U = M gives %+v, want Sin2 0 and Share = First", name, same)
		}
		c := (dot(ux, mx) + dot(uy, my)) / (dot(mx, mx) + dot(my, my))
		ox, oy := slices.Clone(ux), slices.Clone(uy)
		for i := range ox {
			ox[i] -= c * mx[i]
		}
		for i := range oy {
			oy[i] -= c * my[i]
		}
		if d := p.Drift(ox, oy, mx, my); !(math.Abs(d.Sin2-1) <= tol) {
			t.Errorf("%s: U ⊥ M gives Sin2 %v, want 1 within %.3g", name, d.Sin2, tol)
		}
		d := p.Drift(ux, uy, mx, my)
		sx, sy := slices.Clone(mx), slices.Clone(my)
		for i := range sx {
			sx[i] *= 1e-3
		}
		for i := range sy {
			sy[i] *= 1e-3
		}
		scaled := p.Drift(ux, uy, sx, sy)
		if !(math.Abs(scaled.Sin2-d.Sin2) <= tol*d.Sin2 && math.Abs(scaled.First-d.First) <= tol*d.First) || scaled.Share != d.Share {
			t.Errorf("%s: M scaled by 10⁻³ gives %+v, want %+v", name, scaled, d)
		}
		_, sq := p.Orbit(ux, uy)
		if want := sq / (dot(ux, ux) + dot(uy, uy)); d.Share != want {
			t.Errorf("%s: Share %v, want ‖T(Ω)‖²/‖U‖² = %v", name, d.Share, want)
		}
		zx, zy := make([]float64, len(mx)), make([]float64, len(my))
		if z := p.Drift(ux, uy, zx, zy); !math.IsNaN(z.First) || !math.IsNaN(z.Sin2) {
			t.Errorf("%s: a zero first moment gives %+v, want NaN", name, z)
		}
		if z := p.Drift(zx, zy, mx, my); !math.IsNaN(z.Share) || !math.IsNaN(z.Sin2) {
			t.Errorf("%s: a zero direction gives %+v, want NaN", name, z)
		}
	}
}

// TestNullGaussian (the isotropic null, exactly): the share of an iid
// Gaussian velocity is Beta(r/2, (D − r)/2), so its mean over 200 draws on
// each pair of the small GPT's four layouts and two LoRA models lies within
// 5 standard errors of Null, √(NullVariance/200).
func TestNullGaussian(t *testing.T) {
	const draws = 200
	rng := tensor.NewRNG(12)
	cs := append(slices.Clone(models), config(false, "", 4), config(true, gpt.PosRoPE, 4))
	for _, c := range cs {
		ps, _, names := pairsOf(newModel(c, 1))
		var worst float64
		for i := range ps {
			p := &ps[i]
			var mean float64
			for range draws {
				mean += p.shareOf(gaussian(rng, len(p.X), 1), gaussian(rng, len(p.Y), 1)) / draws
			}
			se := math.Sqrt(p.NullVariance() / draws)
			z := (mean - p.Null()) / se
			worst = max(worst, math.Abs(z))
			if !(math.Abs(z) <= 5) {
				t.Errorf("%+v, %s: the mean share %.5f, want Null %.5f within 5 s.e. (%.2g)", c, names[i], mean, p.Null(), se)
			}
		}
		t.Logf("%+v: %d pairs, the mean share at most %.2f s.e. from Null", c, len(ps), worst)
	}
}

// sgdSteps and sgdMomentum are the known answers' runs on the small GPT:
// SGD at sgdRate for 50 steps, without momentum and with 0.9.
const (
	sgdSteps    = 50
	sgdMomentum = 0.9
)

// TestDriftSGD (step 2's known answers): the small GPT trained by SGD on a
// random text, in its four layouts and with LoRA, at every one of 50 steps:
//   - without momentum each step's direction is the gradient, whose share
//     along the leaf is at most step 0's 2(c·u₃₂·s)²/(p_min·‖G‖²);
//   - a turn along the orbit, T(Ω) for a random Ω, has share 1 within step
//     0's τ;
//   - with momentum 0.9 the step's direction is the velocity
//     v ← 0.9·v + g, which this test keeps in float64 beside the SGD's own:
//     its share is measured and logged against Null, not predicted (its
//     gradients were taken at earlier points of the leaf).
func TestDriftSGD(t *testing.T) {
	cs := append(slices.Clone(models), config(false, "", 4), config(true, gpt.PosRoPE, 4))
	for _, c := range cs {
		for _, mu := range []float32{0, sgdMomentum} {
			t.Run(fmt.Sprintf("%v,%v,lora%d,μ%v", c.Untied, c.Pos, c.LoRA, mu), func(t *testing.T) {
				driftSGD(t, c, mu)
			})
		}
	}
}

// driftSGD is TestDriftSGD on the model c at the momentum mu.
func driftSGD(t *testing.T, c gpt.Config, mu float32) {
	m := newModel(c, 1)
	ids := randomIDs(40*c.T, c.V, 7)
	rng := tensor.NewRNG(8)
	opt := optim.NewSGD(m.Params(), mu, 0)
	var vel []Pair // the velocity of each pair, in float64
	var worstGrad, worstTurn float64
	var shares []float64 // the velocity's share over Null, every pair and step
	for step := range sgdSteps {
		pos := []int{c.T + rng.IntN(39*c.T), c.T + rng.IntN(39*c.T)}
		m.ZeroGrad()
		m.LossGrad(ids, pos)
		ps, gs, names := pairsOf(m)
		if vel == nil {
			for _, g := range gs {
				vel = append(vel, Pair{X: make([]float64, len(g.X)), Y: make([]float64, len(g.Y))})
			}
		}
		for i := range ps {
			p, g, v := &ps[i], &gs[i], &vel[i]
			if mu == 0 {
				share, top := p.shareOf(g.X, g.Y), gradientShareTop(p, g)
				worstGrad = max(worstGrad, share/top)
				if !(share <= top) {
					t.Errorf("step %d, %s: SGD's share %.3g, want ≤ %.3g", step, names[i], share, top)
				}
				tx, ty := p.Tangent(randomOmega(rng, p))
				turn := math.Abs(p.shareOf(tx, ty) - 1)
				worstTurn = max(worstTurn, turn/tolerance(p))
				if !(turn <= tolerance(p)) {
					t.Errorf("step %d, %s: a turn's share is 1 − %.3g, want within τ = %.3g", step, names[i], turn, tolerance(p))
				}
				continue
			}
			for j := range v.X {
				v.X[j] = float64(mu)*v.X[j] + g.X[j]
			}
			for j := range v.Y {
				v.Y[j] = float64(mu)*v.Y[j] + g.Y[j]
			}
			shares = append(shares, p.shareOf(v.X, v.Y)/p.Null())
		}
		opt.Step(sgdRate)
	}
	if mu == 0 {
		t.Logf("SGD: the share at most %.3g of its bound; a turn's at most %.3g τ from 1", worstGrad, worstTurn)
		return
	}
	lo, mid, hi := quantiles(shares)
	t.Logf("SGD with momentum %v: the velocity's share over Null %.3g / %.3g / %.3g (least / median / largest over %d pair-steps)", mu, lo, mid, hi, len(shares))
}
