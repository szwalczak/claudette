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

// The balance of a pair under a step, derivation 2 of tasks/12c-symmetry.md:
// step 1's known answer, at the bounds that its Results fixed before the
// tests ran.

// TestBalanceStepByHand: BalanceStep's three parts on a pair small enough to
// expand by hand, X 3×2 with a bias row and Y 2×2 with a bias column, against
// X'ᵀX' − Y'·Y'ᵀ − D of the step itself in float64: their sum is the change to
// rounding, each part is symmetric to the bit, Decay is 0 at λ = 0, Optimizer
// is 0 for U = 0, and Finite is η²·(U_XᵀU_X − U_Y·U_Yᵀ) at λ = 0. Floor is
// its formula, 2u₃₂·[‖X'‖·(‖X'‖ + 2η‖V_X‖) + ‖Y'‖·(‖Y'‖ + 2η‖V_Y‖)]·(1 + 2u₃₂)
// with u₃₂ = 2⁻²⁴ written here, from X', Y' and V = (X − X')/η.
func TestBalanceStepByHand(t *testing.T) {
	p := Pair{X: []float64{1, 2, -1, 0.5, 3, -2}, Y: []float64{0.5, 1, -1, 2}, N: 3, K: 2, M: 2,
		DecX: []bool{true, true, false}, DecY: []bool{true, false}}
	ux, uy := []float64{0.3, -0.1, 0.2, 0.4, -0.5, 0.1}, []float64{0.2, -0.3, 0.1, 0.6}
	for _, tt := range []struct{ eta, lambda float64 }{{0.1, 0}, {0.1, 0.5}, {0.7, 2}} {
		parts := p.BalanceStep(ux, uy, tt.eta, tt.lambda)
		after := Pair{X: slices.Clone(p.X), Y: slices.Clone(p.Y), N: 3, K: 2, M: 2}
		for i := range after.X {
			decay := 0.0
			if p.DecX[i/2] {
				decay = tt.lambda * p.X[i]
			}
			after.X[i] -= tt.eta * (ux[i] + decay)
		}
		for i := range after.Y {
			decay := 0.0
			if p.DecY[i%2] {
				decay = tt.lambda * p.Y[i]
			}
			after.Y[i] -= tt.eta * (uy[i] + decay)
		}
		want := after.Balance()
		const unit = 0x1p-24
		floorOf := func(x, x1 []float64) float64 {
			v := make([]float64, len(x))
			for i := range x {
				v[i] = (x[i] - x1[i]) / tt.eta
			}
			return norm(x1) * (norm(x1) + 2*tt.eta*norm(v))
		}
		wantFloor := 2 * unit * (floorOf(p.X, after.X) + floorOf(p.Y, after.Y)) * (1 + 2*unit)
		if !(math.Abs(parts.Floor-wantFloor) <= 1e-12*wantFloor) {
			t.Errorf("η %v, λ %v: Floor %v, want %v", tt.eta, tt.lambda, parts.Floor, wantFloor)
		}
		d := p.Balance()
		sum := parts.Sum()
		for i := range want {
			if got := d[i] + sum[i]; !(math.Abs(got-want[i]) <= 1e-14) {
				t.Errorf("η %v, λ %v: D + Sum [%d] = %v, want D' = %v", tt.eta, tt.lambda, i, got, want[i])
			}
		}
		for _, part := range [][]float64{parts.Optimizer, parts.Decay, parts.Finite} {
			if part[1] != part[2] {
				t.Errorf("η %v, λ %v: a part is not symmetric: %v", tt.eta, tt.lambda, part)
			}
		}
		if tt.lambda == 0 {
			fin := (&Pair{X: ux, Y: uy, N: 3, K: 2, M: 2}).Balance()
			for i := range fin {
				if parts.Decay[i] != 0 || !(math.Abs(parts.Finite[i]-tt.eta*tt.eta*fin[i]) <= 1e-15) {
					t.Errorf("η %v, λ 0: Decay %v and Finite %v, want 0 and η²·%v", tt.eta, parts.Decay, parts.Finite, fin)
				}
			}
		}
	}
	zero := make([]float64, 6)
	if parts := p.BalanceStep(zero, zero[:4], 0.1, 0.5); slices.ContainsFunc(parts.Optimizer, func(x float64) bool { return x != 0 }) {
		t.Errorf("U = 0: Optimizer %v, want 0", parts.Optimizer)
	}
}

// sgdRate is the rate of TestBalanceSGD's steps: large enough that the
// finite step's part, η²·(G_XᵀG_X − G_Y·G_Yᵀ), stands above the floor of the
// stored weights on the pairs whose gradient is not near 0.
const sgdRate = 0.3

// TestBalanceSGD (step 1's known answer): 100 steps of plain SGD on the
// small GPT of the tests, each on a batch of its own, at λ = 0 and at
// λ = 0.1, in every layout and with LoRA. On every pair (heads, or LoRAs)
// at every step:
//   - the change of the balance of the stored weights is BalanceStep's Sum
//     with U = G, within its Floor;
//   - its Optimizer part in the symmetry's algebra is within 2η·c·u₃₂·s,
//     c = momentC: derivation 1's N(G) = 0, the bound of step 0;
//   - at λ = 0, a step at 2η from the same weights moves the balance's part
//     in the algebra four times as far: ΔD = −2η·sym N(G) + η²·B, so
//     ‖ΔD(2η) − 4·ΔD(η)‖ there is within F(2η) + 4·F(η) + 4η·c·u₃₂·s, F the
//     Floors. With RoPE the scores' sym N(G) is not 0 outside the algebra:
//     only each pair of channels' trace of D is kept. The ratio
//     ‖ΔD(2η)‖/‖ΔD(η)‖ is logged where that bound is under 1% of ‖ΔD(η)‖.
func TestBalanceSGD(t *testing.T) {
	cs := append(slices.Clone(models), config(false, "", 4), config(true, gpt.PosRoPE, 4))
	for _, c := range cs {
		for _, lambda := range []float32{0, 0.1} {
			t.Run(fmt.Sprintf("%v,%v,lora%d,λ%v", c.Untied, c.Pos, c.LoRA, lambda), func(t *testing.T) {
				balanceSGD(t, c, lambda)
			})
		}
	}
}

// balanceSGD is TestBalanceSGD on the model c at the L2 λ = lambda.
func balanceSGD(t *testing.T, c gpt.Config, lambda float32) {
	m := newModel(c, 1)
	ids := randomIDs(40*c.T, c.V, 7)
	rng := tensor.NewRNG(8)
	opt := optim.NewSGD(m.Params(), 0, lambda)
	eta, l := float64(float32(sgdRate)), float64(lambda)
	var worstID, worstOpt, worstRatio float64
	ratios, clearSteps := 0, 0
	for step := range 100 {
		pos := []int{c.T + rng.IntN(39*c.T), c.T + rng.IntN(39*c.T)}
		m.ZeroGrad()
		m.LossGrad(ids, pos)
		ps, gs, names := pairsOf(m)
		var twice [][]float64 // ΔD at 2η, at λ = 0
		if lambda == 0 {
			saved := weightsCopy(m)
			opt.Step(2 * sgdRate)
			after, _, _ := pairsOf(m)
			for i := range ps {
				twice = append(twice, minus(after[i].Balance(), ps[i].Balance()))
			}
			restore(m, saved)
		}
		opt.Step(sgdRate)
		after, _, _ := pairsOf(m)
		for i := range ps {
			p, g := &ps[i], &gs[i]
			parts := p.BalanceStep(g.X, g.Y, eta, l)
			dd := minus(after[i].Balance(), p.Balance())
			res := norm(minus(dd, parts.Sum()))
			worstID = max(worstID, res/parts.Floor)
			if !(res <= parts.Floor) {
				t.Errorf("step %d, %s: ‖ΔD − Sum‖ = %.3g, want ≤ Floor = %.3g", step, names[i], res, parts.Floor)
			}
			s := norm(p.X)*norm(g.X) + norm(g.Y)*norm(p.Y)
			bound := 2 * eta * momentC * u32 * s
			o := norm(p.InAlgebra(parts.Optimizer))
			worstOpt = max(worstOpt, o/(2*eta*u32*s))
			if !(o <= bound) {
				t.Errorf("step %d, %s: the Optimizer part in the algebra %.3g, want ≤ 2η·c·u₃₂·s = %.3g", step, names[i], o, bound)
			}
			if twice == nil {
				continue
			}
			parts2 := p.BalanceStep(g.X, g.Y, 2*eta, 0)
			lim := parts2.Floor + 4*parts.Floor + 2*bound
			one, two := p.InAlgebra(dd), p.InAlgebra(twice[i])
			four := make([]float64, len(one))
			for j := range one {
				four[j] = 4 * one[j]
			}
			if diff := norm(minus(two, four)); !(diff <= lim) {
				t.Errorf("step %d, %s: ‖ΔD(2η) − 4·ΔD(η)‖ in the algebra = %.3g, want ≤ %.3g", step, names[i], diff, lim)
			}
			ratios++
			if lim < norm(one)/100 {
				clearSteps++
				worstRatio = max(worstRatio, math.Abs(norm(two)/norm(one)-4))
			}
		}
	}
	t.Logf("the identity's residual at most %.3f Floors; the Optimizer part in the algebra at most %.3f·2η·u₃₂·s", worstID, worstOpt)
	if lambda == 0 {
		t.Logf("ΔD(2η)/ΔD(η) within %.2g of 4 on %d of %d pair-steps whose bound is under 1%% of ΔD", worstRatio, clearSteps, ratios)
	}
}

// minus returns a − b.
func minus(a, b []float64) []float64 {
	d := make([]float64, len(a))
	for i := range a {
		d[i] = a[i] - b[i]
	}
	return d
}

// weightsCopy returns copies of the weights of every parameter of m.
func weightsCopy(m *gpt.Model) [][]float32 {
	var ws [][]float32
	for _, p := range m.Params() {
		ws = append(ws, slices.Clone(p.W.Data))
	}
	return ws
}

// restore writes weightsCopy's copies back into m.
func restore(m *gpt.Model, ws [][]float32) {
	for k, p := range m.Params() {
		copy(p.W.Data, ws[k])
	}
}
