package symmetry

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"tolk/internal/gpt"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// The tests of a model's pairs: step 0 of tasks/12c-symmetry.md, at the
// tolerances that its Results fixed before the tests ran.

// momentC is c of the moment map's bound ‖N(G)‖ ≤ c·u₃₂·s, derived in step
// 0's Results from the float32 sums that the two terms of N(G) go through.
const momentC = 100

// gradientShareTop returns step 0's bound on the share along the orbit through
// p of a float32 gradient g: 2·(c·u₃₂·s)²/(p_min·‖G‖²), c = momentC, s =
// ‖X‖‖G_X‖ + ‖G_Y‖‖Y‖ and p_min the low end of extremes (TestMomentOfGradient).
func gradientShareTop(p, g *Pair) float64 {
	bound := momentC * u32 * (norm(p.X)*norm(g.X) + norm(g.Y)*norm(p.Y))
	low, _ := extremes(p)
	return 2 * bound * bound / (low * (dot(g.X, g.X) + dot(g.Y, g.Y)))
}

// config returns the small GPT of the tests: d = 32, H = 4 (d_h = 8), L = 2,
// T = 8, at dropout 0, where every symmetry holds for every batch
// (derivation 1).
func config(untied bool, pos string, lora int) gpt.Config {
	return gpt.Config{V: 24, T: 8, D: 32, Heads: 4, L: 2, Untied: untied, Pos: pos, LoRA: lora}
}

// models are the four layouts of the tests: tied and untied, with the table
// of positions and with RoPE.
var models = []gpt.Config{config(false, "", 0), config(true, "", 0), config(false, gpt.PosRoPE, 0), config(true, gpt.PosRoPE, 0)}

// newModel returns gpt.New(c) from seed, with every bias of each Proj drawn
// from N(0, 0.3²), so that the bias rows of the pairs are tested (they are 0
// at the init), and each LoRA's B from N(0, 0.1²), so that its pair is not 0.
func newModel(c gpt.Config, seed uint64) *gpt.Model {
	rng := tensor.NewRNG(seed)
	m := gpt.New(c, rng)
	for _, b := range m.Blocks {
		fill(b.Attn.Proj.B.W.Data, rng, 0.3)
		if lo := b.Attn.Proj.LoRA; lo != nil {
			fill(lo.B.W.Data, rng, 0.1)
			fill(b.Attn.Out.LoRA.B.W.Data, rng, 0.1)
		}
	}
	return m
}

// fill sets every entry of x to a draw of N(0, std²) from rng.
func fill(x []float32, rng *tensor.RNG, std float64) {
	for i := range x {
		x[i] = float32(std * rng.Normal())
	}
}

// randomIDs returns n ids in [0, v) from seed.
func randomIDs(n, v int, seed uint64) []uint16 {
	rng := tensor.NewRNG(seed)
	ids := make([]uint16, n)
	for i := range ids {
		ids[i] = uint16(rng.IntN(v))
	}
	return ids
}

// weightsOf are pointers to the W.Data of every parameter of m, the slices
// that testutil.Floor swaps for their nudged copies.
func weightsOf(m *gpt.Model) []*[]float32 {
	var ws []*[]float32
	for _, p := range m.Params() {
		ws = append(ws, &p.W.Data)
	}
	return ws
}

// TestHeadsRoundTrip: Heads reads L·H heads in order, with D4's shapes and
// AdamW's flags (the matrices' rows and columns decayed, the biases' not),
// Torus on the scores with RoPE only; and Put of every head as read leaves
// every weight of the model to the bit.
func TestHeadsRoundTrip(t *testing.T) {
	for _, c := range models {
		m := newModel(c, 1)
		before := make([][]float32, 0)
		for _, w := range weightsOf(m) {
			before = append(before, slices.Clone(*w))
		}
		hs := Heads(m)
		if len(hs) != c.L*c.Heads {
			t.Fatalf("%+v: %d heads, want %d", c, len(hs), c.L*c.Heads)
		}
		d, dh := c.D, c.D/c.Heads
		rows := append(slices.Repeat([]bool{true}, d), false)
		for i, h := range hs {
			v, s := h.Values, h.Scores
			if h.Layer != i/c.Heads || h.Index != i%c.Heads {
				t.Errorf("%+v: head %d is (%d, %d), want (%d, %d)", c, i, h.Layer, h.Index, i/c.Heads, i%c.Heads)
			}
			if v.N != d+1 || v.K != dh || v.M != d || s.N != d+1 || s.K != dh || s.M != d+1 {
				t.Errorf("%+v: head %d of shapes %d, %d, %d and %d, %d, %d", c, i, v.N, v.K, v.M, s.N, s.K, s.M)
			}
			if !slices.Equal(v.DecX, rows) || !slices.Equal(v.DecY, slices.Repeat([]bool{true}, d)) || !slices.Equal(s.DecX, rows) || !slices.Equal(s.DecY, rows) {
				t.Errorf("%+v: head %d's flags %v, %v, %v, %v", c, i, v.DecX, v.DecY, s.DecX, s.DecY)
			}
			if v.Torus || s.Torus != (c.Pos == gpt.PosRoPE) {
				t.Errorf("%+v: head %d's Torus %v and %v, want false and %v", c, i, v.Torus, s.Torus, c.Pos == gpt.PosRoPE)
			}
			h.Put(m)
		}
		for i, w := range weightsOf(m) {
			if !slices.Equal(*w, before[i]) {
				t.Errorf("%+v: parameter %d changed under Put of Heads", c, i)
			}
		}
	}
}

// randomGL returns A = Q₁·diag(σ)·Q₂ᵀ and A⁻¹ = Q₂·diag(1/σ)·Q₁ᵀ, Q₁ and Q₂
// Haar and ln σ uniform on [−½ ln 10, ½ ln 10]: κ(A) ≤ 10 (step 0's Results).
func randomGL(rng *tensor.RNG, k int) (a, inv []float64) {
	q1, q2 := Haar(rng, k), Haar(rng, k)
	s, si := make([]float64, k), make([]float64, k)
	for i := range s {
		s[i] = math.Exp((2*rng.Float64() - 1) * math.Log(10) / 2)
		si[i] = 1 / s[i]
	}
	a = mul(mul(q1, diag(s), k, k, k), transpose(q2, k, k), k, k, k)
	inv = mul(mul(q2, diag(si), k, k, k), transpose(q1, k, k), k, k, k)
	return a, inv
}

// randomCommutant returns an element of RoPE's commutant (ℂ^×)^{k/2} and its
// inverse: on each pair of channels ρ·e^{iα}, the block ρ·[[cos α, −sin α],
// [sin α, cos α]], with α uniform and ln ρ as randomGL's ln σ, so κ ≤ 10.
func randomCommutant(rng *tensor.RNG, k int) (a, inv []float64) {
	a, inv = make([]float64, k*k), make([]float64, k*k)
	for l := 0; l < k; l += 2 {
		rho := math.Exp((2*rng.Float64() - 1) * math.Log(10) / 2)
		sin, cos := math.Sincos(2 * math.Pi * rng.Float64())
		a[l*k+l], a[l*k+l+1], a[(l+1)*k+l], a[(l+1)*k+l+1] = rho*cos, -rho*sin, rho*sin, rho*cos
		inv[l*k+l], inv[l*k+l+1], inv[(l+1)*k+l], inv[(l+1)*k+l+1] = cos/rho, sin/rho, -sin/rho, cos/rho
	}
	return a, inv
}

// TestGLKeepsFunction (D4): a random A ∈ GL(d_h) of κ ≤ 10 on every head's
// values, and on its scores (with RoPE an element of the commutant), moved
// and put back, changes the logits within testutil.Floor's 10·Δ; with RoPE a
// Haar O(d_h) on the scores moves them by more than 100·10·Δ, since RoPE
// keeps only the commutant.
func TestGLKeepsFunction(t *testing.T) {
	for _, c := range models {
		ids := randomIDs(2*c.T, c.V, 2)
		run := func(m *gpt.Model) func() []float32 { return func() []float32 { return m.Forward(ids, c.T).Data } }
		m := newModel(c, 1)
		ws := weightsOf(m)
		before, delta := testutil.Floor(ws, testutil.Nudged(ws, 3), run(m))
		rng := tensor.NewRNG(4)
		rope := c.Pos == gpt.PosRoPE
		for _, h := range Heads(m) {
			h.Values.Act(randomGL(rng, h.Values.K))
			if rope {
				h.Scores.Act(randomCommutant(rng, h.Scores.K))
			} else {
				h.Scores.Act(randomGL(rng, h.Scores.K))
			}
			h.Put(m)
		}
		d := testutil.MaxDiff(before, run(m)())
		t.Logf("%+v: the logits moved %.3g = %.2f·Δ, Δ = %.3g", c, d, d/delta, delta)
		if !(d <= testutil.FloorFactor*delta) {
			t.Errorf("%+v: the logits moved %.3g under GL, want ≤ 10·Δ = %.3g", c, d, testutil.FloorFactor*delta)
		}
		if !rope {
			continue
		}
		m = newModel(c, 1)
		for _, h := range Heads(m) {
			q := Haar(rng, h.Scores.K)
			h.Scores.Act(q, transpose(q, h.Scores.K, h.Scores.K))
			h.Put(m)
		}
		d = testutil.MaxDiff(before, run(m)())
		t.Logf("%+v: under O(d_h) on the scores the logits moved %.3g = %.3g·Δ", c, d, d/delta)
		if !(d > 100*testutil.FloorFactor*delta) {
			t.Errorf("%+v: the logits moved %.3g under O(d_h) with RoPE, want > 100·10·Δ = %.3g", c, d, 100*testutil.FloorFactor*delta)
		}
	}
}

// pairsOf returns the pairs of m's weights and of its gradients, side by
// side: each head's values and scores, or for a model with LoRA its LoRAs'.
func pairsOf(m *gpt.Model) (ps, gs []Pair, names []string) {
	if m.Config.LoRA > 0 {
		ps, gs = LoRAs(m), LoRAGrads(m)
		for i := range ps {
			names = append(names, fmt.Sprintf("LoRA %d", i))
		}
		return ps, gs, names
	}
	hg := HeadGrads(m)
	for i, h := range Heads(m) {
		ps = append(ps, h.Values, h.Scores)
		gs = append(gs, hg[i].Values, hg[i].Scores)
		names = append(names, fmt.Sprintf("head %d.%d values", h.Layer, h.Index), fmt.Sprintf("head %d.%d scores", h.Layer, h.Index))
	}
	return ps, gs, names
}

// TestMomentOfGradient (derivation 1): the part in the algebra of N(G) of a
// float32 gradient is 0 within c·u₃₂·s, s = ‖X‖‖G_X‖ + ‖G_Y‖‖Y‖, on every
// head's values and scores of the four layouts and on every LoRA, and more
// than 10 bounds for the gradient moved by a random 10⁻² of its norm. With
// RoPE the whole N(G) of the scores is more than 10 bounds too: RoPE breaks
// GL(d_h). The orbit's share of the gradient is at most
// 2·(c·u₃₂·s)²/(p_min·‖G‖²), p_min the low end of extremes.
func TestMomentOfGradient(t *testing.T) {
	rng := tensor.NewRNG(5)
	for _, c := range append(slices.Clone(models), config(false, "", 4), config(true, gpt.PosRoPE, 4)) {
		m := newModel(c, 1)
		ids := randomIDs(4*c.T, c.V, 6)
		m.ZeroGrad()
		m.LossGrad(ids, []int{c.T, 3 * c.T})
		ps, gs, names := pairsOf(m)
		var worst, share float64
		for i := range ps {
			p, g := &ps[i], &gs[i]
			s := norm(p.X)*norm(g.X) + norm(g.Y)*norm(p.Y)
			bound := momentC * u32 * s
			nm := p.Moment(g.X, g.Y)
			a := norm(p.InAlgebra(nm))
			worst = max(worst, a/(u32*s))
			if !(a <= bound) {
				t.Errorf("%+v, %s: ‖N(G)‖ in the algebra = %.3g = %.1f·u₃₂·s, want ≤ %d·u₃₂·s = %.3g", c, names[i], a, a/(u32*s), momentC, bound)
			}
			if p.Torus && !(norm(nm) > 10*bound) {
				t.Errorf("%+v, %s: the whole ‖N(G)‖ = %.3g with RoPE, want > 10 bounds = %.3g", c, names[i], norm(nm), 10*bound)
			}
			e := gaussian(rng, len(g.X), 1)
			scale := 1e-2 * norm(g.X) / norm(e)
			for j := range e {
				e[j] = g.X[j] + scale*e[j]
			}
			if moved := norm(p.InAlgebra(p.Moment(e, g.Y))); !(moved > 10*bound) {
				t.Errorf("%+v, %s: ‖N‖ of a gradient moved by 10⁻² is %.3g, want > 10 bounds = %.3g", c, names[i], moved, 10*bound)
			}
			_, sq := p.Orbit(g.X, g.Y)
			gg := dot(g.X, g.X) + dot(g.Y, g.Y)
			share = max(share, sq/gg)
			if top := gradientShareTop(p, g); !(sq/gg <= top) {
				t.Errorf("%+v, %s: the gradient's share along the orbit is %.3g, want ≤ %.3g", c, names[i], sq/gg, top)
			}
		}
		t.Logf("%+v: %d pairs, the largest ‖N(G)‖ in the algebra %.2f·u₃₂·s, the largest share of a gradient %.3g", c, len(ps), worst, share)
	}
}

// TestHeadsPanics: GQA and LoRA have no heads here (D4), and Put refuses a
// head that is not the model's, a pair of another shape, and a pair whose
// slices do not fit its own shape.
func TestHeadsPanics(t *testing.T) {
	gqa := config(false, "", 0)
	gqa.KVHeads = 2
	testutil.MustPanicWith(t, "GQA", "symmetry: Heads: a model with KVHeads 2 and LoRA 0", func() { Heads(gpt.New(gqa, tensor.NewRNG(1))) })
	testutil.MustPanicWith(t, "LoRA", "symmetry: Heads: a model with KVHeads 0 and LoRA 4", func() { HeadGrads(gpt.New(config(false, "", 4), tensor.NewRNG(1))) })
	m := gpt.New(config(false, "", 0), tensor.NewRNG(1))
	for _, c := range []struct {
		name, want string
		change     func(h *Head)
	}{
		{"layer", "symmetry: Put: head 0 of block 2", func(h *Head) { h.Layer = 2 }},
		{"layer −1", "symmetry: Put: head 0 of block -1", func(h *Head) { h.Layer = -1 }},
		{"index", "symmetry: Put: head 4 of block 0", func(h *Head) { h.Index = 4 }},
		{"index −1", "symmetry: Put: head -1 of block 0", func(h *Head) { h.Index = -1 }},
		{"values' N", "symmetry: Put: values 32×8·8×32", func(h *Head) { h.Values.N, h.Values.X = 32, h.Values.X[:32*8] }},
		{"values' K", "symmetry: Put: values 33×4·4×32", func(h *Head) { h.Values.K, h.Values.X, h.Values.Y = 4, h.Values.X[:33*4], h.Values.Y[:4*32] }},
		{"values' M", "symmetry: Put: values 33×8·8×33", func(h *Head) { h.Values = h.Scores }},
		{"scores' N", "symmetry: Put: values 33×8·8×32 and scores 32×8·8×33", func(h *Head) { h.Scores.N, h.Scores.X = 32, h.Scores.X[:32*8] }},
		{"scores' K", "symmetry: Put: values 33×8·8×32 and scores 33×4·4×33", func(h *Head) { h.Scores.K, h.Scores.X, h.Scores.Y = 4, h.Scores.X[:33*4], h.Scores.Y[:4*33] }},
		{"scores' M", "symmetry: Put: values 33×8·8×32 and scores 33×8·8×32", func(h *Head) { h.Scores = h.Values }},
		{"values' X", "symmetry: Put: X of 263 and Y of 256 numbers", func(h *Head) { h.Values.X = h.Values.X[:263] }},
		{"scores' Y", "symmetry: Put: X of 264 and Y of 263 numbers", func(h *Head) { h.Scores.Y = h.Scores.Y[:263] }},
	} {
		h := Heads(m)[0]
		c.change(&h)
		testutil.MustPanicWith(t, c.name, c.want, func() { h.Put(m) })
	}
	if LoRAs(m) != nil {
		t.Error("LoRAs of a model without LoRA is not nil")
	}
}
