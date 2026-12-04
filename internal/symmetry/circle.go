package symmetry

import (
	"fmt"
	"math"

	"tolk/internal/optim"
	"tolk/internal/tensor"
)

// A toy where each compact leaf is a circle: step 3 of tasks/12c-symmetry.md,
// derivation 7.

// Toy is step 3's problem: a factorization ŷ = V·O·x, V n×2 and O 2×m, the
// pair (X, Y) = (V, O) of rank k = 2 (D4), fitted to
//
//	y = M*·x + σ·ξ,   M* = U·diag(s₁, s₂)·Wᵀ,   x ~ N(0, I_m), ξ ~ N(0, I_n)
//
// by the mean loss of a batch of B samples, L = (1/2B)·Σ_b ‖V·O·x_b − y_b‖².
// With r_b = V·O·x_b − y_b and h_b = O·x_b, its gradient is
//
//	G_V = (1/B)·Σ_b r_b·h_bᵀ,   G_O = (1/B)·Σ_b (Vᵀ·r_b)·x_bᵀ,
//
// so N(G) = VᵀG_V − G_O·Oᵀ = 0 (derivation 1). With B = 0 a step takes the
// population's gradient, the full batch: E[x·xᵀ] = I and E[ξ·xᵀ] = 0 give
// G_V = E·Oᵀ and G_O = Vᵀ·E with E = V·O − M*, the gradient of ½‖E‖².
//
// The weights are one slice θ: V's 2n entries, row-major, then O's 2m.
type Toy struct {
	N, M   int        // V is N×2, O is 2×M
	U, W   []float64  // the target's singular vectors, N×2 and M×2, orthonormal columns
	S      [2]float64 // the target's singular values, s₁ > s₂ > 0
	Target []float64  // M* = U·diag(S)·Wᵀ, N×M
	Sigma  float64    // the noise of y
	Batch  int        // samples a step; 0 for the population's gradient
}

// NewToy returns the toy of shape n×2·2×m whose target has the singular
// values s and singular vectors U and W, the first two columns of Haar
// matrices drawn from rng (U's first), with noise σ and batch B.
//
// Panics unless n, m ≥ 2, s₁ > s₂ > 0, σ ≥ 0 and B ≥ 0.
func NewToy(rng *tensor.RNG, n, m int, s [2]float64, sigma float64, batch int) *Toy {
	if n < 2 || m < 2 || !(s[0] > s[1] && s[1] > 0) || !(sigma >= 0) || batch < 0 {
		panic(fmt.Sprintf("symmetry: NewToy: n, m = %d, %d, s = %v, σ = %v, B = %d; want n, m ≥ 2, s₁ > s₂ > 0, σ ≥ 0 and B ≥ 0", n, m, s, sigma, batch))
	}
	t := &Toy{N: n, M: m, U: twoColumns(Haar(rng, n), n), W: twoColumns(Haar(rng, m), m), S: s, Sigma: sigma, Batch: batch}
	t.Target = make([]float64, n*m)
	for i := range n {
		for j := range m {
			t.Target[i*m+j] = s[0]*t.U[i*2]*t.W[j*2] + s[1]*t.U[i*2+1]*t.W[j*2+1]
		}
	}
	return t
}

// twoColumns returns the first two columns of the n×n matrix q, as n×2.
func twoColumns(q []float64, n int) []float64 {
	c := make([]float64, 2*n)
	for i := range n {
		c[2*i], c[2*i+1] = q[i*n], q[i*n+1]
	}
	return c
}

// Size returns the number of weights, 2n + 2m.
func (t *Toy) Size() int { return 2 * (t.N + t.M) }

// split returns V and O, views of θ.
func (t *Toy) split(theta []float64) (v, o []float64) { return theta[:2*t.N], theta[2*t.N:] }

// Pair returns θ as the pair (V, O), copied; every entry decayed.
func (t *Toy) Pair(theta []float64) Pair {
	v, o := t.split(theta)
	return Pair{X: append([]float64(nil), v...), Y: append([]float64(nil), o...), N: t.N, K: 2, M: t.M,
		DecX: repeat(true, t.N), DecY: repeat(true, t.M)}
}

// Sample draws a batch of b samples from rng into xs (b×m) and ys (b×n):
// for each sample, x's m normals and then ξ's n, y = M*·x + σ·ξ.
func (t *Toy) Sample(rng *tensor.RNG, xs, ys []float64) {
	b := len(xs) / t.M
	for s := range b {
		x, y := xs[s*t.M:(s+1)*t.M], ys[s*t.N:(s+1)*t.N]
		for j := range x {
			x[j] = rng.Normal()
		}
		for i := range y {
			y[i] = dot(t.Target[i*t.M:(i+1)*t.M], x) + t.Sigma*rng.Normal()
		}
	}
}

// Loss returns L = (1/2B)·Σ_b ‖V·O·x_b − y_b‖² of θ on the batch (xs, ys),
// B = len(xs)/m.
func (t *Toy) Loss(theta, xs, ys []float64) float64 {
	v, o := t.split(theta)
	b := len(xs) / t.M
	var l float64
	for s := range b {
		x, y := xs[s*t.M:(s+1)*t.M], ys[s*t.N:(s+1)*t.N]
		h0, h1 := dot(o[:t.M], x), dot(o[t.M:], x)
		for i := range t.N {
			r := float64(v[2*i]*h0) + float64(v[2*i+1]*h1) - y[i]
			l += r * r
		}
	}
	return l / float64(2*b)
}

// Grad writes the gradient of Loss at θ on the batch (xs, ys) into g, of θ's
// layout. Every sum over the hidden coordinates has two terms, each product
// rounded before the sum (a conversion, which Go's spec says keeps a·b + c·d
// from fusing into one FMA), so that the sum is one whichever coordinate
// comes first: a signed permutation of them permutes and flips the gradient
// exactly, to the bit.
func (t *Toy) Grad(theta, xs, ys, g []float64) {
	v, o := t.split(theta)
	gv, gom := t.split(g)
	clear(g)
	b := len(xs) / t.M
	for s := range b {
		x, y := xs[s*t.M:(s+1)*t.M], ys[s*t.N:(s+1)*t.N]
		h0, h1 := dot(o[:t.M], x), dot(o[t.M:], x)
		var a0, a1 float64 // Vᵀ·r
		for i := range t.N {
			r := float64(v[2*i]*h0) + float64(v[2*i+1]*h1) - y[i]
			gv[2*i] += r * h0
			gv[2*i+1] += r * h1
			a0 += v[2*i] * r
			a1 += v[2*i+1] * r
		}
		for j, xj := range x {
			gom[j] += a0 * xj
			gom[t.M+j] += a1 * xj
		}
	}
	for i := range g {
		g[i] /= float64(b)
	}
}

// FullGrad writes the population's gradient at θ into g: G_V = E·Oᵀ and
// G_O = Vᵀ·E, E = V·O − M*.
func (t *Toy) FullGrad(theta, g []float64) {
	v, o := t.split(theta)
	gv, gom := t.split(g)
	clear(g)
	for i := range t.N {
		for j := range t.M {
			e := float64(v[2*i]*o[j]) + float64(v[2*i+1]*o[t.M+j]) - t.Target[i*t.M+j]
			gv[2*i] += e * o[j]
			gv[2*i+1] += e * o[t.M+j]
			gom[j] += v[2*i] * e
			gom[t.M+j] += v[2*i+1] * e
		}
	}
}

// ToyOpt is the optimizer of a toy's run, in float64: AdamW (Adam true) by
// optim.Adam's formulas with decoupled decay,
//
//	m ← β₁m + (1−β₁)g,  v ← β₂v + (1−β₂)g²,  θ ← θ − η·(m̂/(√v̂ + ε) + λθ),
//
// m̂ = m/(1−β₁ᵗ), v̂ = v/(1−β₂ᵗ) and ε = optim.AdamEps; or SGD with decoupled
// decay, θ ← θ − η·(g + λθ). Every weight is decayed: V and O are matrices.
type ToyOpt struct {
	Adam                 bool
	Lambda, Beta1, Beta2 float64
}

// ToyRun is one run of a toy: its weights θ, Adam's moments, and the RNG of
// its batches.
type ToyRun struct {
	Toy       *Toy
	Opt       ToyOpt
	Theta     []float64
	T         int // the steps taken
	m, v      []float64
	data      *tensor.RNG
	xs, ys, g []float64
}

// NewRun returns a run of t from θ₀ (copied), whose batches data draws.
//
// Panics unless θ₀ has t.Size() numbers.
func (t *Toy) NewRun(opt ToyOpt, theta0 []float64, data *tensor.RNG) *ToyRun {
	if len(theta0) != t.Size() {
		panic(fmt.Sprintf("symmetry: NewRun: θ₀ of %d numbers, want %d", len(theta0), t.Size()))
	}
	n := t.Size()
	return &ToyRun{Toy: t, Opt: opt, Theta: append([]float64(nil), theta0...),
		m: make([]float64, n), v: make([]float64, n), data: data,
		xs: make([]float64, t.Batch*t.M), ys: make([]float64, t.Batch*t.N), g: make([]float64, n)}
}

// Init returns θ₀ of iid N(0, scale²) entries drawn from rng, a law that the
// rotations O(2) of the hidden coordinates keep: (V·Q, Qᵀ·O) has it too.
func (t *Toy) Init(rng *tensor.RNG, scale float64) []float64 { return gaussian(rng, t.Size(), scale) }

// Step takes one step at the rate η: the gradient of a fresh batch, or the
// population's at B = 0, then the optimizer's update of every weight.
func (r *ToyRun) Step(eta float64) {
	t := r.Toy
	if t.Batch == 0 {
		t.FullGrad(r.Theta, r.g)
	} else {
		t.Sample(r.data, r.xs, r.ys)
		t.Grad(r.Theta, r.xs, r.ys, r.g)
	}
	r.T++
	o := r.Opt
	if !o.Adam {
		for i, g := range r.g {
			r.Theta[i] -= eta * (g + o.Lambda*r.Theta[i])
		}
		return
	}
	c1, c2 := 1-math.Pow(o.Beta1, float64(r.T)), 1-math.Pow(o.Beta2, float64(r.T))
	for i, g := range r.g {
		r.m[i] = o.Beta1*r.m[i] + (1-o.Beta1)*g
		r.v[i] = o.Beta2*r.v[i] + (1-o.Beta2)*g*g
		u := r.m[i] / c1 / (math.Sqrt(r.v[i]/c2) + optim.AdamEps)
		r.Theta[i] -= eta * (u + o.Lambda*r.Theta[i])
	}
}

// Angle returns where θ lies on its compact leaf: the angle φ ∈ (−π, π] and
// the circle, +1 or −1 (derivation 7 of tasks/12c-symmetry.md). With the
// product V·O = U_t·Σ_t·W_tᵀ, its balanced factor V* = U_t·Σ_t^{1/2}, and
// Q = polar(V*ᵀ·V) ∈ O(2), the orthogonal matrix nearest to V*ᵀV (V*'s
// Procrustes onto V),
//
//	Q = R(φ) on the circle +1,   Q = R(φ)·diag(1, −1) on the circle −1,
//
// R(φ) the turn by φ, so φ = atan2(Q₂₁, Q₁₁) on both. U_t's columns take the
// signs of the target's, u_iᵀ·u*_i > 0, once and for all: a sign flipped there
// would multiply Q on the left, which is no symmetry's action. On the right
// the group acts: (V·P, Pᵀ·O) has Q·P, so a turn R(α) adds α to φ on the
// circle +1 and subtracts it on −1, and diag(1, −1) moves φ from one circle to
// the other, unchanged.
//
// V·O has rank 2 and is never formed: V = Q_V·R_V and Oᵀ = Q_O·R_O by
// Gram–Schmidt, the core K = R_V·R_Oᵀ (2×2) = Ũ·Σ_t·W̃ᵀ by SVD, so U_t = Q_V·Ũ
// and V*ᵀV = Σ_t^{1/2}·Ũᵀ·R_V. The polar factor of a 2×2 matrix A is then in
// closed form: tr(R(φ)ᵀA) = (a₁₁ + a₂₂)·cos φ + (a₂₁ − a₁₂)·sin φ is largest at
// φ = atan2(a₂₁ − a₁₂, a₁₁ + a₂₂), the polar factor when det A > 0, and
// A·diag(1, −1) gives the other circle's when det A < 0.
//
// It is defined when V and O have rank 2 and σ₁ ≠ σ₂ (NaN where they do not).
func (t *Toy) Angle(theta []float64) (phi float64, circle int) {
	v, o := t.split(theta)
	qv, rv := qr2(v, t.N)
	_, ro := qr2(transpose(o, 2, t.M), t.M)
	core := mul(rv, transpose(ro, 2, 2), 2, 2, 2)
	uc, s, _ := SVD(core, 2, 2)
	for c := range 2 { // u_c = Q_V·ũ_c, its sign against the target's
		var d float64
		for i := range t.N {
			d += (qv[2*i]*uc[c] + qv[2*i+1]*uc[2+c]) * t.U[2*i+c]
		}
		if d < 0 {
			uc[c], uc[2+c] = -uc[c], -uc[2+c]
		}
	}
	a := mul(transpose(uc, 2, 2), rv, 2, 2, 2) // Ũᵀ·R_V, then Σ^{1/2} on its rows
	for c := range 2 {
		sq := math.Sqrt(s[c])
		a[2*c] *= sq
		a[2*c+1] *= sq
	}
	if a[0]*a[3]-a[1]*a[2] > 0 {
		return math.Atan2(a[2]-a[1], a[0]+a[3]), 1
	}
	return math.Atan2(a[2]+a[1], a[0]-a[3]), -1
}

// qr2 returns the thin QR decomposition of the n×2 matrix a by Gram–Schmidt,
// twice: q (n×2) with orthonormal columns and r (2×2) upper triangular with a
// positive diagonal, a = q·r.
func qr2(a []float64, n int) (q, r []float64) {
	q, r = make([]float64, 2*n), make([]float64, 4)
	c0, c1 := make([]float64, n), make([]float64, n)
	for i := range n {
		c0[i], c1[i] = a[2*i], a[2*i+1]
	}
	r[0] = norm(c0)
	for i := range c0 {
		c0[i] /= r[0]
	}
	for range 2 {
		d := dot(c0, c1)
		r[1] += d
		for i := range c1 {
			c1[i] -= d * c0[i]
		}
	}
	r[3] = norm(c1)
	for i := range n {
		q[2*i], q[2*i+1] = c0[i], c1[i]/r[3]
	}
	return q, r
}
