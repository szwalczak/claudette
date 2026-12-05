package symmetry

import (
	"math"
	"slices"
	"testing"

	"tolk/internal/gpt"
	"tolk/internal/nn"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// The known answers of step 6 of tasks/12c-symmetry.md: CanWin's two bounds
// against margins worked out exactly, a row at the mean of the others, and a
// witness read back through a model's own LayerNorm and head.

// winGap is the gap that CanWin's bounds may leave about M on a problem of v
// rows: twice the smoothing's 2τ·ln(v − 1) at the last τ, for the ascent's
// own error beside it.
func winGap(v int) float64 { return 4 * winTaus[len(winTaus)-1] * math.Log(float64(v-1)) }

// winTol is how far CanWin's margin may lie above M, and its bound below it:
// the rounding of two ways of summing numbers of size scale.
func winTol(scale float64) float64 { return 1e-9 * scale }

// winCase is a head of v rows of d numbers and a LayerNorm's γ and β, drawn
// from N(0, 1) for C and β and from [0.5, 1.5) for γ.
type winCase struct {
	c          []float32
	v, d       int
	gain, bias []float32
}

// newWinCase draws a winCase from rng.
func newWinCase(rng *tensor.RNG, v, d int) winCase {
	w := winCase{c: make([]float32, v*d), v: v, d: d, gain: make([]float32, d), bias: make([]float32, d)}
	fill(w.c, rng, 1)
	fill(w.bias, rng, 1)
	for k := range w.gain {
		w.gain[k] = float32(0.5 + rng.Float64())
	}
	return w
}

// affine returns b_j and a_j of the margin of row i against row j, from the
// definitions: b_j = (c_i − c_j)·β and a_j = P(γ⊙(c_i − c_j)).
func (w winCase) affine(i, j int) (b float64, a []float64) {
	a = make([]float64, w.d)
	for k := range w.d {
		diff := float64(w.c[i*w.d+k]) - float64(w.c[j*w.d+k])
		b += diff * float64(w.bias[k])
		a[k] = float64(w.gain[k]) * diff
	}
	center(a)
	return b, a
}

// checkBounds fails t unless win's margin and bound hold M within the
// rounding, and lie within winGap of it.
func checkBounds(t *testing.T, what string, win Win, exact, scale float64, v int) {
	t.Helper()
	tol, gap := winTol(scale), winGap(v)
	if !(win.Margin <= exact+tol) || !(win.Bound >= exact-tol) {
		t.Errorf("%s: margin %.12g and bound %.12g, want M = %.12g between them within %.2g", what, win.Margin, win.Bound, exact, tol)
	}
	if !(win.Margin >= exact-gap-tol) || !(win.Bound <= exact+gap+tol) {
		t.Errorf("%s: margin %.12g and bound %.12g, want both within %.3g of M = %.12g", what, win.Margin, win.Bound, gap, exact)
	}
	if !(norm(win.U) <= math.Sqrt(float64(len(win.U)))*(1+1e-12)) || !(math.Abs(sumOf(win.U)) <= 1e-12*math.Sqrt(float64(len(win.U)))) {
		t.Errorf("%s: U of norm %.15g and sum %.3g, want it in the ball of √d = %.15g of H", what, norm(win.U), sumOf(win.U), math.Sqrt(float64(len(win.U))))
	}
}

// checkLambda fails t unless win's λ is its bound's: rows other than i, each
// once, of weight > 0, heaviest first and ties by row, summing to 1, with
// g(λ) from its definition (bound) equal to Bound within the rounding.
func checkLambda(t *testing.T, what string, win Win, p *winProblem, scale float64) {
	t.Helper()
	dense := make([]float64, p.v-1)
	var sum float64
	for n, w := range win.Lambda {
		if w.Row == p.i || w.Row < 0 || w.Row >= p.v || !(w.Weight > 0) || dense[w.Row-btoi(w.Row > p.i)] != 0 {
			t.Fatalf("%s: λ %v, want rows other than %d, each once, of weight > 0", what, win.Lambda, p.i)
		}
		if n > 0 {
			if last := win.Lambda[n-1]; last.Weight < w.Weight || last.Weight == w.Weight && last.Row > w.Row {
				t.Errorf("%s: λ %v, want the heaviest first and ties by row", what, win.Lambda)
			}
		}
		dense[w.Row-btoi(w.Row > p.i)] = w.Weight
		sum += w.Weight
	}
	if g := p.bound(dense); !(math.Abs(sum-1) <= 1e-12) || !(math.Abs(g-win.Bound) <= winTol(scale)) {
		t.Errorf("%s: λ sums to %.15g and gives g = %.12g, want 1 and the bound %.12g", what, sum, g, win.Bound)
	}
}

// btoi returns 1 for true and 0 for false.
func btoi(b bool) int {
	if b {
		return 1
	}
	return 0
}

// sumOf returns the sum of x.
func sumOf(x []float64) float64 {
	var s float64
	for _, a := range x {
		s += a
	}
	return s
}

// TestWinOneRival: with one other row, m(u) = b + a·u is affine, and its
// largest value on the ball is M = b + √d·‖a‖, at u = √d·a/‖a‖. The only λ
// is the other row, so the bound is M to rounding, and so is the margin. β is
// shifted so that M is positive in one case and negative in the other, at
// d = 2, where H is a line, and at d = 8.
func TestWinOneRival(t *testing.T) {
	for seed := uint64(1); seed <= 10; seed++ {
		d := []int{2, 8}[(seed-1)/5]
		w := newWinCase(tensor.NewRNG(seed), 2, d)
		b, a := w.affine(0, 1)
		// Shift β by a multiple of the rows' difference, so that b lands
		// at −1.5 or +0.5 times √d·‖a‖ while a stays as it is: M is −0.5
		// or +1.5 times it.
		reach := math.Sqrt(float64(d)) * norm(a)
		want := []float64{-1.5 * reach, 0.5 * reach}[seed%2]
		var dd float64
		for k := range d {
			diff := float64(w.c[k]) - float64(w.c[d+k])
			dd += diff * diff
		}
		for k := range d {
			diff := float64(w.c[k]) - float64(w.c[d+k])
			w.bias[k] += float32((want - b) * diff / dd)
		}
		b, a = w.affine(0, 1)
		exact := b + math.Sqrt(float64(d))*norm(a)
		win := CanWin(w.c, 2, d, 0, w.gain, w.bias)
		t.Logf("seed %d, d = %d: M = %+.6f, margin %+.6f, bound %+.6f, %d passes", seed, d, exact, win.Margin, win.Bound, win.Passes)
		checkBounds(t, "one rival", win, exact, math.Abs(b)+reach, 2)
		if !(math.Abs(win.Margin-exact) <= winTol(math.Abs(b)+reach)) {
			t.Errorf("seed %d: margin %.15g, want M = %.15g to rounding", seed, win.Margin, exact)
		}
		if win.Wins() != (exact > 0) || win.Never() != (exact < 0) {
			t.Errorf("seed %d: Wins %v and Never %v at M = %.6g", seed, win.Wins(), win.Never(), exact)
		}
		if len(win.Lambda) != 1 || win.Lambda[0] != (Weight{1, 1}) {
			t.Errorf("seed %d: λ %v, want all of it on row 1", seed, win.Lambda)
		}
	}
}

// TestWinTie: two rows of the same bits tie at every h, so m is 0 on all of
// E, and so is g at the only λ. The gradient is 0 at u = 0, which ends each
// temperature before a step: CanWin answers 0 and 0, neither Wins nor Never,
// in its one pass at u = 0.
func TestWinTie(t *testing.T) {
	w := newWinCase(tensor.NewRNG(4), 2, 5)
	copy(w.c[5:], w.c[:5])
	win := CanWin(w.c, 2, 5, 0, w.gain, w.bias)
	if win.Margin != 0 || win.Bound != 0 || win.Wins() || win.Never() || norm(win.U) != 0 || win.Passes != 1 {
		t.Errorf("tie: margin %g, bound %g, Wins %v, Never %v, ‖U‖ %g, %d passes; want 0, 0, false, false, 0 and 1", win.Margin, win.Bound, win.Wins(), win.Never(), norm(win.U), win.Passes)
	}
}

// TestWinByVertices: at d = 3, H is a plane, and the margin's largest value
// on the disk of radius √3 is found exactly among finitely many points: where
// three of the affine pieces meet inside the disk, where two meet on the
// circle, and where one is largest on it. CanWin's bounds must hold that M,
// and lie within winGap of it, on 60 heads of 3 to 14 rows, and its λ must
// be its bound's (checkLambda).
func TestWinByVertices(t *testing.T) {
	rng := tensor.NewRNG(7)
	wins, worst, passes := 0, 0.0, 0
	for n := range 60 {
		v := 3 + n%12
		w := newWinCase(rng, v, 3)
		i := n % v
		exact, scale := w.vertexMax(i)
		win := CanWin(w.c, v, 3, i, w.gain, w.bias)
		checkBounds(t, "vertices", win, exact, scale, v)
		checkLambda(t, "vertices", win, newWinProblem(w.c, v, 3, i, w.gain, w.bias), scale)
		worst = max(worst, (exact-win.Margin)/winGap(v), (win.Bound-exact)/winGap(v))
		passes = max(passes, win.Passes)
		if win.Wins() {
			wins++
		}
		if math.Abs(exact) > winGap(v) && win.Wins() == win.Never() {
			t.Errorf("head %d: M = %.6g outside the gap, but Wins %v and Never %v", n, exact, win.Wins(), win.Never())
		}
	}
	t.Logf("%d of 60 rows win; the bounds' largest distance from M %.3g of winGap; at most %d passes", wins, worst, passes)
	if wins == 0 || wins == 60 {
		t.Errorf("%d of 60 rows win: the cases do not test both answers", wins)
	}
}

// vertexMax returns the exact M of row i of a head of d = 3, and the size of
// its numbers. u = x·e₁ + y·e₂ in the orthonormal basis e₁ = (1, −1, 0)/√2,
// e₂ = (1, 1, −2)/√6 of H, so that each piece is s_j = b_j + p_j·x + q_j·y.
func (w winCase) vertexMax(i int) (exact, scale float64) {
	e1 := []float64{1 / math.Sqrt2, -1 / math.Sqrt2, 0}
	e2 := []float64{1 / math.Sqrt(6), 1 / math.Sqrt(6), -2 / math.Sqrt(6)}
	r := math.Sqrt(3)
	type piece struct{ b, p, q float64 }
	var ps []piece
	for j := range w.v {
		if j != i {
			b, a := w.affine(i, j)
			ps = append(ps, piece{b, dot(a, e1), dot(a, e2)})
			scale = max(scale, math.Abs(b)+r*math.Hypot(dot(a, e1), dot(a, e2)))
		}
	}
	m := func(x, y float64) float64 {
		least := math.Inf(1)
		for _, s := range ps {
			least = min(least, s.b+s.p*x+s.q*y)
		}
		return least
	}
	exact = math.Inf(-1)
	try := func(x, y float64) {
		if math.Hypot(x, y) <= r*(1+1e-12) {
			exact = max(exact, m(x, y))
		}
	}
	for j, s := range ps {
		if n := math.Hypot(s.p, s.q); n > 0 {
			try(r*s.p/n, r*s.q/n)
		}
		for l := j + 1; l < len(ps); l++ {
			// The line s_j = s_l, α·x + β·y = γ, meets the circle at the
			// foot of the perpendicular from 0, ± along the line.
			al, be, ga := s.p-ps[l].p, s.q-ps[l].q, ps[l].b-s.b
			nn := al*al + be*be
			if nn == 0 {
				continue
			}
			fx, fy := ga*al/nn, ga*be/nn
			if rest := r*r - (fx*fx + fy*fy); rest >= 0 {
				h := math.Sqrt(rest / nn)
				try(fx-be*h, fy+al*h)
				try(fx+be*h, fy-al*h)
			}
			for o := l + 1; o < len(ps); o++ {
				al2, be2, ga2 := s.p-ps[o].p, s.q-ps[o].q, ps[o].b-s.b
				det := al*be2 - be*al2
				if det != 0 {
					try((ga*be2-be*ga2)/det, (al*ga2-ga*al2)/det)
				}
			}
		}
	}
	return exact, scale
}

// TestWinAtMean: derivation 10's known answer. A row at the mean of the
// others has g = 0 at λ uniform, so it never wins. When the others span ℝ^d
// and β lies outside γ⊙H, no h of E ties every logit, so M is negative, and
// CanWin's bound shows it. Two heads: one whose mean row is exact, its other
// rows 16 pairs c ± s of small integers in d = 16, so that λ uniform weighs
// each by 1/32 exactly and g is 0 to the bit; and a small GPT grown by one row
// at the mean of its table, as phase 12 grew GPT-2, whose row is the mean
// rounded to float32.
func TestWinAtMean(t *testing.T) {
	t.Run("exact", func(t *testing.T) {
		const pairs, d = 16, 16
		rng := tensor.NewRNG(3)
		w := newWinCase(rng, 2*pairs+1, d)
		for k := range d {
			w.c[k] = float32(rng.IntN(9) - 4)
		}
		for n := range pairs {
			for k := range d {
				s := float32(rng.IntN(9) - 4)
				w.c[(2*n+1)*d+k], w.c[(2*n+2)*d+k] = w.c[k]+s, w.c[k]-s
			}
		}
		uniform := make([]float64, 2*pairs)
		for j := range uniform {
			uniform[j] = 1 / float64(2*pairs)
		}
		p := newWinProblem(w.c, w.v, d, 0, w.gain, w.bias)
		if g := p.bound(uniform); g != 0 {
			t.Errorf("g at λ uniform = %g, want 0 exactly", g)
		}
		win := CanWin(w.c, w.v, d, 0, w.gain, w.bias)
		t.Logf("exact mean: margin %+.6f, bound %+.6f, %d passes", win.Margin, win.Bound, win.Passes)
		if !win.Never() || !(win.Margin <= win.Bound) {
			t.Errorf("exact mean: margin %.6g and bound %.6g, want the bound negative and above the margin", win.Margin, win.Bound)
		}
	})
	t.Run("grown", func(t *testing.T) {
		m := winModel(5, 1)
		m.Grow(1)
		ln := m.Norm.(*nn.LayerNorm)
		v, d := m.Config.V, m.Config.D
		win := CanWin(m.Head.W.Data, v, d, v-1, ln.Gain.W.Data, ln.Bias.W.Data)
		t.Logf("grown: margin %+.6f, bound %+.6f, %d passes", win.Margin, win.Bound, win.Passes)
		if !win.Never() {
			t.Errorf("grown: bound %.6g, want it negative", win.Bound)
		}
	})
}

// winModel returns a small GPT of V = 96 rows of d = 16, more rows than d so
// that they span it, its table drawn from N(0, 1) so that its margins are
// nats rather than the init's hundredths, its LN_f's β from N(0, bias²) and
// its γ from [0.5, 1.5).
func winModel(seed uint64, bias float64) *gpt.Model {
	m := gpt.New(gpt.Config{V: 96, T: 8, D: 16, Heads: 2, L: 1}, tensor.NewRNG(seed))
	rng := tensor.NewRNG(seed + 100)
	fill(m.Tok.Table.W.Data, rng, 1)
	ln := m.Norm.(*nn.LayerNorm)
	fill(ln.Bias.W.Data, rng, bias)
	for k := range ln.Gain.W.Data {
		ln.Gain.W.Data[k] = float32(0.5 + rng.Float64())
	}
	return m
}

// bound returns g(λ) for λ over the rows but i in order, from its
// definition: (c_i − c̄_λ)·β + √d·‖P(γ⊙(c_i − c̄_λ))‖.
func (p *winProblem) bound(lambda []float64) float64 {
	diff := slices.Clone(p.ci)
	n := 0
	for j := range p.v {
		if j == p.i {
			continue
		}
		for k := range p.d {
			diff[k] -= lambda[n] * float64(p.c[j*p.d+k])
		}
		n++
	}
	a := make([]float64, p.d)
	for k := range a {
		a[k] = p.gain[k] * diff[k]
	}
	center(a)
	return dot(diff, p.bias) + p.r*norm(a)
}

// TestWinWitness: on a small GPT whose row 3 is pushed out of the others'
// hull, every row's answer is read back through the model's own LayerNorm and
// head in float32 (modelMargin). A row that wins by more than float32's
// rounding is on top at its U, with CanWin's margin within that rounding; a
// row that never wins is on top at none of 2,000 points of the sphere. Both
// answers occur. No row takes more than winBudget passes.
func TestWinWitness(t *testing.T) {
	m := winModel(8, 2)
	ln := m.Norm.(*nn.LayerNorm)
	v, d := m.Config.V, m.Config.D
	for k := range d {
		m.Head.W.Data[3*d+k] *= 4
	}
	var wins, never []int
	passes := 0
	for i := range v {
		w := CanWin(m.Head.W.Data, v, d, i, ln.Gain.W.Data, ln.Bias.W.Data)
		passes = max(passes, w.Passes)
		switch {
		case w.Wins():
			wins = append(wins, i)
			got, top, tol := modelMargin(m, w.U, i)
			if w.Margin <= tol {
				t.Logf("row %d: margin %.3g within float32's rounding %.3g", i, w.Margin, tol)
				continue
			}
			if top != i || !(math.Abs(got-w.Margin) <= tol) {
				t.Errorf("row %d: margin %.6g, and through the model %.6g with row %d on top, want row %d and the same margin within %.3g", i, w.Margin, got, top, i, tol)
			}
		case w.Never():
			never = append(never, i)
			for n := range 2000 {
				u := gaussian(tensor.NewRNG(uint64(1000*i+n)), d, 1)
				center(u)
				for k := range u {
					u[k] *= math.Sqrt(float64(d)) / norm(u)
				}
				if _, top, _ := modelMargin(m, u, i); top == i {
					t.Errorf("row %d: bound %.6g, but on top at a point of the sphere", i, w.Bound)
					break
				}
			}
		default:
			t.Logf("row %d: margin %+.6f and bound %+.6f, undecided", i, w.Margin, w.Bound)
		}
	}
	t.Logf("%d of %d rows win, %d never do; at most %d passes a row", len(wins), v, len(never), passes)
	if !slices.Contains(wins, 3) || len(never) == 0 {
		t.Errorf("rows that win %v and that never do %v, want row 3 among the first and at least one of the second", wins, never)
	}
	if passes > winBudget {
		t.Errorf("a row took %d passes, want at most %d", passes, winBudget)
	}
}

// winBudget is the most passes that a row of TestWinWitness may take, about
// 1.4 times the 1,773 of its costliest row. Without the cap of a step across
// the ball, or with a rate that does not double after a step, that row takes
// over 3,900.
const winBudget = 2500

// modelMargin returns m(u) of row i as the model computes it in float32, the
// row on top there, and a bound on float32's rounding of m. x = u·s, with s
// such that LN_f(x) has u (s = √(ε/(1 − ρ²)) for ‖u‖ = ρ·√d, at most 10³, where
// u is off by 5·10⁻¹² of itself), goes through m.Norm and then the head's
// product. Each logit is off by at most (d + 3)·u₃₂·Σ_k |c_jk·h_k|, from x,
// h and the product's d sums, so m by twice the largest of these.
func modelMargin(m *gpt.Model, u []float64, i int) (margin float64, top int, tol float64) {
	v, d := m.Config.V, m.Config.D
	rho := norm(u) / math.Sqrt(float64(d))
	s := 1e3
	if rest := 1 - rho*rho; rest > nn.NormEps*1e-6 {
		s = math.Sqrt(nn.NormEps / rest)
	}
	x := tensor.New(1, d)
	for k := range d {
		x.Data[k] = float32(u[k] * s)
	}
	ln := m.Norm.(*nn.LayerNorm)
	ht := tensor.New(d, v)
	for j := range v {
		var abs float64
		for k := range d {
			c := m.Head.W.Data[j*d+k]
			ht.Data[k*v+j] = c
			abs += math.Abs(float64(c) * (float64(ln.Bias.W.Data[k]) + float64(ln.Gain.W.Data[k])*u[k]))
		}
		tol = max(tol, 2*float64(d+3)*u32*abs)
	}
	z := tensor.MatMul(m.Norm.Forward(x, false), ht).Data
	rival := math.Inf(-1)
	for j, x := range z {
		if j != i {
			rival = max(rival, float64(x))
		}
	}
	return float64(z[i]) - rival, argmax(z), tol
}

// argmax returns the first index of z's largest number.
func argmax(z []float32) int {
	at := 0
	for j, x := range z {
		if x > z[at] {
			at = j
		}
	}
	return at
}

// TestWinStep: a step that no rate can make rise as promised, here because
// m_τ(y) is given as 10³⁰⁰, halves its rate winHalvings times, and returns y,
// that value and the rate halved, with the last pass at y. The rate starts at
// 10³⁰, so that its last try, at 10³⁰·2⁻⁵⁹, lands far from y.
func TestWinStep(t *testing.T) {
	w := newWinCase(tensor.NewRNG(12), 20, 6)
	p := newWinProblem(w.c, w.v, w.d, 0, w.gain, w.bias)
	y := []float64{0.5, -0.25, 0.75, -1, 0.5, -0.5}
	p.logits(y)
	want := slices.Clone(p.z)
	fy := 1e300
	grad, _, _ := p.gradient(0.1)
	next, fNext, rate := p.step(y, grad, fy, 1e30, 0.1)
	if !slices.Equal(next, y) || fNext != fy || rate != math.Ldexp(1e30, -winHalvings) || !slices.Equal(p.z, want) {
		t.Errorf("step: %v at %g, rate %g, logits as at y %v; want y, %g, 10³⁰·2^−%d and true", next, fNext, rate, slices.Equal(p.z, want), fy, winHalvings)
	}
}

// TestWinWorkers: CanWin gives the same bits at any number of workers.
func TestWinWorkers(t *testing.T) {
	w := newWinCase(tensor.NewRNG(11), 300, 24)
	testutil.SameAtWorkers(t, func() []float64 {
		win := CanWin(w.c, w.v, w.d, 5, w.gain, w.bias)
		out := append([]float64{win.Margin, win.Bound, float64(win.Passes)}, win.U...)
		for _, l := range win.Lambda {
			out = append(out, float64(l.Row), l.Weight)
		}
		return out
	})
}

// TestWinPanics: a shape that does not fit, a row outside the head, and a
// number that is not finite.
func TestWinPanics(t *testing.T) {
	w := newWinCase(tensor.NewRNG(1), 4, 3)
	nan := slices.Clone(w.c)
	nan[5] = float32(math.NaN())
	inf := slices.Clone(w.gain)
	inf[1] = float32(math.Inf(-1))
	for _, c := range []struct {
		name       string
		c          []float32
		v, d, i    int
		gain, bias []float32
		msg        string
	}{
		{"one row", w.c[:3], 1, 3, 0, w.gain, w.bias, "symmetry: CanWin: row 0 of 3 numbers as 1×3, gain of 3 and bias of 3"},
		{"d = 1", w.c[:4], 4, 1, 0, w.gain[:1], w.bias[:1], "symmetry: CanWin: row 0 of 4 numbers as 4×1, gain of 1 and bias of 1"},
		{"short", w.c[:11], 4, 3, 0, w.gain, w.bias, "symmetry: CanWin: row 0 of 11 numbers as 4×3"},
		{"row −1", w.c, 4, 3, -1, w.gain, w.bias, "symmetry: CanWin: row -1 of 12 numbers"},
		{"row v", w.c, 4, 3, 4, w.gain, w.bias, "symmetry: CanWin: row 4 of 12 numbers"},
		{"gain", w.c, 4, 3, 0, w.gain[:2], w.bias, "symmetry: CanWin: row 0 of 12 numbers as 4×3, gain of 2 and bias of 3"},
		{"bias", w.c, 4, 3, 0, w.gain, w.bias[:2], "symmetry: CanWin: row 0 of 12 numbers as 4×3, gain of 3 and bias of 2"},
		{"NaN", nan, 4, 3, 0, w.gain, w.bias, "symmetry: CanWin: number 5 of a slice of 12 is NaN"},
		{"−Inf", w.c, 4, 3, 0, inf, w.bias, "symmetry: CanWin: number 1 of a slice of 3 is -Inf"},
	} {
		testutil.MustPanicWith(t, c.name, c.msg, func() { CanWin(c.c, c.v, c.d, c.i, c.gain, c.bias) })
	}
}
