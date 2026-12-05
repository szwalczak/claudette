package symmetry

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"tolk/internal/dataset"
	"tolk/internal/gpt"
	"tolk/internal/optim"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// The tests of step 4 of tasks/12c-symmetry.md where the answer is known:
// Ratio, PairRatios and Kurtosis by hand, their nulls by Monte Carlo, the
// init of S, and a short SGD run of a small GPT, whose law no rotation of a
// head changes. The tolerances are those that step 4's Results fixed before
// the tests ran.

// gramKinds names the four Gram matrices of a head, in grams' order.
var gramKinds = [4]string{"S_V", "R_O", "S_Q", "S_K"}

// grams returns the four Gram matrices of each of hs, by kind: the values'
// S = XᵀX and R = Y·Yᵀ, then the scores'.
func grams(hs []Head) (g [4][][]float64) {
	for _, h := range hs {
		sv, ro := h.Values.Gram()
		sq, sk := h.Scores.Gram()
		for i, m := range [][]float64{sv, ro, sq, sk} {
			g[i] = append(g[i], m)
		}
	}
	return g
}

// verdict is a kind's mean ρ over its heads against the null. Under a law of
// the heads that the product of their O(k)s keeps, each head's ρ is a draw of
// its own null, which RatioNull.Of gives, and the draws are independent given
// what the rotations do not change; so ρ̄ has mean 1 and variance
// Σ_h Var_h/n², and z = (ρ̄ − 1)/se.
type verdict struct {
	mean, se, z float64
	n           int
}

// against returns the verdict of the ρs of ms, each weighed by null.
func against(null *RatioNull, ms [][]float64) verdict {
	var v verdict
	var variance float64
	for _, m := range ms {
		v.mean += Ratio(m, null.K)
		vh, _ := moments(null.Of(m))
		variance += vh
	}
	v.n = len(ms)
	v.mean /= float64(v.n)
	v.se = math.Sqrt(variance) / float64(v.n)
	v.z = (v.mean - 1) / v.se
	return v
}

// pairsAgainst is against for PairRatios under RoPE's torus, whose null has
// variance 1/2 a pair exactly: z of the mean over every pair of ms.
func pairsAgainst(ms [][]float64, k int) verdict {
	var v verdict
	for _, m := range ms {
		for _, r := range PairRatios(m, k) {
			v.mean += r
			v.n++
		}
	}
	v.mean /= float64(v.n)
	v.se = math.Sqrt(0.5 / float64(v.n))
	v.z = (v.mean - 1) / v.se
	return v
}

// turned returns Qᵀ·s·Q, made symmetric to the bit.
func turned(s, q []float64, k int) []float64 {
	return sym(mul(transpose(q, k, k), mul(s, q, k, k, k), k, k, k), k)
}

// wishart returns XᵀX for X n×k of iid N(0, 1) draws from rng.
func wishart(rng *tensor.RNG, n, k int) []float64 {
	return gram(transpose(gaussian(rng, n*k, 1), n, k), k, n)
}

// TestRatioByHand: Ratio's closed forms. A diagonal s gives (k+2)/2 to the
// bit and a constant diagonal 0; at k = 2 the closed form 2h²/(h² + c²),
// which is PairRatios'; c·I and k = 1 give NaN; scaling, a shift by c·I and a
// signed permutation keep ρ within 10⁻¹²; every ρ of 200 Wishart matrices lies
// in [0, (k+2)/2].
func TestRatioByHand(t *testing.T) {
	rng := tensor.NewRNG(1)
	for _, k := range []int{2, 8, 32} {
		d := make([]float64, k*k)
		for j := range k {
			d[j*k+j] = rng.Normal()
		}
		if got, want := Ratio(d, k), float64(k+2)/2; got != want {
			t.Errorf("k = %d: Ratio of a diagonal = %v, want (k+2)/2 = %v", k, got, want)
		}
		c := wishart(rng, 3*k, k)
		for j := range k {
			c[j*k+j] = 2.5
		}
		if got := Ratio(c, k); got != 0 {
			t.Errorf("k = %d: Ratio of a constant diagonal = %v, want 0", k, got)
		}
	}
	two := []float64{3, 0.7, 0.7, 1.4}
	h, c := (3-1.4)/2, 0.7
	if got, want := Ratio(two, 2), 2*h*h/(h*h+c*c); !(math.Abs(got-want) <= 1e-15) {
		t.Errorf("Ratio at k = 2 = %v, want 2h²/(h² + c²) = %v", got, want)
	}
	if got, want := Ratio(two, 2), PairRatios(two, 2)[0]; !(math.Abs(got-want) <= 1e-15) {
		t.Errorf("Ratio at k = 2 = %v, PairRatios %v: want the same", got, want)
	}
	for _, s := range []struct {
		m []float64
		k int
	}{{[]float64{2, 0, 0, 2}, 2}, {[]float64{0, 0, 0, 0}, 2}, {[]float64{5}, 1}} {
		if got := Ratio(s.m, s.k); !math.IsNaN(got) {
			t.Errorf("Ratio(%v) = %v, want NaN", s.m, got)
		}
	}
	const k = 8
	s := wishart(rng, 20, k)
	r := Ratio(s, k)
	p := make([]float64, k*k) // a signed permutation: j ↦ (3j + 1) mod k, signs alternating
	for j := range k {
		p[((3*j+1)%k)*k+j] = float64(1 - 2*(j%2))
	}
	shift := append([]float64(nil), s...)
	for j := range k {
		shift[j*k+j] += 7
	}
	for _, v := range []struct {
		name string
		m    []float64
	}{{"3s", scaled(s, 3)}, {"s + 7I", shift}, {"PᵀsP", turned(s, p, k)}} {
		if got := Ratio(v.m, k); !(math.Abs(got-r) <= 1e-12) {
			t.Errorf("Ratio(%s) = %v, want Ratio(s) = %v", v.name, got, r)
		}
	}
	for range 200 {
		if got := Ratio(wishart(rng, 2*k, k), k); !(got >= 0 && got <= float64(k+2)/2) {
			t.Errorf("Ratio of a Wishart matrix = %v, want within [0, %v]", got, float64(k+2)/2)
		}
	}
	testutil.MustPanicWith(t, "Ratio at k = 0", "symmetry: Ratio:", func() { Ratio(nil, 0) })
	testutil.MustPanicWith(t, "Ratio of 3 numbers at k = 2", "symmetry: Ratio:", func() { Ratio([]float64{1, 2, 3}, 2) })
}

// TestPairRatiosByHand: PairRatios' closed forms. A diagonal block gives 2 to
// the bit and a block of constant diagonal 0; the entries off the blocks are
// not read; a block turned by α through a uniform grid of 16 angles of [0, π)
// gives mean 1 and mean square 3/2 within 10⁻¹² (the torus's null: variance
// 1/2); a multiple of I gives NaN.
func TestPairRatiosByHand(t *testing.T) {
	const k = 4
	s := []float64{
		3, 0, 0.4, -1,
		0, 1, 2, 0.5,
		0.4, 2, 2, 0.3,
		-1, 0.5, 0.3, 2,
	}
	got := PairRatios(s, k)
	if got[0] != 2 || got[1] != 0 {
		t.Errorf("PairRatios = %v, want [2 0]: a diagonal block, then one of constant diagonal", got)
	}
	off := append([]float64(nil), s...)
	off[2], off[8], off[7], off[13] = 9, 9, -4, -4
	if again := PairRatios(off, k); again[0] != got[0] || again[1] != got[1] {
		t.Errorf("PairRatios with other entries off the blocks = %v, want %v", again, got)
	}
	if got := PairRatios([]float64{3, 0.25, 0.75, 1}, 2)[0]; !(math.Abs(got-1.6) <= 1e-15) {
		t.Errorf("PairRatios of [[3, 0.25], [0.75, 1]] = %v, want 2h²/(h² + c²) = 1.6 at h = 1, c = 0.5", got)
	}
	block := []float64{3, 0.7, 0.7, 1.4}
	var m1, m2 float64
	const n = 16
	for i := range n {
		a := math.Pi * float64(i) / n
		q := []float64{math.Cos(a), -math.Sin(a), math.Sin(a), math.Cos(a)}
		r := PairRatios(turned(block, q, 2), 2)[0]
		m1, m2 = m1+r/n, m2+r*r/n
	}
	if !(math.Abs(m1-1) <= 1e-12) || !(math.Abs(m2-1.5) <= 1e-12) {
		t.Errorf("a block turned through [0, π): mean ρ %v and mean ρ² %v, want 1 and 3/2", m1, m2)
	}
	if got := PairRatios([]float64{2, 0, 0, 2}, 2); !math.IsNaN(got[0]) {
		t.Errorf("PairRatios of 2I = %v, want NaN", got)
	}
	testutil.MustPanicWith(t, "PairRatios at k = 3", "symmetry: PairRatios:", func() { PairRatios(make([]float64, 9), 3) })
	testutil.MustPanicWith(t, "PairRatios at k = 0", "symmetry: PairRatios:", func() { PairRatios(nil, 0) })
	testutil.MustPanicWith(t, "PairRatios of 5 numbers at k = 2", "symmetry: PairRatios:", func() { PairRatios(make([]float64, 5), 2) })
}

// TestRatioNull: derivation 6's E ρ = 1, three ways, and Of's use of the
// eigenvalues alone. (a) ρ of 4,000 Wishart
// matrices drawn afresh: mean 1 within 5 standard errors, at k = 8 and 32.
// (b) RatioNull.Of of a Wishart matrix, a planted spectrum and a rank-one
// matrix: mean 1 within 5 standard errors. (c) Of against ρ(Qᵀ·s·Q) of 4,000
// rotations Q drawn afresh, turned in full: the means within 5 standard
// errors of their difference, and the variances' log ratio within 5 of its
// standard error √((κ₁ − 1)/n + (κ₂ − 1)/n), κ each sample's kurtosis. (d)
// Of of the planted spectrum turned by a Haar rotation: the draws of the
// unturned one, each within 10⁻⁹, since Of reads s only through its
// eigenvalues, which Eigen sorts.
func TestRatioNull(t *testing.T) {
	rng := tensor.NewRNG(2)
	for _, k := range []int{8, 32} {
		var rhos []float64
		for range 4000 {
			rhos = append(rhos, Ratio(wishart(rng, 3*k, k), k))
		}
		mr, ser := meanSE(rhos)
		if !(math.Abs(mr-1) <= 5*ser) {
			t.Errorf("k = %d: mean ρ of fresh Wishart matrices %.4f ± %.4f, want 1", k, mr, ser)
		}
		null := NewRatioNull(rng, k, 4000)
		planted := make([]float64, k*k)
		for j := range k {
			planted[j*k+j] = float64(j * j)
		}
		v := gaussian(rng, k, 1)
		for _, s := range []struct {
			name string
			m    []float64
		}{{"Wishart", wishart(rng, 3*k, k)}, {"planted", turned(planted, Haar(rng, k), k)}, {"rank one", mul(v, v, k, 1, k)}} {
			if m, se := meanSE(null.Of(s.m)); !(math.Abs(m-1) <= 5*se) {
				t.Errorf("k = %d, %s: mean of Of %.4f ± %.4f, want 1", k, s.name, m, se)
			}
		}
		of := null.Of(planted)
		var fresh []float64
		for range 4000 {
			fresh = append(fresh, Ratio(turned(planted, Haar(rng, k), k), k))
		}
		m1, se1 := meanSE(of)
		m2, se2 := meanSE(fresh)
		if !(math.Abs(m1-m2) <= 5*math.Hypot(se1, se2)) {
			t.Errorf("k = %d: mean of Of %.4f ± %.4f, of rotations in full %.4f ± %.4f", k, m1, se1, m2, se2)
		}
		v1, k1 := moments(of)
		v2, k2 := moments(fresh)
		lim := 5 * math.Sqrt((k1-1)/float64(len(of))+(k2-1)/float64(len(fresh)))
		if !(math.Abs(math.Log(v1/v2)) <= lim) {
			t.Errorf("k = %d: variance of Of %.4g, of rotations in full %.4g: log ratio %.3f, want within %.3f", k, v1, v2, math.Log(v1/v2), lim)
		}
		sp := turned(planted, Haar(rng, k), k)
		for i, r := range null.Of(sp) {
			if !(math.Abs(r-of[i]) <= 1e-9) {
				t.Errorf("k = %d: draw %d of Of of the planted spectrum turned %v, unturned %v", k, i, r, of[i])
				break
			}
		}
		t.Logf("k = %2d: fresh Wishart ρ %.4f; a planted spectrum's null: Of %.4f (sd %.3f), in full %.4f (sd %.3f)", k, mr, m1, math.Sqrt(v1), m2, math.Sqrt(v2))
	}
	testutil.MustPanicWith(t, "NewRatioNull at k = 0", "symmetry: NewRatioNull:", func() { NewRatioNull(rng, 0, 10) })
	testutil.MustPanicWith(t, "NewRatioNull of one draw", "symmetry: NewRatioNull:", func() { NewRatioNull(rng, 2, 1) })
	testutil.MustPanicWith(t, "Of of 5 numbers at K = 2", "symmetry: RatioNull.Of:", func() { NewRatioNull(rng, 2, 2).Of(make([]float64, 5)) })
}

// moments returns the variance of x, over n − 1, and its kurtosis
// m₄/m₂² (3 for a Gaussian).
func moments(x []float64) (variance, kurt float64) {
	m, _ := meanSE(x)
	var m2, m4 float64
	for _, v := range x {
		d := (v - m) * (v - m)
		m2, m4 = m2+d, m4+d*d
	}
	n := float64(len(x))
	return m2 / (n - 1), n * m4 / (m2 * m2)
}

// TestKurtosisByHand: Kurtosis's closed forms and its exact null. A row of
// one coordinate gives k − 3 and a row of ±1 gives −2, both to the bit, and
// the two with a row of 0 their mean, (k − 5)/2: rows of 0 are skipped, and
// only rows of 0 give NaN; 20,000 Gaussian rows, and a
// spiky row turned by 4,000 rotations drawn afresh, give KurtosisNull,
// −6/(k+2), within 5 standard errors, at k = 8 and 32.
func TestKurtosisByHand(t *testing.T) {
	rng := tensor.NewRNG(3)
	for _, k := range []int{1, 8, 32} {
		one, signs := make([]float64, 2*k), make([]float64, k)
		one[k/2] = -4.5
		for i := range signs {
			signs[i] = float64(1 - 2*(i%3%2))
		}
		if got, want := Kurtosis(one, k), float64(k-3); got != want {
			t.Errorf("k = %d: Kurtosis of one coordinate and a row of 0 = %v, want k − 3 = %v", k, got, want)
		}
		if got := Kurtosis(signs, k); got != -2 {
			t.Errorf("k = %d: Kurtosis of a row of ±1 = %v, want −2", k, got)
		}
		mixed := append(append(one[:k:k], signs...), make([]float64, k)...)
		if got, want := Kurtosis(mixed, k), float64(k-5)/2; got != want {
			t.Errorf("k = %d: Kurtosis of one coordinate, a row of ±1 and a row of 0 = %v, want (k − 3 − 2)/2 = %v", k, got, want)
		}
		if got := Kurtosis(make([]float64, 3*k), k); !math.IsNaN(got) {
			t.Errorf("k = %d: Kurtosis of rows of 0 = %v, want NaN", k, got)
		}
	}
	for _, k := range []int{8, 32} {
		want := KurtosisNull(k)
		if want != -6/float64(k+2) {
			t.Errorf("KurtosisNull(%d) = %v, want −6/(k+2)", k, want)
		}
		var gauss, spiky []float64
		for range 20000 {
			gauss = append(gauss, Kurtosis(gaussian(rng, k, 1), k))
		}
		spike := make([]float64, k)
		spike[0], spike[1], spike[k-1] = 5, -1, 0.5
		for range 4000 {
			spiky = append(spiky, Kurtosis(mul(spike, Haar(rng, k), 1, k, k), k))
		}
		for _, s := range []struct {
			name string
			x    []float64
		}{{"Gaussian rows", gauss}, {"a spiky row turned", spiky}} {
			if m, se := meanSE(s.x); !(math.Abs(m-want) <= 5*se) {
				t.Errorf("k = %d, %s: mean κ %.4f ± %.4f, want −6/(k+2) = %.4f", k, s.name, m, se, want)
			}
		}
	}
	testutil.MustPanicWith(t, "Kurtosis at k = 0", "symmetry: Kurtosis:", func() { Kurtosis(nil, 0) })
	testutil.MustPanicWith(t, "Kurtosis of 5 numbers at k = 2", "symmetry: Kurtosis:", func() { Kurtosis(make([]float64, 5), 2) })
}

// TestValueKurtosis: ValueKurtosis sees the model's own activations, on the
// four layouts of the small GPT and two windows of 8 and 5 ids. The stream it
// reads at block l ≥ 1 is, to the bit, what gpt.Model.Inspect gives after
// block l − 1 of the same window, and the embedding it builds is block 0's
// input; its value coordinates, from the float64 pair, give the kurtosis of
// the float32 columns that the block's own Proj computes, within 10⁻⁴; a
// signed permutation of the last head's values (Act, Put) keeps every head's
// kurtosis within 10⁻¹² and the stream's to the bit: that head's coordinates
// are permuted and signed exactly, and nothing measured comes after it. It
// panics on no windows, an empty window, one longer than T, an id ≥ V and a
// model with LoRA.
func TestValueKurtosis(t *testing.T) {
	for _, c := range models {
		t.Run(fmt.Sprintf("%v,%v", c.Untied, c.Pos), func(t *testing.T) {
			m := newModel(c, 1)
			ids := randomIDs(20, c.V, 2)
			windows := [][]uint16{ids[:c.T], ids[10:15]}
			heads, stream := ValueKurtosis(m, windows)
			want, wantStream := byProj(t, m, windows)
			for i := range heads {
				if !(math.Abs(heads[i]-want[i]) <= 1e-4) {
					t.Errorf("head %d: ValueKurtosis %.8f, from Proj's float32 columns %.8f", i, heads[i], want[i])
				}
			}
			for l := range stream {
				if stream[l] != wantStream[l] {
					t.Errorf("block %d: the stream's kurtosis %v, by hand %v", l, stream[l], wantStream[l])
				}
			}
			hs := Heads(m)
			h := &hs[len(hs)-1]
			k := h.Values.K
			p := make([]float64, k*k)
			for j := range k {
				p[((5*j+2)%k)*k+j] = float64(1 - 2*(j%3%2))
			}
			h.Values.Act(p, transpose(p, k, k))
			h.Put(m)
			heads2, stream2 := ValueKurtosis(m, windows)
			for i := range heads {
				if !(math.Abs(heads2[i]-heads[i]) <= 1e-12) {
					t.Errorf("head %d after a signed permutation of the last head's values: %.15f, before %.15f", i, heads2[i], heads[i])
				}
			}
			for l := range stream {
				if stream2[l] != stream[l] {
					t.Errorf("block %d after a signed permutation: the stream's kurtosis %v, before %v", l, stream2[l], stream[l])
				}
			}
			testutil.MustPanicWith(t, "no windows", "symmetry: ValueKurtosis:", func() { ValueKurtosis(m, nil) })
			testutil.MustPanicWith(t, "an empty window", "symmetry: ValueKurtosis:", func() { ValueKurtosis(m, [][]uint16{{}}) })
			testutil.MustPanicWith(t, "a window longer than T", "symmetry: ValueKurtosis:", func() { ValueKurtosis(m, [][]uint16{ids[:c.T+1]}) })
			testutil.MustPanicWith(t, "an id ≥ V", "symmetry: ValueKurtosis:", func() { ValueKurtosis(m, [][]uint16{{1, uint16(c.V)}}) })
		})
	}
	testutil.MustPanicWith(t, "a model with LoRA", "symmetry: Heads:", func() {
		ValueKurtosis(newModel(config(false, "", 4), 1), [][]uint16{{1, 2}})
	})
}

// TestValueKurtosisWorkers: ValueKurtosis gives the same bits at any number
// of workers as on the serial loops, on the four layouts of the small GPT.
func TestValueKurtosisWorkers(t *testing.T) {
	for _, c := range models {
		t.Run(fmt.Sprintf("%v,%v", c.Untied, c.Pos), func(t *testing.T) {
			ids := randomIDs(20, c.V, 2)
			testutil.SameAtWorkers(t, func() []float64 {
				heads, stream := ValueKurtosis(newModel(c, 1), [][]uint16{ids[:c.T], ids[10:15]})
				return append(heads, stream...)
			})
		})
	}
}

// byProj is TestValueKurtosis's reference: each window alone, its stream at
// block 0 from the embedding by hand, checked for a window of T ids against
// Inspect's after the blocks before it (Inspect takes windows of T only), and
// each head's value coordinates as the columns of the block's own Proj, in
// float32.
func byProj(t *testing.T, m *gpt.Model, windows [][]uint16) (heads, stream []float64) {
	t.Helper()
	c := m.Config
	d, dh := c.D, c.D/c.Heads
	heads, stream = make([]float64, len(m.Blocks)*c.Heads), make([]float64, len(m.Blocks))
	var rows float64
	for _, w := range windows {
		n := len(w)
		var trace []gpt.Trace
		if n == c.T {
			_, trace = m.Inspect(append(append([]uint16(nil), w...), 0), []int{n})
		}
		ids, pos := make([]int, n), make([]int, n)
		for j, id := range w {
			ids[j], pos[j] = int(id), j
		}
		x := tensor.CopyInto(nil, m.Tok.Forward(ids, 1))
		if m.Pos != nil {
			x = tensor.Add(x, m.Pos.Forward(pos, 1))
		}
		for l, b := range m.Blocks {
			if l > 0 && trace != nil && !testutil.SameBits(x.Data, trace[l-1].Stream.Data) {
				t.Fatalf("block %d: the stream by hand is not Inspect's", l)
			}
			for r := range n {
				k, _ := kurtosis(x.Data[r*d : (r+1)*d])
				stream[l] += k
			}
			z := b.Attn.Proj.Forward(b.LN1.Forward(x, true))
			for h := range c.Heads {
				for r := range n {
					k, _ := kurtosis(z.Data[r*3*d+2*d+h*dh : r*3*d+2*d+(h+1)*dh])
					heads[l*c.Heads+h] += k
				}
			}
			x = tensor.CopyInto(nil, b.Forward(x, n, nil))
		}
		rows += float64(n)
	}
	for i := range heads {
		heads[i] /= rows
	}
	for l := range stream {
		stream[l] /= rows
	}
	return heads, stream
}

// sInit returns phase 8's S at its init from seed: recipe.New's first draw
// from tensor.NewRNG(seed), as for base10, seed2 and seed3 (D7).
func sInit(seed uint64) *gpt.Model {
	return gpt.New(gpt.Config{V: 4096, T: 256, D: 128, Heads: 4, L: 4}, tensor.NewRNG(seed))
}

// TestRatioInit (step 4's first known answer): S at its init, seeds 1–3, 48
// heads: for each of the four Gram matrices, and for all four pooled, the
// mean ρ within 4 standard errors of 1. Its iid entries make the law of each
// pair rotation-invariant, and the bias rows are 0.
func TestRatioInit(t *testing.T) {
	null := NewRatioNull(tensor.NewRNG(4), 32, 1000)
	var all [4][][]float64
	for seed := uint64(1); seed <= 3; seed++ {
		g := grams(Heads(sInit(seed)))
		for i := range g {
			all[i] = append(all[i], g[i]...)
		}
	}
	var pooled [][]float64
	for i, ms := range all {
		v := against(null, ms)
		t.Logf("%s: mean ρ %.4f ± %.4f over %d heads (z = %+.2f)", gramKinds[i], v.mean, v.se, v.n, v.z)
		if !(math.Abs(v.z) <= 4) {
			t.Errorf("%s at the init: mean ρ %.4f ± %.4f, want 1 within 4 standard errors", gramKinds[i], v.mean, v.se)
		}
		pooled = append(pooled, ms...)
	}
	v := against(null, pooled)
	t.Logf("pooled: mean ρ %.4f ± %.4f over %d matrices (z = %+.2f)", v.mean, v.se, v.n, v.z)
	if !(math.Abs(v.z) <= 4) {
		t.Errorf("pooled at the init: mean ρ %.4f ± %.4f, want 1 within 4 standard errors", v.mean, v.se)
	}
}

// copyText returns n ids in [0, v) from seed, each a copy of the id lag
// places before with probability 3/4 and a fresh draw otherwise: a text whose
// next id attention can find.
func copyText(n, v, lag int, seed uint64) []uint16 {
	rng := tensor.NewRNG(seed)
	ids := make([]uint16, n)
	for i := range ids {
		if i >= lag && rng.Float64() < 0.75 {
			ids[i] = ids[i-lag]
		} else {
			ids[i] = uint16(rng.IntN(v))
		}
	}
	return ids
}

// TestRatioSGD (step 4's last known answer): the small GPT, tied, with the
// table of positions and with RoPE, 6 seeds of 300 steps each on copyText,
// two windows a step drawn from seed 50 + s. SGD at 0.08 with momentum 0.9
// and L2 10⁻³ commutes with every rotation of a head, so the law of the heads
// stays the init's: the mean ρ of each Gram matrix over the 48 heads lies
// within 4 standard errors of 1, and with RoPE so does the scores' mean ρ_l
// over the torus's pairs. The runs must move: the median ‖S_T − S_0‖/‖S_0‖
// of each kind at least 0.3. AdamW from the same inits and windows, at 10⁻²
// with λ = 0.1, is measured beside them, not tested: an experiment, skipped
// under -short.
func TestRatioSGD(t *testing.T) {
	null := NewRatioNull(tensor.NewRNG(5), 8, 1000)
	for _, c := range []gpt.Config{config(false, "", 0), config(false, gpt.PosRoPE, 0)} {
		for _, opt := range []string{"sgd", "adamw"} {
			t.Run(fmt.Sprintf("%v,%s", c.Pos, opt), func(t *testing.T) {
				if opt != "sgd" {
					testutil.Experiment(t)
				}
				var start, end [4][][]float64
				for seed := uint64(1); seed <= 6; seed++ {
					m := newModel(c, seed)
					g0 := grams(Heads(m))
					ids := copyText(400*c.T, c.V, 3, seed)
					var o optim.Optimizer
					rate := float32(0.08)
					if opt == "sgd" {
						o = optim.NewSGD(m.Params(), 0.9, 1e-3)
					} else {
						o, rate = optim.NewAdamW(m.Params(), 0.9, 0.95, 0.1), 1e-2
					}
					rng := tensor.NewRNG(50 + seed)
					for range 300 {
						m.ZeroGrad()
						m.LossGrad(ids, []int{c.T + rng.IntN(398*c.T), c.T + rng.IntN(398*c.T)})
						o.Step(rate)
					}
					g := grams(Heads(m))
					for i := range g {
						start[i], end[i] = append(start[i], g0[i]...), append(end[i], g[i]...)
					}
				}
				for i, ms := range end {
					var moved []float64
					for j, m := range ms {
						moved = append(moved, norm(minus(m, start[i][j]))/norm(start[i][j]))
					}
					_, med, _ := quantiles(moved)
					v := against(null, ms)
					line := fmt.Sprintf("%-6s %s: mean ρ %.3f ± %.3f over %d heads (z = %+.2f); moved %.2f at the median", opt, gramKinds[i], v.mean, v.se, v.n, v.z, med)
					if c.Pos == gpt.PosRoPE && i >= 2 {
						p := pairsAgainst(ms, null.K)
						line += fmt.Sprintf("; the torus's mean ρ_l %.3f ± %.3f over %d pairs (z = %+.2f)", p.mean, p.se, p.n, p.z)
						v = p
					}
					t.Log(line)
					if opt != "sgd" {
						continue
					}
					if !(med >= 0.3) {
						t.Errorf("%s: moved %.3f at the median, want at least 0.3", gramKinds[i], med)
					}
					if !(math.Abs(v.z) <= 4) {
						t.Errorf("%s under SGD: mean ρ %.4f ± %.4f, want 1 within 4 standard errors", gramKinds[i], v.mean, v.se)
					}
				}
			})
		}
	}
}

// TestValWindows: windows of runs of lengths 5, 3, 10, 2, 7 and 4 (with gaps
// between them), cut at t = 4, so 4, 3, 4, 2, 4 and 4 ids, 21 in all. For
// 7 rows the stride is 3: runs 0 and 3, then the runs end at 6 ids. For 5
// rows it is 4: runs 0 and 4, stopping at 8 ids, past 5. For 11 rows it is
// 1, where a total of 22 would give 2: runs 0, 1 and 2, stopping at 11 ids.
// For 100 rows it is 1 (21/100 = 0): every run, all 21 ids. Each window is a slice of ids
// itself, the first min(len, t) ids of its run.
func TestValWindows(t *testing.T) {
	var runs []dataset.Range
	lo := 0
	for _, n := range []int{5, 3, 10, 2, 7, 4} {
		runs = append(runs, dataset.Range{Lo: lo, Hi: lo + n})
		lo += n + 1
	}
	ids := make([]uint16, lo)
	for i := range ids {
		ids[i] = uint16(i)
	}
	for _, tt := range []struct {
		rows int
		want []int // the runs taken
	}{{7, []int{0, 3}}, {5, []int{0, 4}}, {11, []int{0, 1, 2}}, {100, []int{0, 1, 2, 3, 4, 5}}} {
		ws := ValWindows(ids, runs, 4, tt.rows)
		if len(ws) != len(tt.want) {
			t.Fatalf("%d rows: %d windows, want runs %v", tt.rows, len(ws), tt.want)
		}
		for i, r := range tt.want {
			lo, n := runs[r].Lo, min(runs[r].Hi-runs[r].Lo, 4)
			if !slices.Equal(ws[i], ids[lo:lo+n]) || &ws[i][0] != &ids[lo] {
				t.Errorf("%d rows: window %d is %v, want run %d's first %d ids, a slice of ids", tt.rows, i, ws[i], r, n)
			}
		}
	}
}
