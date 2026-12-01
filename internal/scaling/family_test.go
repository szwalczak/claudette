package scaling

import (
	"fmt"
	"math"
	"strings"
	"testing"

	"tolk/internal/gpt"
	"tolk/internal/nn"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// products counts the FLOPs of a token's forward pass through m from the
// shapes of its layers, two for each multiply-add: each matrix of a block
// and the head, 2·rows·cols, and in each head of attention a row of Q
// against T keys and a row of A against T values, 2·T·d_h each, d_h being
// Proj's width over 3 heads.
func products(m *gpt.Model) int64 {
	var n int64
	matrix := func(p *nn.Param) { n += 2 * int64(p.W.Shape[0]) * int64(p.W.Shape[1]) }
	t := int64(m.Config.T)
	for _, b := range m.Blocks {
		for _, l := range []*nn.Linear{b.Attn.Proj, b.Attn.Out, b.Fc1, b.Fc2} {
			matrix(l.W)
		}
		heads := int64(b.Attn.Heads)
		dh := int64(b.Attn.Out.W.W.Shape[0]) / heads
		n += heads * (2*t*dh + 2*t*dh) // Q·Kᵀ and A·V of each head of queries
	}
	matrix(m.Head)
	return n
}

// blockParams returns the parameters of m's blocks, all of N but the
// embeddings and the last LayerNorm: N in Kaplan's count.
func blockParams(m *gpt.Model) int {
	var n int
	for _, b := range m.Blocks {
		for _, p := range b.Params() {
			n += len(p.W.Data)
		}
	}
	return n
}

// TestForward: Forward's count.
//   - At S it is phase 8's 3,145,728 FLOPs a token, and at the wider M of
//     phase 8 the 9,437,184 of D1's table (Reference values).
//   - With SwiGLU, each block's MLP costs 6dh in place of 16d²: 16,384 a
//     token fewer at S, and 32,768 more at the wider M, where h = 688 is
//     above 8d/3 (derivation 4). RMSNorm and RoPE change no product, so all
//     three cost SwiGLU's.
//   - With G < H heads of keys and values, Proj costs 2·d·(d + 2·G·d_h) in
//     place of 6d², and attention's products what they cost before
//     (derivation 8 of tasks/11-modern.md): 196,608 a token fewer at S's
//     G = 1, and 131,072 at G = 2.
//   - On models of several shapes, an untied head and dropout among them, it
//     is the sum of every product of a pass, counted from the shapes of the
//     layers that gpt.New builds (products).
func TestForward(t *testing.T) {
	for _, tt := range []struct {
		name string
		c    gpt.Config
		want int64 // 0: not known in advance
	}{
		{"S", gpt.Config{V: 4096, T: 256, D: 128, Heads: 4, L: 4}, 3_145_728},
		{"wider M", gpt.Config{V: 4096, T: 256, D: 256, Heads: 8, L: 4}, 9_437_184},
		{"deeper M", gpt.Config{V: 4096, T: 256, D: 192, Heads: 6, L: 6}, 8_060_928},
		{"small, untied", gpt.Config{V: 7, T: 5, D: 6, Heads: 3, L: 3, Untied: true}, 0},
		{"S with SwiGLU", gpt.Config{V: 4096, T: 256, D: 128, Heads: 4, L: 4, Act: "swiglu"}, 3_145_728 - 16_384},
		{"wider M with SwiGLU", gpt.Config{V: 4096, T: 256, D: 256, Heads: 8, L: 4, Act: "swiglu"}, 9_437_184 + 32_768},
		{"S with RMSNorm", gpt.Config{V: 4096, T: 256, D: 128, Heads: 4, L: 4, Norm: "rms"}, 3_145_728},
		{"S with RoPE", gpt.Config{V: 4096, T: 256, D: 128, Heads: 4, L: 4, Pos: "rope"}, 3_145_728},
		{"S with all three", gpt.Config{V: 4096, T: 256, D: 128, Heads: 4, L: 4, Norm: "rms", Act: "swiglu", Pos: "rope"}, 3_145_728 - 16_384},
		{"small with SwiGLU, untied", gpt.Config{V: 7, T: 5, D: 6, Heads: 3, L: 3, Untied: true, Act: "swiglu"}, 0},
		{"one of everything", gpt.Config{V: 1, T: 1, D: 1, Heads: 1, L: 1, Dropout: 0.5}, 0},
		// Proj's 2·d·(d + 2k) a block: 49,152 fewer at S's G = 1, 32,768 at G = 2
		{"S with one head of keys and values", gpt.Config{V: 4096, T: 256, D: 128, Heads: 4, L: 4, KVHeads: 1}, 3_145_728 - 4*49_152},
		{"S with two", gpt.Config{V: 4096, T: 256, D: 128, Heads: 4, L: 4, KVHeads: 2}, 3_145_728 - 4*32_768},
		{"small with SwiGLU, RoPE and grouped queries", gpt.Config{V: 7, T: 5, D: 12, Heads: 6, L: 2, Act: "swiglu", Pos: "rope", KVHeads: 3}, 0},
	} {
		got := Forward(tt.c)
		if tt.want != 0 && got != tt.want {
			t.Errorf("%s: Forward = %d, want %d", tt.name, got, tt.want)
		}
		if n := products(gpt.New(tt.c, tensor.NewRNG(1))); got != n {
			t.Errorf("%s: Forward = %d, want %d counted from the layers", tt.name, got, n)
		}
	}
}

// TestFamily: the family of D10, k = 2 to 8.
//   - Family(k) is a GPT that gpt.New builds, with heads of 32, and
//     Family(4) has S's shape, s27's.
//   - FamilySize(k) gives, to the bit, the parameters that gpt.New draws for
//     Family(k), whole (and its NumParams) and in its blocks, and
//     Forward(Family(k)), and these are the Reference values' table of the
//     family.
//   - Between two integers, FamilySize is derivation 6's three polynomials
//     in k, at k of a few bits, where every step is exact.
//   - Family(0) panics.
func TestFamily(t *testing.T) {
	table := []struct {
		k              int
		n, nonEmb, fwd float64
	}{
		{2, 378_624, 99_968, 851_968},
		{3, 753_504, 335_520, 1_744_896},
		{4, 1_350_400, 793_088, 3_145_728},
		{5, 2_243_040, 1_546_400, 5_201_920},
		{6, 3_505_152, 2_669_184, 8_060_928},
		{7, 5_210_464, 4_235_168, 11_870_208},
		{8, 7_432_704, 6_318_080, 16_777_216},
	}
	for _, tt := range table {
		c := Family(tt.k)
		if err := c.Check(); err != nil || c.D/c.Heads != 32 {
			t.Errorf("Family(%d) = %+v: Check %v, d_h = %d, want nil and 32", tt.k, c, err, c.D/c.Heads)
			continue
		}
		m := gpt.New(c, tensor.NewRNG(1))
		var whole int
		for _, p := range m.Params() {
			whole += len(p.W.Data)
		}
		blocks := blockParams(m)
		n, nonEmb, fwd := FamilySize(float64(tt.k))
		if n != float64(whole) || n != float64(m.NumParams()) || nonEmb != float64(blocks) || fwd != float64(Forward(c)) {
			t.Errorf("FamilySize(%d) = %v, %v, %v; gpt.New draws %d (NumParams %d), %d in its blocks, and Forward = %d",
				tt.k, n, nonEmb, fwd, whole, m.NumParams(), blocks, Forward(c))
		}
		if n != tt.n || nonEmb != tt.nonEmb || fwd != tt.fwd {
			t.Errorf("FamilySize(%d) = %v, %v, %v, want the table's %v, %v, %v", tt.k, n, nonEmb, fwd, tt.n, tt.nonEmb, tt.fwd)
		}
	}
	r := s27()
	if s := (gpt.Config{V: r.Vocab, T: r.Context, D: r.Emb, Heads: r.Heads, L: r.Layers}); Family(4) != s {
		t.Errorf("Family(4) = %+v, want S's %+v", Family(4), s)
	}
	for _, k := range []float64{0.5, 3.25, 4.5, 7.75} {
		n, nonEmb, fwd := FamilySize(k)
		k2, k3 := k*k, k*k*k
		if want := 12288*k3 + 416*k2 + 139328*k; n != want {
			t.Errorf("FamilySize(%v): n = %v, want %v", k, n, want)
		}
		if want := 12288*k3 + 416*k2; nonEmb != want {
			t.Errorf("FamilySize(%v): nonEmb = %v, want %v", k, nonEmb, want)
		}
		if want := 24576*k3 + 32768*k2 + 262144*k; fwd != want {
			t.Errorf("FamilySize(%v): fwd = %v, want %v", k, fwd, want)
		}
	}
	testutil.MustPanicWith(t, "Family(0)", "scaling: Family(0)", func() { Family(0) })
}

// TestTokens: a budget's tokens, D = C/(3·fwd(k)), at S's 3,145,728 FLOPs a
// token and at a k between two sizes, where fwd is derivation 6's
// polynomial.
func TestTokens(t *testing.T) {
	if got, want := Tokens(1e14, 4), 1e14/(3*3_145_728.0); got != want {
		t.Errorf("Tokens(1e14, 4) = %v, want %v", got, want)
	}
	k := 4.5
	if got, want := Tokens(3e14, k), 3e14/(3*(24576*k*k*k+32768*k*k+262144*k)); got != want {
		t.Errorf("Tokens(3e14, 4.5) = %v, want %v", got, want)
	}
}

// TestCount: the two counts of N and K, N's inverse.
//   - N is FamilySize's n in Chinchilla's count and its nonEmb in Kaplan's,
//     and each count has its name.
//   - At every k of the family, K(N(k)) is k exactly: N is exact there, and
//     at the float64 below k it is lower.
//   - At other n, from 10⁻³ (k far below 1) to 10³⁰⁰ (past the bracket's
//     first doublings), K returns the k of its contract: N(k) ≥ n and
//     N(k⁻) < n, so N(k) is n to 10⁻¹⁴ of it.
//   - It panics on n that is not finite and above 0.
func TestCount(t *testing.T) {
	if Chinchilla.String() == Kaplan.String() || !strings.Contains(Kaplan.String(), "Kaplan") || !strings.Contains(Chinchilla.String(), "Chinchilla") {
		t.Errorf("the counts' names %q and %q, want each its author's", Chinchilla, Kaplan)
	}
	for k := 1; k <= 8; k++ {
		n, nonEmb, _ := FamilySize(float64(k))
		if Chinchilla.N(float64(k)) != n || Kaplan.N(float64(k)) != nonEmb {
			t.Errorf("N(%d) = %v and %v, want FamilySize's %v and %v", k, Chinchilla.N(float64(k)), Kaplan.N(float64(k)), n, nonEmb)
		}
		for _, c := range []Count{Chinchilla, Kaplan} {
			if got := c.K(c.N(float64(k))); got != float64(k) {
				t.Errorf("%s: K(N(%d)) = %v, want %d", c, k, got, k)
			}
		}
	}
	for _, c := range []Count{Chinchilla, Kaplan} {
		for _, n := range []float64{1e-3, 1, 1e3, 5e5, 1.4e6, 2.5e6, 1e9, 1e300} {
			k := c.K(n)
			if below := math.Nextafter(k, 0); !(c.N(k) >= n && c.N(below) < n) || !near(c.N(k), n, 1e-14) {
				t.Errorf("%s: K(%v) = %v, where N = %v and below it %v; want N(k) ≥ n > N(k⁻)", c, n, k, c.N(k), c.N(below))
			}
		}
		for _, n := range []float64{0, -1, math.NaN(), math.Inf(1)} {
			testutil.MustPanicWith(t, fmt.Sprintf("%s: K(%v)", c, n), "scaling: Count.K", func() { c.K(n) })
		}
	}
}
