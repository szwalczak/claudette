package scaling

import (
	"testing"

	"llm/internal/gpt"
	"llm/internal/nn"
	"llm/internal/tensor"
	"llm/internal/testutil"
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
		dh := int64(b.Attn.Proj.W.W.Shape[1]) / 3 / heads
		n += heads * (2*t*dh + 2*t*dh) // Q·Kᵀ and A·V
	}
	matrix(m.Head)
	return n
}

// TestForward: Forward's count.
//   - At S it is phase 8's 3,145,728 FLOPs a token, and at the wider M of
//     phase 8 the 9,437,184 of D1's table (Reference values).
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
		{"one of everything", gpt.Config{V: 1, T: 1, D: 1, Heads: 1, L: 1, Dropout: 0.5}, 0},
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
		var whole, blocks int
		for _, p := range m.Params() {
			whole += len(p.W.Data)
		}
		for _, b := range m.Blocks {
			for _, p := range b.Params() {
				blocks += len(p.W.Data)
			}
		}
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
