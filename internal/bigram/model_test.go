package bigram

import (
	"math"
	"slices"
	"testing"

	"llm/internal/nn"
	"llm/internal/tensor"
	"llm/internal/testutil"
)

// oneHot returns the len(x)×v matrix X whose row k is e_{x[k]} (derivation 7).
// Only tests build it (D6): the model gathers rows instead.
func oneHot(x []int, v int) *tensor.Tensor {
	o := tensor.New(len(x), v)
	for k, i := range x {
		o.Data[k*v+i] = 1
	}
	return o
}

// pairSets is the text ids as both kinds of pairs of D7, by name.
func pairSets(ids []int, v int) map[string]Pairs {
	return map[string]Pairs{"AllPairs": AllPairs(ids), "Counts.Pairs": Count(ids, v).Pairs()}
}

// randomModel returns a model over v ids with W from N(0, 1), from seed.
func randomModel(seed uint64, v int) *Model {
	m := NewModel(v)
	m.W = tensor.Randn(tensor.NewRNG(seed), v, v)
	return m
}

func TestAllPairs(t *testing.T) {
	tests := []struct {
		ids  []int
		x, y []int
	}{
		{nil, []int{}, []int{}},
		{[]int{3}, []int{}, []int{}},
		{[]int{3, 1}, []int{3}, []int{1}},
		{[]int{1, 2, 3, 2}, []int{1, 2, 3}, []int{2, 3, 2}},
	}
	for _, tt := range tests {
		p := AllPairs(tt.ids)
		if !slices.Equal(p.X, tt.x) || !slices.Equal(p.Y, tt.y) || p.Weight != nil {
			t.Errorf("AllPairs(%v) = %v, %v, %v; want %v, %v, nil", tt.ids, p.X, p.Y, p.Weight, tt.x, tt.y)
		}
	}
	ids := []int{1, 2, 3}
	p := AllPairs(ids)
	ids[0], ids[2] = 9, 9
	if !slices.Equal(p.X, []int{1, 2}) || !slices.Equal(p.Y, []int{2, 3}) {
		t.Errorf("AllPairs shares memory with ids: %v, %v after changing ids", p.X, p.Y)
	}
}

// TestCountsPairs: the 8 distinct pairs of abracadabra! in row-major order of
// the ids "!abcdr" = 0…5, weighted by their counts: a→!, a→b ×2, a→c, a→d,
// b→r ×2, c→a, d→a, r→a ×2.
func TestCountsPairs(t *testing.T) {
	a := newAbra(t)
	p := Count(a.ids, a.tok.Size()).Pairs()
	wantX := []int{1, 1, 1, 1, 2, 3, 4, 5}
	wantY := []int{0, 2, 3, 4, 5, 1, 1, 1}
	wantW := []float32{1, 2, 1, 1, 2, 1, 1, 2}
	if !slices.Equal(p.X, wantX) || !slices.Equal(p.Y, wantY) || !slices.Equal(p.Weight, wantW) {
		t.Errorf("Pairs = %v, %v, %v; want %v, %v, %v", p.X, p.Y, p.Weight, wantX, wantY, wantW)
	}
	if empty := Count(nil, 3).Pairs(); len(empty.X) != 0 || len(empty.Y) != 0 || len(empty.Weight) != 0 {
		t.Errorf("Pairs of no text = %+v, want none", empty)
	}
}

// TestNewModelIsUniform (D6): W = 0 gives every row the uniform distribution,
// so the loss of any data is ln V, here up to the float64 sum of 11 equal
// terms.
func TestNewModelIsUniform(t *testing.T) {
	a := newAbra(t)
	v := a.tok.Size()
	m := NewModel(v)
	for name, p := range pairSets(a.ids, v) {
		if got, want := m.Loss(p), math.Log(float64(v)); !(math.Abs(got-want) <= 1e-15) {
			t.Errorf("%s: initial loss %v, want ln %d = %v", name, got, v, want)
		}
	}
	for i, x := range m.Probs().Data {
		if x != float32(1/float64(v)) {
			t.Fatalf("Probs()[%d] = %v, want 1/%d", i, x, v)
		}
	}
}

// TestOneHotMatMulIsGather (derivation 7): X·W selects the rows of W, bit for
// bit (every other term of a sum is 0·w = 0), and Xᵀ·dZ adds the rows of dZ
// into the rows of W they came from. MatMul sums in float32 and LossGrad in
// float64 with one rounding, so they differ by at most
// (n−1)·2⁻²⁴·Σ|dZ| + 2⁻²⁴·|G|: here at most n = 5 rows of dZ meet in a row of W
// (the 5 a's), each entry below 1/11, which gives 5·2⁻²⁴·5/11 < 2⁻²².
func TestOneHotMatMulIsGather(t *testing.T) {
	a := newAbra(t)
	v := a.tok.Size()
	m := randomModel(1, v)
	p := AllPairs(a.ids)
	x := oneHot(p.X, v)

	z := m.gather(p.X)
	if zx := tensor.MatMul(x, m.W); !slices.Equal(zx.Data, z.Data) {
		t.Errorf("X·W = %v, gather = %v", zx.Data, z.Data)
	}
	dz := tensor.New(z.Shape...)
	nn.SoftmaxCrossEntropy(z, p.Y, nil, dz)
	m.LossGrad(p)
	xtdz := tensor.MatMul(x.Transpose(0, 1), dz)
	for i, g := range m.Grad.Data {
		if !(math.Abs(float64(g-xtdz.Data[i])) <= 0x1p-22) {
			t.Errorf("Grad[%d] = %v, Xᵀ·dZ = %v", i, g, xtdz.Data[i])
		}
	}
}

// TestModelGradCheck checks every entry of W through LossGrad against central
// differences of Loss (derivation 9), on both kinds of pairs. The row of "!",
// which no pair reads, has a gradient of 0 on both sides.
func TestModelGradCheck(t *testing.T) {
	a := newAbra(t)
	v := a.tok.Size()
	for name, p := range pairSets(a.ids, v) {
		m := randomModel(2, v)
		m.LossGrad(p)
		err := testutil.GradCheck(func() float64 { return m.Loss(p) }, m.W.Data, m.Grad.Data, testutil.GradStep)
		t.Logf("%s: largest error %.2e", name, err)
		if !(err <= testutil.GradTol) {
			t.Errorf("%s: largest error %v, want ≤ %v", name, err, testutil.GradTol)
		}
	}
}

// comparePaths runs a model on AllPairs(ids) and on Count(ids).Pairs() (D7),
// and returns the relative difference of the two losses and the largest
// difference of a gradient entry. Each path rounds every entry of dZ to
// float32 (relative 2⁻²⁴) before it sums them in float64, so in row i the two
// differ by at most 2⁻²⁴·Σ|dZ| ≤ 2⁻²⁴·2Nᵢ/N each, plus the final rounding:
// 2⁻²¹ bounds it all.
func comparePaths(m *Model, ids []int) (lossDiff, gradDiff float64) {
	all := AllPairs(ids)
	lossAll := m.LossGrad(all)
	gradAll := slices.Clone(m.Grad.Data)
	lossUnique := m.LossGrad(Count(ids, m.V).Pairs())
	for i, g := range m.Grad.Data {
		gradDiff = max(gradDiff, math.Abs(float64(g-gradAll[i])))
	}
	return math.Abs(lossAll-lossUnique) / lossAll, gradDiff
}

// TestPairsAndAllPairsAgree (D7): weighting the distinct pairs by their counts
// gives the loss and the gradient of the per-example data. The losses are
// float64 sums of up to 10⁶ terms in two orders, which agree to n·2⁻⁵³ ≈ 10⁻¹⁰
// relative at worst. The random text puts 3·10⁵ examples into each row of W,
// as many as the real corpora, without needing them: a gradient summed in
// float32 fails it.
func TestPairsAndAllPairsAgree(t *testing.T) {
	check := func(t *testing.T, m *Model, ids []int) {
		t.Helper()
		lossDiff, gradDiff := comparePaths(m, ids)
		t.Logf("%d pairs: loss differs by %.1e relative, gradient by %.1e", len(ids)-1, lossDiff, gradDiff)
		if !(lossDiff <= 1e-10) {
			t.Errorf("the losses differ by %v relative, want ≤ 1e-10", lossDiff)
		}
		if !(gradDiff <= 0x1p-21) {
			t.Errorf("the gradients differ by %v, want ≤ 2⁻²¹", gradDiff)
		}
	}
	t.Run("abracadabra", func(t *testing.T) {
		a := newAbra(t)
		check(t, randomModel(3, a.tok.Size()), a.ids)
	})
	t.Run("random text, 10⁶ ids over 3", func(t *testing.T) {
		rng := tensor.NewRNG(4)
		ids := make([]int, 1_000_000)
		for k := range ids {
			ids[k] = int(rng.Float64() * 3)
		}
		check(t, randomModel(3, 3), ids)
	})
	for _, name := range corpora {
		t.Run(name, func(t *testing.T) {
			text := loadText(t, name)
			check(t, randomModel(3, text.v), text.train)
		})
	}
}

// TestModelProbs: Probs is the row-wise softmax of W. W = ln P for a
// row-stochastic P gives P back, so the neural model can be any counting model;
// adding a constant to a row changes nothing (exactly, for logits that the
// shift moves exactly); and logits of ±1000 give a finite matrix.
func TestModelProbs(t *testing.T) {
	a := newAbra(t)
	v := a.tok.Size()
	counted := Count(a.ids, v).Probs(1)
	m := NewModel(v)
	for i, p := range counted.Data {
		m.W.Data[i] = float32(math.Log(float64(p)))
	}
	for i, p := range m.Probs().Data {
		if !(math.Abs(float64(p-counted.Data[i])) <= 1e-7) {
			t.Errorf("softmax(ln P)[%d] = %v, P = %v", i, p, counted.Data[i])
		}
	}

	shifted := NewModel(3)
	copy(shifted.W.Data, []float32{0, 1, 2, 100, 101, 102, 1000, 0, -1000})
	p := shifted.Probs().Data
	if !slices.Equal(p[0:3], p[3:6]) {
		t.Errorf("rows (0, 1, 2) and (100, 101, 102) give %v and %v", p[0:3], p[3:6])
	}
	if want := []float32{1, 0, 0}; !slices.Equal(p[6:9], want) {
		t.Errorf("row (1000, 0, −1000) gives %v, want %v", p[6:9], want)
	}
	for i := range 3 {
		var sum float64
		for _, x := range p[i*3 : (i+1)*3] {
			sum += float64(x)
		}
		if !(math.Abs(sum-1) <= 3*0x1p-24) {
			t.Errorf("row %d sums to %v", i, sum)
		}
	}
}

// TestModelGradState: LossGrad overwrites Grad (it does not add to it), and
// Loss leaves it alone.
func TestModelGradState(t *testing.T) {
	a := newAbra(t)
	v := a.tok.Size()
	p := AllPairs(a.ids)
	m := randomModel(4, v)
	m.LossGrad(p)
	want := slices.Clone(m.Grad.Data)

	for i := range m.Grad.Data {
		m.Grad.Data[i] = 7
	}
	m.Loss(p)
	if slices.ContainsFunc(m.Grad.Data, func(g float32) bool { return g != 7 }) {
		t.Error("Loss changed Grad")
	}
	m.LossGrad(p)
	if !slices.Equal(m.Grad.Data, want) {
		t.Errorf("LossGrad after a used Grad = %v, want %v", m.Grad.Data, want)
	}
}

func TestModelBadInputPanics(t *testing.T) {
	m := NewModel(3)
	tests := map[string]Pairs{
		"x = V":                 {X: []int{0, 3}, Y: []int{1, 1}},
		"x < 0":                 {X: []int{-1}, Y: []int{1}},
		"y = V":                 {X: []int{0}, Y: []int{3}},
		"more x than y":         {X: []int{0, 1}, Y: []int{1}},
		"a weight per pair":     {X: []int{0, 1}, Y: []int{1, 2}, Weight: []float32{1}},
		"no pairs":              {},
		"weights that sum to 0": {X: []int{0}, Y: []int{1}, Weight: []float32{0}},
	}
	for name, p := range tests {
		testutil.MustPanic(t, "Loss with "+name, func() { m.Loss(p) })
		testutil.MustPanic(t, "LossGrad with "+name, func() { m.LossGrad(p) })
	}
}
