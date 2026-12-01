package nn

import (
	"math"
	"slices"
	"testing"

	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// newTestLoRA returns newTestLinear's layer, batch and probe with a LoRA of
// rank r at the scale s, whose A and B are both drawn from N(0, 1) after
// them, so that every gradient of derivation 7 of tasks/12-finetune.md is
// nonzero.
func newTestLoRA(seed uint64, b, in, out, r int, s float32) (l *Linear, x, p *tensor.Tensor) {
	l, x, p = newTestLinear(seed, b, in, out)
	rng := tensor.NewRNG(seed + 100)
	l.LoRA = NewLoRA(in, out, r, s, rng)
	copy(l.LoRA.B.W.Data, tensor.Randn(rng, r, out).Data)
	return l, x, p
}

// loraGrads is linearGrads with the LoRA's gradients cleared too.
func loraGrads(l *Linear, x, r *tensor.Tensor) *tensor.Tensor {
	l.LoRA.A.ZeroGrad()
	l.LoRA.B.ZeroGrad()
	return linearGrads(l, x, r)
}

// loraChecks are linearChecks and the LoRA's A and B with their gradients.
func loraChecks(l *Linear, x, dx *tensor.Tensor) []checked {
	return append(linearChecks(l, x, dx),
		checked{"A", l.LoRA.A.W.Data, l.LoRA.A.Grad.Data}, checked{"B", l.LoRA.B.W.Data, l.LoRA.B.Grad.Data})
}

// TestLoRAHandComputed: TestLinearHandComputed's layer with a LoRA of rank 1
// at s = 2, worked out by hand (derivation 7 of tasks/12-finetune.md). Every
// number is small and exact in float32.
//
//	A = (1, 0, −1)ᵀ   B = (1 −2)   U = X·A = (−2, −3)ᵀ   s·U·B = | −4  8 |
//	                                                            | −6 12 |
//	Y = X·W + b + s·U·B = | 6.5  13 |
//	                      | −0.5 14 |
//
//	dB = s·Uᵀ·dY = (8 −18)   dU = s·dY·Bᵀ = (2, −16)ᵀ   dA = Xᵀ·dU = (18, 4, −26)ᵀ
//
//	dX = dY·Wᵀ + dU·Aᵀ = |  1 0  3 | + |   2 0 −2 | = |   3 0  1 |
//	                     | −5 6 −3 |   | −16 0 16 |   | −21 6 13 |
//
// dW and db are the Linear's, as without the LoRA.
func TestLoRAHandComputed(t *testing.T) {
	l := NewLinear(3, 2, 0, nil)
	copy(l.W.W.Data, []float32{1, -1, 0, 2, 3, 1})
	copy(l.B.W.Data, []float32{0.5, -1})
	l.LoRA = NewLoRA(3, 2, 1, 2, tensor.NewRNG(1))
	copy(l.LoRA.A.W.Data, []float32{1, 0, -1})
	copy(l.LoRA.B.W.Data, []float32{1, -2})
	x := tensor.FromSlice([]float32{1, 2, 3, -1, 0, 2}, 2, 3)
	dy := tensor.FromSlice([]float32{1, 0, -2, 3}, 2, 2)

	y := clone(l.Forward(x))
	dx := l.Backward(dy)
	for _, c := range []struct {
		name      string
		got, want *tensor.Tensor
	}{
		{"Y", y, tensor.FromSlice([]float32{6.5, 13, -0.5, 14}, 2, 2)},
		{"dW", l.W.Grad, tensor.FromSlice([]float32{3, -3, 2, 0, -1, 6}, 3, 2)},
		{"db", l.B.Grad, tensor.FromSlice([]float32{-1, 3}, 2)},
		{"dA", l.LoRA.A.Grad, tensor.FromSlice([]float32{18, 4, -26}, 3, 1)},
		{"dB", l.LoRA.B.Grad, tensor.FromSlice([]float32{8, -18}, 1, 2)},
		{"dX", dx, tensor.FromSlice([]float32{3, 0, 1, -21, 6, 13}, 2, 3)},
	} {
		if !slices.Equal(c.got.Shape, c.want.Shape) || !slices.Equal(c.got.Data, c.want.Data) {
			t.Errorf("%s = %v, want %v", c.name, c.got, c.want)
		}
	}
}

// TestNewLoRA: A is in×r from N(0, 1/in), measured on 16,384 draws (the
// standard error of a standard deviation is 0.6%), B = 0 (r×out), both
// gradients 0; and at B = 0 the layer is the Linear without it, to the
// bit: Y, dX, dW and db, while dA is 0 and dB is not (derivation 7 of
// tasks/12-finetune.md).
func TestNewLoRA(t *testing.T) {
	const in, out, r = 2048, 6, 8
	a := NewLoRA(in, out, r, 1, tensor.NewRNG(1))
	if !slices.Equal(a.A.W.Shape, []int{in, r}) || !slices.Equal(a.B.W.Shape, []int{r, out}) || a.Rank() != r {
		t.Fatalf("A has shape %v, B %v and the rank is %d, want [%d %d], [%d %d] and %d", a.A.W.Shape, a.B.W.Shape, a.Rank(), in, r, r, out, r)
	}
	var sum, sq float64
	for _, w := range a.A.W.Data {
		sum += float64(w)
		sq += float64(w) * float64(w)
	}
	n := float64(in * r)
	mean, want := sum/n, 1/math.Sqrt(in)
	if std := math.Sqrt(sq/n - mean*mean); !(math.Abs(mean) <= 3*want/math.Sqrt(n) && math.Abs(std/want-1) <= 0.02) {
		t.Errorf("A has mean %.5f and standard deviation %.5f, want 0 and %.5f", mean, std, want)
	}
	for name, data := range map[string][]float32{"B": a.B.W.Data, "A.Grad": a.A.Grad.Data, "B.Grad": a.B.Grad.Data} {
		if !testutil.IsZero(data) {
			t.Errorf("%s is not all zeros", name)
		}
	}
	if got := a.Params(); !slices.Equal(got, []*Param{a.A, a.B}) {
		t.Error("Params are not A and B")
	}

	plain, x, p := newTestLinear(2, 5, 4, 3)
	with, _, _ := newTestLinear(2, 5, 4, 3)
	with.LoRA = NewLoRA(4, 3, 2, 1, tensor.NewRNG(3))
	y := clone(plain.Forward(x))
	dx := clone(linearGrads(plain, x, p))
	if !slices.Equal(with.Forward(x).Data, y.Data) {
		t.Error("at B = 0, Y is not the Linear's")
	}
	if got := loraGrads(with, x, p); !slices.Equal(got.Data, dx.Data) ||
		!slices.Equal(with.W.Grad.Data, plain.W.Grad.Data) || !slices.Equal(with.B.Grad.Data, plain.B.Grad.Data) {
		t.Error("at B = 0, dX, dW or db is not the Linear's")
	}
	if !testutil.IsZero(with.LoRA.A.Grad.Data) || testutil.IsZero(with.LoRA.B.Grad.Data) {
		t.Errorf("at B = 0, dA = %v and dB = %v, want dA = 0 and dB ≠ 0", with.LoRA.A.Grad.Data, with.LoRA.B.Grad.Data)
	}
}

// TestNewLoRABadArgumentsPanic: a size or rank below 1, and a scale that is
// 0, negative, infinite or NaN.
func TestNewLoRABadArgumentsPanic(t *testing.T) {
	rng := tensor.NewRNG(1)
	for _, c := range []struct {
		in, out, r int
		s          float32
	}{
		{0, 3, 1, 1}, {3, 0, 1, 1}, {3, 3, 0, 1}, {3, 3, 1, 0}, {3, 3, 1, -1},
		{3, 3, 1, float32(math.Inf(1))}, {3, 3, 1, float32(math.NaN())},
	} {
		testutil.MustPanicWith(t, "NewLoRA", "nn: NewLoRA:", func() { NewLoRA(c.in, c.out, c.r, c.s, rng) })
	}
}

// TestLoRAGradCheck checks dX, dW, db, dA and dB through the probe loss
// with the step 1: the layer is linear in each number the check moves, A or
// B alone included. Two scales: s = 1, the recipe's (α = r), and s = 0.5,
// where a gradient that forgot s, or applied it twice, is off by a factor of
// 2. On a batch of 5 through a 4×3 layer of rank 2.
func TestLoRAGradCheck(t *testing.T) {
	for _, s := range []float32{1, 0.5} {
		l, x, r := newTestLoRA(1, 5, 4, 3, 2, s)
		dx := loraGrads(l, x, r)
		f := func() float64 { return testutil.Probe(r, l.Forward(x)) }
		for _, p := range loraChecks(l, x, dx) {
			err := testutil.GradCheck(f, p.x, p.g, linearStep)
			t.Logf("s = %v, d%s: largest error %.1e", s, p.name, err)
			if !(err <= linearTol) {
				t.Errorf("s = %v, d%s: largest error %v, want ≤ %v", s, p.name, err, linearTol)
			}
		}
	}
}

// TestLoRAGradCheckCatchesBugs: planted bugs of derivation 7, at s = 0.5 on
// a layer of rank 2, each failing the check by far more than its
// tolerance: dX without dU·Aᵀ, dB without s, and dA as Xᵀ·dY·Bᵀ without s.
func TestLoRAGradCheckCatchesBugs(t *testing.T) {
	l, x, r := newTestLoRA(2, 5, 4, 3, 2, 0.5)
	loraGrads(l, x, r)
	f := func() float64 { return testutil.Probe(r, l.Forward(x)) }
	u := tensor.MatMul(x, l.LoRA.A.W)
	plain := tensor.MatMul(r, l.W.W.Transpose(0, 1))
	for _, bug := range []checked{
		{"dX without dU·Aᵀ", x.Data, plain.Data},
		{"dB without s", l.LoRA.B.W.Data, tensor.MatMul(u.Transpose(0, 1), r).Data},
		{"dA without s", l.LoRA.A.W.Data, tensor.MatMul(x.Transpose(0, 1), tensor.MatMul(r, l.LoRA.B.W.Transpose(0, 1))).Data},
	} {
		err := testutil.GradCheck(f, bug.x, bug.g, linearStep)
		t.Logf("%s: error %.2f", bug.name, err)
		if !(err > 100*linearTol) {
			t.Errorf("%s: error %v, want far above the tolerance %v", bug.name, err, linearTol)
		}
	}
}

// TestAddScaledRounds: addScaled adds fl(s·x) into each entry, the product
// rounded to float32 before the add, the order of the GPU's product, which
// rounds α·Σ before β·C + it (step 12 of tasks/12-finetune.md). A fused
// multiply-add, one rounding, gives other bits on some of these entries at
// s = 8/3, LoRA's at r = 3.
func TestAddScaledRounds(t *testing.T) {
	rng := tensor.NewRNG(1)
	dst, x := tensor.Randn(rng, 64, 8).Data, tensor.Randn(rng, 64, 8).Data
	s := float32(8.0 / 3)
	want, fused := make([]float32, len(dst)), 0
	for i := range dst {
		p := float32(s * x[i])
		want[i] = dst[i] + p
		if float32(math.FMA(float64(s), float64(x[i]), float64(dst[i]))) != want[i] {
			fused++
		}
	}
	t.Logf("a fused multiply-add gives other bits on %d of %d entries", fused, len(dst))
	addScaled(dst, x, s, 8)
	if !testutil.SameBits(dst, want) {
		t.Error("addScaled does not add fl(s·x), the product rounded before the add")
	}
	if fused == 0 {
		t.Error("no entry tells a fused multiply-add from two roundings: the test has no teeth")
	}
}

// TestLoRAGradientsAccumulate: a second Backward adds A's and B's gradients
// again, so they double exactly, and dX is the same both times; and an x or
// a dY that is a view gives the bits of its contiguous copy.
func TestLoRAGradientsAccumulate(t *testing.T) {
	l, x, r := newTestLoRA(3, 5, 4, 3, 2, 0.5)
	dx := clone(loraGrads(l, x, r))
	once := slices.Concat(l.LoRA.A.Grad.Data, l.LoRA.B.Grad.Data)
	again := l.Backward(r)
	for i, g := range slices.Concat(l.LoRA.A.Grad.Data, l.LoRA.B.Grad.Data) {
		if g != 2*once[i] {
			t.Errorf("gradient %d of A and B is %v after two Backward calls, want 2·%v", i, g, once[i])
		}
	}
	if !slices.Equal(again.Data, dx.Data) {
		t.Errorf("the second Backward returns dX = %v, the first %v", again.Data, dx.Data)
	}

	run := func(x, r *tensor.Tensor) []float32 {
		y := slices.Clone(l.Forward(x).Data)
		dx := loraGrads(l, x, r).Data
		return slices.Concat(y, dx, l.LoRA.A.Grad.Data, l.LoRA.B.Grad.Data)
	}
	want := run(x, r)
	if got := run(asView(x), r); !slices.Equal(got, want) {
		t.Error("a view of x gives other results than its contiguous copy")
	}
	if got := run(x, asView(r)); !slices.Equal(got, want) {
		t.Error("a view of dY gives other results than its contiguous copy")
	}
}

// TestLinearMerge: Merge sets each entry of W to w + s·Σ_k A_ik B_ko summed
// in float64 and rounded once, removes the LoRA and ends the pass; the
// merged layer's Y lies within a few float32 roundings of the unmerged
// layer's (derivation 7 of tasks/12-finetune.md). A Linear without a LoRA
// is left as it is.
func TestLinearMerge(t *testing.T) {
	const b, in, out, r = 6, 5, 4, 3
	l, x, _ := newTestLoRA(4, b, in, out, r, 0.5)
	before := clone(l.Forward(x))
	a, bm, w := l.LoRA.A.W.Data, l.LoRA.B.W.Data, slices.Clone(l.W.W.Data)
	l.Merge()
	if l.LoRA != nil {
		t.Fatal("the LoRA is still there after Merge")
	}
	for i := range in {
		for o := range out {
			var sum float64
			for k := range r {
				sum += float64(a[i*r+k]) * float64(bm[k*out+o])
			}
			if got, want := l.W.W.Data[i*out+o], float32(float64(w[i*out+o])+0.5*sum); got != want {
				t.Errorf("W'[%d][%d] = %v, want %v", i, o, got, want)
			}
		}
	}
	testutil.MustPanic(t, "Backward after Merge, before a Forward", func() { l.Backward(tensor.New(b, out)) })
	after := l.Forward(x)
	// Each output sums in + r + 1 products and adds of numbers of size about
	// 3 in float32: its error is a few ulp of 10, 10⁻⁵.
	if d := testutil.MaxDiff(after.Data, before.Data); !(d <= 1e-5) {
		t.Errorf("the merged layer's Y is %.1e from the unmerged, want ≤ 1e-5", d)
	}

	plain, _, _ := newTestLinear(5, b, in, out)
	w = slices.Clone(plain.W.W.Data)
	plain.Merge()
	if !slices.Equal(plain.W.W.Data, w) {
		t.Error("Merge changed the W of a Linear without a LoRA")
	}
}

// TestLinearLoRAWithBF16Panics: a layer with both BF16 and a LoRA panics in
// Forward, before anything is computed.
func TestLinearLoRAWithBF16Panics(t *testing.T) {
	l, x, _ := newTestLoRA(6, 2, 3, 2, 1, 1)
	l.BF16 = true
	testutil.MustPanicWith(t, "Forward with BF16 and a LoRA", "nn: Linear.Forward: a LoRA with BF16", func() { l.Forward(x) })
}
