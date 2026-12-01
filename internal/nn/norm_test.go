package nn

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// newTestLayerNorm returns a LayerNorm of rows of h numbers whose γ is drawn
// from N(1, 0.3²) and β from N(0, 0.3²), a batch x of b rows from N(0, 2²),
// each shifted by an offset of its own from N(0, 1), and a probe r from
// N(0, 1) of x's shape, all from seed. A γ of 1 and a β of 0 would hide a
// backward that leaves them out, and rows whose r is near 1 one that leaves
// out r.
func newTestLayerNorm(seed uint64, b, h int) (l *LayerNorm, x, r *tensor.Tensor) {
	rng := tensor.NewRNG(seed)
	l = NewLayerNorm(h)
	for j := range h {
		l.Gain.W.Data[j] = float32(1 + 0.3*rng.Normal())
	}
	copy(l.Bias.W.Data, tensor.Randn(rng, h).Scale(0.3).Data)
	x = tensor.Randn(rng, b, h).Scale(2)
	for i := range b {
		offset := float32(rng.Normal())
		for j := range h {
			x.Data[i*h+j] += offset
		}
	}
	return l, x, tensor.Randn(rng, b, h)
}

// normGrads runs a training forward pass and a backward pass of n on x with
// dY = r, from zero gradients, and returns dX.
func normGrads(n Norm, x, r *tensor.Tensor) *tensor.Tensor {
	for _, p := range n.Params() {
		p.ZeroGrad()
	}
	n.Forward(x, true)
	return n.Backward(r)
}

// normChecks are the tensors of a gradient check of a norm n on x: x with dx,
// and its γ and its β, if it has one, with the gradients that Backward added.
func normChecks(n Norm, x, dx *tensor.Tensor) []checked {
	checks := []checked{{"x", x.Data, dx.Data}}
	for i, p := range n.Params() {
		checks = append(checks, checked{[]string{"γ", "β"}[i], p.W.Data, p.Grad.Data})
	}
	return checks
}

// normGradData returns the gradients of n's parameters, one after the other,
// in the layer's own memory.
func normGradData(n Norm) []float32 {
	var gs []float32
	for _, p := range n.Params() {
		gs = append(gs, p.Grad.Data...)
	}
	return gs
}

// layerNorm64 is derivation 5 for one row x, in float64: μ, σ² and r of x
// with the ε given, and γx̂ + β.
func layerNorm64(x []float32, gamma, beta []float32, eps float64) (y []float64, variance, r float64) {
	var mean float64
	for _, v := range x {
		mean += float64(v)
	}
	mean /= float64(len(x))
	for _, v := range x {
		variance += (float64(v) - mean) * (float64(v) - mean)
	}
	variance /= float64(len(x))
	r = 1 / math.Sqrt(variance+eps)
	for j, v := range x {
		y = append(y, float64(gamma[j])*(float64(v)-mean)*r+float64(beta[j]))
	}
	return y, variance, r
}

// scaledRows returns b rows of h numbers from N(0, 1) from seed, row i scaled
// by stds[i%len(stds)] and shifted by an offset from N(0, 1) times that scale.
func scaledRows(seed uint64, b, h int, stds []float64) *tensor.Tensor {
	rng := tensor.NewRNG(seed)
	x := tensor.Randn(rng, b, h)
	for i := range b {
		s := stds[i%len(stds)]
		offset := rng.Normal()
		for j := range h {
			x.Data[i*h+j] = float32(s * (float64(x.Data[i*h+j]) + offset))
		}
	}
	return x
}

// TestLayerNormForward: Y is derivation 5 computed in float64 from the rows,
// to the float32 rounding of Y and of x̂, on rows of standard deviations 1,
// 10⁻², 10⁻³ (where ε is felt) and 10², with a random γ and β. And with γ = 1
// and β = 0 every row of Y has mean 0 and variance σ²/(σ² + ε), with σ² that
// of the row: 1 for a row of variance 1, and 0.09 for one of variance 10⁻⁶.
func TestLayerNormForward(t *testing.T) {
	const b, h = 8, 16
	stds := []float64{1, 1e-2, 1e-3, 1e2}
	x := scaledRows(1, b, h, stds)
	l, _, _ := newTestLayerNorm(2, b, h)
	plain := NewLayerNorm(h)
	y, yPlain := l.Forward(x, true), plain.Forward(x, true)
	for i := range b {
		row := x.Data[i*h : (i+1)*h]
		want, variance, _ := layerNorm64(row, l.Gain.W.Data, l.Bias.W.Data, NormEps)
		for j, w := range want {
			if got := float64(y.Data[i*h+j]); !(math.Abs(got-w) <= 0x1p-22*max(1, math.Abs(w))) {
				t.Errorf("row %d (std %v), column %d: y = %v, derivation 5 gives %v", i, stds[i%len(stds)], j, got, w)
			}
		}
		var mean, second float64
		for _, v := range yPlain.Data[i*h : (i+1)*h] {
			mean, second = mean+float64(v), second+float64(v)*float64(v)
		}
		mean /= h
		got, wantVar := second/h-mean*mean, variance/(variance+NormEps)
		t.Logf("row %d: σ² = %.3g, the variance of the normalized row %.7f, σ²/(σ² + ε) = %.7f", i, variance, got, wantVar)
		if !(math.Abs(mean) <= 0x1p-22) || !(math.Abs(got-wantVar) <= 0x1p-21*wantVar) {
			t.Errorf("row %d (σ² = %v), γ = 1, β = 0: mean %v and variance %v, want 0 and σ²/(σ² + ε) = %v", i, variance, mean, got, wantVar)
		}
	}
}

// TestLayerNormScaleInvariance (derivation 5): LN(a·x) is LN(x) with ε/a² in
// place of ε, for a = 10⁻² and 10², to the float32 rounding of a·x and of Y,
// on rows of variance 1 and 10⁻⁴ with a random γ and β. So LayerNorm is
// invariant to the scale of its input up to ε: on rows of variance 1,
// LN(10²·x) is LN(x) to 10⁻⁴ (they differ by about x̂·ε/2σ²). In the three
// other cases a row of variance 10⁻⁴, before or after the scaling, has ε at a
// tenth of its σ², and the two differ by more than 1%.
func TestLayerNormScaleInvariance(t *testing.T) {
	const b, h = 8, 16
	stds := []float64{1, 1e-2}
	x := scaledRows(3, b, h, stds)
	l, _, _ := newTestLayerNorm(4, b, h)
	y := clone(l.Forward(x, true)) // the layer's own, until its next Forward
	for _, a := range []float64{1e-2, 1e2} {
		ya := l.Forward(x.Scale(float32(a)), true)
		for i := range b {
			row := x.Data[i*h : (i+1)*h]
			want, _, _ := layerNorm64(row, l.Gain.W.Data, l.Bias.W.Data, NormEps/(a*a))
			var worst, moved float64 // against the formula, and against LN(x)
			for j, w := range want {
				got := float64(ya.Data[i*h+j])
				worst = max(worst, math.Abs(got-w)/max(1, math.Abs(w)))
				moved = max(moved, math.Abs(got-float64(y.Data[i*h+j])))
			}
			if !(worst <= 0x1p-21) {
				t.Errorf("a = %v, row %d (std %v): LN(a·x) differs from LN(x) with ε/a² by %v relative", a, i, stds[i%len(stds)], worst)
			}
			std := stds[i%len(stds)]
			if invariant := std == 1 && a > 1; invariant && !(moved <= 1e-4) || !invariant && !(moved > 1e-2) {
				t.Errorf("a = %v, row %d (std %v): LN(a·x) moves from LN(x) by %v", a, i, std, moved)
			}
		}
	}
}

// TestLayerNormConstantRow: a row of equal numbers has x − μ = 0 exactly in
// float64 and σ² = 0, so its x̂ is 0 and its Y is β, exactly; a row of zeros
// too. The other rows are normalized as usual.
func TestLayerNormConstantRow(t *testing.T) {
	l, x, _ := newTestLayerNorm(5, 3, 6)
	for j := range 6 {
		x.Data[j] = 3.7
		x.Data[6+j] = 0
	}
	y := l.Forward(x, true)
	for i := range 2 {
		if got := y.Data[i*6 : (i+1)*6]; !slices.Equal(got, l.Bias.W.Data) {
			t.Errorf("row %d of equal numbers gives %v, want β = %v", i, got, l.Bias.W.Data)
		}
	}
	if slices.Equal(y.Data[12:], l.Bias.W.Data) {
		t.Error("a row of different numbers gives β too")
	}
}

// TestLayerNormNonFinite: a row with a NaN, or with an infinity, gives NaN in
// every entry of that row, and the other rows are what they are without it.
func TestLayerNormNonFinite(t *testing.T) {
	l, x, _ := newTestLayerNorm(6, 3, 4)
	want := slices.Clone(l.Forward(x, true).Data[8:]) // the layer's own, until its next Forward
	for _, bad := range []float32{float32(math.NaN()), float32(math.Inf(1)), float32(math.Inf(-1))} {
		xb := tensor.FromSlice(slices.Clone(x.Data), 3, 4)
		xb.Data[1], xb.Data[6] = bad, bad
		y := l.Forward(xb, true)
		if slices.ContainsFunc(y.Data[:8], func(v float32) bool { return !math.IsNaN(float64(v)) }) {
			t.Errorf("rows with %v give %v, want NaN throughout", bad, y.Data[:8])
		}
		if !slices.Equal(y.Data[8:], want) {
			t.Errorf("with %v in other rows, the last row is %v, want %v", bad, y.Data[8:], want)
		}
	}
}

// TestLayerNormGradCheck checks dX, dγ and dβ through the probe loss with
// phase 4's step and tolerance for a forward pass that rounds to float32,
// which TestNormGradCheckStep measured to fit LayerNorm (D12).
func TestLayerNormGradCheck(t *testing.T) {
	l, x, r := newTestLayerNorm(7, 5, 6)
	dx := normGrads(l, x, r)
	f := func() float64 { return testutil.Probe(r, l.Forward(x, true)) }
	for _, p := range normChecks(l, x, dx) {
		err := testutil.GradCheck(f, p.x, p.g, testutil.GradStep32)
		t.Logf("d%s: largest error %.1e", p.name, err)
		if !(err <= testutil.GradTol32) {
			t.Errorf("d%s: largest error %v, want ≤ %v", p.name, err, testutil.GradTol32)
		}
	}
}

// TestLayerNormGradientIsProjected (derivation 5): every row of dX sums to 0,
// to the float32 rounding of its entries, since the normalization undoes a
// shift of the row; and it is orthogonal to x̂ up to ε, since it undoes a
// change of scale: Σⱼ x̂ⱼ·dxⱼ = r·(Σⱼ x̂ⱼ·dx̂ⱼ)·ε/(σ² + ε). On rows of variance
// about 1 that is under 10⁻⁴ of |x̂|·|dx|; on rows of variance ε it is half of
// r·Σⱼ x̂ⱼ·dx̂ⱼ, and Backward gives the formula's number to 10⁻⁴.
func TestLayerNormGradientIsProjected(t *testing.T) {
	const b, h = 8, 16
	stds := []float64{1, math.Sqrt(NormEps)}
	x := scaledRows(8, b, h, stds)
	l, _, r := newTestLayerNorm(9, b, h)
	dx := normGrads(l, x, r)
	for i := range b {
		var sum, abs, dot, xx, dd, dotHat float64
		_, variance, ri := layerNorm64(x.Data[i*h:(i+1)*h], l.Gain.W.Data, l.Bias.W.Data, NormEps)
		for j := range h {
			k := i*h + j
			xh, d := float64(l.xhat.Data[k]), float64(dx.Data[k])
			sum, abs = sum+d, abs+math.Abs(d)
			dot, xx, dd = dot+xh*d, xx+xh*xh, dd+d*d
			dotHat += xh * float64(r.Data[k]) * float64(l.Gain.W.Data[j])
		}
		if !(math.Abs(sum) <= 0x1p-22*abs) {
			t.Errorf("row %d: dX sums to %v, against Σ|dx| = %v", i, sum, abs)
		}
		want := ri * dotHat * NormEps / (variance + NormEps)
		cos := dot / math.Sqrt(xx*dd)
		t.Logf("row %d: σ² = %.2g, x̂·dx = %.3e, the formula %.3e, cos = %.1e", i, variance, dot, want, cos)
		if std := stds[i%len(stds)]; std == 1 && !(math.Abs(cos) <= 1e-4) || std < 1 && !(math.Abs(dot-want) <= 1e-4*math.Abs(want)) {
			t.Errorf("row %d (σ² = %v): x̂·dx = %v, cos %v; want the formula's %v", i, variance, dot, cos, want)
		}
	}
}

// TestLayerNormGradCheckCatchesBugs: the planted bugs of step 5, each written
// as the right gradient with one term put back or taken out: dX without the
// mean term (+ r·mean(dx̂)), without the projection term
// (+ r·x̂·mean(dx̂ ⊙ x̂)), or without the factor r (÷ r); and dγ without x̂, the
// column sums of dY, which is dβ. The rows of newTestLayerNorm have r near ½
// and γ ≠ 1, so that each fails the check by far more than its tolerance.
func TestLayerNormGradCheckCatchesBugs(t *testing.T) {
	const b, h = 5, 6
	l, x, r := newTestLayerNorm(10, b, h)
	dx := normGrads(l, x, r)
	noMean, noProjection, noR := tensor.New(b, h), tensor.New(b, h), tensor.New(b, h)
	for i := range b {
		var meanD, meanDX float64
		for j := range h {
			d := float64(r.Data[i*h+j]) * float64(l.Gain.W.Data[j])
			meanD += d / h
			meanDX += d * float64(l.xhat.Data[i*h+j]) / h
		}
		for j := range h {
			k := i*h + j
			noMean.Data[k] = dx.Data[k] + float32(l.r[i]*meanD)
			noProjection.Data[k] = dx.Data[k] + float32(l.r[i]*float64(l.xhat.Data[k])*meanDX)
			noR.Data[k] = float32(float64(dx.Data[k]) / l.r[i])
		}
	}
	f := func() float64 { return testutil.Probe(r, l.Forward(x, true)) }
	for _, bug := range []checked{
		{"no mean term", x.Data, noMean.Data},
		{"no projection term", x.Data, noProjection.Data},
		{"no factor r", x.Data, noR.Data},
		{"dγ without x̂", l.Gain.W.Data, l.Bias.Grad.Data},
	} {
		err := testutil.GradCheck(f, bug.x, bug.g, testutil.GradStep32)
		t.Logf("%s: error %.2f", bug.name, err)
		if !(err > 100*testutil.GradTol32) {
			t.Errorf("%s: error %v, want far above the tolerance %v", bug.name, err, testutil.GradTol32)
		}
	}
}

// TestNormParams: LayerNorm and BatchNorm list γ and then β, and RMSNorm γ
// alone, their own and not copies; a BatchNorm's running averages are not
// among them.
func TestNormParams(t *testing.T) {
	l, rms, bn := NewLayerNorm(3), NewRMSNorm(3), NewBatchNorm(3)
	if got, want := l.Params(), []*Param{l.Gain, l.Bias}; !slices.Equal(got, want) {
		t.Error("LayerNorm: Params are not γ and β")
	}
	if got, want := rms.Params(), []*Param{rms.Gain}; !slices.Equal(got, want) {
		t.Error("RMSNorm: Params are not γ")
	}
	if got, want := bn.Params(), []*Param{bn.Gain, bn.Bias}; !slices.Equal(got, want) {
		t.Error("BatchNorm: Params are not γ and β")
	}
}

// testNorms make a LayerNorm, an RMSNorm or a BatchNorm with newTestLayerNorm,
// newTestRMSNorm or newTestBatchNorm, for the tests that treat them alike, and
// return it with a batch x and a probe r.
var testNorms = []struct {
	name string
	new  func(seed uint64, b, h int) (n Norm, x, r *tensor.Tensor)
}{
	{"LayerNorm", func(seed uint64, b, h int) (Norm, *tensor.Tensor, *tensor.Tensor) {
		return newTestLayerNorm(seed, b, h)
	}},
	{"RMSNorm", func(seed uint64, b, h int) (Norm, *tensor.Tensor, *tensor.Tensor) {
		return newTestRMSNorm(seed, b, h)
	}},
	{"BatchNorm", func(seed uint64, b, h int) (Norm, *tensor.Tensor, *tensor.Tensor) {
		return newTestBatchNorm(seed, b, h)
	}},
}

// rowNorms are the norms that scale each row by its own numbers, LayerNorm
// and RMSNorm, by their constructors, for the tests that treat the two alike
// and BatchNorm apart.
var rowNorms = []struct {
	name string
	new  func(h int) Norm
}{
	{"LayerNorm", func(h int) Norm { return NewLayerNorm(h) }},
	{"RMSNorm", func(h int) Norm { return NewRMSNorm(h) }},
}

// TestRowNormModes (D5): a row norm's Forward ignores the mode, so training
// and evaluation give the same Y to the bit, and a Backward follows either
// with the same dX and gradients. BatchNorm's modes differ
// (TestBatchNormEvaluation). Phase 5's TestLayerNormModes, with RMSNorm.
func TestRowNormModes(t *testing.T) {
	for _, tn := range testNorms {
		if tn.name == "BatchNorm" {
			continue
		}
		n, x, r := tn.new(11, 5, 6)
		var results [][]float32
		for _, train := range []bool{true, false} {
			for _, p := range n.Params() {
				p.ZeroGrad()
			}
			y := n.Forward(x, train)
			results = append(results, slices.Concat(y.Data, n.Backward(r).Data, normGradData(n)))
		}
		if !slices.Equal(results[0], results[1]) {
			t.Errorf("%s: training and evaluation give different results", tn.name)
		}
	}
}

// TestRowNormBadInputPanics, for LayerNorm and RMSNorm, each panic naming the
// layer: New of no columns; Forward of an x that is not a matrix with H
// columns; Backward before any Forward, and of a dY whose shape is not that of
// the last Forward's x, before any gradient is written. Phase 5's
// TestLayerNormBadInputPanics, with RMSNorm.
func TestRowNormBadInputPanics(t *testing.T) {
	for _, rn := range rowNorms {
		testutil.MustPanicWith(t, "New"+rn.name+"(0)", "nn: New"+rn.name, func() { rn.new(0) })
		l := rn.new(3)
		fwd, bwd := "nn: "+rn.name+".Forward", "nn: "+rn.name+".Backward"
		testutil.MustPanicWith(t, rn.name+": Backward before Forward", bwd, func() { l.Backward(tensor.New(4, 3)) })
		for _, shape := range [][]int{{3}, {4, 2}, {4, 3, 1}} {
			testutil.MustPanicWith(t, fmt.Sprintf("%s: Forward of x %v", rn.name, shape), fwd, func() { l.Forward(tensor.New(shape...), true) })
		}
		l.Forward(ones(4, 3), true)
		for _, shape := range [][]int{{3}, {5, 3}, {4, 2}, {3, 4}, {4, 3, 1}} {
			testutil.MustPanicWith(t, fmt.Sprintf("%s: Backward of dy %v after a batch of 4", rn.name, shape), bwd, func() { l.Backward(ones(shape...)) })
		}
		if g := normGradData(l); !testutil.IsZero(g) {
			t.Errorf("%s: a Backward that panicked wrote gradients: %v", rn.name, g)
		}
	}
}

// TestNormGradientsAccumulate (D3), for every norm: a second Backward adds the
// same gradients again, so the Grad of γ and of β double, exactly, and dX is
// the same both times. Backward uses the last Forward: after Forward(x₁) and
// Forward(x₂) it is the gradient of x₂.
func TestNormGradientsAccumulate(t *testing.T) {
	for _, tn := range testNorms {
		n, x, r := tn.new(12, 5, 6)
		dx := clone(normGrads(n, x, r)) // the layer's own, until its next Backward
		once := slices.Clone(normGradData(n))
		again := n.Backward(r)
		for i, g := range normGradData(n) {
			if g != 2*once[i] {
				t.Errorf("%s: gradient %d is %v after two Backward calls, want 2·%v", tn.name, i, g, once[i])
			}
		}
		if !slices.Equal(again.Data, dx.Data) {
			t.Errorf("%s: the second Backward returns dX = %v, the first %v", tn.name, again.Data, dx.Data)
		}

		_, other, _ := tn.new(13, 5, 6)
		for _, p := range n.Params() {
			p.ZeroGrad()
		}
		n.Forward(other, true)
		n.Forward(x, true)
		got := n.Backward(r)
		if !slices.Equal(got.Data, dx.Data) || !slices.Equal(normGradData(n), once) {
			t.Errorf("%s: after Forward(other), Forward(x), Backward gives other gradients than those of x", tn.name)
		}
	}
}

// TestNormReadsViews, for every norm: an x or a dY that is a view gives the Y,
// dX and gradients of its contiguous copy, bit for bit.
func TestNormReadsViews(t *testing.T) {
	for _, tn := range testNorms {
		n, x, r := tn.new(14, 5, 6)
		run := func(x, r *tensor.Tensor) []float32 {
			y := slices.Clone(n.Forward(x, true).Data) // the layer's own, until its next Forward
			dx := normGrads(n, x, r).Data
			return slices.Concat(y, dx, normGradData(n))
		}
		want := run(x, r)
		if got := run(asView(x), r); !slices.Equal(got, want) {
			t.Errorf("%s: a view of x gives other results than its contiguous copy", tn.name)
		}
		if got := run(x, asView(r)); !slices.Equal(got, want) {
			t.Errorf("%s: a view of dY gives other results than its contiguous copy", tn.name)
		}
	}
}

// newTestBatchNorm is newTestLayerNorm along the columns: a BatchNorm of h
// columns whose γ is drawn from N(1, 0.3²) and β from N(0, 0.3²), a batch x
// of b rows from N(0, 2²), each column shifted by an offset of its own from
// N(0, 1), the running mean from N(0, 1) and the running variance from
// [2, 6), and a probe r from N(0, 1) of x's shape, all from seed. The running
// averages are not NewBatchNorm's 0 and 1, which an evaluation that ignored
// them would also give.
func newTestBatchNorm(seed uint64, b, h int) (bn *BatchNorm, x, r *tensor.Tensor) {
	rng := tensor.NewRNG(seed)
	bn = NewBatchNorm(h)
	for j := range h {
		bn.Gain.W.Data[j] = float32(1 + 0.3*rng.Normal())
	}
	copy(bn.Bias.W.Data, tensor.Randn(rng, h).Scale(0.3).Data)
	x = tensor.Randn(rng, b, h).Scale(2)
	for j := range h {
		offset := float32(rng.Normal())
		for i := range b {
			x.Data[i*h+j] += offset
		}
	}
	for j := range h {
		bn.Mean[j], bn.Var[j] = rng.Normal(), 2+4*rng.Float64()
	}
	return bn, x, tensor.Randn(rng, b, h)
}

// column returns column j of the matrix x.
func column(x *tensor.Tensor, j int) []float32 {
	b, h := x.Shape[0], x.Shape[1]
	c := make([]float32, b)
	for i := range b {
		c[i] = x.Data[i*h+j]
	}
	return c
}

// fill returns n copies of v.
func fill(v float32, n int) []float32 {
	return slices.Repeat([]float32{v}, n)
}

// batchNorm64 is derivation 6 for column j of x in training, in float64: it
// is derivation 5, layerNorm64, down the column, with that column's γ and β
// in every row. It returns γx̂ + β of every row, and σ² and r of the column.
func batchNorm64(bn *BatchNorm, x *tensor.Tensor, j int, eps float64) (y []float64, variance, r float64) {
	b := x.Shape[0]
	return layerNorm64(column(x, j), fill(bn.Gain.W.Data[j], b), fill(bn.Bias.W.Data[j], b), eps)
}

// scaledColumns returns b rows of h numbers whose columns are scaledRows':
// column j from N(0, 1), scaled by stds[j%len(stds)] and shifted by an offset
// from N(0, 1) times that scale.
func scaledColumns(seed uint64, b, h int, stds []float64) *tensor.Tensor {
	return scaledRows(seed, h, b, stds).Transpose(0, 1).Contiguous()
}

// TestBatchNormForward: in training, Y is derivation 6 computed in float64
// from the columns, to the float32 rounding of Y and of x̂, on columns of
// standard deviations 1, 10⁻², 10⁻³ (where ε is felt) and 10², with a random
// γ and β; and so is the Y of a·x for a = 10⁻² and 10², with ε/a² in place of
// ε (scale invariance up to ε, derivation 5). With γ = 1 and β = 0 every
// column of Y has mean 0 and variance σ²/(σ² + ε), with σ² that of the
// column.
func TestBatchNormForward(t *testing.T) {
	const b, h = 16, 8
	stds := []float64{1, 1e-2, 1e-3, 1e2}
	x := scaledColumns(1, b, h, stds)
	bn, _, _ := newTestBatchNorm(2, b, h)
	for _, a := range []float64{1, 1e-2, 1e2} {
		y := bn.Forward(x.Scale(float32(a)), true)
		for j := range h {
			want, _, _ := batchNorm64(bn, x, j, NormEps/(a*a))
			for i, w := range want {
				if got := float64(y.Data[i*h+j]); !(math.Abs(got-w) <= 0x1p-21*max(1, math.Abs(w))) {
					t.Errorf("a = %v, column %d (std %v), row %d: y = %v, derivation 6 gives %v", a, j, stds[j%len(stds)], i, got, w)
				}
			}
		}
	}
	plain := NewBatchNorm(h)
	y := plain.Forward(x, true)
	for j := range h {
		_, variance, _ := batchNorm64(plain, x, j, NormEps)
		var mean, second float64
		for _, v := range column(y, j) {
			mean, second = mean+float64(v), second+float64(v)*float64(v)
		}
		mean /= b
		got, wantVar := second/b-mean*mean, variance/(variance+NormEps)
		t.Logf("column %d: σ² = %.3g, the variance of the normalized column %.7f, σ²/(σ² + ε) = %.7f", j, variance, got, wantVar)
		if !(math.Abs(mean) <= 0x1p-22) || !(math.Abs(got-wantVar) <= 0x1p-21*wantVar) {
			t.Errorf("column %d (σ² = %v), γ = 1, β = 0: mean %v and variance %v, want 0 and σ²/(σ² + ε) = %v", j, variance, mean, got, wantVar)
		}
	}
}

// TestBatchNormRunningStatistics (D6): NewBatchNorm starts the running mean at
// 0, the running variance at 1 and the momentum at 0.1, and after each of
// three training batches, of 5, 2 and 8 rows, they are what the formulas
// give, computed here one batch at a time in float64, to 10⁻¹² relative:
// μ̄ ← 0.9·μ̄ + 0.1·μ and σ̄² ← 0.9·σ̄² + 0.1·s², with s² = Σᵣ(xᵣ − μ)²/(B − 1)
// the unbiased variance of the column. Then with the momentum 1 they are the
// statistics of the last batch alone. An evaluation and a Backward leave them
// as they are, to the bit.
func TestBatchNormRunningStatistics(t *testing.T) {
	const h = 4
	bn := NewBatchNorm(h)
	mean, variance := make([]float64, h), slices.Repeat([]float64{1}, h)
	if bn.Momentum != 0.1 || !slices.Equal(bn.Mean, mean) || !slices.Equal(bn.Var, variance) {
		t.Fatalf("NewBatchNorm: momentum %v, mean %v, variance %v; want 0.1, 0 and 1", bn.Momentum, bn.Mean, bn.Var)
	}
	for k, rows := range []int{5, 2, 8, 3} {
		if k == 3 {
			bn.Momentum = 1
		}
		m := bn.Momentum
		x := scaledColumns(uint64(20+k), rows, h, []float64{1, 3, 0.1})
		y := bn.Forward(x, true)
		for j := range h {
			c := column(x, j)
			var mu, s2 float64
			for _, v := range c {
				mu += float64(v) / float64(rows)
			}
			for _, v := range c {
				s2 += (float64(v) - mu) * (float64(v) - mu) / float64(rows-1)
			}
			mean[j], variance[j] = (1-m)*mean[j]+m*mu, (1-m)*variance[j]+m*s2
			if !(math.Abs(bn.Mean[j]-mean[j]) <= 1e-12*max(1, math.Abs(mean[j]))) || !(math.Abs(bn.Var[j]-variance[j]) <= 1e-12*variance[j]) {
				t.Errorf("after batch %d (%d rows, m = %v), column %d: running mean %v and variance %v, want %v and %v",
					k+1, rows, m, j, bn.Mean[j], bn.Var[j], mean[j], variance[j])
			}
		}
		saved := slices.Concat(bn.Mean, bn.Var)
		bn.Backward(y)
		bn.Forward(x, false)
		if !slices.Equal(slices.Concat(bn.Mean, bn.Var), saved) {
			t.Errorf("after batch %d: a Backward and an evaluation moved the running averages", k+1)
		}
	}
}

// TestBatchNormEvaluation (D6): in evaluation, Y is γ·(x − μ̄)/√(σ̄² + ε) + β
// with the running averages, computed in float64, to the float32 rounding of
// Y; so a row's output does not depend on the other rows: changing row 2
// leaves row 0's output as it was, to the bit, and row 0 alone, a batch of
// one row, gives it too. In training it does depend on them: changing row 2
// changes every entry of row 0's output, through the statistics of every
// column.
func TestBatchNormEvaluation(t *testing.T) {
	const b, h = 5, 6
	bn, x, _ := newTestBatchNorm(15, b, h)
	y := clone(bn.Forward(x, false)) // the layer's own, until its next Forward
	for i := range b {
		for j := range h {
			w := float64(bn.Gain.W.Data[j])*(float64(x.Data[i*h+j])-bn.Mean[j])/math.Sqrt(bn.Var[j]+NormEps) + float64(bn.Bias.W.Data[j])
			if got := float64(y.Data[i*h+j]); !(math.Abs(got-w) <= 0x1p-22*max(1, math.Abs(w))) {
				t.Errorf("row %d, column %d: y = %v in evaluation, want %v", i, j, got, w)
			}
		}
	}

	changed := tensor.FromSlice(slices.Clone(x.Data), b, h)
	for j := range h {
		changed.Data[2*h+j] += 1
	}
	if got := bn.Forward(changed, false).Data[:h]; !slices.Equal(got, y.Data[:h]) {
		t.Errorf("in evaluation, changing row 2 changes row 0's output from %v to %v", y.Data[:h], got)
	}
	if got := bn.Forward(tensor.FromSlice(slices.Clone(x.Data[:h]), 1, h), false).Data; !slices.Equal(got, y.Data[:h]) {
		t.Errorf("in evaluation, row 0 alone gives %v, in its batch %v", got, y.Data[:h])
	}
	trained := slices.Clone(bn.Forward(x, true).Data[:h])
	again := bn.Forward(changed, true).Data[:h]
	for j := range h {
		if trained[j] == again[j] {
			t.Errorf("in training, changing row 2 leaves row 0's output in column %d at %v", j, trained[j])
		}
	}
}

// TestBatchNormConstantColumn: in training, a column of equal numbers has
// x − μ = 0 exactly in float64 and σ² = 0, so its x̂ is 0 and its Y is β in
// every row, exactly; a column of zeros too. The other columns are normalized
// as usual.
func TestBatchNormConstantColumn(t *testing.T) {
	const b, h = 5, 3
	bn, x, _ := newTestBatchNorm(16, b, h)
	for i := range b {
		x.Data[i*h], x.Data[i*h+1] = 3.7, 0
	}
	y := bn.Forward(x, true)
	for j := range 2 {
		if got := column(y, j); !slices.Equal(got, fill(bn.Bias.W.Data[j], b)) {
			t.Errorf("column %d of equal numbers gives %v, want β = %v", j, got, bn.Bias.W.Data[j])
		}
	}
	if slices.Equal(column(y, 2), fill(bn.Bias.W.Data[2], b)) {
		t.Error("a column of different numbers gives β too")
	}
}

// TestBatchNormNonFinite: in training, a column with a NaN, or with an
// infinity, gives NaN in every entry of that column, and its running averages
// stop being finite (an infinity makes the mean infinite and the variance
// NaN); the other columns, and their running averages, are what they are
// without it. In evaluation a NaN gives NaN in its own entry alone.
func TestBatchNormNonFinite(t *testing.T) {
	const b, h = 4, 3
	bn, x, _ := newTestBatchNorm(17, b, h)
	start := slices.Concat(bn.Mean, bn.Var)
	want := clone(bn.Forward(x, true)) // the layer's own, until its next Forward
	wantStats := slices.Concat(bn.Mean, bn.Var)
	isNaN := func(v float32) bool { return math.IsNaN(float64(v)) }
	isFinite := func(v float64) bool { return !math.IsInf(v, 0) && !math.IsNaN(v) }
	for _, bad := range []float32{float32(math.NaN()), float32(math.Inf(1)), float32(math.Inf(-1))} {
		copy(bn.Mean, start[:h])
		copy(bn.Var, start[h:])
		xb := tensor.FromSlice(slices.Clone(x.Data), b, h)
		xb.Data[1*h+1] = bad
		y := bn.Forward(xb, true)
		for j := range h {
			if got := column(y, j); j == 1 && slices.ContainsFunc(got, func(v float32) bool { return !isNaN(v) }) ||
				j != 1 && !slices.Equal(got, column(want, j)) {
				t.Errorf("%v in column 1: column %d gives %v", bad, j, got)
			}
			if j == 1 && (isFinite(bn.Mean[j]) || isFinite(bn.Var[j])) || j != 1 && (bn.Mean[j] != wantStats[j] || bn.Var[j] != wantStats[h+j]) {
				t.Errorf("%v in column 1: the running averages of column %d are %v and %v", bad, j, bn.Mean[j], bn.Var[j])
			}
		}
	}

	bn, x, _ = newTestBatchNorm(17, b, h)
	want = clone(bn.Forward(x, false))
	x.Data[1*h+1] = float32(math.NaN())
	y := bn.Forward(x, false)
	for k, v := range y.Data {
		if k == 1*h+1 && !isNaN(v) || k != 1*h+1 && v != want.Data[k] {
			t.Errorf("in evaluation, a NaN at entry %d gives %v at entry %d", 1*h+1, v, k)
		}
	}
}

// TestBatchNormGradCheck checks dX, dγ and dβ through the probe loss, in
// training, with phase 4's step and tolerance for a forward pass that rounds
// to float32, which TestNormGradCheckStep measured to fit BatchNorm (D12).
func TestBatchNormGradCheck(t *testing.T) {
	bn, x, r := newTestBatchNorm(18, 5, 6)
	dx := normGrads(bn, x, r)
	f := func() float64 { return testutil.Probe(r, bn.Forward(x, true)) }
	for _, p := range normChecks(bn, x, dx) {
		err := testutil.GradCheck(f, p.x, p.g, testutil.GradStep32)
		t.Logf("d%s: largest error %.1e", p.name, err)
		if !(err <= testutil.GradTol32) {
			t.Errorf("d%s: largest error %v, want ≤ %v", p.name, err, testutil.GradTol32)
		}
	}
}

// TestBatchNormGradientIsProjected (derivation 6): every column of dX sums to
// 0, to the float32 rounding of its entries, and is orthogonal to the column
// of x̂ up to ε, Σᵣ x̂ᵣ·dxᵣ = r·(Σᵣ x̂ᵣ·dx̂ᵣ)·ε/(σ² + ε), with dx̂ = γ·dY: on
// columns of variance about 1 that is under 10⁻⁴ of |x̂|·|dx|; on columns of
// variance ε, Backward gives the formula's number to 10⁻⁴.
func TestBatchNormGradientIsProjected(t *testing.T) {
	const b, h = 16, 8
	stds := []float64{1, math.Sqrt(NormEps)}
	x := scaledColumns(19, b, h, stds)
	bn, _, r := newTestBatchNorm(20, b, h)
	dx := normGrads(bn, x, r)
	for j := range h {
		var sum, abs, dot, xx, dd, dotHat float64
		_, variance, rj := batchNorm64(bn, x, j, NormEps)
		for i := range b {
			k := i*h + j
			xh, d := float64(bn.xhat.Data[k]), float64(dx.Data[k])
			sum, abs = sum+d, abs+math.Abs(d)
			dot, xx, dd = dot+xh*d, xx+xh*xh, dd+d*d
			dotHat += xh * float64(r.Data[k]) * float64(bn.Gain.W.Data[j])
		}
		if !(math.Abs(sum) <= 0x1p-22*abs) {
			t.Errorf("column %d: dX sums to %v, against Σ|dx| = %v", j, sum, abs)
		}
		want := rj * dotHat * NormEps / (variance + NormEps)
		cos := dot / math.Sqrt(xx*dd)
		t.Logf("column %d: σ² = %.2g, x̂·dx = %.3e, the formula %.3e, cos = %.1e", j, variance, dot, want, cos)
		if std := stds[j%len(stds)]; std == 1 && !(math.Abs(cos) <= 1e-4) || std < 1 && !(math.Abs(dot-want) <= 1e-4*math.Abs(want)) {
			t.Errorf("column %d (σ² = %v): x̂·dx = %v, cos %v; want the formula's %v", j, variance, dot, cos, want)
		}
	}
}

// TestBatchNormGradCheckCatchesBugs: LayerNorm's planted bugs along the
// columns, each written as the right gradient with one term put back or taken
// out: dX without the mean term (+ r·γ·dβ/B), without the projection term
// (+ r·γ·x̂·dγ/B), or without the factor r (÷ r); and dγ without x̂, the
// column sums of dY, which is dβ. Each fails the check by far more than its
// tolerance.
func TestBatchNormGradCheckCatchesBugs(t *testing.T) {
	const b, h = 5, 6
	bn, x, r := newTestBatchNorm(21, b, h)
	dx := normGrads(bn, x, r)
	noMean, noProjection, noR := tensor.New(b, h), tensor.New(b, h), tensor.New(b, h)
	for i := range b {
		for j := range h {
			k := i*h + j
			rg := bn.r[j] * float64(bn.Gain.W.Data[j]) / b
			noMean.Data[k] = dx.Data[k] + float32(rg*float64(bn.Bias.Grad.Data[j]))
			noProjection.Data[k] = dx.Data[k] + float32(rg*float64(bn.xhat.Data[k])*float64(bn.Gain.Grad.Data[j]))
			noR.Data[k] = float32(float64(dx.Data[k]) / bn.r[j])
		}
	}
	f := func() float64 { return testutil.Probe(r, bn.Forward(x, true)) }
	for _, bug := range []checked{
		{"no mean term", x.Data, noMean.Data},
		{"no projection term", x.Data, noProjection.Data},
		{"no factor r", x.Data, noR.Data},
		{"dγ without x̂", bn.Gain.W.Data, bn.Bias.Grad.Data},
	} {
		err := testutil.GradCheck(f, bug.x, bug.g, testutil.GradStep32)
		t.Logf("%s: error %.2f", bug.name, err)
		if !(err > 100*testutil.GradTol32) {
			t.Errorf("%s: error %v, want far above the tolerance %v", bug.name, err, testutil.GradTol32)
		}
	}
}

// TestBatchNormBadInputPanics: NewBatchNorm of no columns; Forward of an x
// that is not a matrix with H columns; a training Forward of one row, before
// the running averages move; Backward before any Forward, after an evaluation
// (which keeps nothing, D6), and of a dY whose shape is not that of the last
// Forward's x, before any gradient is written.
func TestBatchNormBadInputPanics(t *testing.T) {
	testutil.MustPanic(t, "NewBatchNorm(0)", func() { NewBatchNorm(0) })
	bn := NewBatchNorm(3)
	testutil.MustPanic(t, "Backward before Forward", func() { bn.Backward(tensor.New(4, 3)) })
	for _, shape := range [][]int{{3}, {4, 2}, {4, 4}, {4, 3, 1}} {
		for _, train := range []bool{true, false} {
			testutil.MustPanic(t, fmt.Sprintf("Forward of x %v, train %v", shape, train), func() { bn.Forward(tensor.New(shape...), train) })
		}
	}
	testutil.MustPanic(t, "a training Forward of one row", func() { bn.Forward(ones(1, 3), true) })
	if !slices.Equal(bn.Mean, []float64{0, 0, 0}) || !slices.Equal(bn.Var, []float64{1, 1, 1}) {
		t.Errorf("a Forward that panicked moved the running averages to %v and %v", bn.Mean, bn.Var)
	}
	bn.Forward(ones(4, 3), true)
	bn.Forward(ones(4, 3), false)
	testutil.MustPanic(t, "Backward after an evaluation", func() { bn.Backward(ones(4, 3)) })
	bn.Forward(ones(4, 3), true)
	for _, shape := range [][]int{{3}, {5, 3}, {4, 2}, {3, 4}, {4, 3, 1}} {
		testutil.MustPanic(t, fmt.Sprintf("Backward of dy %v after a batch of 4", shape), func() { bn.Backward(ones(shape...)) })
	}
	if !testutil.IsZero(bn.Gain.Grad.Data) || !testutil.IsZero(bn.Bias.Grad.Data) {
		t.Errorf("a Backward that panicked wrote gradients: %v, %v", bn.Gain.Grad.Data, bn.Bias.Grad.Data)
	}
}
