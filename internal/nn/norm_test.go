package nn

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"llm/internal/tensor"
	"llm/internal/testutil"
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

// layerNormGrads runs a forward and a backward pass of l on x with dY = r,
// from zero gradients, and returns dX.
func layerNormGrads(l *LayerNorm, x, r *tensor.Tensor) *tensor.Tensor {
	l.Gain.ZeroGrad()
	l.Bias.ZeroGrad()
	l.Forward(x, true)
	return l.Backward(r)
}

// layerNormChecks are the tensors of a gradient check of l on x: x with dx,
// and γ and β with the gradients that Backward added.
func layerNormChecks(l *LayerNorm, x, dx *tensor.Tensor) []checked {
	return []checked{{"x", x.Data, dx.Data}, {"γ", l.Gain.W.Data, l.Gain.Grad.Data}, {"β", l.Bias.W.Data, l.Bias.Grad.Data}}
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
	y := l.Forward(x, true)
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
	want := l.Forward(x, true).Data[8:]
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
// which TestLayerNormGradCheckStep measured to fit LayerNorm (D12).
func TestLayerNormGradCheck(t *testing.T) {
	l, x, r := newTestLayerNorm(7, 5, 6)
	dx := layerNormGrads(l, x, r)
	f := func() float64 { return probe(r, l.Forward(x, true)) }
	for _, p := range layerNormChecks(l, x, dx) {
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
	dx := layerNormGrads(l, x, r)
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
	dx := layerNormGrads(l, x, r)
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
	f := func() float64 { return probe(r, l.Forward(x, true)) }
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

// TestLayerNormModes (D5): Forward ignores the mode, so training and
// evaluation give the same Y to the bit, and a Backward follows either with
// the same dX and gradients.
func TestLayerNormModes(t *testing.T) {
	l, x, r := newTestLayerNorm(11, 5, 6)
	var results [][]float32
	for _, train := range []bool{true, false} {
		l.Gain.ZeroGrad()
		l.Bias.ZeroGrad()
		y := l.Forward(x, train)
		results = append(results, slices.Concat(y.Data, l.Backward(r).Data, l.Gain.Grad.Data, l.Bias.Grad.Data))
	}
	if !slices.Equal(results[0], results[1]) {
		t.Error("training and evaluation give different results")
	}
}

// TestLayerNormGradientsAccumulate (D3): a second Backward adds the same
// gradients again, so Gain.Grad and Bias.Grad double, exactly, and dX is the
// same both times. Backward uses the last Forward: after Forward(x₁) and
// Forward(x₂) it is the gradient of x₂.
func TestLayerNormGradientsAccumulate(t *testing.T) {
	l, x, r := newTestLayerNorm(12, 5, 6)
	dx := layerNormGrads(l, x, r)
	once := slices.Concat(l.Gain.Grad.Data, l.Bias.Grad.Data)
	again := l.Backward(r)
	for i, g := range slices.Concat(l.Gain.Grad.Data, l.Bias.Grad.Data) {
		if g != 2*once[i] {
			t.Errorf("gradient %d is %v after two Backward calls, want 2·%v", i, g, once[i])
		}
	}
	if !slices.Equal(again.Data, dx.Data) {
		t.Errorf("the second Backward returns dX = %v, the first %v", again.Data, dx.Data)
	}

	_, other, _ := newTestLayerNorm(13, 5, 6)
	l.Gain.ZeroGrad()
	l.Bias.ZeroGrad()
	l.Forward(other, true)
	l.Forward(x, true)
	got := l.Backward(r)
	if !slices.Equal(got.Data, dx.Data) || !slices.Equal(slices.Concat(l.Gain.Grad.Data, l.Bias.Grad.Data), once) {
		t.Error("after Forward(other), Forward(x), Backward gives other gradients than those of x")
	}
}

// TestLayerNormReadsViews: an x or a dY that is a view gives the Y, dX and
// gradients of its contiguous copy, bit for bit.
func TestLayerNormReadsViews(t *testing.T) {
	l, x, r := newTestLayerNorm(14, 5, 6)
	run := func(x, r *tensor.Tensor) []float32 {
		y := l.Forward(x, true).Data
		dx := layerNormGrads(l, x, r).Data
		return slices.Concat(y, dx, l.Gain.Grad.Data, l.Bias.Grad.Data)
	}
	want := run(x, r)
	if got := run(asView(x), r); !slices.Equal(got, want) {
		t.Error("a view of x gives other results than its contiguous copy")
	}
	if got := run(x, asView(r)); !slices.Equal(got, want) {
		t.Error("a view of dY gives other results than its contiguous copy")
	}
}

// TestLayerNormBadInputPanics: NewLayerNorm of no columns; Forward of an x
// that is not a matrix with H columns; Backward before any Forward, and of a
// dY whose shape is not that of the last Forward's x, before any gradient is
// written.
func TestLayerNormBadInputPanics(t *testing.T) {
	testutil.MustPanic(t, "NewLayerNorm(0)", func() { NewLayerNorm(0) })
	l := NewLayerNorm(3)
	testutil.MustPanic(t, "Backward before Forward", func() { l.Backward(tensor.New(4, 3)) })
	for _, shape := range [][]int{{3}, {4, 2}, {4, 3, 1}} {
		testutil.MustPanic(t, fmt.Sprintf("Forward of x %v", shape), func() { l.Forward(tensor.New(shape...), true) })
	}
	l.Forward(ones(4, 3), true)
	for _, shape := range [][]int{{3}, {5, 3}, {4, 2}, {3, 4}, {4, 3, 1}} {
		testutil.MustPanic(t, fmt.Sprintf("Backward of dy %v after a batch of 4", shape), func() { l.Backward(ones(shape...)) })
	}
	if !testutil.IsZero(l.Gain.Grad.Data) || !testutil.IsZero(l.Bias.Grad.Data) {
		t.Errorf("a Backward that panicked wrote gradients: %v, %v", l.Gain.Grad.Data, l.Bias.Grad.Data)
	}
}
