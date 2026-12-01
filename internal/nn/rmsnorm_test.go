package nn

import (
	"math"
	"slices"
	"testing"

	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// The tests of RMSNorm, derivation 1 of tasks/11-modern.md (step 4). Those that
// it shares with LayerNorm and BatchNorm run it through testNorms.

// newTestRMSNorm is newTestLayerNorm without β: an RMSNorm of rows of h
// numbers with its γ, from N(1, 0.3²), and its batch x and probe r, so that a
// seed gives both norms the same rows. A γ of 1 would hide a backward that
// leaves it out, and rows whose r is near 1 one that leaves out r.
func newTestRMSNorm(seed uint64, b, h int) (l *RMSNorm, x, r *tensor.Tensor) {
	ln, x, r := newTestLayerNorm(seed, b, h)
	l = NewRMSNorm(h)
	copy(l.Gain.W.Data, ln.Gain.W.Data)
	return l, x, r
}

// rmsNorm64 is derivation 1 for one row x, in float64: ms and r of x with the
// ε given, and γ·x̂.
func rmsNorm64(x []float32, gamma []float32, eps float64) (y []float64, ms, r float64) {
	for _, v := range x {
		ms += float64(v) * float64(v)
	}
	ms /= float64(len(x))
	r = 1 / math.Sqrt(ms+eps)
	for j, v := range x {
		y = append(y, float64(gamma[j])*float64(v)*r)
	}
	return y, ms, r
}

// centeredRows returns b rows of h numbers from N(0, 1) from seed, row i
// scaled by stds[i%len(stds)]: rows whose mean square is about the square of
// their scale, which an offset would raise.
func centeredRows(seed uint64, b, h int, stds []float64) *tensor.Tensor {
	x := tensor.Randn(tensor.NewRNG(seed), b, h)
	for i := range b {
		for j := range h {
			x.Data[i*h+j] *= float32(stds[i%len(stds)])
		}
	}
	return x
}

// TestRMSNormForward: Y is derivation 1 computed in float64 from the rows, to
// the float32 rounding of Y and of x̂, on rows of scales 1, 10⁻², 10⁻³ (where
// ε is felt) and 10², with a random γ. And with γ = 1 every row of Y has the
// mean square ms/(ms + ε), with ms that of the row: 1 for a row whose ms is
// far above ε, and less where ε is felt. Its mean is not 0: RMSNorm does not
// center.
func TestRMSNormForward(t *testing.T) {
	const b, h = 8, 16
	stds := []float64{1, 1e-2, 1e-3, 1e2}
	x := scaledRows(1, b, h, stds)
	l, _, _ := newTestRMSNorm(2, b, h)
	plain := NewRMSNorm(h)
	y, yPlain := l.Forward(x, true), plain.Forward(x, true)
	var largestMean float64
	for i := range b {
		row := x.Data[i*h : (i+1)*h]
		want, ms, _ := rmsNorm64(row, l.Gain.W.Data, NormEps)
		for j, w := range want {
			if got := float64(y.Data[i*h+j]); !(math.Abs(got-w) <= 0x1p-22*max(1, math.Abs(w))) {
				t.Errorf("row %d (scale %v), column %d: y = %v, derivation 1 gives %v", i, stds[i%len(stds)], j, got, w)
			}
		}
		var mean, second float64
		for _, v := range yPlain.Data[i*h : (i+1)*h] {
			mean, second = mean+float64(v), second+float64(v)*float64(v)
		}
		mean, second = mean/h, second/h
		wantMS := ms / (ms + NormEps)
		largestMean = max(largestMean, math.Abs(mean))
		t.Logf("row %d: ms = %.3g, the mean square of the scaled row %.7f, ms/(ms + ε) = %.7f, its mean %.3f", i, ms, second, wantMS, mean)
		if !(math.Abs(second-wantMS) <= 0x1p-21*wantMS) {
			t.Errorf("row %d (ms = %v), γ = 1: mean square %v, want ms/(ms + ε) = %v", i, ms, second, wantMS)
		}
	}
	if !(largestMean > 0.1) { // scaledRows shifts each row by about its scale
		t.Errorf("every row of Y has a mean within %v of 0, as if RMSNorm centered it", largestMean)
	}
}

// TestRMSNormInvariance (derivation 1): RMSNorm keeps one of LayerNorm's two
// invariances.
//
//   - A scale: RMS(a·x) is RMS(x) with ε/a² in place of ε, for a = 10⁻² and
//     10², to the float32 rounding of a·x and of Y, on rows of scale 1 and
//     10⁻² with a random γ. On rows of scale 1, RMS(10²·x) is RMS(x) to
//     10⁻⁴: they differ by about x̂·ε/2ms. In the three other cases a row of
//     scale 10⁻², before or after the scaling, has ε at a tenth of its ms, and
//     the two differ by more than 1%.
//   - Not a shift: RMS(x + 1) moves from RMS(x) by more than 0.1 on rows of
//     scale 1, where LayerNorm(x + 1) is LayerNorm(x) to 10⁻⁵, the rounding of
//     x + 1 in float32.
func TestRMSNormInvariance(t *testing.T) {
	const b, h = 8, 16
	stds := []float64{1, 1e-2}
	x := centeredRows(3, b, h, stds)
	l, _, _ := newTestRMSNorm(4, b, h)
	y := clone(l.Forward(x, true)) // the layer's own, until its next Forward
	for _, a := range []float64{1e-2, 1e2} {
		ya := l.Forward(x.Scale(float32(a)), true)
		for i := range b {
			row := x.Data[i*h : (i+1)*h]
			want, _, _ := rmsNorm64(row, l.Gain.W.Data, NormEps/(a*a))
			var worst, moved float64 // against the formula, and against RMS(x)
			for j, w := range want {
				got := float64(ya.Data[i*h+j])
				worst = max(worst, math.Abs(got-w)/max(1, math.Abs(w)))
				moved = max(moved, math.Abs(got-float64(y.Data[i*h+j])))
			}
			if !(worst <= 0x1p-21) {
				t.Errorf("a = %v, row %d (scale %v): RMS(a·x) differs from RMS(x) with ε/a² by %v relative", a, i, stds[i%len(stds)], worst)
			}
			std := stds[i%len(stds)]
			if invariant := std == 1 && a > 1; invariant && !(moved <= 1e-4) || !invariant && !(moved > 1e-2) {
				t.Errorf("a = %v, row %d (scale %v): RMS(a·x) moves from RMS(x) by %v", a, i, std, moved)
			}
		}
	}

	ln := NewLayerNorm(h)
	copy(ln.Gain.W.Data, l.Gain.W.Data)
	lnY := clone(ln.Forward(x, true))
	shifted := tensor.FromSlice(slices.Clone(x.Data), b, h)
	for k := range shifted.Data {
		shifted.Data[k]++
	}
	rmsMoved, lnMoved := l.Forward(shifted, true), ln.Forward(shifted, true)
	for i := range b {
		if stds[i%len(stds)] != 1 {
			continue
		}
		var rms, layer float64
		for j := range h {
			k := i*h + j
			rms = max(rms, math.Abs(float64(rmsMoved.Data[k]-y.Data[k])))
			layer = max(layer, math.Abs(float64(lnMoved.Data[k]-lnY.Data[k])))
		}
		t.Logf("row %d: x + 1 moves RMSNorm's row by %.3f, LayerNorm's by %.1e", i, rms, layer)
		if !(rms > 0.1) || !(layer <= 1e-5) {
			t.Errorf("row %d: x + 1 moves RMSNorm's row by %v and LayerNorm's by %v; want more than 0.1, and at most 10⁻⁵", i, rms, layer)
		}
	}
}

// TestRMSNormZeroRow: a row of zeros has ms = 0, so r = 1/√ε, and its x̂ and
// Y are 0, exactly. Its gradient is r·dx̂, to the bit, since x̂ = 0 leaves
// nothing else: the row is scaled by 1/√ε, not normalized. The other rows are
// normalized as usual.
func TestRMSNormZeroRow(t *testing.T) {
	l, x, r := newTestRMSNorm(5, 3, 6)
	clear(x.Data[:6])
	y := l.Forward(x, true)
	if !testutil.IsZero(y.Data[:6]) || !testutil.IsZero(l.xhat.Data[:6]) {
		t.Errorf("a row of zeros gives y = %v and x̂ = %v, want zeros", y.Data[:6], l.xhat.Data[:6])
	}
	if testutil.IsZero(y.Data[6:12]) {
		t.Error("a row of other numbers gives zeros too")
	}
	dx := l.Backward(r)
	for j := range 6 {
		want := float32(1 / math.Sqrt(NormEps) * (float64(r.Data[j]) * float64(l.Gain.W.Data[j])))
		if dx.Data[j] != want {
			t.Errorf("a row of zeros, column %d: dx = %v, want r·dx̂ = %v", j, dx.Data[j], want)
		}
	}
}

// TestRMSNormNonFinite: a row with a NaN gives NaN in every entry of that row.
// A row with an infinity gives NaN at it and 0 at every finite entry, since
// its r is 0 (RMSNorm.Forward). The other rows are what they are without
// either.
func TestRMSNormNonFinite(t *testing.T) {
	l, x, _ := newTestRMSNorm(6, 3, 4)
	want := slices.Clone(l.Forward(x, true).Data[8:]) // the layer's own, until its next Forward
	nan := func(v float32) bool { return math.IsNaN(float64(v)) }
	for _, bad := range []float32{float32(math.NaN()), float32(math.Inf(1)), float32(math.Inf(-1))} {
		xb := tensor.FromSlice(slices.Clone(x.Data), 3, 4)
		xb.Data[1], xb.Data[6] = bad, bad
		y := l.Forward(xb, true)
		for i := range 2 {
			row := y.Data[i*4 : (i+1)*4]
			for j, v := range row {
				switch {
				case math.IsNaN(float64(bad)) && !nan(v):
					t.Errorf("row %d with NaN, column %d: y = %v, want NaN", i, j, v)
				case !math.IsNaN(float64(bad)) && i*4+j == []int{1, 6}[i] && !nan(v):
					t.Errorf("row %d with %v: y = %v at the infinity, want NaN", i, bad, v)
				case !math.IsNaN(float64(bad)) && i*4+j != []int{1, 6}[i] && v != 0:
					t.Errorf("row %d with %v, column %d: y = %v, want 0", i, bad, j, v)
				}
			}
		}
		if !slices.Equal(y.Data[8:], want) {
			t.Errorf("with %v in other rows, the last row is %v, want %v", bad, y.Data[8:], want)
		}
	}
}

// TestRMSNormGradCheck checks dX and dγ through the probe loss with phase 4's
// step and tolerance for a forward pass that rounds to float32, which
// TestNormGradCheckStep measures for every norm (D12 of tasks/05-deep.md).
func TestRMSNormGradCheck(t *testing.T) {
	l, x, r := newTestRMSNorm(7, 5, 6)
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

// TestRMSNormGradient (derivation 1): what RMSNorm's dx keeps of LayerNorm's,
// and what it drops.
//
//   - It is orthogonal to x̂ up to ε, since the scaling undoes a change of
//     scale: Σⱼ x̂ⱼ·dxⱼ = r·(Σⱼ x̂ⱼ·dx̂ⱼ)·ε/(ms + ε). On rows of mean square
//     about 1 that is under 10⁻⁴ of |x̂|·|dx|; on rows of mean square ε it is
//     half of r·Σⱼ x̂ⱼ·dx̂ⱼ, and Backward gives the formula's number to 10⁻⁴.
//   - It does not sum to 0, since a shift is not undone: Σⱼ dxⱼ =
//     r·(Σⱼ dx̂ⱼ − mean(dx̂ ⊙ x̂)·Σⱼ x̂ⱼ), which Backward gives to the float32
//     rounding of its entries. Where LayerNorm's sums are 2⁻²² of Σⱼ |dxⱼ| or
//     less, the largest of these is above a tenth of it.
func TestRMSNormGradient(t *testing.T) {
	const b, h = 8, 16
	stds := []float64{1, math.Sqrt(NormEps)}
	x := centeredRows(8, b, h, stds)
	l, _, r := newTestRMSNorm(9, b, h)
	dx := normGrads(l, x, r)
	var uncentered float64 // the largest |Σⱼ dxⱼ| / Σⱼ |dxⱼ| of a row
	for i := range b {
		var sum, abs, dot, xx, dd, dotHat, sumHat, sumXHat float64
		_, ms, ri := rmsNorm64(x.Data[i*h:(i+1)*h], l.Gain.W.Data, NormEps)
		for j := range h {
			k := i*h + j
			xh, d := float64(l.xhat.Data[k]), float64(dx.Data[k])
			dxh := float64(r.Data[k]) * float64(l.Gain.W.Data[j])
			sum, abs = sum+d, abs+math.Abs(d)
			dot, xx, dd = dot+xh*d, xx+xh*xh, dd+d*d
			dotHat, sumHat, sumXHat = dotHat+xh*dxh, sumHat+dxh, sumXHat+xh
		}
		want := ri * dotHat * NormEps / (ms + NormEps)
		cos := dot / math.Sqrt(xx*dd)
		wantSum := ri * (sumHat - dotHat/h*sumXHat)
		t.Logf("row %d: ms = %.2g, x̂·dx = %.3e, the formula %.3e, cos = %.1e; Σdx = %.3e, the formula %.3e, against Σ|dx| = %.3e",
			i, ms, dot, want, cos, sum, wantSum, abs)
		std := stds[i%len(stds)]
		if std == 1 && !(math.Abs(cos) <= 1e-4) || std < 1 && !(math.Abs(dot-want) <= 1e-4*math.Abs(want)) {
			t.Errorf("row %d (ms = %v): x̂·dx = %v, cos %v; want the formula's %v", i, ms, dot, cos, want)
		}
		if !(math.Abs(sum-wantSum) <= 0x1p-22*abs) {
			t.Errorf("row %d: dX sums to %v, the formula gives %v, against Σ|dx| = %v", i, sum, wantSum, abs)
		}
		uncentered = max(uncentered, math.Abs(sum)/abs)
	}
	if !(uncentered > 0.1) {
		t.Errorf("every row of dX sums to %v of Σ|dx| or less, as if RMSNorm centered its rows", uncentered)
	}
}

// TestRMSNormGradCheckCatchesBugs: planted bugs, each written as the right
// gradient with one term put back or taken out:
//   - LayerNorm's dx, with the mean term put back (− r·mean(dx̂)), the one term
//     that RMSNorm drops;
//   - dx without the projection term (+ r·x̂·mean(dx̂ ⊙ x̂));
//   - dx without the factor r (÷ r);
//   - dγ without x̂: the column sums of dY.
//
// The rows of newTestRMSNorm have r near ½ and γ ≠ 1, so that each fails the
// check by far more than its tolerance.
func TestRMSNormGradCheckCatchesBugs(t *testing.T) {
	const b, h = 5, 6
	l, x, r := newTestRMSNorm(10, b, h)
	dx := normGrads(l, x, r)
	withMean, noProjection, noR := tensor.New(b, h), tensor.New(b, h), tensor.New(b, h)
	sums := make([]float32, h)
	for i := range b {
		var meanD, meanDX float64
		for j := range h {
			d := float64(r.Data[i*h+j]) * float64(l.Gain.W.Data[j])
			meanD += d / h
			meanDX += d * float64(l.xhat.Data[i*h+j]) / h
			sums[j] += r.Data[i*h+j]
		}
		for j := range h {
			k := i*h + j
			withMean.Data[k] = dx.Data[k] - float32(l.r[i]*meanD)
			noProjection.Data[k] = dx.Data[k] + float32(l.r[i]*float64(l.xhat.Data[k])*meanDX)
			noR.Data[k] = float32(float64(dx.Data[k]) / l.r[i])
		}
	}
	f := func() float64 { return testutil.Probe(r, l.Forward(x, true)) }
	for _, bug := range []checked{
		{"LayerNorm's mean term", x.Data, withMean.Data},
		{"no projection term", x.Data, noProjection.Data},
		{"no factor r", x.Data, noR.Data},
		{"dγ without x̂", l.Gain.W.Data, sums},
	} {
		err := testutil.GradCheck(f, bug.x, bug.g, testutil.GradStep32)
		t.Logf("%s: error %.2f", bug.name, err)
		if !(err > 100*testutil.GradTol32) {
			t.Errorf("%s: error %v, want far above the tolerance %v", bug.name, err, testutil.GradTol32)
		}
	}
}

// TestRMSNormAllocates (D10 of tasks/08-tinystories.md): after its first call,
// a Forward and a Backward allocate no tensor. Two batches below
// tensor.ParallelWork run on one goroutine: they allocate the same bytes, so no
// buffer grows with the batch, and at most as often as LayerNorm's do; what is
// left is the closures of the loops. A third, of b·h = ParallelWork, runs on
// every core, where the goroutines of the parallel loops allocate too, by an
// amount that varies from run to run (882 to 1,554 bytes measured): it
// allocates fewer bytes than its Y. Each count is the least of three
// measurements (testutil.LeastAllocated), so that what the runtime allocates
// on its own under load does not count.
func TestRMSNormAllocates(t *testing.T) {
	first := -1.0
	for _, s := range []struct{ b, h int }{{5, 6}, {parRows, parCols}, {64, 512}} {
		ln, x, r := newTestLayerNorm(12, s.b, s.h)
		rms, _, _ := newTestRMSNorm(12, s.b, s.h)
		lnAllocs, _ := testutil.LeastAllocated(3, 10, func() {
			ln.Forward(x, true)
			ln.Backward(r)
		})
		allocs, bytes := testutil.LeastAllocated(3, 10, func() {
			rms.Forward(x, true)
			rms.Backward(r)
		})
		y := float64(4 * s.b * s.h)
		t.Logf("%d rows of %d: %.0f allocations, %.0f bytes a pass; LayerNorm's %.0f allocations; Y is %.0f bytes", s.b, s.h, allocs, bytes, lnAllocs, y)
		if s.b*s.h >= tensor.ParallelWork {
			if !(bytes < y) {
				t.Errorf("%d rows of %d, on every core: %.0f bytes a pass, want fewer than a Y's %.0f", s.b, s.h, bytes, y)
			}
			continue
		}
		if first < 0 {
			first = bytes
		}
		if allocs > lnAllocs || bytes != first {
			t.Errorf("%d rows of %d: %.0f allocations, %.0f bytes a pass; want at most LayerNorm's %.0f, and the %.0f bytes of the smaller batch",
				s.b, s.h, allocs, bytes, lnAllocs, first)
		}
	}
}
