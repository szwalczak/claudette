package nn

import (
	"math"
	"slices"
	"testing"

	"llm/internal/tensor"
	"llm/internal/testutil"
)

// The experiments of step 5 of phase 3, on SoftmaxCrossEntropy: their
// derivations are those of tasks/03-bigram.md, whose Results record their
// numbers.

// TestGradCheckStep measures the error of the gradient check (derivation 9)
// against the step h, on the weighted N(0, 3²) batch of
// TestSoftmaxCrossEntropyGradCheck, dividing by the realized step and by the
// nominal 2h. The realized error is the truncation, h²/6·|f‴|, down to the
// rounding of g to float32, 2⁻²⁵·|g|. The nominal one also carries the rounding
// of xᵢ ± h to float32, up to ulp(xᵢ)/2h relative, which grows as h shrinks: at
// testutil.GradStep it would fail a correct gradient.
func TestGradCheckStep(t *testing.T) {
	testutil.Experiment(t)
	logits, y, w := gradBatch()
	_, dz := lossAndGrad(logits, y, w)
	f := func() float64 { return SoftmaxCrossEntropy(logits, y, w, nil) }
	steps := []float64{1e-1, 1e-2, 1e-3, 1e-4, 1e-5}
	var realized, nominal []float64
	for _, h := range steps {
		var errR, errN float64
		for i := range logits.Data {
			r, n := testutil.CentralDiff32(f, logits.Data, i, h)
			errR = max(errR, math.Abs(float64(dz.Data[i])-r))
			errN = max(errN, math.Abs(float64(dz.Data[i])-n))
		}
		realized, nominal = append(realized, errR), append(nominal, errN)
		t.Logf("h = %.0e: largest error %.2e (realized step), %.2e (nominal step)", h, errR, errN)
	}

	if ratio := realized[0] / realized[1]; !(ratio >= 50 && ratio <= 200) {
		t.Errorf("from h = 0.1 to 0.01 the error falls %.1f times, want about 100 (h²)", ratio)
	}
	if floor := realized[len(steps)-1]; !(floor <= 0x1p-25) {
		t.Errorf("error %v at h = %v, want the float32 rounding of g, ≤ 2⁻²⁵", floor, steps[len(steps)-1])
	}
	at := slices.Index(steps, testutil.GradStep)
	if !(realized[at] <= testutil.GradTol/100 && nominal[at] > testutil.GradTol) {
		t.Errorf("at h = %v: error %v (realized), %v (nominal); want the first far below %v and the second above it",
			testutil.GradStep, realized[at], nominal[at], testutil.GradTol)
	}
}

// naiveCE64 is −ln softmax(z)_y the textbook way, in float64: the exponentials
// of the raw logits, their sum, p, and then its log (derivation 5).
func naiveCE64(z []float32, y int) float64 {
	var s float64
	for _, x := range z {
		s += math.Exp(float64(x))
	}
	return -math.Log(math.Exp(float64(z[y])) / s)
}

// naiveCE32 is naiveCE64 in float32: every exponential, the sum, p and the log
// are rounded to float32. Go has no float32 exp; the float64 one rounded to
// float32 is what a correctly rounded float32 exp would return.
func naiveCE32(z []float32, y int) float32 {
	exp := func(x float32) float32 { return float32(math.Exp(float64(x))) }
	var s float32
	for _, x := range z {
		s += exp(x)
	}
	return -float32(math.Log(float64(exp(z[y]) / s)))
}

// naiveResult tallies the naive losses of one precision against
// SoftmaxCrossEntropy.
type naiveResult struct {
	broken int     // rows with a loss of ±Inf or NaN
	maxErr float64 // the largest |naive − stable| over the other rows
}

func (r *naiveResult) add(naive, stable float64) {
	if math.IsNaN(naive) || math.IsInf(naive, 0) {
		r.broken++
		return
	}
	r.maxErr = max(r.maxErr, math.Abs(naive-stable))
}

// TestNaiveSoftmax (derivation 5): the loss of 1,000 rows of 65 logits from
// N(0, scale²), computed naively in float32 and float64 against
// SoftmaxCrossEntropy. The naive form breaks when the exponentials overflow,
// above 88.7 in float32 and 709.8 in float64: the sum becomes +Inf, so p is 0
// (loss +Inf) or Inf/Inf (NaN). It is also wrong when they underflow: p = 0 for
// a target whose logit is far below the others.
func TestNaiveSoftmax(t *testing.T) {
	testutil.Experiment(t)
	const b, v = 1000, 65
	var broken32, broken64 []int // per scale
	for _, scale := range []float32{1, 10, 100, 1000} {
		logits, y := randomBatch(8, b, v, scale)
		var r32, r64 naiveResult
		var mean float64
		for k := range b {
			row := logits.Data[k*v : (k+1)*v]
			stable := SoftmaxCrossEntropy(tensor.FromSlice(row, 1, v), y[k:k+1], nil, nil)
			if math.IsNaN(stable) || math.IsInf(stable, 0) {
				t.Fatalf("scale %v, row %d: SoftmaxCrossEntropy gives %v", scale, k, stable)
			}
			mean += stable / b
			r32.add(float64(naiveCE32(row, y[k])), stable)
			r64.add(naiveCE64(row, y[k]), stable)
		}
		t.Logf("scale %4v: mean loss %8.3f; float32 %4d rows broken, largest error of the rest %.1e; float64 %4d broken, %.1e",
			scale, mean, r32.broken, r32.maxErr, r64.broken, r64.maxErr)
		broken32, broken64 = append(broken32, r32.broken), append(broken64, r64.broken)
		if scale == 1 && !(r32.maxErr <= 1e-5 && r64.maxErr <= 1e-12) {
			t.Errorf("scale 1: the naive losses are off by %v (float32) and %v (float64)", r32.maxErr, r64.maxErr)
		}
	}
	// The scales 1, 10, 100, 1000: float32 breaks first at 100, float64 at 1000.
	if broken32[1] != 0 || broken32[2] == 0 {
		t.Errorf("float32 broken rows per scale %v, want none at 10 and some at 100", broken32)
	}
	if broken64[2] != 0 || broken64[3] == 0 {
		t.Errorf("float64 broken rows per scale %v, want none at 100 and some at 1000", broken64)
	}

	// The two failures on one row: overflow (NaN or +Inf) and underflow (+Inf).
	for _, c := range []struct {
		z []float32
		y int
	}{{[]float32{1000, 0}, 0}, {[]float32{1000, 0}, 1}, {[]float32{-1000, 0}, 0}} {
		t.Logf("logits %v, target %d: naive %v, SoftmaxCrossEntropy %v",
			c.z, c.y, naiveCE64(c.z, c.y), SoftmaxCrossEntropy(tensor.FromSlice(c.z, 1, 2), []int{c.y}, nil, nil))
	}
}

// The experiments of phase 4 (tasks/04-mlp.md).

// TestLinearGradCheckStep measures the error of the gradient check of Linear
// (derivation 11) against the step h, through the probe loss, on the layer of
// TestLinearGradCheck (a batch of 5 through 4×3) and on a larger one (16
// through 32×16). The probe loss is linear in every number that the check
// moves, so the central difference has no truncation error: what is left is
// the float32 rounding of the layer's outputs divided by the step. Moving a
// number by h moves every output it enters by h times a weight or an input,
// and their rounding grows with them, so E(h) ≈ δ₀/h + E∞: the error falls as
// 1/h up to h ≈ 0.1, then levels off near E∞, the rounding (2⁻²⁴ relative) of
// outputs of order 1.
func TestLinearGradCheckStep(t *testing.T) {
	testutil.Experiment(t)
	steps := []float64{1e-4, 1e-3, 1e-2, 1e-1, 1, 10}
	for _, size := range []struct{ b, in, out int }{{5, 4, 3}, {16, 32, 16}} {
		l, x, r := newTestLinear(1, size.b, size.in, size.out)
		dx := linearGrads(l, x, r)
		f := func() float64 { return probe(r, l.Forward(x)) }
		var errs []float64
		for _, h := range steps {
			var err float64
			for _, p := range linearChecks(l, x, dx) {
				err = max(err, testutil.GradCheck(f, p.x, p.g, h))
			}
			errs = append(errs, err)
			t.Logf("batch %d through %d×%d, h = %.0e: largest error %.1e, h·error %.1e",
				size.b, size.in, size.out, h, err, h*err)
		}
		at3, at1 := slices.Index(steps, 1e-3), slices.Index(steps, linearStep)
		if ratio := errs[at3] / errs[at1]; !(ratio >= 100 && ratio <= 10000) {
			t.Errorf("batch %d: from h = 10⁻³ to 1 the error falls %.0f times, want about 1000 (1/h)", size.b, ratio)
		}
		if !(errs[at1] <= linearTol/10) {
			t.Errorf("batch %d: error %v at h = 1, want ten times below the tolerance %v", size.b, errs[at1], linearTol)
		}
	}
}

// BenchmarkLinear times the two linear layers of the main model (D4), on a
// batch of B = 64: the hidden layer, n·d = 128 inputs to H = 256 units, and
// the output layer, 256 to V = 65 logits. forward and backward are Linear's
// passes, with GFLOPS from derivation 2's count (2·B·I·O and 4·B·I·O); matmul
// is the forward product alone, as phase 1 measured MatMul; copies are the two
// transposed copies that Backward makes for MatMul, Xᵀ and Wᵀ, whose share is
// D4's question (step 3's Results: the kernels are decided in step 8).
//
//	go test -run '^$' -bench Linear ./internal/nn
func BenchmarkLinear(b *testing.B) {
	for _, layer := range []struct {
		name    string
		in, out int
	}{{"hidden", 128, 256}, {"output", 256, 65}} {
		const batch = 64
		rng := tensor.NewRNG(1)
		l := NewLinear(layer.in, layer.out, 1/float32(math.Sqrt(float64(layer.in))), rng)
		x, dy := tensor.Randn(rng, batch, layer.in), tensor.Randn(rng, batch, layer.out)
		flops := 2 * float64(batch*layer.in*layer.out)
		gflops := func(b *testing.B, perOp float64) {
			b.ReportMetric(perOp*float64(b.N)/b.Elapsed().Seconds()/1e9, "GFLOPS")
		}
		b.Run(layer.name+"/forward", func(b *testing.B) {
			for b.Loop() {
				l.Forward(x)
			}
			gflops(b, flops)
		})
		b.Run(layer.name+"/backward", func(b *testing.B) {
			l.Forward(x)
			for b.Loop() {
				l.Backward(dy)
			}
			gflops(b, 2*flops)
		})
		b.Run(layer.name+"/matmul", func(b *testing.B) {
			for b.Loop() {
				tensor.MatMul(x, l.W.W)
			}
			gflops(b, flops)
		})
		b.Run(layer.name+"/copies", func(b *testing.B) {
			for b.Loop() {
				x.Transpose(0, 1).Contiguous()
				l.W.W.Transpose(0, 1).Contiguous()
			}
		})
	}
}
