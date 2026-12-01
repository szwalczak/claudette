package nn

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// The experiments of step 5 of phase 3, on SoftmaxCrossEntropy: their
// derivations are those of tasks/03-bigram.md, whose Results record their
// numbers.

// TestGradCheckStep measures the error of the gradient check (derivation 9)
// against the step h, on the weighted N(0, 3²) batch of
// TestSoftmaxCrossEntropyGradCheck, dividing by the realized step and by the
// nominal 2h. The realized error is the truncation, h²/6·|f‴|, down to the
// rounding of g to float32, 2⁻²⁵·|g| (every |g| is below 1, so the errors are
// absolute). The nominal one also carries the rounding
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
		errR, errN := testutil.GradCheckSteps(f, logits.Data, dz.Data, h)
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
		f := func() float64 { return testutil.Probe(r, l.Forward(x)) }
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

// chain is Linear → activation → Linear: the MLP of step 6 without its
// embedding and its loss, at the sizes of that step's gradient check (B = 5
// contexts of n·d = 12 inputs, H = 6, V = 7).
type chain struct {
	hidden, out *Linear
	act         Activation
}

// newChain returns a chain through act, an input x from N(0, 1) (the
// embeddings of D5) and a probe r, all from seed. W₁ is N(0, 1/12) (D5), W₂
// N(0, 0.5²) and both biases N(0, 0.3²), so that every gradient is non-zero.
func newChain(seed uint64, act Activation) (c *chain, x, r *tensor.Tensor) {
	rng := tensor.NewRNG(seed)
	c = &chain{NewLinear(12, 6, float32(1/math.Sqrt(12)), rng), NewLinear(6, 7, 0.5, rng), act}
	copy(c.hidden.B.W.Data, tensor.Randn(rng, 6).Scale(0.3).Data)
	copy(c.out.B.W.Data, tensor.Randn(rng, 7).Scale(0.3).Data)
	return c, tensor.Randn(rng, 5, 12), tensor.Randn(rng, 5, 7)
}

func (c *chain) forward(x *tensor.Tensor) *tensor.Tensor {
	return c.out.Forward(c.act.Forward(c.hidden.Forward(x)))
}

// checks runs a forward and a backward pass on x with dY = r, from zero
// gradients, and returns the tensors of a gradient check: x and the four
// parameters, with their gradients.
func (c *chain) checks(x, r *tensor.Tensor) []checked {
	for _, p := range []*Param{c.hidden.W, c.hidden.B, c.out.W, c.out.B} {
		p.ZeroGrad()
	}
	c.forward(x)
	dx := c.hidden.Backward(c.act.Backward(c.out.Backward(r)))
	return []checked{
		{"x", x.Data, dx.Data},
		{"W₁", c.hidden.W.W.Data, c.hidden.W.Grad.Data}, {"b₁", c.hidden.B.W.Data, c.hidden.B.Grad.Data},
		{"W₂", c.out.W.W.Data, c.out.W.Grad.Data}, {"b₂", c.out.B.W.Data, c.out.B.Grad.Data},
	}
}

// TestActivationGradCheckStep measures the error of the gradient check
// (derivation 11) against the step h, dividing by the realized and by the
// nominal step, as the largest over 8 seeds: for Tanh and GELU alone, through
// the probe loss on 16 × 32 inputs from N(0, 2²), and for a chain
// Linear → activation → Linear (x and all four parameters). f is nonlinear in
// what the check moves, so the truncation error h²·|f‴|/6 is back at large
// steps, while the float32 rounding of the forward pass, δ/h, grows at small
// ones. The chain's floor is higher than an activation's: its matrix products
// sum in float32, and moving one number re-rounds every output it reaches.
// The floor near h = 5·10⁻³ fixes testutil.GradStep32 and GradTol32, a
// tolerance ten times above it.
func TestActivationGradCheckStep(t *testing.T) {
	testutil.Experiment(t)
	const seeds = 8
	steps := []float64{1e-1, 3e-2, 1e-2, 5e-3, 3e-3, 1e-3, 3e-4, 1e-4}
	// A setup builds, from a seed, the f of a gradient check and the tensors
	// it moves, with their gradients.
	type setup func(seed uint64) (f func() float64, checks []checked)
	alone := func(i int) setup {
		return func(seed uint64) (func() float64, []checked) {
			a := newActivations()[i].a
			x, r := activationInputs(seed, 16, 32)
			a.Forward(x)
			dx := a.Backward(r)
			return func() float64 { return testutil.Probe(r, a.Forward(x)) }, []checked{{"x", x.Data, dx.Data}}
		}
	}
	inChain := func(i int) setup {
		return func(seed uint64) (func() float64, []checked) {
			c, x, r := newChain(seed, newActivations()[i].a)
			return func() float64 { return testutil.Probe(r, c.forward(x)) }, c.checks(x, r)
		}
	}
	type run struct {
		name  string
		setup setup
	}
	var runs []run
	for i, c := range newActivations() {
		runs = append(runs, run{c.name, alone(i)}, run{"Linear → " + c.name + " → Linear", inChain(i)})
	}

	at := func(h float64) int { return slices.Index(steps, h) }
	for _, run := range runs {
		realized, nominal := make([]float64, len(steps)), make([]float64, len(steps))
		for seed := range uint64(seeds) {
			f, checks := run.setup(seed + 1)
			for k, h := range steps {
				for _, p := range checks {
					r, n := testutil.GradCheckSteps(f, p.x, p.g, h)
					realized[k], nominal[k] = max(realized[k], r), max(nominal[k], n)
				}
			}
		}
		for k, h := range steps {
			t.Logf("%s, h = %.0e: largest error %.1e (realized step), %.1e (nominal step)", run.name, h, realized[k], nominal[k])
		}

		if ratio := realized[at(1e-1)] / realized[at(1e-2)]; !(ratio >= 50 && ratio <= 200) {
			t.Errorf("%s: from h = 0.1 to 0.01 the error falls %.0f times, want about 100 (h²)", run.name, ratio)
		}
		if ratio := realized[at(1e-4)] / realized[at(1e-3)]; !(ratio >= 3) {
			t.Errorf("%s: from h = 10⁻³ to 10⁻⁴ the error grows %.1f times, want several (1/h)", run.name, ratio)
		}
		if e := realized[at(testutil.GradStep32)]; !(e <= testutil.GradTol32/10) {
			t.Errorf("%s: error %v at h = %v, want ten times below the tolerance %v", run.name, e, testutil.GradStep32, testutil.GradTol32)
		}
		if e := realized[at(testutil.GradStep)]; !(e > testutil.GradTol) {
			t.Errorf("%s: error %v at phase 3's step %v, want above its tolerance %v", run.name, e, testutil.GradStep, testutil.GradTol)
		}
	}
}

// TestGELUTanhForm compares GELU's tanh form, as Forward and Backward compute
// it, with the exact GELU, x·Φ(x) with Φ(x) = ½·(1 + erf(x/√2)), and its
// derivative Φ(x) + x·φ(x), on x from −8 to 8 in steps of 10⁻³. Both
// differences stay below 10⁻³ (the prediction in Results), yet far above the
// float32 rounding: the two are different functions, and GPT-2's weights were
// trained with the tanh form, which is why phases 7 and 10 need it (D6).
func TestGELUTanhForm(t *testing.T) {
	testutil.Experiment(t)
	const n = 16001
	x := tensor.New(n)
	for i := range n {
		x.Data[i] = float32(-8 + float64(i)/1000)
	}
	var a GELU
	g, dg := a.Forward(x), a.Backward(ones(n))
	var worst, worstD, at, atD float64
	for i, xi := range x.Data {
		v := float64(xi)
		phi := 0.5 * (1 + math.Erf(v/math.Sqrt2))
		pdf := math.Exp(-v*v/2) / math.Sqrt(2*math.Pi)
		if d := math.Abs(float64(g.Data[i]) - v*phi); testutil.Larger(d, worst) {
			worst, at = d, v
		}
		if d := math.Abs(float64(dg.Data[i]) - (phi + v*pdf)); testutil.Larger(d, worstD) {
			worstD, atD = d, v
		}
	}
	t.Logf("largest |tanh form − x·Φ(x)| = %.2e at x = %.3f; of the derivatives %.2e at x = %.3f", worst, at, worstD, atD)
	if !(worst <= 1e-3 && worstD <= 1e-3) {
		t.Errorf("the tanh form differs from the exact GELU by %v, its derivative by %v; want both ≤ 10⁻³", worst, worstD)
	}
}

// The experiments of phase 5 (tasks/05-deep.md).

// TestNormGradCheckStep is the experiment of steps 5 and 6 of
// tasks/05-deep.md (D12): the error of the gradient check of LayerNorm, of
// RMSNorm, and of BatchNorm in training, alone through the probe loss against
// the step h, as TestActivationGradCheckStep measured it for an activation:
// the largest error over x, γ and β and 8 seeds, dividing by the realized and
// by the nominal step, on a batch of the small model's shape (B = 5 rows of
// H = 6) and on a larger one (16 rows of 32). A norm is linear in γ and β but
// not in x, so h = 1 does not apply, and E(h) has both of derivation 11's
// terms: truncation h²·|f‴|/6 at large steps and the float32 rounding of Y,
// δ/h, at small ones. Predicted before the run, for LayerNorm: the best step near
// 5·10⁻³ and a floor near 10⁻⁵; for BatchNorm, whose columns of 5 numbers
// have a σ that varies more than that of rows of 6, a floor 10 times
// LayerNorm's. The batches have a standard deviation of about 2, so r ≈ ½ and
// the curvature is small: the truncation shows only above 3·10⁻², and the h²
// law is asserted from 0.3 to 0.1. If the error at testutil.GradStep32 is ten
// times below GradTol32, the check of the norm uses phase 4's pair.
//
// The prediction for BatchNorm failed: its floor is 1.8 to 2.1 times
// LayerNorm's (step 6's Results), so it uses phase 4's pair too. RMSNorm
// (step 4 of tasks/11-modern.md) joined the experiment unpredicted: at
// GradStep32 its error is 2.6·10⁻⁵ and 5.7·10⁻⁵, so it uses the pair as well.
func TestNormGradCheckStep(t *testing.T) {
	testutil.Experiment(t)
	const seeds = 8
	steps := []float64{3e-1, 1e-1, 3e-2, 1e-2, 5e-3, 3e-3, 1e-3, 3e-4, 1e-4}
	at := func(h float64) int { return slices.Index(steps, h) }
	for _, tn := range testNorms {
		for _, size := range []struct{ b, h int }{{5, 6}, {16, 32}} {
			name := fmt.Sprintf("%s, %d rows of %d", tn.name, size.b, size.h)
			realized, nominal := make([]float64, len(steps)), make([]float64, len(steps))
			for seed := range uint64(seeds) {
				l, x, r := tn.new(seed+1, size.b, size.h)
				dx := normGrads(l, x, r)
				f := func() float64 { return testutil.Probe(r, l.Forward(x, true)) }
				for k, h := range steps {
					for _, p := range normChecks(l, x, dx) {
						re, no := testutil.GradCheckSteps(f, p.x, p.g, h)
						realized[k], nominal[k] = max(realized[k], re), max(nominal[k], no)
					}
				}
			}
			for k, h := range steps {
				t.Logf("%s, h = %.0e: largest error %.1e (realized step), %.1e (nominal step)", name, h, realized[k], nominal[k])
			}

			if ratio := realized[at(3e-1)] / realized[at(1e-1)]; !(ratio >= 5 && ratio <= 15) {
				t.Errorf("%s: from h = 0.3 to 0.1 the error falls %.1f times, want about 9 (h²)", name, ratio)
			}
			if ratio := realized[at(1e-4)] / realized[at(1e-3)]; !(ratio >= 3) {
				t.Errorf("%s: from h = 10⁻³ to 10⁻⁴ the error grows %.1f times, want several (1/h)", name, ratio)
			}
			if e := realized[at(testutil.GradStep32)]; !(e <= testutil.GradTol32/10) {
				t.Errorf("%s: error %v at h = %v, want ten times below the tolerance %v", name, e, testutil.GradStep32, testutil.GradTol32)
			}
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

// The experiments of phase 7 (tasks/07-gpt.md).

// TestAttendGradCheckStep is the measurement of step 1: the error of the
// gradient check of one head through the probe loss against the step h, the
// largest over Q, K and V and the seeds, at the size of TestAttendGradCheck
// with Q and K at three scales, and at two larger sizes. Predicted: truncation
// at large steps and rounding at small ones, as for a whole model (derivation
// 11).
//
// The prediction failed: it is rounding alone, and over these steps the error
// only falls as h grows. One head is little curved, and the float32 rounding
// of O, of the order of 2⁻²⁵·√(T·d_h) in the probe, divided by h, is all that
// shows. So the error grows with the size of the head and hardly moves with
// the scale of Q and K.
func TestAttendGradCheckStep(t *testing.T) {
	testutil.Experiment(t)
	steps := []float64{5e-3, 3e-3, 1e-3, 5e-4, 3e-4, 1e-4}
	at := func(h float64) int { return slices.Index(steps, h) }
	for _, tt := range []struct {
		n, dh int
		scale float32
		seeds uint64
	}{
		{5, 4, 0.02, 20}, {5, 4, 1, 20}, {5, 4, 3, 20}, {16, 8, 1, 20}, {64, 32, 1, 1},
	} {
		name := fmt.Sprintf("T = %d, d_h = %d, Q and K at scale %v", tt.n, tt.dh, tt.scale)
		worst := make([]float64, len(steps))
		for seed := range tt.seeds {
			q, k, v, r := attendInputs(seed+100, tt.n, tt.dh)
			q, k = q.Scale(tt.scale), k.Scale(tt.scale)
			var h attend
			checks := attendGrads(&h, q, k, v, r)
			f := func() float64 { return testutil.Probe(r, h.forward(q, k, v)) }
			for i, step := range steps {
				for _, p := range checks {
					worst[i] = max(worst[i], testutil.GradCheck(f, p.x, p.g, step))
				}
			}
		}
		for i, step := range steps {
			t.Logf("%s, h = %.0e: largest error %.1e", name, step, worst[i])
		}
		if ratio := worst[at(1e-4)] / worst[at(1e-3)]; !(ratio >= 3) {
			t.Errorf("%s: from h = 10⁻³ to 10⁻⁴ the error grows %.1f times, want several (1/h)", name, ratio)
		}
		limit := testutil.GradTolDeep
		if tt.n == 5 && tt.scale == 1 { // what TestAttendGradCheck runs
			limit /= 10
		}
		if e := worst[at(testutil.GradStepDeep)]; !(e <= limit) {
			t.Errorf("%s: error %v at the step of the check, want ≤ %v", name, e, limit)
		}
	}
}

// TestScoreScale measures derivation 2's reason for the √d_h. With Q and K of
// unit variance, Q_i·K_j has variance d_h, and c = 1/√d_h brings it back to 1
// at every head size. Since ln A_ij = S_ij − ln Σ_l exp(S_il), the standard
// deviation of ln A over a row is that of S, so it can be read off A, after the
// whole forward pass. With c undone, by multiplying Q by √d_h, it grows as √d_h
// and the softmax leans on one entry. Each number is the mean over 20 seeds of
// the last row, T = 64, where all of the row is in the prefix.
func TestScoreScale(t *testing.T) {
	testutil.Experiment(t)
	const n, seeds = 64, 20
	for _, dh := range []int{1, 4, 32, 128} {
		root := math.Sqrt(float64(dh))
		for _, undone := range []bool{false, true} {
			var spread, largest float64
			for seed := range uint64(seeds) {
				q, k, v, _ := attendInputs(seed+1, n, dh)
				if undone {
					q = q.Scale(float32(root))
				}
				var h attend
				h.forward(q, k, v)
				var sum, sq, top float64
				for _, x := range h.a.Data[(n-1)*n:] {
					l := math.Log(float64(x))
					sum, sq, top = sum+l, sq+l*l, max(top, float64(x))
				}
				spread += math.Sqrt(sq/n-sum*sum/(n*n)) / seeds
				largest += top / seeds
			}
			want := 1.0
			if undone {
				want = root
			}
			t.Logf("d_h = %d, c undone: %v: standard deviation of the scores %.3f, largest weight %.3f", dh, undone, spread, largest)
			if !(math.Abs(spread/want-1) <= 0.25) {
				t.Errorf("d_h = %d, c undone: %v: standard deviation %v, want about %v", dh, undone, spread, want)
			}
			if !undone && !(largest <= 0.2) || undone && dh >= 32 && !(largest >= 0.5) {
				t.Errorf("d_h = %d, c undone: %v: largest weight %v", dh, undone, largest)
			}
		}
	}
}

// BenchmarkAttention times one Attention at the size of D12's main model: B =
// 32, T = 64, d = 128, h = 4. forward and backward are the layer's passes, and
// linears are Proj and Out alone, so the heads take about the difference. GFLOPS
// come from the count of derivation 10: 4·B·T²·d and 8·B·T²·d for the heads,
// 8·B·T·d² and 16·B·T·d² for the Linears.
//
//	go test -run '^$' -bench Attention ./internal/nn
func BenchmarkAttention(b *testing.B) {
	const batch, n, d = 32, 64, 128
	rng := tensor.NewRNG(1)
	a := NewAttention(d, 4, 0.02, 0.02, rng)
	x, o, dy := tensor.Randn(rng, batch*n, d), tensor.Randn(rng, batch*n, d), tensor.Randn(rng, batch*n, d)
	dz := tensor.Randn(rng, batch*n, 3*d)
	heads, linears := float64(batch*n*n*d), float64(batch*n*d*d)
	for _, pass := range []struct {
		name  string
		flops float64
		run   func()
	}{
		{"forward", 4*heads + 8*linears, func() { a.Forward(x, n) }},
		{"backward", 8*heads + 16*linears, func() { a.Backward(dy) }},
		{"linears/forward", 8 * linears, func() { a.Proj.Forward(x); a.Out.Forward(o) }},
		{"linears/backward", 16 * linears, func() { a.Out.Backward(dy); a.Proj.Backward(dz) }},
	} {
		b.Run(pass.name, func(b *testing.B) {
			a.Forward(x, n)
			for b.Loop() {
				pass.run()
			}
			b.ReportMetric(pass.flops*float64(b.N)/b.Elapsed().Seconds()/1e9, "GFLOPS")
		})
	}
}
