package nn

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"tolk/internal/micrograd"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// The gradient check of SoftmaxCrossEntropy is testutil.GradCheck at
// testutil.GradStep (derivation 9 of tasks/03-bigram.md). With the realized
// steps and f in float64, a correct gradient is off by the truncation error
// h²/6·|f‴| (|f‴| ≤ 0.0962 for softmax + cross-entropy at weight 1) plus the
// rounding of g to float32, 2⁻²⁵·|g| ≤ 3·10⁻⁸. The two are equal near
// h = 10⁻³, where the sum is about 5·10⁻⁸; TestGradCheckStep measures it, and
// testutil.GradTol is 200 times that.
//
// The tests of SoftmaxCrossEntropy were written in phase 3, and the derivations
// and decisions they cite (derivations 5 and 9, D7, D8) are those of
// tasks/03-bigram.md.

// lossAndGrad calls SoftmaxCrossEntropy with a new dz and returns both.
func lossAndGrad(logits *tensor.Tensor, y []int, w []float32) (float64, *tensor.Tensor) {
	dz := tensor.New(logits.Shape...)
	return SoftmaxCrossEntropy(logits, y, w, dz), dz
}

// randomBatch returns b×v logits from N(0, scale²) and b targets, from seed.
func randomBatch(seed uint64, b, v int, scale float32) (*tensor.Tensor, []int) {
	rng := tensor.NewRNG(seed)
	logits := tensor.Randn(rng, b, v).Scale(scale)
	y := make([]int, b)
	for k := range y {
		y[k] = int(rng.Float64() * float64(v))
	}
	return logits, y
}

// gradBatch is the batch of the gradient checks: 4 rows of 5 logits from
// N(0, 3²), with the weights 1, 2, ½, 3 (W = 6.5).
func gradBatch() (logits *tensor.Tensor, y []int, w []float32) {
	logits, y = randomBatch(5, 4, 5, 3)
	return logits, y, []float32{1, 2, 0.5, 3}
}

// TestSoftmaxCrossEntropyEqualLogits: V equal logits are the uniform
// distribution, whatever their value: the loss is ln V and the gradient
// 1/V − [j = y].
func TestSoftmaxCrossEntropyEqualLogits(t *testing.T) {
	for _, v := range []int{1, 2, 5, 65} {
		for _, value := range []float32{0, 7.5, -1000, 1000} {
			logits := tensor.New(1, v)
			for j := range logits.Data {
				logits.Data[j] = value
			}
			loss, dz := lossAndGrad(logits, []int{v - 1}, nil)
			if want := math.Log(float64(v)); !(math.Abs(loss-want) <= 1e-12) {
				t.Errorf("V = %d, logits %v: loss %v, want ln V = %v", v, value, loss, want)
			}
			for j, g := range dz.Data {
				want := float32(1 / float64(v))
				if j == v-1 {
					want = float32(1/float64(v) - 1)
				}
				if g != want {
					t.Errorf("V = %d, logits %v: dz[%d] = %v, want %v", v, value, j, g, want)
				}
			}
		}
	}
}

// TestSoftmaxCrossEntropyHandComputed, two examples with V = 3 and weights 1
// and 3, so W = 4. Row A, logits (1, 2, 3), target 2:
// LSE = 3 + ln(1 + e⁻¹ + e⁻²) = 3.4076059644,
// p = (0.0900305732, 0.2447284711, 0.6652409558), ℓ = LSE − 3.
// Row B, logits (0, 0, 0), target 1: ℓ = ln 3, p = ⅓ each. Then
// L = (0.4076059644 + 3 ln 3)/4 = 0.9258607076, dz_A = ¼(p − e₂) and
// dz_B = ¾(⅓ − e₁) = (¼, −½, ¼).
func TestSoftmaxCrossEntropyHandComputed(t *testing.T) {
	logits := tensor.FromSlice([]float32{1, 2, 3, 0, 0, 0}, 2, 3)
	loss, dz := lossAndGrad(logits, []int{2, 1}, []float32{1, 3})
	if want := 0.9258607076121774; !(math.Abs(loss-want) <= 1e-12) {
		t.Errorf("loss = %.12f, want %.12f", loss, want)
	}
	want := []float64{0.0225076433, 0.0611821178, -0.0836897611, 0.25, -0.5, 0.25}
	for i, g := range dz.Data {
		if !(math.Abs(float64(g)-want[i]) <= 1e-8) {
			t.Errorf("dz[%d] = %.10f, want %.10f", i, g, want[i])
		}
	}
}

// TestSoftmaxCrossEntropyGradientRows: each row of dz is (wₖ/W)(p − onehot): it
// sums to 0, up to the rounding of its entries to float32, which is at most
// 2⁻²⁴·Σⱼ|gⱼ| = 2⁻²⁴·2c(1 − p_y) < 2⁻²³·c; the target entry is ≤ 0 and every
// other entry ≥ 0.
func TestSoftmaxCrossEntropyGradientRows(t *testing.T) {
	const b, v = 50, 65
	logits, y := randomBatch(1, b, v, 3)
	rng := tensor.NewRNG(2)
	w := make([]float32, b)
	var total float64
	for k := range w {
		w[k] = float32(2 * rng.Float64())
		total += float64(w[k])
	}
	_, dz := lossAndGrad(logits, y, w)
	for k := range b {
		row := dz.Data[k*v : (k+1)*v]
		var sum float64
		for j, g := range row {
			sum += float64(g)
			if j == y[k] && g > 0 || j != y[k] && g < 0 {
				t.Errorf("row %d: dz[%d] = %v has the wrong sign (target %d)", k, j, g, y[k])
			}
		}
		if c := float64(w[k]) / total; !(math.Abs(sum) <= 0x1p-23*c) {
			t.Errorf("row %d sums to %v, want 0 within %v", k, sum, 0x1p-23*c)
		}
	}
}

// TestSoftmaxCrossEntropyWeights: the weights enter only as wₖ/W. Scaling them
// all by 2 is exact in binary, so it gives the same bits, and so does nil
// against all ones; a zero weight adds exactly 0 to both sums, so the example
// might as well be absent; a weight of 2 is the example twice (D7), up to the
// order of the sums and float32 rounding.
func TestSoftmaxCrossEntropyWeights(t *testing.T) {
	const v = 6
	logits, y := randomBatch(4, 3, v, 2)
	row := func(k int) []float32 { return logits.Data[k*v : (k+1)*v] }
	w := []float32{0.5, 1.5, 3}
	loss, dz := lossAndGrad(logits, y, w)

	doubled, dzDoubled := lossAndGrad(logits, y, []float32{1, 3, 6})
	if doubled != loss || !slices.Equal(dzDoubled.Data, dz.Data) {
		t.Errorf("doubling every weight changed the result: %v against %v", doubled, loss)
	}
	ones, dzOnes := lossAndGrad(logits, y, []float32{1, 1, 1})
	unweighted, dzNil := lossAndGrad(logits, y, nil)
	if unweighted != ones || !slices.Equal(dzNil.Data, dzOnes.Data) {
		t.Errorf("nil weights give %v, all ones %v", unweighted, ones)
	}

	// Row 1 with weight 0 against rows 0 and 2 alone.
	withZero, dzZero := lossAndGrad(logits, y, []float32{0.5, 0, 3})
	rows02 := tensor.FromSlice(slices.Concat(row(0), row(2)), 2, v)
	without, dzWithout := lossAndGrad(rows02, []int{y[0], y[2]}, []float32{0.5, 3})
	if withZero != without {
		t.Errorf("a weight of 0 gives %v, leaving the row out %v", withZero, without)
	}
	if !slices.Equal(slices.Concat(dzZero.Data[:v], dzZero.Data[2*v:]), dzWithout.Data) ||
		!testutil.IsZero(dzZero.Data[v:2*v]) {
		t.Errorf("a weight of 0: dz = %v, want the rows of %v around a row of zeros", dzZero.Data, dzWithout.Data)
	}

	// Row 0 with weight 2 against row 0 twice, weight 1 each.
	twice := tensor.FromSlice(slices.Concat(row(0), row(0)), 2, v)
	repeated, dzRepeated := lossAndGrad(twice, []int{y[0], y[0]}, nil)
	weighted, dzWeighted := lossAndGrad(tensor.FromSlice(row(0), 1, v), y[:1], []float32{2})
	if !(math.Abs(weighted-repeated) <= 1e-15) {
		t.Errorf("a weight of 2 gives %v, the example twice %v", weighted, repeated)
	}
	for j := range v {
		if sum := dzRepeated.Data[j] + dzRepeated.Data[v+j]; !(math.Abs(float64(dzWeighted.Data[j]-sum)) <= 1e-7) {
			t.Errorf("dz[%d]: a weight of 2 gives %v, the example twice %v", j, dzWeighted.Data[j], sum)
		}
	}

	// The largest float32 is a finite weight like any other.
	huge, _ := lossAndGrad(logits, y, []float32{math.MaxFloat32, 1, 1})
	if want := SoftmaxCrossEntropy(tensor.FromSlice(row(0), 1, v), y[:1], nil, nil); !(math.Abs(huge-want) <= 1e-12) {
		t.Errorf("weights (MaxFloat32, 1, 1) give %v, want the loss of row 0, %v", huge, want)
	}
}

// TestSoftmaxCrossEntropyLargeLogits (derivation 5): e^±1000 is 0 or +Inf in
// float64, yet the losses are ordinary numbers and the fused form gets them
// exactly: for (1000, 0), LSE = 1000 + ln(1 + e⁻¹⁰⁰⁰) = 1000, and p = (1, 0).
func TestSoftmaxCrossEntropyLargeLogits(t *testing.T) {
	tests := []struct {
		logits []float32
		y      int
		loss   float64
		dz     []float32
	}{
		{[]float32{1000, 0}, 1, 1000, []float32{1, -1}},
		{[]float32{1000, 0}, 0, 0, []float32{0, 0}},
		{[]float32{-1000, 0}, 0, 1000, []float32{-1, 1}},
		{[]float32{-1000, 0}, 1, 0, []float32{0, 0}},
	}
	for _, tt := range tests {
		loss, dz := lossAndGrad(tensor.FromSlice(tt.logits, 1, 2), []int{tt.y}, nil)
		if loss != tt.loss || !slices.Equal(dz.Data, tt.dz) {
			t.Errorf("logits %v, target %d: loss %v, dz %v; want %v, %v", tt.logits, tt.y, loss, dz.Data, tt.loss, tt.dz)
		}
	}
}

// TestSoftmaxCrossEntropyNonFiniteLogits: a logit of −Inf is a probability of
// exactly 0, harmless unless it is the target's; NaN and +Inf make the row NaN,
// and so does a row of −Inf, whose maximum leaves −Inf − (−Inf) = NaN.
// (Phase 3's contract said that every non-finite logit gives NaN; −Inf does
// not.)
func TestSoftmaxCrossEntropyNonFiniteLogits(t *testing.T) {
	inf, nan := float32(math.Inf(1)), float32(math.NaN())
	tests := []struct {
		name   string
		logits []float32
		y      int
		loss   float64
		dz     []float32 // nil: every entry NaN, as the loss
	}{
		{"−Inf, not the target", []float32{-inf, 0}, 1, 0, []float32{0, 0}},
		{"−Inf, the target", []float32{-inf, 0}, 0, math.Inf(1), []float32{-1, 1}},
		{"NaN", []float32{0, nan}, 0, math.NaN(), nil},
		{"+Inf", []float32{0, inf}, 0, math.NaN(), nil},
		{"a row of −Inf", []float32{-inf, -inf}, 0, math.NaN(), nil},
	}
	for _, tt := range tests {
		loss, dz := lossAndGrad(tensor.FromSlice(tt.logits, 1, 2), []int{tt.y}, nil)
		if tt.dz == nil {
			if !math.IsNaN(loss) || slices.ContainsFunc(dz.Data, func(g float32) bool { return !math.IsNaN(float64(g)) }) {
				t.Errorf("%s: loss %v, dz %v; want NaN everywhere", tt.name, loss, dz.Data)
			}
			continue
		}
		if loss != tt.loss || !slices.Equal(dz.Data, tt.dz) {
			t.Errorf("%s: loss %v, dz %v; want %v, %v", tt.name, loss, dz.Data, tt.loss, tt.dz)
		}
	}
}

// TestSoftmaxCrossEntropyGradCheck checks every logit against central
// differences (derivation 9), for small and large logits, with and without
// weights.
func TestSoftmaxCrossEntropyGradCheck(t *testing.T) {
	tests := []struct {
		name  string
		scale float32
		w     []float32
	}{
		{"N(0, 1)", 1, nil},
		{"N(0, 3²), weighted", 3, []float32{1, 2, 0.5, 3}},
		{"N(0, 30²), weighted", 30, []float32{1, 2, 0.5, 3}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			logits, y := randomBatch(5, 4, 5, tt.scale)
			_, dz := lossAndGrad(logits, y, tt.w)
			f := func() float64 { return SoftmaxCrossEntropy(logits, y, tt.w, nil) }
			err := testutil.GradCheck(f, logits.Data, dz.Data, testutil.GradStep)
			t.Logf("largest error %.2e", err)
			if !(err <= testutil.GradTol) {
				t.Errorf("largest error %v, want ≤ %v", err, testutil.GradTol)
			}
		})
	}
}

// TestGradCheckCatchesBugs: two wrong gradients, the one without the 1/W and
// the one with p + y for p − y, fail the check by far more than its
// tolerance.
func TestGradCheckCatchesBugs(t *testing.T) {
	logits, y, w := gradBatch()
	v := logits.Shape[1]
	var total float32
	for _, wk := range w {
		total += wk
	}
	_, dz := lossAndGrad(logits, y, w)
	f := func() float64 { return SoftmaxCrossEntropy(logits, y, w, nil) }

	noMean := make([]float32, len(dz.Data))
	plusY := slices.Clone(dz.Data)
	for i, g := range dz.Data {
		noMean[i] = g * total
	}
	for k, target := range y {
		plusY[k*v+target] += 2 * w[k] / total // (w/W)(p − y) + 2(w/W)y = (w/W)(p + y)
	}
	for name, bad := range map[string][]float32{"without 1/W": noMean, "p + y": plusY} {
		err := testutil.GradCheck(f, logits.Data, bad, testutil.GradStep)
		t.Logf("%s: error %.2f", name, err)
		if !(err > 100*testutil.GradTol) {
			t.Errorf("%s: error %v, want far above the tolerance %v", name, err, testutil.GradTol)
		}
	}
}

// TestSoftmaxCrossEntropyMatchesMicrograd is the independent check of D8:
// micrograd builds the same weighted loss the long way,
// −ln(e^{z_y} / Σⱼ e^{zⱼ}) per row, with no shift and no fusion, and gets its
// gradient by backpropagation through Exp, Sum, Div, Log and Mul. The two must
// agree to float32 rounding.
func TestSoftmaxCrossEntropyMatchesMicrograd(t *testing.T) {
	const b, v = 3, 4
	logits, y := randomBatch(6, b, v, 2)
	w := []float32{1, 0.25, 2}
	loss, dz := lossAndGrad(logits, y, w)

	zs := make([]*micrograd.Value, b*v)
	for i, x := range logits.Data {
		zs[i] = micrograd.New(float64(x))
	}
	var terms []*micrograd.Value
	var total float64
	for k := range b {
		exps := make([]*micrograd.Value, v)
		for j := range v {
			exps[j] = zs[k*v+j].Exp()
		}
		p := exps[y[k]].Div(micrograd.Sum(exps...))
		terms = append(terms, p.Log().Neg().Mul(micrograd.New(float64(w[k]))))
		total += float64(w[k])
	}
	mean := micrograd.Sum(terms...).Div(micrograd.New(total))
	mean.Backward()

	if !(math.Abs(mean.Data-loss) <= 1e-12) {
		t.Errorf("loss: micrograd %v, SoftmaxCrossEntropy %v", mean.Data, loss)
	}
	for i, z := range zs {
		if !(math.Abs(z.Grad-float64(dz.Data[i])) <= 1e-7) {
			t.Errorf("dz[%d]: micrograd %v, SoftmaxCrossEntropy %v", i, z.Grad, dz.Data[i])
		}
	}
}

// TestSoftmaxCrossEntropyReuse: dz is overwritten, not added to; a second call
// gives the same bits; dz = nil gives the same loss; a view is read as its
// contiguous copy.
func TestSoftmaxCrossEntropyReuse(t *testing.T) {
	logits, y := randomBatch(7, 3, 4, 2)
	loss, dz := lossAndGrad(logits, y, nil)

	dirty := tensor.New(3, 4)
	for i := range dirty.Data {
		dirty.Data[i] = 7
	}
	if again := SoftmaxCrossEntropy(logits, y, nil, dirty); again != loss || !slices.Equal(dirty.Data, dz.Data) {
		t.Errorf("into a used dz: %v, %v; want %v, %v", again, dirty.Data, loss, dz.Data)
	}
	if lossOnly := SoftmaxCrossEntropy(logits, y, nil, nil); lossOnly != loss {
		t.Errorf("dz = nil gives %v, want %v", lossOnly, loss)
	}
	view := logits.Transpose(0, 1).Contiguous().Transpose(0, 1) // the same matrix, as a view
	if view.IsContiguous() {
		t.Fatal("the view is contiguous; the test needs a view")
	}
	if viewLoss, viewDz := lossAndGrad(view, y, nil); viewLoss != loss || !slices.Equal(viewDz.Data, dz.Data) {
		t.Errorf("a view gives %v, want %v", viewLoss, loss)
	}
}

// TestCrossEntropyAppendLosses: AppendLosses appends the loss of every row
// after what dst holds, each SoftmaxCrossEntropy of its row alone, to the bit
// (step 6c of tasks/10-gpt2.md). It runs on one core and on every core, on 37
// rows of 70 logits, which make 3 blocks of rowBlock. The logits are drawn from
// N(0, 30²), so most terms of a row's sum are far below its largest, and the
// non-finite rows of TestSoftmaxCrossEntropyNonFiniteLogits are among them. A
// second call, on the CrossEntropy's kept buffer, gives the same bits. A bad
// target and a batch of no rows panic as Loss does.
func TestCrossEntropyAppendLosses(t *testing.T) {
	defer func(w int) { tensor.ParallelWork = w }(tensor.ParallelWork)
	inf, nan := float32(math.Inf(1)), float32(math.NaN())
	logits, y := randomBatch(11, parRows, parCols, 30)
	row := func(k int) []float32 { return logits.Data[k*parCols : (k+1)*parCols] }
	row(3)[(y[3]+1)%parCols] = -inf // not the target: no effect
	row(17)[y[17]] = -inf           // the target: +Inf
	for j := range parCols {
		row(22)[j] = -inf // a row of −Inf: NaN
	}
	row(30)[0] = nan
	row(36)[5] = inf
	var want []float64
	for k := range parRows {
		want = append(want, SoftmaxCrossEntropy(tensor.FromSlice(row(k), 1, parCols), y[k:k+1], nil, nil))
	}
	for _, work := range []int{0, math.MaxInt} {
		tensor.ParallelWork = work
		var ce CrossEntropy
		for call := range 2 {
			got := ce.AppendLosses([]float64{-1}, logits, y)
			if len(got) != parRows+1 || got[0] != -1 || !slices.EqualFunc(got[1:], want, testutil.Same) {
				t.Errorf("ParallelWork = %d, call %d: %v, want -1 and then %v", work, call, got, want)
			}
		}
	}
	var ce CrossEntropy
	bad := slices.Clone(y)
	bad[parRows-1] = parCols
	testutil.MustPanicWith(t, "a target past V", "nn: SoftmaxCrossEntropy", func() { ce.AppendLosses(nil, logits, bad) })
	testutil.MustPanicWith(t, "no rows", "nn: SoftmaxCrossEntropy", func() { ce.AppendLosses(nil, tensor.New(0, 3), []int{}) })
}

func TestSoftmaxCrossEntropyBadInputPanics(t *testing.T) {
	logits := tensor.New(2, 3)
	y := []int{0, 2}
	tests := []struct {
		name   string
		logits *tensor.Tensor
		y      []int
		w      []float32
		dz     *tensor.Tensor
	}{
		{"1-D logits", tensor.New(6), y, nil, nil},
		{"3-D logits", tensor.New(2, 3, 1), y, nil, nil},
		{"too few targets", logits, []int{0}, nil, nil},
		{"target V", logits, []int{0, 3}, nil, nil},
		{"negative target", logits, []int{-1, 0}, nil, nil},
		{"too few weights", logits, y, []float32{1}, nil},
		{"too many weights", logits, y, []float32{1, 1, 1}, nil},
		{"negative weight", logits, y, []float32{2, -1}, nil}, // W = 1 > 0: only the sign is wrong
		{"NaN weight", logits, y, []float32{1, float32(math.NaN())}, nil},
		{"infinite weight", logits, y, []float32{1, float32(math.Inf(1))}, nil},
		{"weights sum to 0", logits, y, []float32{0, 0}, nil},
		{"no rows", tensor.New(0, 3), []int{}, nil, nil},
		{"dz of the wrong shape", logits, y, nil, tensor.New(3, 2)},
		{"dz a view", logits, y, nil, tensor.New(3, 2).Transpose(0, 1)},
	}
	for _, tt := range tests {
		testutil.MustPanic(t, "SoftmaxCrossEntropy with "+tt.name, func() { SoftmaxCrossEntropy(tt.logits, tt.y, tt.w, tt.dz) })
	}
}

// TestSoftmaxCrossEntropyChecksBeforeWriting: a bad target or weight in the
// last row panics before any row of dz is written.
func TestSoftmaxCrossEntropyChecksBeforeWriting(t *testing.T) {
	logits, y := randomBatch(9, 3, 4, 1)
	for name, bad := range map[string]func() ([]int, []float32){
		"target V":        func() ([]int, []float32) { return []int{y[0], y[1], 4}, nil },
		"negative target": func() ([]int, []float32) { return []int{y[0], y[1], -1}, nil },
		"negative weight": func() ([]int, []float32) { return y, []float32{1, 1, -1} },
	} {
		dz := tensor.New(3, 4)
		targets, w := bad()
		testutil.MustPanic(t, "SoftmaxCrossEntropy with a "+name+" in the last row", func() { SoftmaxCrossEntropy(logits, targets, w, dz) })
		if !testutil.IsZero(dz.Data) {
			t.Errorf("%s in the last row: dz was written before the panic: %v", name, dz.Data)
		}
	}
}

// TestSoftmax: on 50 rows of 65 logits from N(0, 3²), every entry of Softmax
// is e^(zⱼ − LSE(z)), where LSE(z) − zⱼ is the loss that SoftmaxCrossEntropy
// gives the row for the target j: the two agree to the rounding of p to
// float32, 2⁻²⁴ relative, with as much again to spare for the float64
// arithmetic. Every row sums to 1 within 2⁻²³: its roundings add up to at most
// 2⁻²⁴·Σⱼ pⱼ. And Softmax rounds the very p that SoftmaxCrossEntropy computes:
// for one row of weight 1 the entries of dz off the target are float32(pⱼ),
// bit for bit.
func TestSoftmax(t *testing.T) {
	const b, v = 50, 65
	logits, y := randomBatch(10, b, v, 3)
	p := Softmax(logits)
	if !slices.Equal(p.Shape, []int{b, v}) {
		t.Fatalf("Softmax of a %d×%d matrix has shape %v", b, v, p.Shape)
	}
	for k := range b {
		z := tensor.FromSlice(logits.Data[k*v:(k+1)*v], 1, v)
		row := p.Data[k*v : (k+1)*v]
		var sum float64
		for j, pj := range row {
			sum += float64(pj)
			if want := math.Exp(-SoftmaxCrossEntropy(z, []int{j}, nil, nil)); !(math.Abs(float64(pj)-want) <= 0x1p-23*want) {
				t.Errorf("row %d: p[%d] = %v, e^(z − LSE) = %v", k, j, pj, want)
			}
		}
		if !(math.Abs(sum-1) <= 0x1p-23) {
			t.Errorf("row %d sums to %v", k, sum)
		}
		_, dz := lossAndGrad(z, y[k:k+1], nil)
		for j, g := range dz.Data {
			if j != y[k] && g != row[j] {
				t.Errorf("row %d: p[%d] = %v, but SoftmaxCrossEntropy's dz has %v", k, j, row[j], g)
			}
		}
	}
}

// TestSoftmaxRows: single rows by hand. Equal logits are uniform, whatever
// their value; e^±1000 is 0 or +Inf in float64, yet (1000, 0, −1000) gives
// exactly (1, 0, 0); one logit is a certain outcome; −Inf is a probability of
// exactly 0; NaN and +Inf give a row of NaN, and so does a row of −Inf. Adding
// 100 to (0, 1, 2) moves every logit exactly, so it changes no bit.
func TestSoftmaxRows(t *testing.T) {
	inf, nan := float32(math.Inf(1)), float32(math.NaN())
	third := float32(1.0 / 3)
	tests := []struct {
		name   string
		logits []float32
		want   []float32 // nil: a row of NaN
	}{
		{"equal logits", []float32{7, 7, 7}, []float32{third, third, third}},
		{"large logits", []float32{1000, 0, -1000}, []float32{1, 0, 0}},
		{"large logits, reversed", []float32{-1000, 0, 1000}, []float32{0, 0, 1}},
		{"one logit", []float32{-5}, []float32{1}},
		{"−Inf", []float32{-inf, 0, 0}, []float32{0, 0.5, 0.5}},
		{"NaN", []float32{0, nan, 0}, nil},
		{"+Inf", []float32{0, 0, inf}, nil},
		{"a row of −Inf", []float32{-inf, -inf}, nil},
	}
	for _, tt := range tests {
		got := Softmax(tensor.FromSlice(tt.logits, 1, len(tt.logits))).Data
		if tt.want == nil {
			if slices.ContainsFunc(got, func(p float32) bool { return !math.IsNaN(float64(p)) }) {
				t.Errorf("%s: %v gives %v, want a row of NaN", tt.name, tt.logits, got)
			}
			continue
		}
		if !slices.Equal(got, tt.want) {
			t.Errorf("%s: %v gives %v, want %v", tt.name, tt.logits, got, tt.want)
		}
	}

	low := Softmax(tensor.FromSlice([]float32{0, 1, 2}, 1, 3)).Data
	high := Softmax(tensor.FromSlice([]float32{100, 101, 102}, 1, 3)).Data
	if !slices.Equal(low, high) {
		t.Errorf("(0, 1, 2) gives %v, (100, 101, 102) gives %v", low, high)
	}
}

// TestSoftmaxReadsViews: a view gives the softmax of its contiguous copy, and
// the logits are left as they were.
func TestSoftmaxReadsViews(t *testing.T) {
	logits, _ := randomBatch(11, 4, 3, 2)
	saved := slices.Clone(logits.Data)
	view := logits.Transpose(0, 1)
	if view.IsContiguous() {
		t.Fatal("the transpose is contiguous; the test needs a view")
	}
	got, want := Softmax(view), Softmax(view.Contiguous())
	if !slices.Equal(got.Shape, []int{3, 4}) || !slices.Equal(got.Data, want.Data) {
		t.Errorf("a view gives %v %v, its contiguous copy %v %v", got.Shape, got.Data, want.Shape, want.Data)
	}
	if !slices.Equal(logits.Data, saved) {
		t.Error("Softmax changed its logits")
	}
}

// TestSoftmaxShapes: a matrix with no rows has a softmax with no rows; a
// tensor that is not a matrix, and a matrix with no columns, panic.
func TestSoftmaxShapes(t *testing.T) {
	if p := Softmax(tensor.New(0, 5)); !slices.Equal(p.Shape, []int{0, 5}) {
		t.Errorf("Softmax of a 0×5 matrix has shape %v", p.Shape)
	}
	for _, shape := range [][]int{{3}, {2, 3, 1}, {2, 0}, {0, 0}} {
		testutil.MustPanic(t, fmt.Sprintf("Softmax of shape %v", shape), func() { Softmax(tensor.New(shape...)) })
	}
}
