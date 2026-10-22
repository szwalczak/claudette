package bigram

import (
	"math"
	"slices"
	"testing"

	"llm/internal/micrograd"
	"llm/internal/tensor"
	"llm/internal/testutil"
)

// The gradient check of derivation 9. With the realized steps and f in
// float64, a correct gradient is off by the truncation error h²/6·|f‴|
// (|f‴| ≤ 0.0962 for softmax + cross-entropy at weight 1) plus the rounding of
// g to float32, 2⁻²⁵·|g| ≤ 3·10⁻⁸. The two are equal near h = 10⁻³, where the
// sum is about 5·10⁻⁸; TestGradCheckStep measures it. The tolerance is 200
// times that, and a real bug, such as a missing factor or a wrong sign, is of
// the order of the gradient itself.
const (
	gradStep = 1e-3
	gradTol  = 1e-5
)

// centralDiff32 is the central difference of f in the float32 parameter x[i]
// (derivation 9). x[i] is set to float32(x[i] ± h), so the steps taken are
// h₊ = float32(xᵢ+h) − xᵢ and h₋ = xᵢ − float32(xᵢ−h), not h:
//
//	realized = (f(x+h₊) − f(x−h₋)) / (h₊ + h₋)
//	nominal  = (f(x+h₊) − f(x−h₋)) / 2h
//
// nominal is the naive recipe, for TestGradCheckStep. f must read x; x[i] is
// put back to its saved value.
func centralDiff32(f func() float64, x []float32, i int, h float64) (realized, nominal float64) {
	xi := x[i]
	x[i] = float32(float64(xi) + h)
	hPlus := float64(x[i]) - float64(xi)
	fPlus := f()
	x[i] = float32(float64(xi) - h)
	hMinus := float64(xi) - float64(x[i])
	fMinus := f()
	x[i] = xi
	return (fPlus - fMinus) / (hPlus + hMinus), (fPlus - fMinus) / (2 * h)
}

// gradCheck compares the analytic gradient g of f with the realized central
// difference in every element of x, and returns the largest error
//
//	err = |gᵢ − numericᵢ| / max(1, ‖g‖∞)
//
// which is absolute for gradients smaller than 1 and relative to the largest
// one otherwise. A NaN anywhere makes the error NaN, so callers compare with
// !(err <= tol).
func gradCheck(f func() float64, x, g []float32, h float64) float64 {
	scale := 1.0
	for _, gi := range g {
		scale = max(scale, math.Abs(float64(gi)))
	}
	var maxErr float64
	for i := range x {
		numeric, _ := centralDiff32(f, x, i, h)
		maxErr = max(maxErr, math.Abs(float64(g[i])-numeric)/scale)
	}
	return maxErr
}

// lossAndGrad calls softmaxCE with a new dz and returns both.
func lossAndGrad(logits *tensor.Tensor, y []int, w []float32) (float64, *tensor.Tensor) {
	dz := tensor.New(logits.Shape...)
	return softmaxCE(logits, y, w, dz), dz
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

// TestSoftmaxCEEqualLogits: V equal logits are the uniform distribution,
// whatever their value: the loss is ln V and the gradient 1/V − [j = y].
func TestSoftmaxCEEqualLogits(t *testing.T) {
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

// TestSoftmaxCEHandComputed, two examples with V = 3 and weights 1 and 3, so
// W = 4. Row A, logits (1, 2, 3), target 2: LSE = 3 + ln(1 + e⁻¹ + e⁻²) =
// 3.4076059644, p = (0.0900305732, 0.2447284711, 0.6652409558), ℓ = LSE − 3.
// Row B, logits (0, 0, 0), target 1: ℓ = ln 3, p = ⅓ each. Then
// L = (0.4076059644 + 3 ln 3)/4 = 0.9258607076, dz_A = ¼(p − e₂) and
// dz_B = ¾(⅓ − e₁) = (¼, −½, ¼).
func TestSoftmaxCEHandComputed(t *testing.T) {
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

// TestSoftmaxCEGradientRows: each row of dz is (wₖ/W)(p − onehot): it sums to
// 0, up to the rounding of its entries to float32, which is at most
// 2⁻²⁴·Σⱼ|gⱼ| = 2⁻²⁴·2c(1 − p_y) < 2⁻²³·c; the target entry is ≤ 0 and every
// other entry ≥ 0.
func TestSoftmaxCEGradientRows(t *testing.T) {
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

// TestSoftmaxCEWeights: the weights enter only as wₖ/W. Scaling them all by 2
// is exact in binary, so it gives the same bits, and so does nil against all
// ones; a zero weight adds exactly 0 to both sums, so the example might as
// well be absent; a weight of 2 is the example twice (D7), up to the order of
// the sums and float32 rounding.
func TestSoftmaxCEWeights(t *testing.T) {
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
		slices.ContainsFunc(dzZero.Data[v:2*v], func(g float32) bool { return g != 0 }) {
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
	if want := softmaxCE(tensor.FromSlice(row(0), 1, v), y[:1], nil, nil); !(math.Abs(huge-want) <= 1e-12) {
		t.Errorf("weights (MaxFloat32, 1, 1) give %v, want the loss of row 0, %v", huge, want)
	}
}

// TestSoftmaxCELargeLogits (derivation 5): e^±1000 is 0 or +Inf in float64, yet
// the losses are ordinary numbers and the fused form gets them exactly:
// for (1000, 0), LSE = 1000 + ln(1 + e⁻¹⁰⁰⁰) = 1000, and p = (1, 0).
func TestSoftmaxCELargeLogits(t *testing.T) {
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

// TestSoftmaxCEGradCheck checks every logit against central differences
// (derivation 9), for small and large logits, with and without weights.
func TestSoftmaxCEGradCheck(t *testing.T) {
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
			f := func() float64 { return softmaxCE(logits, y, tt.w, nil) }
			err := gradCheck(f, logits.Data, dz.Data, gradStep)
			t.Logf("largest error %.2e", err)
			if !(err <= gradTol) {
				t.Errorf("largest error %v, want ≤ %v", err, gradTol)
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
	f := func() float64 { return softmaxCE(logits, y, w, nil) }

	noMean := make([]float32, len(dz.Data))
	plusY := slices.Clone(dz.Data)
	for i, g := range dz.Data {
		noMean[i] = g * total
	}
	for k, target := range y {
		plusY[k*v+target] += 2 * w[k] / total // (w/W)(p − y) + 2(w/W)y = (w/W)(p + y)
	}
	for name, bad := range map[string][]float32{"without 1/W": noMean, "p + y": plusY} {
		err := gradCheck(f, logits.Data, bad, gradStep)
		t.Logf("%s: error %.2f", name, err)
		if !(err > 100*gradTol) {
			t.Errorf("%s: error %v, want far above the tolerance %v", name, err, gradTol)
		}
	}
}

// TestSoftmaxCEMatchesMicrograd is the independent check of D8: micrograd
// builds the same weighted loss the long way, −ln(e^{z_y} / Σⱼ e^{zⱼ}) per row,
// with no shift and no fusion, and gets its gradient by backpropagation through
// Exp, Sum, Div, Log and Mul. The two must agree to float32 rounding.
func TestSoftmaxCEMatchesMicrograd(t *testing.T) {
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
		t.Errorf("loss: micrograd %v, softmaxCE %v", mean.Data, loss)
	}
	for i, z := range zs {
		if !(math.Abs(z.Grad-float64(dz.Data[i])) <= 1e-7) {
			t.Errorf("dz[%d]: micrograd %v, softmaxCE %v", i, z.Grad, dz.Data[i])
		}
	}
}

// TestSoftmaxCEReuse: dz is overwritten, not added to; a second call gives the
// same bits; dz = nil gives the same loss; a view is read as its contiguous copy.
func TestSoftmaxCEReuse(t *testing.T) {
	logits, y := randomBatch(7, 3, 4, 2)
	loss, dz := lossAndGrad(logits, y, nil)

	dirty := tensor.New(3, 4)
	for i := range dirty.Data {
		dirty.Data[i] = 7
	}
	if again := softmaxCE(logits, y, nil, dirty); again != loss || !slices.Equal(dirty.Data, dz.Data) {
		t.Errorf("into a used dz: %v, %v; want %v, %v", again, dirty.Data, loss, dz.Data)
	}
	if lossOnly := softmaxCE(logits, y, nil, nil); lossOnly != loss {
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

func TestSoftmaxCEBadInputPanics(t *testing.T) {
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
		testutil.MustPanic(t, "softmaxCE with "+tt.name, func() { softmaxCE(tt.logits, tt.y, tt.w, tt.dz) })
	}
}

// TestSoftmaxCEChecksBeforeWriting: a bad target or weight in the last row
// panics before any row of dz is written.
func TestSoftmaxCEChecksBeforeWriting(t *testing.T) {
	logits, y := randomBatch(9, 3, 4, 1)
	for name, bad := range map[string]func() ([]int, []float32){
		"target V":        func() ([]int, []float32) { return []int{y[0], y[1], 4}, nil },
		"negative target": func() ([]int, []float32) { return []int{y[0], y[1], -1}, nil },
		"negative weight": func() ([]int, []float32) { return y, []float32{1, 1, -1} },
	} {
		dz := tensor.New(3, 4)
		targets, w := bad()
		testutil.MustPanic(t, "softmaxCE with a "+name+" in the last row", func() { softmaxCE(logits, targets, w, dz) })
		if slices.ContainsFunc(dz.Data, func(g float32) bool { return g != 0 }) {
			t.Errorf("%s in the last row: dz was written before the panic: %v", name, dz.Data)
		}
	}
}
