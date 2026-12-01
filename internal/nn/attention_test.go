package nn

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// The derivations and decisions these tests cite are those of tasks/07-gpt.md.

// attendInputs returns Q, K and V (t×dh) and a probe r (t×dh), all from
// N(0, 1), from seed.
func attendInputs(seed uint64, t, dh int) (q, k, v, r *tensor.Tensor) {
	rng := tensor.NewRNG(seed)
	return tensor.Randn(rng, t, dh), tensor.Randn(rng, t, dh), tensor.Randn(rng, t, dh), tensor.Randn(rng, t, dh)
}

// clone returns a contiguous copy of x.
func clone(x *tensor.Tensor) *tensor.Tensor {
	return tensor.FromSlice(slices.Clone(x.Data), x.Shape...)
}

// softmaxOf returns causalSoftmax of a copy of s, and leaves s as it is.
func softmaxOf(s *tensor.Tensor) *tensor.Tensor {
	a := clone(s)
	causalSoftmax(a, make([]float64, s.Shape[0]))
	return a
}

// backwardOf returns causalSoftmaxBackward of a and a copy of da, and leaves da
// as it is.
func backwardOf(a, da *tensor.Tensor) *tensor.Tensor {
	ds := clone(da)
	causalSoftmaxBackward(a, ds)
	return ds
}

// TestAttendHandComputed: 3 positions, d_h = 2, so c = 1/√2.
//
//	Q = | 1 0 |   K = | 1  1 |   V = | 1 2 |
//	    | 0 1 |       | 0  1 |       | 3 4 |
//	    | 1 1 |       | 1 −1 |       | 5 6 |
//
//	S = c·Q·Kᵀ = | 1/√2  0     1/√2 |
//	             | 1/√2  1/√2 −1/√2 |
//	             | √2    1/√2  0    |
//
// Row 0 has one entry to weigh, so its other two, 0 and 1/√2, count for
// nothing. Row 1 has two equal entries, so ½ and ½, whatever its third is. Row
// 2 is the softmax of all three: with e^√2 = 4.11325…, e^(1/√2) = 2.02811… and
// 1 over a sum of 7.14136…,
//
//	A = | 1        0        0        |   O = A·V = | 1        2        |
//	    | ½        ½        0        |             | 2        3        |
//	    | 0.575975 0.283995 0.140029 |             | 2.128108 3.128108 |
func TestAttendHandComputed(t *testing.T) {
	q := tensor.FromSlice([]float32{1, 0, 0, 1, 1, 1}, 3, 2)
	k := tensor.FromSlice([]float32{1, 1, 0, 1, 1, -1}, 3, 2)
	v := tensor.FromSlice([]float32{1, 2, 3, 4, 5, 6}, 3, 2)
	var h attend
	o := h.forward(q, k, v)
	if !slices.Equal(o.Shape, []int{3, 2}) || !slices.Equal(h.a.Shape, []int{3, 3}) {
		t.Fatalf("O has shape %v and A %v, want [3 2] and [3 3]", o.Shape, h.a.Shape)
	}
	wantA := []float64{1, 0, 0, 0.5, 0.5, 0, 0.5759753452153620, 0.2839954097412600, 0.1400292450433780}
	wantO := []float64{1, 2, 2, 3, 2.1281077996560321, 3.1281077996560321}
	for _, c := range []struct {
		name string
		got  []float32
		want []float64
	}{{"A", h.a.Data, wantA}, {"O", o.Data, wantO}} {
		for i, x := range c.got {
			if !(math.Abs(float64(x)-c.want[i]) <= 0x1p-22*c.want[i]) {
				t.Errorf("%s[%d] = %v, want %v", c.name, i, x, c.want[i])
			}
		}
	}
}

// TestAttendWeights: for random Q and K, every row of A is the prefix of a
// distribution. It is ≥ 0, it sums to 1 up to the rounding of its entries,
// which is at most 2⁻²⁴·Σ_j A_ij, it is exactly 0 above the diagonal, and row 0
// is exactly 1 at j = 0.
func TestAttendWeights(t *testing.T) {
	for _, tt := range []struct {
		t, dh int
		scale float32
	}{{1, 1, 1}, {1, 4, 1}, {2, 4, 1}, {5, 1, 1}, {5, 4, 1}, {64, 32, 1}, {64, 32, 5}} {
		name := fmt.Sprintf("T=%d dh=%d scale=%v", tt.t, tt.dh, tt.scale)
		q, k, v, _ := attendInputs(uint64(tt.t*100+tt.dh), tt.t, tt.dh)
		var h attend
		h.forward(q.Scale(tt.scale), k.Scale(tt.scale), v)
		for i := range tt.t {
			row := h.a.Data[i*tt.t : (i+1)*tt.t]
			var sum float64
			for j, x := range row {
				sum += float64(x)
				if x < 0 || j > i && x != 0 {
					t.Errorf("%s: A[%d][%d] = %v", name, i, j, x)
				}
			}
			if !(math.Abs(sum-1) <= 0x1p-23) {
				t.Errorf("%s: row %d sums to %v", name, i, sum)
			}
		}
		if h.a.Data[0] != 1 {
			t.Errorf("%s: A[0][0] = %v, want 1", name, h.a.Data[0])
		}
	}
}

// TestCausalSoftmaxIsMaskedSoftmax (D2): the softmax over the prefix is the
// softmax over the whole row with S_ij = −Inf above the diagonal, to the bit,
// and the entries of S above the diagonal are not read: a NaN there changes
// nothing.
func TestCausalSoftmaxIsMaskedSoftmax(t *testing.T) {
	const n = 9
	s := tensor.Randn(tensor.NewRNG(1), n, n).Scale(3)
	masked := clone(s)
	nans := clone(s)
	for i := range n {
		for j := i + 1; j < n; j++ {
			masked.Set(float32(math.Inf(-1)), i, j)
			nans.Set(float32(math.NaN()), i, j)
		}
	}
	if got, want := softmaxOf(s), Softmax(masked); !slices.Equal(got.Data, want.Data) {
		t.Errorf("causalSoftmax = %v, the masked Softmax %v", got, want)
	}
	if got, want := softmaxOf(nans), softmaxOf(s); !slices.Equal(got.Data, want.Data) {
		t.Errorf("with NaN above the diagonal: %v, want %v", got, want)
	}
}

// TestAttendZeroQueries: with Q = 0 every score is 0, so whatever K is, row i
// of A is uniform over its i + 1 entries and O is the running mean of V, the
// first idea of derivation 2. Each entry of A rounds to float32 and each sum of
// O runs in float32, so O is within a few ulps of a value of about 1.
func TestAttendZeroQueries(t *testing.T) {
	const n, dh = 8, 4
	_, k, v, _ := attendInputs(2, n, dh)
	var h attend
	o := h.forward(tensor.New(n, dh), k, v)
	mean := make([]float64, dh)
	for i := range n {
		for c := range dh {
			mean[c] += float64(v.At(i, c))
			want := mean[c] / float64(i+1)
			if !(math.Abs(float64(o.At(i, c))-want) <= 1e-6) {
				t.Errorf("O[%d][%d] = %v, want the running mean %v", i, c, o.At(i, c), want)
			}
		}
		for j := range i + 1 {
			if want := float32(1 / float64(i+1)); h.a.At(i, j) != want {
				t.Errorf("A[%d][%d] = %v, want %v", i, j, h.a.At(i, j), want)
			}
		}
	}
}

// TestAttendCausal (derivation 2): changing rows ≥ i of Q, K and V changes no
// row before i of O, to the bit, even for a change of 10⁶. Row i itself does
// change, so the test has something to detect.
func TestAttendCausal(t *testing.T) {
	const n, dh = 7, 4
	q, k, v, _ := attendInputs(3, n, dh)
	var h attend
	want := clone(h.forward(q, k, v)) // the attend's own, until its next forward
	for i := range n {
		changed := []*tensor.Tensor{clone(q), clone(k), clone(v)}
		for _, x := range changed {
			for r := i; r < n; r++ {
				for c := range dh {
					x.Set(1e6*float32(r+c+1), r, c)
				}
			}
		}
		got := h.forward(changed[0], changed[1], changed[2])
		if !slices.Equal(got.Data[:i*dh], want.Data[:i*dh]) {
			t.Errorf("changing rows ≥ %d moved an earlier row: %v, want %v", i, got.Data[:i*dh], want.Data[:i*dh])
		}
		if slices.Equal(got.Data[i*dh:(i+1)*dh], want.Data[i*dh:(i+1)*dh]) {
			t.Errorf("changing rows ≥ %d left row %d as it was", i, i)
		}
	}
}

// TestCausalSoftmaxBackwardRows (derivation 3): every row of dS sums to 0, up
// to rounding. With M = Σ_j A_j·|dA_j|, m's factor 1 − Σ_j A_j is at most 2⁻²⁴
// and the entries round by 2⁻²⁴·Σ_j|dS_j| ≤ 2⁻²³·M, so the sum is below 2⁻²²·M.
// Each entry is the formula in float64 rounded once, to the bit. Entries above
// the diagonal are exactly 0, and those of dA there, which dO·Vᵀ fills, are not
// read: a NaN there changes nothing.
func TestCausalSoftmaxBackwardRows(t *testing.T) {
	const n = 16
	rng := tensor.NewRNG(4)
	a := softmaxOf(tensor.Randn(rng, n, n))
	da := tensor.Randn(rng, n, n).Scale(3)
	ds := backwardOf(a, da)
	nans := clone(da)
	for i := range n {
		var m, sum, bound float64
		for j := range i + 1 {
			m += float64(a.At(i, j)) * float64(da.At(i, j))
			bound += float64(a.At(i, j)) * math.Abs(float64(da.At(i, j)))
		}
		for j := range n {
			var want float32
			if j <= i {
				want = float32(float64(a.At(i, j)) * (float64(da.At(i, j)) - m))
				sum += float64(ds.At(i, j))
			} else {
				nans.Set(float32(math.NaN()), i, j)
			}
			if ds.At(i, j) != want {
				t.Errorf("dS[%d][%d] = %v, want %v", i, j, ds.At(i, j), want)
			}
		}
		if !(math.Abs(sum) <= 0x1p-22*bound) {
			t.Errorf("row %d of dS sums to %v, against a bound of %v", i, sum, 0x1p-22*bound)
		}
	}
	if got := backwardOf(a, nans); !slices.Equal(got.Data, ds.Data) {
		t.Errorf("with NaN above the diagonal of dA: %v, want %v", got, ds)
	}
}

// TestCausalSoftmaxShift (derivation 3): adding one constant to a row of S
// changes nothing in A, the fact the sums of dS are the backward of. The scores
// are multiples of 2⁻⁸ below 8 in size, and the shift is 1024, so S + 1024 is
// exact in float32 and the result is the same to the bit.
func TestCausalSoftmaxShift(t *testing.T) {
	const n = 8
	rng := tensor.NewRNG(5)
	s := tensor.New(n, n)
	for i := range s.Data {
		s.Data[i] = float32(rng.IntN(4096)-2048) / 256
	}
	want := softmaxOf(s)
	for i := range n {
		shifted := clone(s)
		for j := range n {
			shifted.Set(s.At(i, j)+1024, i, j)
		}
		if got := softmaxOf(shifted); !slices.Equal(got.Data, want.Data) {
			t.Errorf("shifting row %d: %v, want %v", i, got, want)
		}
	}
}

// attendGrads runs a forward and a backward pass with dO = r and returns the
// tensors of a gradient check.
func attendGrads(h *attend, q, k, v, r *tensor.Tensor) []checked {
	h.forward(q, k, v)
	dq, dk, dv := h.backward(r)
	return []checked{{"Q", q.Data, dq.Data}, {"K", k.Data, dk.Data}, {"V", v.Data, dv.Data}}
}

// TestAttendGradCheck checks dQ, dK and dV through the probe loss, a random
// linear function of O, with the step and tolerance of done-when item 1, which
// TestAttendGradCheckStep measured to fit one head. At T = 1, A = 1 and nothing
// depends on Q or K: their gradients are exactly 0.
func TestAttendGradCheck(t *testing.T) {
	for _, n := range []int{1, 2, 5} {
		for _, dh := range []int{1, 4} {
			q, k, v, r := attendInputs(uint64(10*n+dh), n, dh)
			var h attend
			checks := attendGrads(&h, q, k, v, r)
			f := func() float64 { return testutil.Probe(r, h.forward(q, k, v)) }
			for _, p := range checks {
				err := testutil.GradCheck(f, p.x, p.g, testutil.GradStepDeep)
				t.Logf("T = %d, d_h = %d, d%s: largest error %.1e", n, dh, p.name, err)
				if !(err <= testutil.GradTolDeep) {
					t.Errorf("T = %d, d_h = %d, d%s: largest error %v, want ≤ %v", n, dh, p.name, err, testutil.GradTolDeep)
				}
				if n == 1 && p.name != "V" && !testutil.IsZero(p.g) {
					t.Errorf("T = 1: d%s = %v, want 0", p.name, p.g)
				}
			}
		}
	}
}

// TestAttendGradCheckCatchesBugs: planted bugs, each written as the right
// gradient with one thing changed: c left out of dQ or of dK, dS without m, dS
// and A not transposed where derivation 4 transposes them. d_h = 4, since at
// d_h = 1 c is 1.
func TestAttendGradCheckCatchesBugs(t *testing.T) {
	const n, dh = 5, 4
	q, k, v, r := attendInputs(6, n, dh)
	var h attend
	h.forward(q, k, v)
	dq, dk, _ := h.backward(r)
	da := tensor.MatMul(r, v.Transpose(0, 1))
	ds := backwardOf(h.a, da)
	f := func() float64 { return testutil.Probe(r, h.forward(q, k, v)) }
	for _, bug := range []checked{
		{"dQ without c", q.Data, dq.Scale(1 / h.c).Data},
		{"dK without c", k.Data, dk.Scale(1 / h.c).Data},
		{"dS without m", q.Data, tensor.MatMul(tensor.Mul(h.a, da), k).Scale(h.c).Data},
		{"dK from dS, not dSᵀ", k.Data, tensor.MatMul(ds, q).Scale(h.c).Data},
		{"dV from A, not Aᵀ", v.Data, tensor.MatMul(h.a, r).Data},
	} {
		err := testutil.GradCheck(f, bug.x, bug.g, testutil.GradStepDeep)
		t.Logf("%s: error %.3f", bug.name, err)
		if !(err > 30*testutil.GradTolDeep) {
			t.Errorf("%s: error %v, want far above the tolerance %v", bug.name, err, testutil.GradTolDeep)
		}
	}
}

// TestAttendHugeScores: scores of ±1000 do not overflow (D2). With Q all 1 and
// K of alternating ±1000 at d_h = 1, row i is equal over its even j and 0 over
// the odd ones, since e^−2000 underflows to exactly 0, and O and the gradients
// are finite. So is A for scores drawn anywhere in ±1000.
func TestAttendHugeScores(t *testing.T) {
	const n = 6
	q, k, v := tensor.New(n, 1), tensor.New(n, 1), tensor.New(n, 1)
	for i := range n {
		q.Data[i] = 1
		k.Data[i] = 1000
		if i%2 == 1 {
			k.Data[i] = -1000
		}
		v.Data[i] = float32(i)
	}
	var h attend
	o := h.forward(q, k, v)
	for i := range n {
		for j := range n {
			var want float32
			if j <= i && j%2 == 0 {
				want = 1 / float32(i/2+1)
			}
			if h.a.At(i, j) != want {
				t.Errorf("A[%d][%d] = %v, want %v", i, j, h.a.At(i, j), want)
			}
		}
	}
	dq, dk, dv := h.backward(tensor.FromSlice([]float32{1, 2, 3, 4, 5, 6}, n, 1))
	for _, x := range [][]float32{o.Data, dq.Data, dk.Data, dv.Data} {
		if slices.ContainsFunc(x, notFinite) {
			t.Errorf("not finite: %v", x)
		}
	}

	rng := tensor.NewRNG(7)
	s := tensor.New(n, n)
	for i := range s.Data {
		s.Data[i] = 2000*float32(rng.Float64()) - 1000
	}
	if a := softmaxOf(s); slices.ContainsFunc(a.Data, notFinite) {
		t.Errorf("scores of ±1000 give A = %v", a)
	}
}

// notFinite reports a NaN or an infinity.
func notFinite(x float32) bool {
	return math.IsNaN(float64(x)) || math.IsInf(float64(x), 0)
}

// TestAttendNonFinite: a NaN is not hidden. In row r of Q it makes row r of A
// NaN, in row r of K rows ≥ r, and the rows before r are what they were. In row
// r of V it leaves A alone and reaches every row of O, those before r too,
// through 0·NaN, so causality is a statement about a finite V. The second
// column of O, which reads no NaN, stays as it was.
func TestAttendNonFinite(t *testing.T) {
	const n, dh, r = 5, 2, 2
	q, k, v, _ := attendInputs(11, n, dh)
	var h attend
	wantO, wantA := clone(h.forward(q, k, v)), clone(h.a) // the attend's own, until its next forward
	nan := float32(math.NaN())
	notNaN := func(x float32) bool { return !math.IsNaN(float64(x)) }
	for _, tt := range []struct {
		name string
		in   *tensor.Tensor
		last int // the last row of A that is NaN
	}{{"Q", q, r}, {"K", k, n - 1}} {
		saved := tt.in.At(r, 0)
		tt.in.Set(nan, r, 0)
		h.forward(q, k, v)
		tt.in.Set(saved, r, 0)
		for i := range n {
			got, want := h.a.Data[i*n:i*n+i+1], wantA.Data[i*n:i*n+i+1]
			if i >= r && i <= tt.last {
				if slices.ContainsFunc(got, notNaN) {
					t.Errorf("NaN in row %d of %s: row %d of A = %v, want NaN", r, tt.name, i, got)
				}
			} else if !slices.Equal(got, want) {
				t.Errorf("NaN in row %d of %s: row %d of A = %v, want %v", r, tt.name, i, got, want)
			}
		}
	}
	v.Set(nan, r, 0)
	o := h.forward(q, k, v)
	if !slices.Equal(h.a.Data, wantA.Data) {
		t.Errorf("NaN in V moved A: %v, want %v", h.a, wantA)
	}
	for i := range n {
		if got := o.At(i, 0); notNaN(got) {
			t.Errorf("NaN in V: O[%d][0] = %v, want NaN", i, got)
		}
		if got, want := o.At(i, 1), wantO.At(i, 1); got != want {
			t.Errorf("NaN in V: O[%d][1] = %v, want %v", i, got, want)
		}
	}
}

// TestAttendReadsViews: views of Q, K, V and dO give what their contiguous
// copies give, to the bit, and no input changes.
func TestAttendReadsViews(t *testing.T) {
	const n, dh = 5, 4
	q, k, v, r := attendInputs(8, dh, n)
	inputs := []*tensor.Tensor{q, k, v, r}
	saved := make([][]float32, len(inputs))
	views := make([]*tensor.Tensor, len(inputs))
	for i, x := range inputs {
		saved[i] = slices.Clone(x.Data)
		views[i] = x.Transpose(0, 1)
		if views[i].IsContiguous() {
			t.Fatal("the transpose is contiguous; the test needs a view")
		}
	}
	var h, plain attend
	gotO := h.forward(views[0], views[1], views[2])
	gotQ, gotK, gotV := h.backward(views[3])
	wantO := plain.forward(views[0].Contiguous(), views[1].Contiguous(), views[2].Contiguous())
	wantQ, wantK, wantV := plain.backward(views[3].Contiguous())
	for i, pair := range [][2]*tensor.Tensor{{gotO, wantO}, {gotQ, wantQ}, {gotK, wantK}, {gotV, wantV}} {
		if !slices.Equal(pair[0].Data, pair[1].Data) {
			t.Errorf("result %d: views give %v, their copies %v", i, pair[0], pair[1])
		}
	}
	for i, x := range inputs {
		if !slices.Equal(x.Data, saved[i]) {
			t.Errorf("input %d changed", i)
		}
	}
}

// TestAttendReuse: a forward pass replaces all that an attend holds, T and d_h
// included, so one used before, whose buffers are larger, gives what a fresh one
// gives, and a backward repeated gives the same.
func TestAttendReuse(t *testing.T) {
	q, k, v, r := attendInputs(9, 3, 2)
	var used, fresh attend
	earlierQ, earlierK, earlierV, earlierR := attendInputs(10, 5, 4)
	used.forward(earlierQ, earlierK, earlierV)
	used.backward(earlierR)
	got := used.forward(q, k, v)
	want := fresh.forward(q, k, v)
	if !slices.Equal(got.Data, want.Data) {
		t.Errorf("after an earlier call O = %v, want %v", got, want)
	}
	gotQ, gotK, gotV := used.backward(r)
	gotQ, gotK, gotV = clone(gotQ), clone(gotK), clone(gotV) // the attend's own, until its next backward
	againQ, againK, againV := used.backward(r)
	wantQ, wantK, wantV := fresh.backward(r)
	for i, pair := range [][3]*tensor.Tensor{{gotQ, againQ, wantQ}, {gotK, againK, wantK}, {gotV, againV, wantV}} {
		if !slices.Equal(pair[0].Data, pair[2].Data) || !slices.Equal(pair[1].Data, pair[2].Data) {
			t.Errorf("gradient %d: %v and %v, want %v", i, pair[0], pair[1], pair[2])
		}
	}
}

// TestAttendBadShapesPanic: Q, K and V that are not r×d_h and two n×d_h with
// 1 ≤ r ≤ n panic in forward, and backward panics before a forward and for a
// dO of another shape than O, each with attend's message. K and V of more rows
// than Q are no error, but an offset (derivation 6 of tasks/09-inference.md).
func TestAttendBadShapesPanic(t *testing.T) {
	ok := tensor.New(3, 2)
	for _, tt := range []struct {
		name    string
		q, k, v *tensor.Tensor
	}{
		{"Q not a matrix", tensor.New(6), tensor.New(6), tensor.New(6)},
		{"no positions", tensor.New(0, 2), tensor.New(0, 2), tensor.New(0, 2)},
		{"no columns", tensor.New(3, 0), tensor.New(3, 0), tensor.New(3, 0)},
		{"K not a matrix", ok, tensor.New(8), tensor.New(4, 2)},
		{"K and V of fewer rows", ok, tensor.New(2, 2), tensor.New(2, 2)},
		{"K of more rows than V", ok, tensor.New(4, 2), ok},
		{"K of other columns", ok, tensor.New(3, 1), ok},
		{"K and V of other columns", ok, tensor.New(4, 3), tensor.New(4, 3)},
		{"V of other rows", ok, ok, tensor.New(2, 2)},
		{"V of more rows than K", ok, tensor.New(4, 2), tensor.New(5, 2)},
		{"V of other columns", ok, ok, tensor.New(3, 1)},
	} {
		testutil.MustPanicWith(t, tt.name, "nn: attend.forward: Q, K and V have shapes", func() {
			var h attend
			h.forward(tt.q, tt.k, tt.v)
		})
	}
	var offset attend
	if o := offset.forward(ok, tensor.New(4, 2), tensor.New(4, 2)); !slices.Equal(o.Shape, []int{3, 2}) {
		t.Errorf("at the offset 1 O has shape %v, want 3×2", o.Shape)
	}
	testutil.MustPanicWith(t, "backward before forward", "nn: attend.Backward: no Forward before it", func() {
		var h attend
		h.backward(ok)
	})
	for _, shape := range [][]int{{3}, {2, 2}, {3, 1}} {
		testutil.MustPanicWith(t, fmt.Sprintf("backward with dO of shape %v", shape), "nn: attend.Backward: dy has shape", func() {
			var h attend
			h.forward(ok, ok, ok)
			h.backward(tensor.New(shape...))
		})
	}
}

// attentionStd is the σ of the weights of most tests of Attention: at d = 12
// the entries of Z are then about 1.
const attentionStd = 0.3

// newTestAttention returns a layer of d columns with weights from N(0, std²)
// and biases from N(0, 1), and a batch x of b windows of n rows and a probe r,
// both from N(0, 1), all from seed: newTestGQA at kvHeads = heads.
func newTestAttention(seed uint64, b, n, d, heads int, std float32) (a *Attention, x, r *tensor.Tensor) {
	return newTestGQA(seed, b, n, d, heads, heads, std)
}

// newTestGQA is newTestAttention for a layer of kvHeads heads of keys and
// values (derivation 8 of tasks/11-modern.md).
func newTestGQA(seed uint64, b, n, d, heads, kvHeads int, std float32) (a *Attention, x, r *tensor.Tensor) {
	rng := tensor.NewRNG(seed)
	a = NewGroupedAttention(d, heads, kvHeads, std, std, rng)
	copy(a.Proj.B.W.Data, tensor.Randn(rng, len(a.Proj.B.W.Data)).Data)
	copy(a.Out.B.W.Data, tensor.Randn(rng, d).Data)
	return a, tensor.Randn(rng, b*n, d), tensor.Randn(rng, b*n, d)
}

// TestNewAttention: Proj and then Out are what NewLinear draws from the same
// RNG, each with its own σ, and Params lists their four tensors. Both σ = 0
// draw nothing, so rng may be nil.
func TestNewAttention(t *testing.T) {
	const d, heads = 12, 3
	rng := tensor.NewRNG(1)
	a := NewAttention(d, heads, 0.5, 2, rng)
	rng = tensor.NewRNG(1)
	proj, out := NewLinear(d, 3*d, 0.5, rng), NewLinear(d, d, 2, rng)
	if a.Heads != heads {
		t.Errorf("Heads = %d, want %d", a.Heads, heads)
	}
	params := a.Params()
	if len(params) != 4 {
		t.Fatalf("%d parameters, want 4", len(params))
	}
	for i, wantP := range []*Param{proj.W, proj.B, out.W, out.B} {
		if !slices.Equal(params[i].W.Shape, wantP.W.Shape) || !slices.Equal(params[i].W.Data, wantP.W.Data) {
			t.Errorf("parameter %d = %v, want %v", i, params[i].W, wantP.W)
		}
	}
	for i, p := range []*Param{a.Proj.W, a.Proj.B, a.Out.W, a.Out.B} {
		if params[i] != p {
			t.Errorf("parameter %d is not the layer's own", i)
		}
	}
	if z := NewAttention(d, heads, 0, 0, nil); !testutil.IsZero(z.Proj.W.W.Data) || !testutil.IsZero(z.Out.W.W.Data) {
		t.Errorf("σ = 0 gave weights %v and %v", z.Proj.W.W, z.Out.W.W)
	}
	if a.KVHeads != heads {
		t.Errorf("KVHeads = %d, want %d: a head of keys and values for each head", a.KVHeads, heads)
	}
}

// TestNewGroupedAttention (derivation 8 of tasks/11-modern.md): with G heads of
// keys and values, Proj is d → d + 2·G·d_h, drawn first, and Out d → d after
// it, as NewLinear draws them from the same RNG. At G = H the layer is
// NewAttention's, to the bit.
func TestNewGroupedAttention(t *testing.T) {
	const d, heads = 12, 6 // d_h = 2
	for _, kv := range []int{1, 2, 3, 6} {
		a := NewGroupedAttention(d, heads, kv, 0.5, 2, tensor.NewRNG(1))
		rng := tensor.NewRNG(1)
		proj, out := NewLinear(d, d+2*kv*2, 0.5, rng), NewLinear(d, d, 2, rng)
		if a.Heads != heads || a.KVHeads != kv {
			t.Errorf("G = %d: Heads = %d, KVHeads = %d", kv, a.Heads, a.KVHeads)
		}
		for i, wantP := range []*Param{proj.W, proj.B, out.W, out.B} {
			if p := a.Params()[i]; !slices.Equal(p.W.Shape, wantP.W.Shape) || !slices.Equal(p.W.Data, wantP.W.Data) {
				t.Errorf("G = %d: parameter %d = %v, want %v", kv, i, p.W, wantP.W)
			}
		}
	}
	gqa, mha := NewGroupedAttention(d, heads, heads, 0.5, 2, tensor.NewRNG(2)), NewAttention(d, heads, 0.5, 2, tensor.NewRNG(2))
	for i, p := range gqa.Params() {
		if !slices.Equal(p.W.Data, mha.Params()[i].W.Data) {
			t.Errorf("G = H: parameter %d differs from NewAttention's", i)
		}
	}
}

// TestAttentionShapes: at several sizes, Y and dX are (B·T)×d, and Weights is
// T×T, whatever the batch.
func TestAttentionShapes(t *testing.T) {
	for _, tt := range []struct{ b, n, d, heads int }{
		{1, 1, 1, 1}, {3, 1, 4, 2}, {1, 7, 4, 4}, {2, 5, 12, 3}, {4, 3, 12, 12},
	} {
		a, x, r := newTestAttention(2, tt.b, tt.n, tt.d, tt.heads, attentionStd)
		y := a.Forward(x, tt.n)
		dx := a.Backward(r)
		want := []int{tt.b * tt.n, tt.d}
		if !slices.Equal(y.Shape, want) || !slices.Equal(dx.Shape, want) {
			t.Errorf("%+v: Y has shape %v and dX %v, want %v", tt, y.Shape, dx.Shape, want)
		}
		if got := a.Weights(tt.b-1, tt.heads-1).Shape; !slices.Equal(got, []int{tt.n, tt.n}) {
			t.Errorf("%+v: Weights has shape %v, want %d×%d", tt, got, tt.n, tt.n)
		}
	}
}

// TestAttentionOneRow: at T = 1 every A is (1), so O = V, to the bit, and Q and
// K count for nothing: their columns of Proj get a gradient of exactly 0, and
// the V columns do not.
func TestAttentionOneRow(t *testing.T) {
	const windows, d, heads = 3, 8, 2
	a, x, r := newTestAttention(3, windows, 1, d, heads, attentionStd)
	y := clone(a.Forward(x, 1)) // Out's own, until its next Forward
	a.Backward(r)
	z := a.Proj.Forward(x)
	v := tensor.New(windows, d)
	for i := range windows {
		copy(v.Data[i*d:(i+1)*d], z.Data[i*3*d+2*d:(i+1)*3*d])
	}
	if want := a.Out.Forward(v); !slices.Equal(y.Data, want.Data) {
		t.Errorf("Y = %v, want Out(V) = %v", y, want)
	}
	dw, db := a.Proj.W.Grad.Data, a.Proj.B.Grad.Data
	if !testutil.IsZero(db[:2*d]) {
		t.Errorf("the biases of Q and K have gradient %v, want 0", db[:2*d])
	}
	if testutil.IsZero(db[2*d:]) {
		t.Error("the biases of V have gradient 0")
	}
	for i := range d {
		row := dw[i*3*d : (i+1)*3*d]
		if !testutil.IsZero(row[:2*d]) {
			t.Errorf("row %d of Proj's W: the columns of Q and K have gradient %v, want 0", i, row[:2*d])
		}
		if testutil.IsZero(row[2*d:]) {
			t.Errorf("row %d of Proj's W: the columns of V have gradient 0", i)
		}
	}
}

// TestAttentionIsItsHeads: with an Out that hands O over as it is, each (window,
// head) of Y is what attend gives on its own rows and columns of Z, to the bit,
// in the order of GPT-2's split: Q, K, V, and then head 0, 1, …. The columns
// are read here entry by entry, not with cut. One head is attend on all of each
// third of Z, and heads = d is the smallest head there is. With a Rotary, Z is
// Proj's output with its Q and K columns turned, each window from position 0
// (D6 of tasks/11-modern.md), by a Rotary of the test's own. With BF16, each
// head is an attend with bf16 (D12 there), as TestAttendBF16 checks it. With
// G < H heads of keys and values (derivation 8 there), Z has d + 2·G·d_h
// columns, and head h reads the keys at d + g·d_h and the values at
// d + G·d_h + g·d_h, g = ⌊h·G/H⌋: at G = 1 every head reads the same.
func TestAttentionIsItsHeads(t *testing.T) {
	const windows, n, d = 2, 5, 12
	for _, tt := range []struct {
		heads, kv  int
		rope, bf16 bool
	}{{1, 1, false, false}, {2, 2, false, false}, {3, 3, false, false}, {12, 12, false, false}, {1, 1, true, false}, {2, 2, true, false}, {3, 3, true, false}, {6, 6, true, false},
		{2, 2, false, true}, {3, 3, true, true},
		{2, 1, false, false}, {6, 1, false, false}, {6, 2, false, false}, {6, 3, false, false}, {12, 4, false, false}, {6, 2, true, false}, {6, 3, true, true}} {
		heads, kv := tt.heads, tt.kv
		a, x, _ := newTestGQA(uint64(heads+20*kv), windows, n, d, heads, kv, attentionStd)
		clear(a.Out.W.W.Data)
		clear(a.Out.B.W.Data)
		for i := range d {
			a.Out.W.W.Set(1, i, i)
		}
		dh := d / heads
		if tt.rope {
			a.Rotary = NewRotary(dh)
		}
		a.BF16 = tt.bf16
		y := a.Forward(x, n)
		z := a.Proj.Forward(x)
		if tt.rope {
			NewRotary(dh).Forward(z, d+kv*dh, n, 0)
		}
		for b := range windows {
			for h := range heads {
				part := func(col int) *tensor.Tensor {
					m := tensor.New(n, dh)
					for i := range n {
						for j := range dh {
							m.Set(z.At(b*n+i, col+j), i, j)
						}
					}
					return m
				}
				g := h * kv / heads
				one := attend{bf16: tt.bf16}
				o := one.forward(part(h*dh), part(d+g*dh), part(d+kv*dh+g*dh))
				for i := range n {
					for j := range dh {
						if got, want := y.At(b*n+i, h*dh+j), o.At(i, j); got != want {
							t.Errorf("%+v, window %d, head %d: O[%d][%d] = %v, want %v", tt, b, h, i, j, got, want)
						}
					}
				}
				if got := a.Weights(b, h); !slices.Equal(got.Data, one.a.Data) {
					t.Errorf("%+v: Weights(%d, %d) = %v, want %v", tt, b, h, got, one.a)
				}
			}
		}
	}
}

// TestAttentionRotary: a Rotary turns each window from position 0 (D6 of
// tasks/11-modern.md). So row 0 of every window, whose query and key sit at
// position 0 and which attends to itself alone, is the layer's row without a
// Rotary, to the bit, and every later row changes. Turned at its row of the
// batch, the first row of every window but the first would change too.
func TestAttentionRotary(t *testing.T) {
	const windows, n, d, heads = 3, 4, 8, 2
	a, x, _ := newTestAttention(7, windows, n, d, heads, attentionStd)
	plain := clone(a.Forward(x, n)) // Out's own, until its next Forward
	a.Rotary = NewRotary(d / heads)
	turned := a.Forward(x, n)
	for r := range windows * n {
		same := slices.Equal(turned.Data[r*d:(r+1)*d], plain.Data[r*d:(r+1)*d])
		if first := r%n == 0; same != first {
			t.Errorf("row %d, position %d of its window: the same as without RoPE: %t", r, r%n, same)
		}
	}
}

// TestAttentionWindowsDoNotMix: changing a window changes every row of it, and
// leaves the rows of every other window alone, to the bit.
func TestAttentionWindowsDoNotMix(t *testing.T) {
	const windows, n, d, heads = 3, 4, 6, 2
	a, x, _ := newTestAttention(4, windows, n, d, heads, attentionStd)
	want := clone(a.Forward(x, n)) // Out's own, until its next Forward
	for b := range windows {
		changed := clone(x)
		for i := b * n * d; i < (b+1)*n*d; i++ {
			changed.Data[i]++
		}
		got := a.Forward(changed, n)
		for r := range windows * n {
			same := slices.Equal(got.Data[r*d:(r+1)*d], want.Data[r*d:(r+1)*d])
			if inside := r/n == b; same == inside {
				t.Errorf("window %d changed: row %d: same = %t", b, r, same)
			}
		}
	}
}

// TestAttentionNaN: a NaN in one entry of x makes every entry of its window of
// Y NaN, the rows before it too (the contract of attend), and no other window
// changes by a bit.
func TestAttentionNaN(t *testing.T) {
	const windows, n, d, heads = 3, 5, 6, 2
	a, x, _ := newTestAttention(5, windows, n, d, heads, attentionStd)
	want := clone(a.Forward(x, n)) // Out's own, until its next Forward
	x.Set(float32(math.NaN()), 1*n+3, 2)
	got := a.Forward(x, n)
	for r := range windows * n {
		row := got.Data[r*d : (r+1)*d]
		if r/n == 1 {
			if slices.ContainsFunc(row, func(y float32) bool { return !math.IsNaN(float64(y)) }) {
				t.Errorf("row %d of the window of the NaN = %v, want NaN", r, row)
			}
		} else if !slices.Equal(row, want.Data[r*d:(r+1)*d]) {
			t.Errorf("row %d of another window = %v, want %v", r, row, want.Data[r*d:(r+1)*d])
		}
	}
}

// TestAttentionCausal: through the whole layer, changing rows ≥ i of a window
// changes no row before i, to the bit, and does change row i. The change is
// large, so that a weight that leaked would show. A Rotary turns each row
// alone, so it keeps that.
func TestAttentionCausal(t *testing.T) {
	const windows, n, d = 2, 6, 12
	for _, tt := range []struct {
		heads int
		rope  bool
	}{{1, false}, {3, false}, {3, true}} {
		heads := tt.heads
		a, x, _ := newTestAttention(uint64(heads), windows, n, d, heads, attentionStd)
		if tt.rope {
			a.Rotary = NewRotary(d / heads)
		}
		want := clone(a.Forward(x, n)) // Out's own, until its next Forward
		for b := range windows {
			for i := range n {
				changed := clone(x)
				for j := (b*n + i) * d; j < (b+1)*n*d; j++ {
					changed.Data[j] += 1000
				}
				got := a.Forward(changed, n)
				first := b * n * d
				if end := (b*n + i) * d; !slices.Equal(got.Data[first:end], want.Data[first:end]) {
					t.Errorf("heads = %d, RoPE %t, window %d: changing rows ≥ %d changed an earlier row", heads, tt.rope, b, i)
				}
				row := (b*n + i) * d
				if slices.Equal(got.Data[row:row+d], want.Data[row:row+d]) {
					t.Errorf("heads = %d, RoPE %t, window %d: changing rows ≥ %d left row %d alone", heads, tt.rope, b, i, i)
				}
			}
		}
	}
}

// TestAttentionHasNoOrder is the order argument of derivation 2: swapping rows
// 0 and 1 of every window of x changes no row ≥ 2 of the output beyond
// rounding, as such a row sums the same terms in another order. The tolerance
// is ten times the largest move measured. Rows 0 and 1 do change: each of them
// sees one row of the two.
func TestAttentionHasNoOrder(t *testing.T) {
	const windows, n, d, heads, tol = 3, 6, 12, 3, 5e-6
	for seed := range uint64(4) {
		a, x, _ := newTestAttention(seed, windows, n, d, heads, attentionStd)
		want := clone(a.Forward(x, n)) // Out's own, until its next Forward
		swapped := clone(x)
		for b := range windows {
			row0, row1 := swapped.Data[b*n*d:(b*n+1)*d], swapped.Data[(b*n+1)*d:(b*n+2)*d]
			for j := range d {
				row0[j], row1[j] = row1[j], row0[j]
			}
		}
		got := a.Forward(swapped, n)
		var worst float64
		for r := range windows * n {
			var largest float64
			for j := range d {
				largest = math.Max(largest, math.Abs(float64(got.At(r, j))-float64(want.At(r, j))))
			}
			if r%n >= 2 {
				worst = math.Max(worst, largest)
				if !(largest <= tol) {
					t.Errorf("seed %d: row %d moved by %v, want ≤ %v", seed, r, largest, tol)
				}
			} else if !(largest > 100*tol) {
				t.Errorf("seed %d: row %d moved by %v, want it to change", seed, r, largest)
			}
		}
		t.Logf("seed %d: rows ≥ 2 moved by at most %.1e", seed, worst)
	}
}

// TestAttentionGradCheck: Backward against finite differences, over x and every
// parameter, at D6's σ = 0.02 and at a larger one, with one window and several,
// one head and several, down to heads of one column, and at T = 1. With a
// Rotary (step 6 of tasks/11-modern.md), at the same step and tolerance, down
// to heads of one pair. With G < H heads of keys and values (derivation 8
// there), whose dK and dV add over a group's heads, at G = 1 and between, with
// and without a Rotary.
func TestAttentionGradCheck(t *testing.T) {
	names := []string{"Proj's W", "Proj's b", "Out's W", "Out's b"}
	for _, tt := range []struct {
		b, n, d, heads, kv int
		std                float32
		rope               bool
	}{
		{1, 1, 4, 1, 1, attentionStd, false},
		{2, 1, 4, 2, 2, attentionStd, false},
		{1, 2, 4, 2, 2, attentionStd, false},
		{2, 3, 4, 2, 2, attentionStd, false},
		{2, 3, 4, 4, 4, attentionStd, false},
		{2, 5, 8, 4, 4, attentionStd, false},
		{3, 4, 12, 3, 3, attentionStd, false},
		{2, 5, 8, 4, 4, 0.02, false},
		{3, 4, 12, 3, 3, 0.02, false},
		{2, 6, 16, 2, 2, attentionStd, false},
		{1, 1, 4, 1, 1, attentionStd, true},
		{1, 2, 4, 2, 2, attentionStd, true},
		{2, 3, 4, 2, 2, attentionStd, true},
		{2, 5, 8, 4, 4, attentionStd, true},
		{3, 4, 12, 3, 3, attentionStd, true},
		{2, 6, 16, 2, 2, attentionStd, true},
		{2, 5, 8, 4, 4, 0.02, true},
		{3, 4, 12, 3, 3, 0.02, true},
		{2, 1, 4, 2, 1, attentionStd, false},
		{2, 3, 4, 4, 1, attentionStd, false},
		{2, 5, 8, 4, 1, attentionStd, false},
		{2, 5, 8, 4, 2, attentionStd, false},
		{3, 4, 12, 6, 3, attentionStd, false},
		{2, 5, 8, 4, 1, 0.02, false},
		{2, 3, 8, 2, 1, attentionStd, true},
		{2, 5, 8, 4, 2, attentionStd, true},
		{3, 4, 12, 6, 2, attentionStd, true},
		{2, 5, 8, 4, 1, 0.02, true},
	} {
		a, x, r := newTestGQA(uint64(tt.b+10*tt.n+100*tt.heads+1000*tt.kv), tt.b, tt.n, tt.d, tt.heads, tt.kv, tt.std)
		if tt.rope {
			a.Rotary = NewRotary(tt.d / tt.heads)
		}
		a.Forward(x, tt.n)
		checks := []checked{{"x", x.Data, a.Backward(r).Data}}
		for i, p := range a.Params() {
			checks = append(checks, checked{names[i], p.W.Data, p.Grad.Data})
		}
		f := func() float64 { return testutil.Probe(r, a.Forward(x, tt.n)) }
		for _, p := range checks {
			err := testutil.GradCheck(f, p.x, p.g, testutil.GradStepDeep)
			t.Logf("%+v, d%s: largest error %.1e", tt, p.name, err)
			if !(err <= testutil.GradTolDeep) {
				t.Errorf("%+v, d%s: largest error %v, want ≤ %v", tt, p.name, err, testutil.GradTolDeep)
			}
			if testutil.IsZero(p.g) {
				t.Errorf("%+v, d%s = 0", tt, p.name)
			}
		}
	}
}

// TestAttentionGroupSums (derivation 8 of tasks/11-modern.md): with G < H, the
// rows of dZ that Backward hands Proj hold, in window b, each head's dQ in its
// own columns, and in the K and V columns of group g the sum of the dK and dV
// of its heads, each computed by the head's attend, added in float32 in the
// order of h from the group's first: the order that the GPU's model adds them
// in, to the bit. At G = H each head's own, as before G.
func TestAttentionGroupSums(t *testing.T) {
	const windows, n, d = 3, 5, 12
	for _, tt := range []struct{ heads, kv int }{{4, 1}, {6, 2}, {6, 3}, {3, 3}} {
		a, x, r := newTestGQA(uint64(7*tt.heads+tt.kv), windows, n, d, tt.heads, tt.kv, attentionStd)
		a.Forward(x, n)
		a.Backward(r)
		dh, per := d/tt.heads, tt.heads/tt.kv
		kv := tt.kv * dh
		for b := range windows {
			for g := range tt.kv {
				wantK, wantV := tensor.New(n, dh), tensor.New(n, dh)
				for j := range per {
					h := g*per + j
					head := a.head(b, h)
					for i := range n {
						for c := range dh {
							if got, want := a.dz.At(b*n+i, h*dh+c), head.dq.At(i, c); got != want {
								t.Errorf("%+v, window %d, head %d: dQ[%d][%d] = %v, want the head's %v", tt, b, h, i, c, got, want)
							}
							if j == 0 {
								wantK.Set(head.dk.At(i, c), i, c)
								wantV.Set(head.dv.At(i, c), i, c)
							} else {
								wantK.Set(wantK.At(i, c)+head.dk.At(i, c), i, c)
								wantV.Set(wantV.At(i, c)+head.dv.At(i, c), i, c)
							}
						}
					}
				}
				for i := range n {
					for c := range dh {
						if got, want := a.dz.At(b*n+i, d+g*dh+c), wantK.At(i, c); math.Float32bits(got) != math.Float32bits(want) {
							t.Errorf("%+v, window %d, group %d: dK[%d][%d] = %v, want %v", tt, b, g, i, c, got, want)
						}
						if got, want := a.dz.At(b*n+i, d+kv+g*dh+c), wantV.At(i, c); math.Float32bits(got) != math.Float32bits(want) {
							t.Errorf("%+v, window %d, group %d: dV[%d][%d] = %v, want %v", tt, b, g, i, c, got, want)
						}
					}
				}
			}
		}
	}
}

// TestAttentionAccumulates: two Backward calls return the same dX and add
// twice, exactly, as Linear's do.
func TestAttentionAccumulates(t *testing.T) {
	a, x, r := newTestAttention(6, 2, 4, 8, 2, attentionStd)
	a.Forward(x, 4)
	dx := clone(a.Backward(r)) // Proj's own, until its next Backward
	once := make([]*tensor.Tensor, 4)
	for i, p := range a.Params() {
		once[i] = clone(p.Grad)
	}
	if again := a.Backward(r); !slices.Equal(again.Data, dx.Data) {
		t.Errorf("a second Backward gave dX = %v, want %v", again, dx)
	}
	for i, p := range a.Params() {
		for j, g := range p.Grad.Data {
			if want := 2 * once[i].Data[j]; g != want {
				t.Errorf("parameter %d, entry %d: gradient %v, want %v", i, j, g, want)
			}
		}
	}
}

// TestAttentionReuse: a layer that ran on another T and B gives what a fresh
// layer gives, in both passes, for t below the T of the earlier call, as
// sampling will, and above it.
func TestAttentionReuse(t *testing.T) {
	const d, heads = 8, 2
	for _, tt := range []struct{ b, n, earlierB, earlierN int }{{2, 3, 4, 5}, {4, 5, 2, 3}, {1, 1, 2, 7}} {
		used, x, r := newTestAttention(7, tt.b, tt.n, d, heads, attentionStd)
		fresh, _, _ := newTestAttention(7, tt.b, tt.n, d, heads, attentionStd)
		used.Forward(tensor.Randn(tensor.NewRNG(8), tt.earlierB*tt.earlierN, d), tt.earlierN)
		got, want := used.Forward(x, tt.n), fresh.Forward(x, tt.n)
		if !slices.Equal(got.Data, want.Data) {
			t.Errorf("%+v: Y = %v, want %v", tt, got, want)
		}
		if gotDX, wantDX := used.Backward(r), fresh.Backward(r); !slices.Equal(gotDX.Data, wantDX.Data) {
			t.Errorf("%+v: dX = %v, want %v", tt, gotDX, wantDX)
		}
		if got := used.Weights(tt.b-1, heads-1); !slices.Equal(got.Data, fresh.Weights(tt.b-1, heads-1).Data) {
			t.Errorf("%+v: Weights = %v", tt, got)
		}
	}
}

// TestAttentionReadsViews: x and dY may be views, and neither they nor the
// tensors under them change.
func TestAttentionReadsViews(t *testing.T) {
	const windows, n, d, heads = 2, 3, 4, 2
	a, _, _ := newTestAttention(9, windows, n, d, heads, attentionStd)
	rng := tensor.NewRNG(10)
	x, r := tensor.Randn(rng, d, windows*n).Transpose(0, 1), tensor.Randn(rng, d, windows*n).Transpose(0, 1)
	if x.IsContiguous() || r.IsContiguous() {
		t.Fatal("the transpose is contiguous; the test needs a view")
	}
	savedX, savedR := slices.Clone(x.Data), slices.Clone(r.Data)
	gotY := clone(a.Forward(x, n)) // the layers' own, until their next call
	gotDX := clone(a.Backward(r))
	wantY := a.Forward(x.Contiguous(), n)
	wantDX := a.Backward(r.Contiguous())
	if !slices.Equal(gotY.Data, wantY.Data) || !slices.Equal(gotDX.Data, wantDX.Data) {
		t.Errorf("views give Y = %v and dX = %v, their copies %v and %v", gotY, gotDX, wantY, wantDX)
	}
	if !slices.Equal(x.Data, savedX) || !slices.Equal(r.Data, savedR) {
		t.Error("an input changed")
	}
}

// TestAttentionBadInputPanics: every way the layer can be misused panics.
// Weights(0, heads) and Weights(1, −1) matter most: the index b·heads + h is
// then in range, and names a head of the next window or of the one before.
func TestAttentionBadInputPanics(t *testing.T) {
	for _, tt := range []struct {
		name     string
		d, heads int
	}{{"no heads", 4, 0}, {"negative heads", 4, -2}, {"heads not dividing d", 6, 4}, {"no columns", 0, 2}} {
		testutil.MustPanic(t, tt.name, func() { NewAttention(tt.d, tt.heads, 0, 0, nil) })
	}
	testutil.MustPanic(t, "a negative σ", func() { NewAttention(4, 2, -1, 0, nil) })
	for _, kv := range []int{0, -1, 3, 8} { // none, negative, not dividing 4 heads, more than them
		testutil.MustPanicWith(t, fmt.Sprintf("kvHeads = %d", kv), "nn: NewGroupedAttention", func() { NewGroupedAttention(8, 4, kv, 0, 0, nil) })
	}

	const windows, n, d, heads = 2, 3, 4, 2
	newLayer := func() (*Attention, *tensor.Tensor) {
		a, x, _ := newTestAttention(11, windows, n, d, heads, attentionStd)
		return a, x
	}
	for _, tt := range []struct {
		name string
		x    *tensor.Tensor
		t    int
	}{
		{"rows not a multiple of t", tensor.New(7, d), n},
		{"fewer rows than t", tensor.New(2, d), n},
		{"no rows", tensor.New(0, d), n},
		{"t = 0", tensor.New(6, d), 0},
		{"negative t", tensor.New(6, d), -3},
		{"x not a matrix", tensor.New(6), n},
		{"other columns", tensor.New(6, d+1), n},
	} {
		testutil.MustPanic(t, tt.name, func() {
			a, _ := newLayer()
			a.Forward(tt.x, tt.t)
		})
	}
	for _, dh := range []int{d, 2 * d} { // a head of two pairs, not one
		testutil.MustPanicWith(t, fmt.Sprintf("a Rotary of d_h = %d", dh), "nn: Attention.Forward", func() {
			a, x := newLayer()
			a.Rotary = NewRotary(dh)
			a.Forward(x, n)
		})
	}
	testutil.MustPanic(t, "Backward before Forward", func() {
		a, _ := newLayer()
		a.Backward(tensor.New(windows*n, d))
	})
	testutil.MustPanic(t, "Backward with another shape", func() {
		a, x := newLayer()
		a.Forward(x, n)
		a.Backward(tensor.New(windows*n, d+1))
	})
	testutil.MustPanic(t, "Weights before Forward", func() {
		a, _ := newLayer()
		a.Weights(0, 0)
	})
	for _, pair := range [][2]int{{-1, 0}, {windows, 0}, {0, -1}, {1, -1}, {0, heads}} {
		testutil.MustPanic(t, fmt.Sprintf("Weights(%d, %d)", pair[0], pair[1]), func() {
			a, x := newLayer()
			a.Forward(x, n)
			a.Weights(pair[0], pair[1])
		})
	}
}
