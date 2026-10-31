package nn

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"llm/internal/tensor"
	"llm/internal/testutil"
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
	if got, want := causalSoftmax(s), Softmax(masked); !slices.Equal(got.Data, want.Data) {
		t.Errorf("causalSoftmax = %v, the masked Softmax %v", got, want)
	}
	if got, want := causalSoftmax(nans), causalSoftmax(s); !slices.Equal(got.Data, want.Data) {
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
	want := h.forward(q, k, v)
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
	a := causalSoftmax(tensor.Randn(rng, n, n))
	da := tensor.Randn(rng, n, n).Scale(3)
	ds := causalSoftmaxBackward(a, da)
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
	if got := causalSoftmaxBackward(a, nans); !slices.Equal(got.Data, ds.Data) {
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
	want := causalSoftmax(s)
	for i := range n {
		shifted := clone(s)
		for j := range n {
			shifted.Set(s.At(i, j)+1024, i, j)
		}
		if got := causalSoftmax(shifted); !slices.Equal(got.Data, want.Data) {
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
			f := func() float64 { return probe(r, h.forward(q, k, v)) }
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
	ds := causalSoftmaxBackward(h.a, da)
	f := func() float64 { return probe(r, h.forward(q, k, v)) }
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
	if a := causalSoftmax(s); slices.ContainsFunc(a.Data, notFinite) {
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
	wantO, wantA := h.forward(q, k, v), clone(h.a)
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
// included, so one used before gives what a fresh one gives, and a backward
// repeated gives the same.
func TestAttendReuse(t *testing.T) {
	q, k, v, r := attendInputs(9, 3, 2)
	var used, fresh attend
	earlierQ, earlierK, earlierV, _ := attendInputs(10, 5, 4)
	used.forward(earlierQ, earlierK, earlierV)
	got := used.forward(q, k, v)
	want := fresh.forward(q, k, v)
	if !slices.Equal(got.Data, want.Data) {
		t.Errorf("after an earlier call O = %v, want %v", got, want)
	}
	gotQ, gotK, gotV := used.backward(r)
	againQ, againK, againV := used.backward(r)
	wantQ, wantK, wantV := fresh.backward(r)
	for i, pair := range [][3]*tensor.Tensor{{gotQ, againQ, wantQ}, {gotK, againK, wantK}, {gotV, againV, wantV}} {
		if !slices.Equal(pair[0].Data, pair[2].Data) || !slices.Equal(pair[1].Data, pair[2].Data) {
			t.Errorf("gradient %d: %v and %v, want %v", i, pair[0], pair[1], pair[2])
		}
	}
}

func TestAttendBadShapesPanic(t *testing.T) {
	ok := tensor.New(3, 2)
	for _, tt := range []struct {
		name    string
		q, k, v *tensor.Tensor
	}{
		{"Q not a matrix", tensor.New(6), tensor.New(6), tensor.New(6)},
		{"no positions", tensor.New(0, 2), tensor.New(0, 2), tensor.New(0, 2)},
		{"no columns", tensor.New(3, 0), tensor.New(3, 0), tensor.New(3, 0)},
		{"K of fewer rows", ok, tensor.New(2, 2), ok},
		{"K of more rows", ok, tensor.New(4, 2), ok},
		{"K of other columns", ok, tensor.New(3, 1), ok},
		{"V of other rows", ok, ok, tensor.New(2, 2)},
		{"V of other columns", ok, ok, tensor.New(3, 1)},
	} {
		testutil.MustPanic(t, tt.name, func() {
			var h attend
			h.forward(tt.q, tt.k, tt.v)
		})
	}
	testutil.MustPanic(t, "backward before forward", func() {
		var h attend
		h.backward(ok)
	})
	for _, shape := range [][]int{{3}, {2, 2}, {3, 1}} {
		testutil.MustPanic(t, fmt.Sprintf("backward with dO of shape %v", shape), func() {
			var h attend
			h.forward(ok, ok, ok)
			h.backward(tensor.New(shape...))
		})
	}
}
