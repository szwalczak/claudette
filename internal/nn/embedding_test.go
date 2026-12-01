package nn

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// newTestEmbedding returns a table of v rows of d numbers from N(0, 1), and
// b contexts of n ids drawn uniformly from [0, v−1): the last row is never
// looked up. All from seed.
func newTestEmbedding(seed uint64, v, d, b, n int) (*Embedding, []int) {
	rng := tensor.NewRNG(seed)
	e := NewEmbedding(v, d, rng)
	ids := make([]int, b*n)
	for k := range ids {
		ids[k] = int(rng.Float64() * float64(v-1))
	}
	return e, ids
}

// smallInts returns a b×m matrix of integers in [−3, 3], from seed: sums of
// a few of them are exact in float32, so gradients built from them can be
// compared bit for bit, whatever the order of the sums.
func smallInts(seed uint64, b, m int) *tensor.Tensor {
	rng := tensor.NewRNG(seed)
	t := tensor.New(b, m)
	for i := range t.Data {
		t.Data[i] = float32(int(rng.Float64()*7) - 3)
	}
	return t
}

// block returns columns [q·d, (q+1)·d) of the matrix m, as a new matrix.
func block(m *tensor.Tensor, q, d int) *tensor.Tensor {
	rows, cols := m.Shape[0], m.Shape[1]
	out := tensor.New(rows, d)
	for r := range rows {
		copy(out.Data[r*d:(r+1)*d], m.Data[r*cols+q*d:r*cols+(q+1)*d])
	}
	return out
}

// TestEmbeddingHandComputed: V = 4, d = 2, two contexts of n = 2, worked out
// by hand (derivation 3). Context 1 holds id 1 twice, so row 1 of dC gets both
// of its blocks; id 3 occurs nowhere, so row 3 of dC stays 0.
//
//	C = | 1 2 |   ids = (2, 0 | 1, 1)   E = | 5 6 1 2 |   dE = | 1 2 3 4 |
//	    | 3 4 |                             | 3 4 3 4 |        | 5 6 7 8 |
//	    | 5 6 |
//	    | 7 8 |   dC = (3 4 | 5+7 6+8 | 1 2 | 0 0) = (3 4 | 12 14 | 1 2 | 0 0)
func TestEmbeddingHandComputed(t *testing.T) {
	e := NewEmbedding(4, 2, tensor.NewRNG(1))
	copy(e.Table.W.Data, []float32{1, 2, 3, 4, 5, 6, 7, 8})
	got := e.Forward([]int{2, 0, 1, 1}, 2)
	if want := []float32{5, 6, 1, 2, 3, 4, 3, 4}; !slices.Equal(got.Shape, []int{2, 4}) || !slices.Equal(got.Data, want) {
		t.Errorf("E = %v, want [2 4] %v", got, want)
	}
	e.Backward(tensor.FromSlice([]float32{1, 2, 3, 4, 5, 6, 7, 8}, 2, 4))
	if want := []float32{3, 4, 12, 14, 1, 2, 0, 0}; !slices.Equal(e.Table.Grad.Data, want) {
		t.Errorf("dC = %v, want %v", e.Table.Grad.Data, want)
	}
}

// TestEmbeddingIsOneHotProduct (derivation 3): block q of E is X_q·C, with
// X_q the one-hot matrix of the ids at position q, bit for bit (every other
// term of each sum is 0·c = 0); and dC is Σ_q X_qᵀ·dE_q. With dE made of
// small integers every sum is exact, so the two agree bit for bit too. Some
// ids repeat, and the row of the id that never occurs gets 0.
func TestEmbeddingIsOneHotProduct(t *testing.T) {
	const v, d, b, n = 7, 3, 5, 4
	e, ids := newTestEmbedding(1, v, d, b, n)
	got := e.Forward(ids, n)
	dE := smallInts(2, b, n*d)
	e.Backward(dE)

	want := tensor.New(v, d)
	for q := range n {
		posQ := make([]int, b) // the ids at position q of every context
		for r := range b {
			posQ[r] = ids[r*n+q]
		}
		x := testutil.OneHot(posQ, v)
		if xc := tensor.MatMul(x, e.Table.W); !slices.Equal(block(got, q, d).Data, xc.Data) {
			t.Errorf("block %d of E = %v, X_q·C = %v", q, block(got, q, d).Data, xc.Data)
		}
		for i, g := range tensor.MatMul(x.Transpose(0, 1), block(dE, q, d)).Data {
			want.Data[i] += g
		}
	}
	if !slices.Equal(e.Table.Grad.Data, want.Data) {
		t.Errorf("dC = %v, Σ X_qᵀ·dE_q = %v", e.Table.Grad.Data, want.Data)
	}
	if last := e.Table.Grad.Data[(v-1)*d:]; !testutil.IsZero(last) {
		t.Errorf("the row of an id that never occurs has the gradient %v, want 0", last)
	}
}

// TestEmbeddingGradCheck checks dC through the probe loss with the step 1
// (D8). E is a copy of rows of C, which rounds nothing, so f is linear in C
// and its central difference is exact up to the float64 sum of the probe; the
// error left is the float32 rounding of the sums in dC, 2⁻²⁴ relative.
func TestEmbeddingGradCheck(t *testing.T) {
	e, ids := newTestEmbedding(3, 7, 3, 5, 4)
	r := tensor.Randn(tensor.NewRNG(4), 5, 12)
	e.Forward(ids, 4)
	e.Backward(r)
	f := func() float64 { return testutil.Probe(r, e.Forward(ids, 4)) }
	err := testutil.GradCheck(f, e.Table.W.Data, e.Table.Grad.Data, linearStep)
	t.Logf("dC: largest error %.1e", err)
	if !(err <= linearTol) {
		t.Errorf("dC: largest error %v, want ≤ %v", err, linearTol)
	}
}

// TestEmbeddingGradientsAccumulate (D3): Backward adds into Table.Grad, it
// does not overwrite it; and it uses the ids of the last Forward.
func TestEmbeddingGradientsAccumulate(t *testing.T) {
	e, ids := newTestEmbedding(5, 7, 3, 5, 4)
	dE := smallInts(6, 5, 12)
	e.Forward(ids, 4)
	e.Backward(dE)
	once := slices.Clone(e.Table.Grad.Data)

	for i := range e.Table.Grad.Data {
		e.Table.Grad.Data[i] = 1
	}
	_, other := newTestEmbedding(7, 7, 3, 5, 4)
	e.Forward(other, 4)
	e.Forward(ids, 4)
	e.Backward(dE)
	for i, g := range e.Table.Grad.Data {
		if g != 1+once[i] {
			t.Errorf("Table.Grad[%d] = %v, want 1 + %v", i, g, once[i])
		}
	}
}

// TestEmbeddingReadsViews: a dE that is a view adds the gradient of its
// contiguous copy.
func TestEmbeddingReadsViews(t *testing.T) {
	e, ids := newTestEmbedding(8, 7, 3, 5, 4)
	dE := tensor.Randn(tensor.NewRNG(9), 5, 12)
	e.Forward(ids, 4)
	e.Backward(dE)
	want := slices.Clone(e.Table.Grad.Data)
	e.Table.ZeroGrad()
	e.Backward(asView(dE))
	if !slices.Equal(e.Table.Grad.Data, want) {
		t.Error("a view of dE gives another gradient than its contiguous copy")
	}
}

// TestNewEmbedding: the table is the next v·d normal draws of rng, in
// row-major order, and its gradient is 0.
func TestNewEmbedding(t *testing.T) {
	e := NewEmbedding(5, 3, tensor.NewRNG(1))
	if want := tensor.Randn(tensor.NewRNG(1), 5, 3); !slices.Equal(e.Table.W.Shape, want.Shape) || !slices.Equal(e.Table.W.Data, want.Data) {
		t.Errorf("table %v, want the draws %v", e.Table.W, want)
	}
	if !testutil.IsZero(e.Table.Grad.Data) {
		t.Errorf("the gradient starts at %v, want 0", e.Table.Grad.Data)
	}
	for _, size := range [][2]int{{0, 3}, {5, 0}, {-1, 3}} {
		testutil.MustPanic(t, fmt.Sprintf("NewEmbedding(%d, %d)", size[0], size[1]), func() { NewEmbedding(size[0], size[1], tensor.NewRNG(1)) })
	}
}

// TestNewEmbeddingStd: the table is NewEmbedding's draws scaled by std, to the
// bit, so at std = 1 it is NewEmbedding's table, which is what keeps every
// model of phases 3–5 as it was. A std that gives no table panics.
func TestNewEmbeddingStd(t *testing.T) {
	for _, std := range []float32{1, 0.02, 3} {
		e := NewEmbeddingStd(5, 3, std, tensor.NewRNG(1))
		if want := NewEmbedding(5, 3, tensor.NewRNG(1)).Table.W.Scale(std); !slices.Equal(e.Table.W.Shape, want.Shape) || !slices.Equal(e.Table.W.Data, want.Data) {
			t.Errorf("std = %v: table %v, want the draws scaled, %v", std, e.Table.W, want)
		}
	}
	for _, tt := range []struct {
		v, d int
		std  float64
	}{{0, 3, 1}, {5, 0, 1}, {5, 3, 0}, {5, 3, -1}, {5, 3, math.NaN()}, {5, 3, math.Inf(1)}} {
		testutil.MustPanic(t, fmt.Sprintf("NewEmbeddingStd(%d, %d, %v)", tt.v, tt.d, tt.std), func() {
			NewEmbeddingStd(tt.v, tt.d, float32(tt.std), tensor.NewRNG(1))
		})
	}
}

// TestEmbeddingNoContexts: no ids are B = 0 contexts, a 0×(n·d) E, and a
// Backward of a 0×(n·d) dE adds nothing.
func TestEmbeddingNoContexts(t *testing.T) {
	e := NewEmbedding(4, 2, tensor.NewRNG(1))
	if got := e.Forward(nil, 3); !slices.Equal(got.Shape, []int{0, 6}) {
		t.Errorf("Forward of no ids has shape %v, want [0 6]", got.Shape)
	}
	e.Backward(tensor.New(0, 6))
	if !testutil.IsZero(e.Table.Grad.Data) {
		t.Errorf("Backward of no contexts left the gradient %v", e.Table.Grad.Data)
	}
}

func TestEmbeddingBadInputPanics(t *testing.T) {
	e := NewEmbedding(4, 2, tensor.NewRNG(1))
	testutil.MustPanic(t, "Backward before Forward", func() { e.Backward(tensor.New(2, 4)) })
	for _, c := range []struct {
		ids []int
		n   int
	}{
		{[]int{0, 1}, 0}, {[]int{0, 1}, -1}, {[]int{0, 1, 2}, 2},
		{[]int{0, 4}, 2}, {[]int{-1, 0}, 2},
	} {
		testutil.MustPanic(t, fmt.Sprintf("Forward(%v, %d)", c.ids, c.n), func() { e.Forward(c.ids, c.n) })
	}
	e.Forward([]int{0, 1, 2, 3}, 2)
	for _, shape := range [][]int{{8}, {3, 4}, {2, 2}, {2, 6}, {2, 4, 1}} {
		testutil.MustPanic(t, fmt.Sprintf("Backward of dE %v after 2 contexts of 2", shape), func() { e.Backward(ones(shape...)) })
		if !testutil.IsZero(e.Table.Grad.Data) {
			t.Errorf("Backward of dE %v wrote the gradient %v before it panicked", shape, e.Table.Grad.Data)
			e.Table.ZeroGrad()
		}
	}

	// The check is against V, not against what the table's slice holds: a
	// Param may wrap a slice with room beyond the table, as NewParam allows.
	roomy := &Embedding{Table: NewParam(tensor.FromSlice(make([]float32, 8, 16), 4, 2))}
	testutil.MustPanic(t, "Forward of id V over a table with spare capacity", func() { roomy.Forward([]int{4, 0}, 2) })
}
