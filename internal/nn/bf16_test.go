package nn

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// The products in bf16 of D12 of tasks/11-modern.md: with BF16, every product
// of a layer reads its two operands rounded to bf16, to nearest, and sums in
// float32. A pass that rounds has no gradient check: its loss is a step
// function of its inputs, flat between the roundings' midpoints. So each test
// here checks each product instead, against tensor.MatMul of the operands
// rounded by tensor.RoundBF16Into, to the bit.

// bf is x rounded to bf16 to nearest, a new contiguous tensor: the operand
// that a product of D12 reads. x may be a view.
func bf(x *tensor.Tensor) *tensor.Tensor { return tensor.RoundBF16Into(nil, x) }

// transposed is xᵀ, a new contiguous tensor.
func transposed(x *tensor.Tensor) *tensor.Tensor { return tensor.TransposeInto(nil, x) }

// sameBits reports, and fails t with what, unless got and want have one shape
// and the same bits.
func sameBits(t *testing.T, what string, got, want *tensor.Tensor) bool {
	t.Helper()
	if !slices.Equal(got.Shape, want.Shape) || !testutil.SameBits(got.Data[:got.Size()], want.Data[:want.Size()]) {
		t.Errorf("%s: %v, want the product of the rounded operands %v", what, got, want)
		return false
	}
	return true
}

// TestLinearBF16 (D12): with BF16 a Linear's three products read their
// operands rounded, and nothing else changes, to the bit:
//   - Y = bf(X)·bf(W), plus b added as without BF16;
//   - the gradient of W, from 0, is bf(X)ᵀ·bf(dY), and that of b is the
//     column sums of dY itself, the bits of the same layer without BF16;
//   - dX = bf(dY)·bf(W)ᵀ;
//   - W, b, X and dY are left as they were.
//
// It holds at a shape of one row, at one whose operands are past
// tensor.ParallelWork, which rounds them on every core, for an X that is a
// view, and on a second call of another batch, through the buffers kept from
// the first. The rounding matters: Y differs from the layer's without BF16.
func TestLinearBF16(t *testing.T) {
	for _, tt := range []struct {
		b, in, out int
		view       bool
	}{{1, 5, 3, false}, {6, 7, 4, false}, {9, 200, 190, false}, {6, 7, 4, true}} {
		name := fmt.Sprintf("%d×%d·%d×%d, a view %t", tt.b, tt.in, tt.in, tt.out, tt.view)
		l, x, dy := newTestLinear(uint64(tt.b*tt.in), tt.b, tt.in, tt.out)
		if tt.view {
			x = tensor.Randn(tensor.NewRNG(3), tt.in, tt.b).Transpose(0, 1)
		}
		plain := &Linear{W: NewParam(clone(l.W.W)), B: NewParam(clone(l.B.W))}
		yPlain := clone(plain.Forward(x))
		plain.Backward(dy)
		w, b, x0, dy0 := clone(l.W.W), clone(l.B.W), clone(x.Contiguous()), clone(dy)

		l.BF16 = true
		for call := range 2 { // the second call reads the buffers of the first
			l.W.ZeroGrad()
			l.B.ZeroGrad()
			y := l.Forward(x)
			want := tensor.MatMul(bf(x), bf(l.W.W))
			for r := range tt.b {
				for o, bias := range l.B.W.Data {
					want.Data[r*tt.out+o] += bias
				}
			}
			what := fmt.Sprintf("%s, call %d", name, call)
			sameBits(t, what+": Y", y, want)
			if call == 0 && testutil.SameBits(y.Data, yPlain.Data) {
				t.Errorf("%s: Y is the layer's without BF16", what)
			}
			dx := l.Backward(dy)
			sameBits(t, what+": dX", dx, tensor.MatMul(bf(dy), bf(transposed(l.W.W))))
			dw := tensor.MatMul(bf(transposed(x)), bf(dy))
			for i := range dw.Data {
				dw.Data[i] += 0 // as Backward adds into a Grad of 0, which makes −0 +0
			}
			sameBits(t, what+": W's gradient", l.W.Grad, dw)
			if !testutil.SameBits(l.B.Grad.Data, plain.B.Grad.Data) {
				t.Errorf("%s: b's gradient %v, want the column sums of dY, %v", what, l.B.Grad, plain.B.Grad)
			}
			for _, k := range []struct {
				name      string
				got, want *tensor.Tensor
			}{{"W", l.W.W, w}, {"b", l.B.W, b}, {"X", x.Contiguous(), x0}, {"dY", dy, dy0}} {
				if !testutil.SameBits(k.got.Data, k.want.Data) {
					t.Errorf("%s: %s changed", what, k.name)
				}
			}
		}
	}
}

// attendBF16 is what an attend with bf16 must compute (D12): forward's S, A
// and O, and backward's dQ, dK and dV for dO, from the products of rounded
// operands by tensor.MatMul, and the softmax and its backward on the
// unrounded S and dA, at the offset n₀ = 0.
func attendBF16(q, k, v, do *tensor.Tensor) (a, o, dq, dk, dv *tensor.Tensor) {
	c := float32(1 / math.Sqrt(float64(q.Shape[1])))
	s := tensor.MatMul(bf(q), bf(transposed(k)))
	scale(s, c)
	a = softmaxOf(s)
	o = tensor.MatMul(bf(a), bf(v))
	dv = tensor.MatMul(bf(transposed(a)), bf(do))
	ds := bf(backwardOf(a, tensor.MatMul(bf(do), bf(transposed(v)))))
	dq = tensor.MatMul(ds, bf(k))
	scale(dq, c)
	dk = tensor.MatMul(transposed(ds), bf(q))
	scale(dk, c)
	return a, o, dq, dk, dv
}

// TestAttendBF16 (D12): an attend with bf16 computes its six products from
// rounded operands, the softmax and its backward from unrounded S and dA
// (attendBF16), to the bit; its inputs are left as they were; and each
// product's rounding matters: A, O, dQ, dK and dV each differ from those of
// the attend without bf16. From a cache's Kᵀ, a view of the first n columns
// of a wider buffer, at the offset n₀ = n − r, forwardT gives the last r rows
// of forward's O, to the bit, as without bf16 (step 7 of
// tasks/09-inference.md). Holds at T = 1, at a few rows, and at T = 200, whose
// A is past tensor.ParallelWork, which an attend still rounds on its own
// goroutine.
func TestAttendBF16(t *testing.T) {
	for _, tt := range []struct{ n, dh int }{{1, 4}, {7, 4}, {200, 8}} {
		q, k, v, do := attendInputs(uint64(tt.n), tt.n, tt.dh)
		in := []*tensor.Tensor{clone(q), clone(k), clone(v), clone(do)}
		var plain, h attend
		plain.forward(q, k, v)
		pdq, pdk, pdv := plain.backward(do)
		h.bf16 = true
		o := h.forward(q, k, v)
		dq, dk, dv := h.backward(do)
		wa, wo, wdq, wdk, wdv := attendBF16(q, k, v, do)
		name := fmt.Sprintf("T = %d, d_h = %d", tt.n, tt.dh)
		for _, x := range []struct {
			name           string
			got, want, off *tensor.Tensor
		}{{"A", h.a, wa, plain.a}, {"O", o, wo, plain.o}, {"dQ", dq, wdq, pdq}, {"dK", dk, wdk, pdk}, {"dV", dv, wdv, pdv}} {
			if sameBits(t, name+": "+x.name, x.got, x.want) && tt.n > 1 && testutil.SameBits(x.got.Data, x.off.Data) {
				t.Errorf("%s: %s is the attend's without bf16", name, x.name)
			}
		}
		for i, x := range []*tensor.Tensor{q, k, v, do} {
			if !testutil.SameBits(x.Data, in[i].Data) {
				t.Errorf("%s: input %d of Q, K, V and dO changed", name, i)
			}
		}

		// A cache's Kᵀ: the first n columns of a d_h × (n + 3) buffer.
		const extra = 3
		kT := tensor.New(tt.dh, tt.n+extra)
		for i := range tt.n {
			for j := range tt.dh {
				kT.Set(k.At(i, j), j, i)
			}
		}
		kT.Shape[1] = tt.n // its rows n + extra apart, as a KV keeps them
		r := (tt.n + 1) / 2
		last := tensor.FromSlice(q.Data[(tt.n-r)*tt.dh:], r, tt.dh)
		var g attend
		g.bf16 = true
		got := g.forwardT(last, kT, v)
		if !testutil.SameBits(got.Data, o.Data[(tt.n-r)*tt.dh:]) {
			t.Errorf("%s: forwardT at the offset %d from a cache's Kᵀ gives %v, want forward's last rows %v", name, tt.n-r, got, o.Data[(tt.n-r)*tt.dh:])
		}
	}
}
