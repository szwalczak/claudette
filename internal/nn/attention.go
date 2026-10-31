package nn

import (
	"fmt"
	"math"
	"slices"

	"llm/internal/tensor"
)

// attend is one head of attention on one sequence (D3 of tasks/07-gpt.md). Its
// queries Q, keys K and values V are T×d_h, a row per position, and position i
// gets a weighted average of the values of positions j ≤ i, with weights
// computed from Q and K (derivation 2):
//
//	S    = Q·Kᵀ·c,   c = 1/√d_h                         (T×T)
//	A_ij = exp(S_ij) / Σ_{l≤i} exp(S_il),   j ≤ i       (T×T)
//	A_ij = 0,                               j > i
//	O    = A·V                                          (T×d_h)
//
// and, given dO = ∂L/∂O (T×d_h), the chain rule gives (derivations 3 and 4)
//
//	dV    = Aᵀ·dO                                       (T×d_h)
//	dA    = dO·Vᵀ                                       (T×T)
//	dS_ij = A_ij·(dA_ij − m_i),   j ≤ i                 (T×T)
//	dS_ij = 0,                    j > i
//	m_i   = Σ_{j≤i} A_ij·dA_ij
//	dQ    = c·dS·K                                      (T×d_h)
//	dK    = c·dSᵀ·Q                                     (T×d_h)
//
// Contract:
//   - causality: for a finite V, row i of O reads row i of Q and rows j ≤ i of K
//     and V, and nothing else, to the bit. Only the outputs are causal: row j of
//     dK and dV reads later rows, as a later output depends on position j
//   - every row of A is ≥ 0 and sums to 1 up to the rounding of its entries,
//     and row 0 is exactly (1, 0, …, 0), so at T = 1 O = V
//   - scores of any finite size give a finite A (D2)
//   - a NaN is not hidden. In row r of Q it makes row r of A NaN, and in row r of
//     K rows ≥ r, leaving the rows before r alone; in V it reaches every row of
//     O, as O = A·V multiplies the rest of V by 0 and 0·NaN = NaN
//   - the products go through tensor.MatMul and sum in float32; the softmax and
//     its backward run in float64 and round once (derivation 3)
//
// The zero value is ready to use, and a forward pass replaces all it holds, so
// T and d_h may change from one call to the next.
type attend struct {
	q, k, v *tensor.Tensor // the inputs of the last forward, for backward: T×d_h each
	a       *tensor.Tensor // A of the last forward, T×T
	c       float32        // 1/√d_h
}

// forward returns O = A·V (T×d_h) for q, k and v (T×d_h each), a new tensor,
// and keeps A. It keeps q, k and v, not copies, for backward: they must not
// change until then. Views are read through MatMul, which copies them.
//
// Panics unless q, k and v have one shape T×d_h with T ≥ 1 and d_h ≥ 1.
func (h *attend) forward(q, k, v *tensor.Tensor) *tensor.Tensor {
	if len(q.Shape) != 2 || q.Shape[0] < 1 || q.Shape[1] < 1 ||
		!slices.Equal(k.Shape, q.Shape) || !slices.Equal(v.Shape, q.Shape) {
		panic(fmt.Sprintf("nn: attend.forward: Q, K and V have shapes %v, %v and %v, want one T×d_h with T, d_h ≥ 1", q.Shape, k.Shape, v.Shape))
	}
	h.q, h.k, h.v = q, k, v
	h.c = float32(1 / math.Sqrt(float64(q.Shape[1])))
	h.a = causalSoftmax(tensor.MatMul(q, k.Transpose(0, 1)).Scale(h.c))
	return tensor.MatMul(h.a, v)
}

// backward takes do = ∂L/∂O (T×d_h) for the inputs of the last forward and
// returns dQ, dK and dV (T×d_h each), new tensors, in the order of derivation
// 4. It holds no parameters, so it adds to nothing, and two calls give the same
// result. A view is read through MatMul.
//
// Panics if no forward came before, or unless do has the shape of O.
func (h *attend) backward(do *tensor.Tensor) (dq, dk, dv *tensor.Tensor) {
	checkedDY("attend", h.v, do)
	dv = tensor.MatMul(h.a.Transpose(0, 1), do)
	da := tensor.MatMul(do, h.v.Transpose(0, 1))
	ds := causalSoftmaxBackward(h.a, da)
	dq = tensor.MatMul(ds, h.k).Scale(h.c)
	dk = tensor.MatMul(ds.Transpose(0, 1), h.q).Scale(h.c)
	return dq, dk, dv
}

// causalSoftmax returns A (T×T) for the scores s (T×T, contiguous), a new
// tensor: row i is the softmax of the first i + 1 entries of row i of s, and 0
// after them (D2). Each row is computed in float64 and rounded once, as in
// Softmax, and this is the A that Softmax gives with S_ij = −Inf above the
// diagonal. Entries of s above the diagonal are not read.
func causalSoftmax(s *tensor.Tensor) *tensor.Tensor {
	t := s.Shape[0]
	a := tensor.New(t, t)
	e := make([]float64, t) // the terms of the softmax of the current row
	for i := range t {
		n := i + 1
		_, sum := expShifted(s.Data[i*t:i*t+n], e[:n])
		for j, x := range e[:n] {
			a.Data[i*t+j] = float32(x / sum)
		}
	}
	return a
}

// causalSoftmaxBackward returns dS (T×T), a new tensor, for the A of
// causalSoftmax and da = ∂L/∂A (T×T, contiguous) (derivation 3):
//
//	dS_ij = A_ij·(dA_ij − m_i),   m_i = Σ_{j≤i} A_ij·dA_ij,   j ≤ i
//	dS_ij = 0,                                                j > i
//
// Each m_i and each entry run in float64, and the entries round once. Entries
// of da above the diagonal are not read: dO·Vᵀ fills them, but A has no entry
// there to change.
//
// Every row of dS sums to 0 up to rounding, as Σ_j dS_ij = m_i − m_i·Σ_j A_ij.
// That is the backward of a fact of the forward pass: adding a constant to a
// row of S changes nothing in A.
func causalSoftmaxBackward(a, da *tensor.Tensor) *tensor.Tensor {
	t := a.Shape[0]
	ds := tensor.New(t, t)
	for i := range t {
		n := i + 1
		ai, dai := a.Data[i*t:i*t+n], da.Data[i*t:i*t+n]
		var m float64
		for j, x := range ai {
			m += float64(x) * float64(dai[j])
		}
		for j, x := range ai {
			ds.Data[i*t+j] = float32(float64(x) * (float64(dai[j]) - m))
		}
	}
	return ds
}
