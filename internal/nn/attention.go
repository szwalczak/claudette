package nn

import (
	"fmt"
	"math"
	"slices"

	"llm/internal/tensor"
)

// Attention is multi-head self-attention, in GPT-2's form (D1 and derivation 5
// of tasks/07-gpt.md). A batch is B windows of T rows of d columns, one matrix
// X with row b·T + i for window b and position i, and with d_h = d/Heads
//
//	Z       = Proj(X)                                   ((B·T)×3d)
//	Q, K, V = columns [0, d), [d, 2d) and [2d, 3d) of Z
//	Q⁽ᵇʰ⁾   = the rows of window b in columns [h·d_h, (h+1)·d_h) of Q, and so
//	          K⁽ᵇʰ⁾ and V⁽ᵇʰ⁾                           (T×d_h)
//	O⁽ᵇʰ⁾   = attend(Q⁽ᵇʰ⁾, K⁽ᵇʰ⁾, V⁽ᵇʰ⁾)               (T×d_h)
//	O       = each O⁽ᵇʰ⁾ in the place its Q⁽ᵇʰ⁾ had in Q ((B·T)×d)
//	Y       = Out(O)                                    ((B·T)×d)
//
// and, given dY = ∂L/∂Y ((B·T)×d), backward runs the same way in reverse:
//
//	dO = Out.Backward(dY)                               ((B·T)×d)
//	dQ⁽ᵇʰ⁾, dK⁽ᵇʰ⁾, dV⁽ᵇʰ⁾ = attend.backward(dO⁽ᵇʰ⁾)
//	dZ = each of those in the place it has in Q, K or V ((B·T)×3d)
//	dX = Proj.Backward(dZ)                              ((B·T)×d)
//
// Contract:
//   - windows do not mix: row i of window b of Y reads only window b of X
//   - causality: for a finite X, that row reads rows ≤ i of the window, to the
//     bit. A NaN in a row of X reaches every row of its window, by way of V
//     (see attend), and no other window
//   - no order: swapping rows of X before row i changes row i by rounding only
//   - only Forward knows T, so T and B may change from one call to the next
//
// The heads cost 12·B·T²·d FLOPs per forward and backward pass, and Proj and Out
// 24·B·T·d² (derivation 10). Each (window, head) is one unit of
// tensor.ForBlocks, with plain loops and serial products inside, so the B·Heads
// units run on every core (D9 of tasks/08-tinystories.md). A unit writes only
// its attend and its own columns of the rows of its window.
type Attention struct {
	Proj, Out *Linear // d → 3d (GPT-2's c_attn), d → d (c_proj)
	Heads     int

	t       int      // T of the last Forward
	attends []attend // one per (window, head) of the last Forward: see head
}

// NewAttention returns a layer of d columns and the given number of heads. Proj
// is drawn with std and then Out with outStd, from rng, as NewLinear draws them.
//
// Panics unless heads ≥ 1 and heads divides d, and as NewLinear does.
func NewAttention(d, heads int, std, outStd float32, rng *tensor.RNG) *Attention {
	if heads < 1 || d%heads != 0 {
		panic(fmt.Sprintf("nn: NewAttention: d = %d, heads = %d; want heads ≥ 1 dividing d", d, heads))
	}
	return &Attention{Proj: NewLinear(d, 3*d, std, rng), Out: NewLinear(d, d, outStd, rng), Heads: heads}
}

// Params returns the weights and biases of Proj and of Out, in that order.
func (a *Attention) Params() []*Param { return slices.Concat(a.Proj.Params(), a.Out.Params()) }

// Forward returns Y ((B·t)×d) for x ((B·t)×d), windows of t rows, a new tensor.
// It keeps x, not a copy, for Backward: x must not change until then. A view
// is read through MatMul.
//
// Panics unless x is a matrix of d columns and B·t rows, with B ≥ 1 and t ≥ 1.
func (a *Attention) Forward(x *tensor.Tensor, t int) *tensor.Tensor {
	if t < 1 || len(x.Shape) != 2 || x.Shape[0] < 1 || x.Shape[0]%t != 0 {
		panic(fmt.Sprintf("nn: Attention.Forward: x has shape %v, want (B·t)×d with B ≥ 1, for t = %d", x.Shape, t))
	}
	z := a.Proj.Forward(x)
	d, windows := x.Shape[1], x.Shape[0]/t
	dh := d / a.Heads
	a.t, a.attends = t, make([]attend, windows*a.Heads)
	o := tensor.New(x.Shape[0], d)
	a.eachHead(func(b, h int) {
		r, c := b*t, h*dh
		q := cut(z, r, c, t, dh)
		k := cut(z, r, d+c, t, dh)
		v := cut(z, r, 2*d+c, t, dh)
		paste(o, r, c, a.head(b, h).forward(q, k, v))
	})
	return a.Out.Forward(o)
}

// Backward takes dy = ∂L/∂Y ((B·T)×d) for the input of the last Forward, adds
// into the gradients of Proj and Out, and returns dX ((B·T)×d), a new tensor.
// Gradients accumulate: two calls with the same dy add twice, exactly. A view
// is read through Contiguous.
//
// Panics, in Out, with nothing added, if no Forward came before, or unless dy
// has the shape of Y.
func (a *Attention) Backward(dy *tensor.Tensor) *tensor.Tensor {
	do := a.Out.Backward(dy)
	d, t := do.Shape[1], a.t
	dh := d / a.Heads
	dz := tensor.New(do.Shape[0], 3*d)
	a.eachHead(func(b, h int) {
		r, c := b*t, h*dh
		dq, dk, dv := a.head(b, h).backward(cut(do, r, c, t, dh))
		paste(dz, r, c, dq)
		paste(dz, r, d+c, dk)
		paste(dz, r, 2*d+c, dv)
	})
	return a.Proj.Backward(dz)
}

// eachHead runs fn(b, h) for every window b and head h of the last Forward, as
// one unit each of tensor.ForBlocks. Their work is the entries of the B·Heads
// matrices A, each T×T.
func (a *Attention) eachHead(fn func(b, h int)) {
	units := len(a.attends)
	tensor.ForBlocks(units, 1, units*a.t*a.t, func(lo, hi int) {
		for u := lo; u < hi; u++ {
			fn(u/a.Heads, u%a.Heads)
		}
	})
}

// Weights returns A (T×T) of window b and head h from the last Forward (D15).
// It is the tensor that Backward reads, not a copy, so it must not change.
//
// Panics unless the last Forward has that window and the layer that head, so
// also if no Forward came before.
func (a *Attention) Weights(b, h int) *tensor.Tensor {
	windows := len(a.attends) / a.Heads
	if b < 0 || b >= windows || h < 0 || h >= a.Heads {
		panic(fmt.Sprintf("nn: Attention.Weights: window %d and head %d, of %d windows and %d heads", b, h, windows, a.Heads))
	}
	return a.head(b, h).a
}

// head returns the attend of window b and head h.
func (a *Attention) head(b, h int) *attend { return &a.attends[b*a.Heads+h] }

// cut returns rows r … r+t−1 of columns c … c+w−1 of z (contiguous), a new t×w
// tensor.
func cut(z *tensor.Tensor, r, c, t, w int) *tensor.Tensor {
	y, n := tensor.New(t, w), z.Shape[1]
	for i := range t {
		first := (r+i)*n + c
		copy(y.Data[i*w:(i+1)*w], z.Data[first:first+w])
	}
	return y
}

// paste writes y (t×w, contiguous) into z (contiguous) at row r and column c:
// the reverse of cut.
func paste(z *tensor.Tensor, r, c int, y *tensor.Tensor) {
	t, w, n := y.Shape[0], y.Shape[1], z.Shape[1]
	for i := range t {
		copy(z.Data[(r+i)*n+c:], y.Data[i*w:(i+1)*w])
	}
}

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
//   - the products go through tensor.MatMulSerial, since an attend is one unit
//     of a parallel loop, and sum in float32; the softmax and its backward run
//     in float64 and round once (derivation 3)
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
// change until then. Views are read through MatMulSerial, which copies them.
//
// Panics unless q, k and v have one shape T×d_h with T ≥ 1 and d_h ≥ 1.
func (h *attend) forward(q, k, v *tensor.Tensor) *tensor.Tensor {
	if len(q.Shape) != 2 || q.Shape[0] < 1 || q.Shape[1] < 1 ||
		!slices.Equal(k.Shape, q.Shape) || !slices.Equal(v.Shape, q.Shape) {
		panic(fmt.Sprintf("nn: attend.forward: Q, K and V have shapes %v, %v and %v, want one T×d_h with T, d_h ≥ 1", q.Shape, k.Shape, v.Shape))
	}
	h.q, h.k, h.v = q, k, v
	h.c = float32(1 / math.Sqrt(float64(q.Shape[1])))
	h.a = causalSoftmax(tensor.MatMulSerial(q, k.Transpose(0, 1)).Scale(h.c))
	return tensor.MatMulSerial(h.a, v)
}

// backward takes do = ∂L/∂O (T×d_h) for the inputs of the last forward and
// returns dQ, dK and dV (T×d_h each), new tensors, in the order of derivation
// 4. It holds no parameters, so it adds to nothing, and two calls give the same
// result. A view is read through MatMulSerial.
//
// Panics if no forward came before, or unless do has the shape of O.
func (h *attend) backward(do *tensor.Tensor) (dq, dk, dv *tensor.Tensor) {
	checkedDY("attend", h.v, do)
	dv = tensor.MatMulSerial(h.a.Transpose(0, 1), do)
	da := tensor.MatMulSerial(do, h.v.Transpose(0, 1))
	ds := causalSoftmaxBackward(h.a, da)
	dq = tensor.MatMulSerial(ds, h.k).Scale(h.c)
	dk = tensor.MatMulSerial(ds.Transpose(0, 1), h.q).Scale(h.c)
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
