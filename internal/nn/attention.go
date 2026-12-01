package nn

import (
	"fmt"
	"math"
	"slices"

	"tolk/internal/tensor"
)

// Attention is multi-head self-attention, in GPT-2's form (D1 and derivation 5
// of tasks/07-gpt.md), whose H heads of queries may share G heads of keys and
// values, G dividing H: grouped-query attention, GQA (Ainslie et al. 2023),
// and at G = 1 multi-query attention, MQA (Shazeer 2019), derivation 8 of
// tasks/11-modern.md. GPT-2's layout is G = H, every head with keys and
// values of its own. A batch is B windows of T rows of d columns, one matrix
// X with row b·T + i for window b and position i, and with d_h = d/H, the
// G·d_h = d·G/H columns of K and of V, and g(h) = ⌊h·G/H⌋, the group of r = H/G
// heads that head h belongs to:
//
//	Z       = Proj(X)                                   ((B·T)×(d + 2·G·d_h))
//	Q, K, V = columns [0, d), [d, d + G·d_h) and [d + G·d_h, d + 2·G·d_h) of
//	          Z, Q and K turned by Rotary if the layer has one, row b·T + i at
//	          position i
//	Q⁽ᵇʰ⁾   = the rows of window b in columns [h·d_h, (h+1)·d_h) of Q, and
//	          K⁽ᵇᵍ⁾ and V⁽ᵇᵍ⁾ those of window b in columns [g·d_h, (g+1)·d_h) of
//	          K and V                                   (T×d_h)
//	O⁽ᵇʰ⁾   = attend(Q⁽ᵇʰ⁾, K⁽ᵇᵍ⁽ʰ⁾⁾, V⁽ᵇᵍ⁽ʰ⁾⁾)         (T×d_h)
//	O       = each O⁽ᵇʰ⁾ in the place its Q⁽ᵇʰ⁾ had in Q ((B·T)×d)
//	Y       = Out(O)                                    ((B·T)×d)
//
// and, given dY = ∂L/∂Y ((B·T)×d), backward runs the same way in reverse:
//
//	dO = Out.Backward(dY)                               ((B·T)×d)
//	dQ⁽ᵇʰ⁾, dK⁽ᵇʰ⁾, dV⁽ᵇʰ⁾ = attend.backward(dO⁽ᵇʰ⁾), head h's own
//	dK⁽ᵇᵍ⁾ = Σ dK⁽ᵇʰ⁾ over the r heads h of group g, in the order of h, and
//	         so dV⁽ᵇᵍ⁾: K⁽ᵇᵍ⁾ reaches the loss through each of them
//	dZ = each of those in the place it has in Q, K or V ((B·T)×(d + 2·G·d_h)),
//	     the columns of dQ and dK turned back by Rotary if the layer has one
//	dX = Proj.Backward(dZ)                              ((B·T)×d)
//
// Contract:
//   - windows do not mix: row i of window b of Y reads only window b of X
//   - causality: for a finite X, that row reads rows ≤ i of the window, to the
//     bit. A NaN in a row of X reaches every row of its window, by way of V
//     (see attend), and no other window
//   - no order: swapping rows of X before row i changes row i by rounding only
//   - only Forward knows T, so T and B may change from one call to the next
//   - with a Rotary, a score of a query at position m and a key at n depends
//     on m and n only through n − m, up to rounding (derivation 3 of
//     tasks/11-modern.md). Without one it reads no position at all (no order,
//     above), and a model adds the positions to X
//   - with BF16, each of the heads' six products reads its operands rounded
//     to bf16 (attend), as Proj and Out do with their own BF16 (D12 of
//     tasks/11-modern.md). The layer's BF16 is the heads' alone: a model sets
//     all three
//   - at G = H every group is one head, whose sum is its own dK and dV: the
//     layer of GPT-2's layout, every bit as before G
//
// The heads cost 12·B·T²·d FLOPs per forward and backward pass whatever G is,
// and Proj and Out 6·B·T·d·(2d + 2·G·d_h), 24·B·T·d² at G = H (derivation 10
// of tasks/07-gpt.md, 8 of tasks/11-modern.md). Each (window, head) of
// Forward, and each (window, group) of Backward, whose heads run one after
// another so that their sums keep one order, is one unit of tensor.ForBlocks,
// with plain loops and serial products inside, so the units run on every
// core (D9 of tasks/08-tinystories.md). A unit writes only its attends and
// its own columns of the rows of its window. Each attend keeps its buffers,
// so the layer keeps those of the most windows it has seen (D10 there).
//
// Extend (kv.go) runs the same layer on one sequence a few rows at a time, for
// generation: the keys and values of the rows before are kept in a KV, and are
// not computed again (D5 of tasks/09-inference.md). It runs through the attends
// of window 0, and overwrites what Backward and Weights read.
type Attention struct {
	Proj, Out *Linear // d → d + 2·G·d_h, 3d at G = H (GPT-2's c_attn), d → d (c_proj)
	Heads     int     // H, the heads of queries
	KVHeads   int     // G, the heads of keys and values, a divisor of H; H in GPT-2's layout
	Rotary    *Rotary // nil: none; else RoPE on Q and K, of d_h = d/Heads (D6 of tasks/11-modern.md), which a caller sets
	BF16      bool    // the heads' products read their operands in bf16 (D12 of tasks/11-modern.md); Proj's and Out's are theirs

	t       int            // T of the last Forward; 0 before one, and after an Extend
	attends []attend       // one per (window, head) of the last Forward, none after an Extend: see head; beyond them, those of more windows before
	o, dz   *tensor.Tensor // O and dZ, kept from call to call (D10 of tasks/08-tinystories.md)
}

// NewAttention returns a layer of d columns and the given number of heads,
// each with keys and values of its own (G = H, GPT-2's layout), without a
// Rotary: NewGroupedAttention(d, heads, heads, std, outStd, rng).
//
// Panics as NewGroupedAttention does.
func NewAttention(d, heads int, std, outStd float32, rng *tensor.RNG) *Attention {
	return NewGroupedAttention(d, heads, heads, std, outStd, rng)
}

// NewGroupedAttention returns a layer of d columns, heads heads of queries
// and kvHeads heads of keys and values (derivation 8 of tasks/11-modern.md),
// without a Rotary. Proj, d → d + 2·kvHeads·d_h, is drawn with std and then
// Out with outStd, from rng, as NewLinear draws them. So at kvHeads = heads
// the layer is NewAttention's, to the bit, and below it Proj has fewer
// columns and Out draws other numbers.
//
// Panics unless heads ≥ 1 divides d and kvHeads ≥ 1 divides heads, and as
// NewLinear does.
func NewGroupedAttention(d, heads, kvHeads int, std, outStd float32, rng *tensor.RNG) *Attention {
	if heads < 1 || d%heads != 0 || kvHeads < 1 || heads%kvHeads != 0 {
		panic(fmt.Sprintf("nn: NewGroupedAttention: d = %d, heads = %d, kvHeads = %d; want heads ≥ 1 dividing d, and kvHeads ≥ 1 dividing heads", d, heads, kvHeads))
	}
	return &Attention{Proj: NewLinear(d, d+2*kvHeads*(d/heads), std, rng), Out: NewLinear(d, d, outStd, rng), Heads: heads, KVHeads: kvHeads}
}

// Params returns the weights and biases of Proj and of Out, in that order.
func (a *Attention) Params() []*Param { return slices.Concat(a.Proj.Params(), a.Out.Params()) }

// Forward returns Y ((B·t)×d) for x ((B·t)×d), windows of t rows, Out's tensor
// until the next Forward or Extend. It keeps x, not a copy, for Backward: x must
// not change until then. A view is read through MatMul. A Rotary turns the Q
// and K columns of Proj's output in place, before the heads cut them. Each
// head cuts the keys and values of its group into copies of its own.
//
// Panics unless x is a matrix of d columns and B·t rows, with B ≥ 1 and t ≥ 1,
// or if the layer's Rotary turns heads of another d_h than d/Heads.
func (a *Attention) Forward(x *tensor.Tensor, t int) *tensor.Tensor {
	if t < 1 || len(x.Shape) != 2 || x.Shape[0] < 1 || x.Shape[0]%t != 0 {
		panic(fmt.Sprintf("nn: Attention.Forward: x has shape %v, want (B·t)×d with B ≥ 1, for t = %d", x.Shape, t))
	}
	a.checkRotary("Forward")
	z := a.Proj.Forward(x)
	a.turn(z, t, 0)
	d, windows := x.Shape[1], x.Shape[0]/t
	dh, kv := a.widths(d)
	units := windows * a.Heads
	a.t, a.attends = t, a.grow(units)
	a.o = tensor.Reuse(a.o, x.Shape[0], d)
	o := a.o
	a.each(units, a.Heads, units*t*t, func(b, h int) {
		r, c, g, head := b*t, h*dh, a.group(h)*dh, a.head(b, h)
		head.bf16 = a.BF16
		head.cq = cut(head.cq, z, r, c, t, dh)
		head.ck = cut(head.ck, z, r, d+g, t, dh)
		head.cv = cut(head.cv, z, r, d+kv+g, t, dh)
		paste(o, r, c, head.forward(head.cq, head.ck, head.cv))
	})
	return a.Out.Forward(o)
}

// Backward takes dy = ∂L/∂Y ((B·T)×d) for the input of the last Forward, adds
// into the gradients of Proj and Out, and returns dX ((B·T)×d), Proj's tensor
// until the next Backward. Gradients accumulate: two calls with the same dy add
// twice, exactly. A view is read through Contiguous. The dK and dV of a group
// are its heads' in float32, added in the order of h: (dK⁽ʰ⁰⁾ + dK⁽ʰ⁰⁺¹⁾) + …
// from its first head h₀ = g·r, which the GPU's model adds in the same order
// (derivation 8 of tasks/11-modern.md).
//
// Panics, with nothing added, if no Forward came before, or an Extend came
// after it, and, in Out, unless dy has the shape of Y.
func (a *Attention) Backward(dy *tensor.Tensor) *tensor.Tensor {
	if a.t == 0 {
		panic("nn: Attention.Backward: no Forward before it, or an Extend since")
	}
	do := a.Out.Backward(dy)
	d, t := do.Shape[1], a.t
	dh, kv := a.widths(d)
	per := a.Heads / a.KVHeads
	a.dz = tensor.Reuse(a.dz, do.Shape[0], d+2*kv)
	dz := a.dz
	units := len(a.attends) / per
	a.each(units, a.KVHeads, units*per*t*t, func(b, g int) {
		r := b * t
		for j := range per {
			h := g*per + j
			head := a.head(b, h)
			head.do = cut(head.do, do, r, h*dh, t, dh)
			dq, dk, dv := head.backward(head.do)
			paste(dz, r, h*dh, dq)
			if j == 0 {
				paste(dz, r, d+g*dh, dk)
				paste(dz, r, d+kv+g*dh, dv)
			} else {
				add(dz, r, d+g*dh, dk)
				add(dz, r, d+kv+g*dh, dv)
			}
		}
	})
	if a.Rotary != nil {
		a.Rotary.Backward(dz, d+kv, t, 0)
	}
	return a.Proj.Backward(dz)
}

// checkRotary panics, naming the method pass, if the layer has a Rotary of
// another d_h than its heads': its pairs would cross the heads, or turn at
// other frequencies.
func (a *Attention) checkRotary(pass string) {
	d := a.Proj.W.W.Shape[0]
	if a.Rotary != nil && a.Rotary.Dh() != d/a.Heads {
		panic(fmt.Sprintf("nn: Attention.%s: a Rotary of d_h = %d in a layer of %d heads of %d", pass, a.Rotary.Dh(), a.Heads, d/a.Heads))
	}
}

// turn turns the Q and K columns of z (Proj's output, r×(d + 2·G·d_h),
// contiguous), the first d + G·d_h, in place by the layer's Rotary, if it has
// one, row k at position n₀ + k mod t (D6 of tasks/11-modern.md): windows of
// t rows from n₀ = 0 in Forward, and the r rows of an Extend from the
// position after those its cache holds, n₀ = Start + Len (KV).
func (a *Attention) turn(z *tensor.Tensor, t, n0 int) {
	if a.Rotary != nil {
		d := a.Proj.W.W.Shape[0]
		_, kv := a.widths(d)
		a.Rotary.Forward(z, d+kv, t, n0)
	}
}

// widths returns d_h = d/H and G·d_h, the columns of K and of V, for a layer
// of d columns.
func (a *Attention) widths(d int) (dh, kv int) {
	dh = d / a.Heads
	return dh, a.KVHeads * dh
}

// group returns g(h) = ⌊h·G/H⌋, the group of keys and values that head h
// reads (derivation 8 of tasks/11-modern.md): heads g·r … g·r + r − 1 share
// group g, r = H/G.
func (a *Attention) group(h int) int { return h / (a.Heads / a.KVHeads) }

// grow returns the first n attends of the layer, which it grows to n if it
// keeps fewer. Those beyond n keep their buffers for a later call of more.
func (a *Attention) grow(n int) []attend {
	if n > cap(a.attends) {
		a.attends = slices.Grow(a.attends[:cap(a.attends)], n-cap(a.attends))
	}
	return a.attends[:n]
}

// each runs fn(b, i) for the windows b and the i < n of units = windows·n
// pairs, as one unit each of tensor.ForBlocks: the heads of Forward and
// Extend, n = H, and the groups of Backward, n = G. work is the entries of
// their matrices A: B·H of T×T for Forward and Backward, H of r×n for Extend.
func (a *Attention) each(units, n, work int, fn func(b, i int)) {
	tensor.ForBlocks(units, 1, work, func(lo, hi int) {
		for u := lo; u < hi; u++ {
			fn(u/n, u%n)
		}
	})
}

// Weights returns A (T×T) of window b and head h from the last Forward (D15).
// It is the tensor that Backward reads, not a copy, so it must not change. The
// next Forward or Extend overwrites it.
//
// Panics unless the last Forward has that window and the layer that head, so
// also if no Forward came before, or an Extend came after it.
func (a *Attention) Weights(b, h int) *tensor.Tensor {
	windows := len(a.attends) / a.Heads
	if b < 0 || b >= windows || h < 0 || h >= a.Heads {
		panic(fmt.Sprintf("nn: Attention.Weights: window %d and head %d, of %d windows and %d heads", b, h, windows, a.Heads))
	}
	return a.head(b, h).a
}

// head returns the attend of window b and head h.
func (a *Attention) head(b, h int) *attend { return &a.attends[b*a.Heads+h] }

// cut returns rows r … r+t−1 of columns c … c+w−1 of z (contiguous), a t×w
// tensor in dst's memory, tensor.Reuse(dst, t, w).
func cut(dst, z *tensor.Tensor, r, c, t, w int) *tensor.Tensor {
	y, n := tensor.Reuse(dst, t, w), z.Shape[1]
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

// add adds y (t×w, contiguous) into z (contiguous) at row r and column c,
// each entry in float32: paste, adding to what is there.
func add(z *tensor.Tensor, r, c int, y *tensor.Tensor) {
	t, w, n := y.Shape[0], y.Shape[1], z.Shape[1]
	for i := range t {
		row := z.Data[(r+i)*n+c : (r+i)*n+c+w]
		for j, x := range y.Data[i*w : (i+1)*w] {
			row[j] += x
		}
	}
}

// attend is one head of attention on one sequence (D3 of tasks/07-gpt.md). Its
// keys K and values V are n×d_h, a row per position, and its queries Q are
// r×d_h, those of the last r positions, n₀ … n−1 with n₀ = n − r. Row i of Q,
// position n₀ + i, gets a weighted average of the values of positions
// j ≤ n₀ + i, with weights computed from Q and K (derivation 2):
//
//	S    = Q·Kᵀ·c,   c = 1/√d_h                         (r×n)
//	A_ij = exp(S_ij) / Σ_{l≤n₀+i} exp(S_il),   j ≤ n₀+i (r×n)
//	A_ij = 0,                                  j > n₀+i
//	O    = A·V                                          (r×d_h)
//
// Training is the offset n₀ = 0, every position at once: r = n = T. Generation
// asks for the last rows, with the K and V of a cache (D5 and derivation 6 of
// tasks/09-inference.md). Backward runs only after a forward at n₀ = 0, where,
// given dO = ∂L/∂O (T×d_h), the chain rule gives (derivations 3 and 4)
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
//   - causality: for a finite V, row i of O reads row i of Q and rows
//     j ≤ n₀ + i of K and V, and nothing else, to the bit. Only the outputs are
//     causal: row j of dK and dV reads later rows, as a later output depends on
//     position j
//   - an offset is the last rows of the whole: at n₀, O is rows n₀ … n−1 of the
//     O of all n queries at n₀ = 0, to the bit, a zero's sign included, as each
//     row adds the same n terms in the same order (derivation 6 of
//     tasks/09-inference.md)
//   - every row of A is ≥ 0 and sums to 1 up to the rounding of its entries,
//     and at n₀ = 0 row 0 is exactly (1, 0, …, 0), so at T = 1 O = V
//   - scores of any finite size give a finite A (D2)
//   - a NaN is not hidden. In row i of Q it makes row i of A NaN, and in row j
//     of K the rows of the positions ≥ j, leaving those before alone; in V it
//     reaches every row of O, as O = A·V multiplies the rest of V by 0 and
//     0·NaN = NaN
//   - the products go through tensor.MatMulSerial, since an attend is one unit
//     of a parallel loop, and sum in float32; the softmax and its backward run
//     in float64 and round once (derivation 3)
//   - from a cache: forwardT takes Kᵀ in place of K, as a cache keeps it, and
//     gives forward's O and A to the bit (step 7 of tasks/09-inference.md)
//   - with bf16, each of the six products reads its two operands rounded to
//     bf16, to nearest, and sums in float32 (D12 of tasks/11-modern.md):
//     S = bf(Q)·bf(K)ᵀ·c, O = bf(A)·bf(V), and backward's bf(A)ᵀ·bf(dO),
//     bf(dO)·bf(V)ᵀ, bf(dS)·bf(K) and bf(dS)ᵀ·bf(Q). The softmax and its
//     backward read A, dA and S unrounded. Q, K, V, A and dO stay as they
//     are: the rounded operands are copies (bf), as Kᵀ is
//
// The zero value is ready to use, and a forward pass replaces all it holds, so
// r, n and d_h may change from one call to the next. Its results and its
// scratch are its own, kept from call to call (D10 of tasks/08-tinystories.md).
type attend struct {
	q, k, v *tensor.Tensor // the inputs of the last forward, for backward: r×d_h, and n×d_h each for K and V; no K after a forwardT
	a       *tensor.Tensor // A of the last forward, r×n
	c       float32        // 1/√d_h
	bf16    bool           // round the operands of every product to bf16, as Attention.BF16 says

	cq, ck, cv    *tensor.Tensor // Q, K and V as Attention cuts them for it, in its own memory; v is the cache's V after an Extend, which no cut may overwrite
	o, dq, dk, dv *tensor.Tensor // the results of forward and backward, r×d_h each
	do            *tensor.Tensor // dO, which Attention cuts for backward
	kT, vT        *tensor.Tensor // Kᵀ and Vᵀ, d_h×n, the copies that the products read
	tT            *tensor.Tensor // Aᵀ, then dSᵀ: a T×T copy for a product, one after the other
	ds            *tensor.Tensor // dA, then dS in its place, T×T; with bf16 dS is rounded in place
	e             []float64      // the softmax's terms of a row of A, n of them

	rq, rk, ra, rv, rdo *tensor.Tensor // with bf16, the rounded Q, Kᵀ (K in backward), A, V and dO that the products read
}

// forward returns O = A·V (r×d_h) for q (r×d_h), and k and v (n×d_h each), the
// attend's own tensor until the next forward, and keeps A. The offset n₀ = n − r
// follows from the shapes. It keeps q, k and v, not copies, for backward: they
// must not change until then. Views are read through MatMulSerialInto, and K
// through TransposeInto, into a Kᵀ of the attend's own, which forwardT reads.
//
// Panics unless q is r×d_h, and k and v have one shape n×d_h, with
// 1 ≤ r ≤ n and d_h ≥ 1.
func (h *attend) forward(q, k, v *tensor.Tensor) *tensor.Tensor {
	if len(q.Shape) != 2 || q.Shape[0] < 1 || q.Shape[1] < 1 || len(k.Shape) != 2 ||
		k.Shape[0] < q.Shape[0] || k.Shape[1] != q.Shape[1] || !slices.Equal(v.Shape, k.Shape) {
		panic(fmt.Sprintf("nn: attend.forward: Q, K and V have shapes %v, %v and %v, want r×d_h and two n×d_h with 1 ≤ r ≤ n and d_h ≥ 1", q.Shape, k.Shape, v.Shape))
	}
	h.kT = tensor.TransposeInto(h.kT, k)
	o := h.forwardT(q, h.kT, v)
	h.k = k
	return o
}

// forwardT is forward from kT = Kᵀ (d_h×n) in place of K, as a cache keeps the
// keys (KV): S = Q·Kᵀ·c reads kT where it is, through MatMulSerialInto, which
// reads in place a view whose rows are each contiguous, such as the first n
// columns of a cache's d_h×capacity buffer (step 7 of tasks/09-inference.md).
// The products and the softmax are forward's, so O and A are forward's to the
// bit. It keeps q and v for backward, and no K, so backward panics until the
// next forward. Its shapes are Extend's to make, q r×d_h, kT d_h×n and v
// n×d_h with 1 ≤ r ≤ n, and are not checked here.
func (h *attend) forwardT(q, kT, v *tensor.Tensor) *tensor.Tensor {
	h.q, h.k, h.v = q, nil, v
	h.c = float32(1 / math.Sqrt(float64(q.Shape[1])))
	h.a = tensor.MatMulSerialInto(h.a, h.bf(&h.rq, q), h.bf(&h.rk, kT))
	scale(h.a, h.c)
	h.e = reuse(h.e, kT.Shape[1])
	causalSoftmax(h.a, h.e)
	h.o = tensor.MatMulSerialInto(h.o, h.bf(&h.ra, h.a), h.bf(&h.rv, v))
	return h.o
}

// backward takes do = ∂L/∂O (T×d_h) for the inputs of the last forward and
// returns dQ, dK and dV (T×d_h each), the attend's own tensors until the next
// backward, in the order of derivation 4. It holds no parameters, so it adds to
// nothing, and two calls give the same result. A view is read through
// MatMulSerialInto.
//
// Panics if no forward came before, unless do has the shape of O, if the last
// forward was a forwardT, which keeps no K, or if it was at an offset n₀ > 0.
func (h *attend) backward(do *tensor.Tensor) (dq, dk, dv *tensor.Tensor) {
	checkedDY("attend", h.o, do)
	if h.k == nil {
		panic("nn: attend.backward: after a forward from Kᵀ, want one from K")
	}
	if h.q.Shape[0] != h.k.Shape[0] {
		panic(fmt.Sprintf("nn: attend.backward: after a forward of %d queries at the offset %d, want one at 0", h.q.Shape[0], h.k.Shape[0]-h.q.Shape[0]))
	}
	h.tT = tensor.TransposeInto(h.tT, h.a)
	h.bf(&h.tT, h.tT)
	do = h.bf(&h.rdo, do)
	h.dv = tensor.MatMulSerialInto(h.dv, h.tT, do)
	h.vT = tensor.TransposeInto(h.vT, h.v)
	h.bf(&h.vT, h.vT)
	h.ds = tensor.MatMulSerialInto(h.ds, do, h.vT) // dA
	causalSoftmaxBackward(h.a, h.ds)               // dS, in dA's place
	h.bf(&h.ds, h.ds)
	h.dq = tensor.MatMulSerialInto(h.dq, h.ds, h.bf(&h.rk, h.k))
	scale(h.dq, h.c)
	h.tT = tensor.TransposeInto(h.tT, h.ds)
	h.dk = tensor.MatMulSerialInto(h.dk, h.tT, h.bf(&h.rq, h.q))
	scale(h.dk, h.c)
	return h.dq, h.dk, h.dv
}

// bf returns what a product of the attend reads of x, an r×c matrix whose
// rows are each contiguous, as MatMulSerialInto reads it: x itself, or with
// bf16 x rounded to bf16 to nearest (tensor.RoundBF16), into *buf, which it
// sets to tensor.Reuse(*buf, r, c). *buf may be x itself if x is contiguous,
// a copy that the attend owns, which is then rounded in place. Without bf16
// *buf is left as it is. It runs on the calling goroutine, as the products
// do: an attend is one unit of a parallel loop, and Operand would start
// goroutines inside it.
func (h *attend) bf(buf **tensor.Tensor, x *tensor.Tensor) *tensor.Tensor {
	if !h.bf16 {
		return x
	}
	r, c := x.Shape[0], x.Shape[1]
	y := tensor.Reuse(*buf, r, c)
	for i := range r {
		row := x.Data[i*x.Strides[0] : i*x.Strides[0]+c]
		for j, v := range row {
			y.Data[i*c+j] = tensor.RoundBF16(v)
		}
	}
	*buf = y
	return y
}

// scale multiplies every entry of t (contiguous) by c, in place: the products
// of t.Scale(c), to the bit, without a new tensor.
func scale(t *tensor.Tensor, c float32) {
	for i := range t.Data {
		t.Data[i] *= c
	}
}

// causalSoftmax turns the scores in s (r×n, contiguous, r ≤ n) into A, in
// place: row i, position n₀ + i with n₀ = n − r, becomes the softmax of its
// first n₀ + i + 1 entries, and 0 after them (D2). Each row is computed in
// float64 and rounded once, as in Softmax, and this is the A that Softmax gives
// with S_ij = −Inf after position n₀ + i. Those entries of s are not read. At
// n₀ = 0, s is square, and row i keeps its entries up to the diagonal. e is the
// scratch of a row, n numbers.
func causalSoftmax(s *tensor.Tensor, e []float64) {
	r, n := s.Shape[0], s.Shape[1]
	for i := range r {
		k := n - r + i + 1
		row := s.Data[i*n : (i+1)*n]
		_, sum := expShifted(row[:k], e[:k])
		for j, x := range e[:k] {
			row[j] = float32(x / sum)
		}
		clear(row[k:])
	}
}

// causalSoftmaxBackward turns da = ∂L/∂A (T×T, contiguous) into dS, in place,
// for the A of causalSoftmax (derivation 3):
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
func causalSoftmaxBackward(a, da *tensor.Tensor) {
	t := a.Shape[0]
	for i := range t {
		n := i + 1
		ai, row := a.Data[i*t:i*t+n], da.Data[i*t:(i+1)*t]
		var m float64
		for j, x := range ai {
			m += float64(x) * float64(row[j])
		}
		for j, x := range ai {
			row[j] = float32(float64(x) * (float64(row[j]) - m))
		}
		clear(row[n:])
	}
}
