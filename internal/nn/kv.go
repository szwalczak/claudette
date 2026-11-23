package nn

import (
	"fmt"

	"llm/internal/tensor"
)

// KV is the cache of one sequence in one layer of attention (D5 of
// tasks/09-inference.md): for each head g of keys and values, the keys K⁽ᵍ⁾
// and the values V⁽ᵍ⁾ of positions 0 … Len()−1, a row of d_h each, which
// Attention.Extend appends and reads. A new position needs the keys and
// values of every position before it, and nothing else of them (derivation 6
// there), so a cache of them is all that generation keeps of the sequence. A
// layer of GPT-2's has a head of keys and values for each of its H heads; one
// of grouped queries has G, which its H/G heads of queries in a group share
// (derivation 8 of tasks/11-modern.md), and its cache is H/G times smaller.
//
// It holds at most the capacity that NewKV gave it, whose memory,
// 2·capacity·G·d_h float32s, NewKV allocates once. Each head keeps two
// buffers of its own, so that both products of attention read them in place,
// with no copy at a step:
//   - Kᵀ⁽ᵍ⁾, d_h×capacity, a column per position. Q·Kᵀ reads its first Len()
//     columns, a view whose rows are capacity apart, which tensor.MatMul reads
//     where it is (step 7 of tasks/09-inference.md). Its transpose for every
//     step took 14% of a cached step at GPT-2's shape (D5 there)
//   - V⁽ᵍ⁾, capacity×d_h, a row per position. A·V reads its first Len() rows
//
// One KV holds one sequence of one layer: a model keeps one for each of its
// blocks.
type KV struct {
	kT, v       []*tensor.Tensor // per head of keys and values: Kᵀ⁽ᵍ⁾, d_h×Len(), the first columns of a d_h×capacity buffer; V⁽ᵍ⁾, Len()×d_h, the first rows of a capacity×d_h one
	dh          int              // d_h
	n, capacity int              // the positions held, and the most there is room for
}

// NewKV returns an empty cache of the given number of heads of keys and
// values, d columns of each in all, d/heads a head, with room for capacity
// positions. For a layer of GPT-2's, d and heads are the layer's; for one of
// G heads of keys and values, of d_h columns each, they are G·d_h and G.
//
// Panics unless d ≥ 1, heads ≥ 1 divides d, and capacity ≥ 1.
func NewKV(d, heads, capacity int) *KV {
	if d < 1 || heads < 1 || d%heads != 0 || capacity < 1 {
		panic(fmt.Sprintf("nn: NewKV: d = %d, heads = %d, capacity = %d; want heads ≥ 1 dividing d ≥ 1, and capacity ≥ 1", d, heads, capacity))
	}
	c := &KV{kT: make([]*tensor.Tensor, heads), v: make([]*tensor.Tensor, heads), dh: d / heads, capacity: capacity}
	for h := range heads {
		c.kT[h], c.v[h] = tensor.New(c.dh, capacity), tensor.New(capacity, c.dh)
	}
	c.Reset()
	return c
}

// Len returns the number of positions that c holds.
func (c *KV) Len() int { return c.n }

// Reset empties c, Len 0, and keeps its memory for the next sequence.
func (c *KV) Reset() { c.resize(0) }

// resize sets Len to n, 0 ≤ n ≤ capacity: each head's Kᵀ becomes the first n
// columns of its buffer, its Shape[1] = n with its strides (capacity, 1) kept,
// and its V the first n rows of its own. Their numbers stay where they are.
func (c *KV) resize(n int) {
	for h := range c.kT {
		c.kT[h].Shape[1] = n
		firstRows(c.v[h], n)
	}
	c.n = n
}

// firstRows makes t, a contiguous matrix whose Data has the capacity of n rows,
// its first n rows: Data resliced and Shape[0] = n, its numbers kept, without
// allocating. tensor.Reuse would do the same, but its contract leaves the
// numbers undefined.
func firstRows(t *tensor.Tensor, n int) {
	t.Data, t.Shape[0] = t.Data[:n*t.Shape[1]], n
}

// append adds r positions to c, whose keys and values are in z
// (r×(d + 2·G·d_h), Proj's output for them, in Attention's order of
// columns): for each head g of the G that c holds, the columns d + g·d_h …
// of K, as columns of Kᵀ, and d + G·d_h + g·d_h … of V, as rows, after the
// Len() positions held. K starts after Q's d columns, at the width of z less
// the 2·G·d_h of K and V.
func (c *KV) append(z *tensor.Tensor) {
	r, w, n0 := z.Shape[0], z.Shape[1], c.n
	kv := len(c.kT) * c.dh
	k0 := w - 2*kv // d, where K starts
	c.resize(n0 + r)
	for g := range c.kT {
		kT, v, dh := c.kT[g].Data, c.v[g].Data, c.dh
		for i := range r {
			row, at := z.Data[i*w:(i+1)*w], n0+i
			for p, x := range row[k0+g*dh : k0+(g+1)*dh] {
				kT[p*c.capacity+at] = x // Kᵀ[p, n₀+i]
			}
			copy(v[at*dh:(at+1)*dh], row[k0+kv+g*dh:])
		}
	}
}

// Extend runs the layer on r new rows of one sequence, x (r×d), the positions
// n₀ … n₀+r−1 after the n₀ = c.Len() whose keys and values c holds (D5 and
// derivation 6 of tasks/09-inference.md). It appends the new rows' keys and
// values to c, and returns Y (r×d), Out's tensor until the next Forward or
// Extend:
//
//	Z          = Proj(x)                                (r×(d + 2·G·d_h))
//	Q, K       = turned by Rotary, if the layer has one, row i at
//	             position n₀ + i
//	K⁽ᵍ⁾, V⁽ᵍ⁾ = c's rows of head g of keys and values, then those of Z
//	             after them                                  ((n₀+r)×d_h)
//	O⁽ʰ⁾       = attend(Q⁽ʰ⁾, K⁽ᵍ⁽ʰ⁾⁾, V⁽ᵍ⁽ʰ⁾⁾), at the offset n₀  (r×d_h)
//	Y          = Out(O)                                        (r×d)
//
// with g(h) the group of head h (derivation 8 of tasks/11-modern.md), so the
// r = H/G heads of a group read one head of c. attend reads K⁽ᵍ⁾ as c keeps
// it, Kᵀ⁽ᵍ⁾, in place (attend.forwardT). With a
// Rotary, c keeps the keys turned at their positions, as Forward turns them
// (D6 of tasks/11-modern.md). With BF16, c keeps K and V as Proj gives them,
// and the heads' products round them as they read them, as in Forward (D12
// there), so the contract below holds with it too.
//
// Contract:
//   - Extend is Forward a few rows at a time: from an empty c, Extend of the t
//     rows of a window in chunks of any sizes gives Forward(x, t)'s rows, chunk
//     by chunk, to the bit, but that a zero may differ in sign. A row of an
//     earlier chunk adds fewer of A's zeros in A·V than Forward does, and
//     −0 + 0 = +0 (derivation 6). c then holds Forward's K and V of the window,
//     to the bit, K turned by the layer's Rotary if it has one
//   - it runs Proj, Out and the attends of window 0 of the last Forward, so it
//     overwrites what Backward and Weights read: they panic until the next
//     Forward, which works as on a fresh layer
//   - it allocates no tensor once its buffers have grown, by an Extend of as
//     many rows at as long a cache: what is left is the closures of the
//     parallel loops, as in Forward (D10 of tasks/08-tinystories.md)
//
// The heads are the units of a parallel loop, as in Forward, with the entries
// of their r×(n₀+r) matrices A as its work. So a prefill of many rows runs on
// every core, and a step of one row on the calling goroutine.
//
// Panics, with nothing changed, unless x is a matrix of r ≥ 1 rows and d
// columns, c was made for the layer's G heads of keys and values of d_h, and
// c has room for r more positions, or if the layer's Rotary turns heads of
// another d_h than d/Heads.
func (a *Attention) Extend(x *tensor.Tensor, c *KV) *tensor.Tensor {
	d := a.Proj.W.W.Shape[0]
	if len(x.Shape) != 2 || x.Shape[0] < 1 || x.Shape[1] != d {
		panic(fmt.Sprintf("nn: Attention.Extend: x has shape %v, want r×%d with r ≥ 1", x.Shape, d))
	}
	a.checkRotary("Extend")
	r, dh := x.Shape[0], d/a.Heads
	if len(c.kT) != a.KVHeads || c.dh != dh {
		panic(fmt.Sprintf("nn: Attention.Extend: a cache of %d heads of %d columns, want %d heads of %d", len(c.kT), c.dh, a.KVHeads, dh))
	}
	if c.n+r > c.capacity {
		panic(fmt.Sprintf("nn: Attention.Extend: %d rows after the %d of a cache of capacity %d", r, c.n, c.capacity))
	}
	z := a.Proj.Forward(x)
	a.turn(z, r, c.n)
	c.append(z)
	heads := a.grow(a.Heads)
	a.t, a.attends = 0, a.attends[:0] // no Forward to go back through
	a.o = tensor.Reuse(a.o, r, d)
	o := a.o
	a.each(a.Heads, a.Heads, a.Heads*r*c.n, func(_, h int) {
		col, g, head := h*dh, a.group(h), &heads[h]
		head.bf16 = a.BF16
		head.cq = cut(head.cq, z, 0, col, r, dh)
		paste(o, 0, col, head.forwardT(head.cq, c.kT[g], c.v[g]))
	})
	return a.Out.Forward(o)
}
