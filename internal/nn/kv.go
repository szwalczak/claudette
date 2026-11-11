package nn

import (
	"fmt"

	"llm/internal/tensor"
)

// KV is the cache of one sequence in one layer of attention (D5 of
// tasks/09-inference.md): for each head h, the keys K⁽ʰ⁾ and the values V⁽ʰ⁾
// of positions 0 … Len()−1, a row of d_h each, which Attention.Extend appends
// and reads. A new position needs the keys and values of every position before
// it, and nothing else of them (derivation 6 there), so a cache of them is all
// that generation keeps of the sequence.
//
// It holds at most the capacity that NewKV gave it, whose memory, 2·capacity·d
// float32s, NewKV allocates once. Each head's K and V are a buffer of their
// own, the rows in order, so that the product A·V reads V in place. One KV holds
// one sequence of one layer: a model keeps one for each of its blocks.
type KV struct {
	k, v        []*tensor.Tensor // per head: K⁽ʰ⁾ and V⁽ʰ⁾, Len()×d_h, the first rows of a buffer of capacity rows
	dh          int              // d_h, the columns of each
	n, capacity int              // the positions held, and the most there is room for
}

// NewKV returns an empty cache for a layer of d columns and the given number of
// heads, with room for capacity positions.
//
// Panics unless d ≥ 1, heads ≥ 1 divides d, and capacity ≥ 1.
func NewKV(d, heads, capacity int) *KV {
	if d < 1 || heads < 1 || d%heads != 0 || capacity < 1 {
		panic(fmt.Sprintf("nn: NewKV: d = %d, heads = %d, capacity = %d; want heads ≥ 1 dividing d ≥ 1, and capacity ≥ 1", d, heads, capacity))
	}
	c := &KV{k: make([]*tensor.Tensor, heads), v: make([]*tensor.Tensor, heads), dh: d / heads, capacity: capacity}
	for h := range heads {
		c.k[h], c.v[h] = tensor.New(capacity, c.dh), tensor.New(capacity, c.dh)
	}
	c.Reset()
	return c
}

// Len returns the number of positions that c holds.
func (c *KV) Len() int { return c.n }

// Reset empties c, Len 0, and keeps its memory for the next sequence.
func (c *KV) Reset() { c.resize(0) }

// resize sets Len to n, 0 ≤ n ≤ capacity: each head's K and V become the first
// n rows of their buffers, whose numbers stay where they are.
func (c *KV) resize(n int) {
	for h := range c.k {
		firstRows(c.k[h], n)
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

// append adds r positions to c, whose keys and values are in z (r×3d, Proj's
// output for them, in Attention's order of columns): for each head h, the
// columns d + h·d_h … of K and 2d + h·d_h … of V, after the Len() rows held.
func (c *KV) append(z *tensor.Tensor) {
	r, d, n0 := z.Shape[0], z.Shape[1]/3, c.n
	c.resize(n0 + r)
	for h := range c.k {
		k, v, dh := c.k[h].Data, c.v[h].Data, c.dh
		for i := range r {
			row, at := z.Data[i*3*d:(i+1)*3*d], (n0+i)*dh
			copy(k[at:at+dh], row[d+h*dh:])
			copy(v[at:at+dh], row[2*d+h*dh:])
		}
	}
}

// Extend runs the layer on r new rows of one sequence, x (r×d), the positions
// n₀ … n₀+r−1 after the n₀ = c.Len() whose keys and values c holds (D5 and
// derivation 6 of tasks/09-inference.md). It appends the new rows' keys and
// values to c, and returns Y (r×d), Out's tensor until the next Forward or
// Extend:
//
//	Z          = Proj(x)                                       (r×3d)
//	K⁽ʰ⁾, V⁽ʰ⁾ = c's rows of head h, then those of Z after them ((n₀+r)×d_h)
//	O⁽ʰ⁾       = attend(Q⁽ʰ⁾, K⁽ʰ⁾, V⁽ʰ⁾), at the offset n₀       (r×d_h)
//	Y          = Out(O)                                        (r×d)
//
// Contract:
//   - Extend is Forward a few rows at a time: from an empty c, Extend of the t
//     rows of a window in chunks of any sizes gives Forward(x, t)'s rows, chunk
//     by chunk, to the bit, but that a zero may differ in sign. A row of an
//     earlier chunk adds fewer of A's zeros in A·V than Forward does, and
//     −0 + 0 = +0 (derivation 6). c then holds Forward's K and V of the window,
//     to the bit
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
// columns, c was made for d and the layer's heads, and c has room for r more
// positions.
func (a *Attention) Extend(x *tensor.Tensor, c *KV) *tensor.Tensor {
	d := a.Proj.W.W.Shape[0]
	if len(x.Shape) != 2 || x.Shape[0] < 1 || x.Shape[1] != d {
		panic(fmt.Sprintf("nn: Attention.Extend: x has shape %v, want r×%d with r ≥ 1", x.Shape, d))
	}
	r, dh := x.Shape[0], d/a.Heads
	if len(c.k) != a.Heads || c.dh != dh {
		panic(fmt.Sprintf("nn: Attention.Extend: a cache of %d heads of %d columns, want %d heads of %d", len(c.k), c.dh, a.Heads, dh))
	}
	if c.n+r > c.capacity {
		panic(fmt.Sprintf("nn: Attention.Extend: %d rows after the %d of a cache of capacity %d", r, c.n, c.capacity))
	}
	z := a.Proj.Forward(x)
	c.append(z)
	heads := a.grow(a.Heads)
	a.t, a.attends = 0, a.attends[:0] // no Forward to go back through
	a.o = tensor.Reuse(a.o, r, d)
	o := a.o
	a.eachHead(a.Heads, a.Heads*r*c.n, func(_, h int) {
		col, head := h*dh, &heads[h]
		head.cq = cut(head.cq, z, 0, col, r, dh)
		paste(o, 0, col, head.forward(head.cq, c.k[h], c.v[h]))
	})
	return a.Out.Forward(o)
}
