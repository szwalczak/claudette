package gpu

import (
	"fmt"

	"llm/internal/metal"
)

// The sums that give the CPU's bits (step 5, D6, D12, derivations 8 and 10):
// each runs in the CPU's order, by the CPU's arithmetic, one thread for each
// sum, so its result is the CPU's to the bit on the same inputs.

// sumParams is the MSL struct SumParams of sums.metal.
type sumParams struct{ Rows, Cols uint32 }

// colGroup is the threadgroup of the column sums: one SIMD group of 32
// columns, so that the few columns of a sum, d to 4d, spread over the
// cores. A column is a chain of additions, each waiting for the one before:
// about 0.6 µs each on the M3, so a sum of 2,048 rows takes 1.3 ms whatever
// its width, and only more columns at once fill the GPU (step 5's Results).
const colGroup = 32

// ColSums records dst += 1ᵀ·x: into dst[j] (1×cols) the sum of column j of x
// (rows×cols),
//
//	dst[j] ← dst[j] + float32(Σ_r float64(x[r][j]))
//
// summed in float64 over the rows in order from +0 and rounded once, as
// nn.Linear's Backward adds the column sums of dY into its bias's gradient,
// and nn.LayerNorm's into dβ. The GPU has no float64: sums.metal adds in it
// by integers, rounding to nearest, ties to even, as float64's addition does
// (derivation 10). So dst has the CPU's bits, and a sum that reaches float32's
// infinity, or holds a NaN, gives the CPU's infinity or a NaN. dst shares no
// float32 with x. At rows = 0, dst gains +0, which leaves its bits but for
// −0, as on the CPU.
func (c *Context) ColSums(b *metal.Batch, dst, x Mat) {
	dense("x", x, x.Rows, x.Cols)
	dense("dst", dst, 1, x.Cols)
	c.colSum(b, c.colSums, dst, named{"x", x})
}

// ColDots records dst += the column sums of x ⊙ y,
//
//	dst[j] ← dst[j] + float32(Σ_r float64(x[r][j])·float64(y[r][j]))
//
// with each product exact in float64, summed over the rows in order from +0
// and rounded once: what nn.LayerNorm's Backward adds into dγ, with x = dY
// and y = x̂. Two float32s' product has 48 bits, which float64 holds, so a
// fused multiply-add and a plain one give the same sum, and dst has the
// CPU's bits whether or not Go fuses them (derivation 10). x and y have one
// shape, and dst shares no float32 with them.
func (c *Context) ColDots(b *metal.Batch, dst, x, y Mat) {
	dense("x", x, x.Rows, x.Cols)
	dense("y", y, x.Rows, x.Cols)
	dense("dst", dst, 1, x.Cols)
	c.colSum(b, c.colDots, dst, named{"x", x}, named{"y", y})
}

// colSum records the kernel p, which reads the matrices ins, of one shape
// that the caller has checked, and adds their column sums into dst.
func (c *Context) colSum(b *metal.Batch, p *metal.Pipeline, dst Mat, ins ...named) {
	rows, cols := ins[0].m.Rows, dst.Cols
	if cols == 0 {
		return
	}
	apartAll([]named{{"dst", dst}}, ins)
	var args []metal.Arg
	for _, in := range ins {
		if rows == 0 {
			in.m = dst // no entry is read, and a Buf has a byte at least
		}
		args = append(args, arg(in.m))
	}
	args = append(args, arg(dst), metal.Bytes(sumParams{uint32(rows), uint32(cols)}))
	b.Dispatch(p, [3]int{ceilDiv(cols, colGroup), 1, 1}, [3]int{colGroup, 1, 1}, args...)
}

// SortRows writes into order the scatter's order of the n ids in keys (D12,
// derivation 8): first the rows 0 … n−1 sorted stably by their key, so that
// the rows of one key stay in their order, then their keys in that order. It
// is a counting sort, O(n + v), on the CPU, which holds the ids anyway. For
// the embedding's dC the keys are the ids of the rows; for dP, their
// positions r mod t.
//
// It panics unless len(order) = 2n and every key is below v.
func SortRows(order, keys []uint32, v int) {
	n := len(keys)
	if len(order) != 2*n {
		panic(fmt.Sprintf("gpu: SortRows of %d keys into %d uint32s, want %d", n, len(order), 2*n))
	}
	start := make([]int, v+1) // the count of each key, then where its rows begin
	for k, x := range keys {
		if int(x) >= v {
			panic(fmt.Sprintf("gpu: SortRows: key %d at %d, want below %d", x, k, v))
		}
		start[x+1]++
	}
	for x := range v {
		start[x+1] += start[x]
	}
	for r, x := range keys {
		order[start[x]], order[n+start[x]] = uint32(r), x
		start[x]++
	}
}

// scatterParams is the MSL struct ScatterParams of sums.metal.
type scatterParams struct{ N, D uint32 }

// ScatterAdd records the scatter-add of D12: each row r of src (n×d) added
// into row key(r) of dst (v×d), by order (1×2n, uint32s), which SortRows
// writes:
//
//	dst[k] ← (((dst[k] + src[r₁]) + src[r₂]) + …),   r₁ < r₂ < … the rows of key k
//
// in float32. These are the additions of nn.Embedding's Backward in its
// order, so dst has the CPU's bits where no subnormal arises, which the GPU
// flushes to zero (gpu.go): dC from dE and the ids, and dP from dE and the
// positions. A thread adds one column of one key's rows, so no two
// threads write one float32, and none needs an atomic add (derivation 8).
// dst shares no float32 with src or order.
//
// It panics, beside the checks of dense, apart and indices, unless the keys
// of order run in order: a key that came back would give two threads the
// same row of dst.
func (c *Context) ScatterAdd(b *metal.Batch, dst, src, order Mat) {
	n, d := src.Rows, src.Cols
	dense("src", src, n, d)
	dense("dst", dst, dst.Rows, d)
	dense("order", order, 1, 2*n)
	if n == 0 {
		return
	}
	indices("order's rows", Dense(order.Buf, order.Off, 1, n), n, n)
	keys := indices("order's keys", Dense(order.Buf, order.Off+n, 1, n), n, dst.Rows)
	for k := 1; k < n; k++ {
		if keys[k] < keys[k-1] {
			panic(fmt.Sprintf("gpu: ScatterAdd: order's key %d at %d comes after %d, want them in order", keys[k], k, keys[k-1]))
		}
	}
	if d == 0 {
		return
	}
	apart("dst", dst, "src", src)
	apart("dst", dst, "order", order)
	g, t := line(n * d)
	b.Dispatch(c.scatterAdd, g, t, arg(src), arg(order), arg(dst), metal.Bytes(scatterParams{uint32(n), uint32(d)}))
}
