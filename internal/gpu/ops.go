package gpu

import (
	"fmt"

	"llm/internal/metal"
)

// The ops of one entry at a time (step 5), each a thread an entry of its
// output. Every operand is a dense matrix (check.go), and each method panics
// as dense, apart and indices say, before anything is recorded (D2).

// Add records z = x + y, entry by entry: the residual adds of a block,
// forward (U = X + a) and backward (dX = dU + the branch's). Each entry is
// one float32 addition, as in tensor.AddInto, so z has the CPU's bits (D6)
// where no subnormal arises, which the GPU flushes to zero (gpu.go).
// x, y and z have one shape; z may be x or y itself, and shares no other
// float32 with them. Nothing is recorded for no entry.
func (c *Context) Add(b *metal.Batch, z, x, y Mat) {
	dense("x", x, z.Rows, z.Cols)
	dense("y", y, z.Rows, z.Cols)
	dense("z", z, z.Rows, z.Cols)
	n := z.Rows * z.Cols
	if n == 0 {
		return
	}
	apartOrSame("z", z, "x", x)
	apartOrSame("z", z, "y", y)
	g, t := line(n)
	b.Dispatch(c.add, g, t, arg(x), arg(y), arg(z), metal.Bytes(uint32(n)))
}

// biasParams is the MSL struct BiasParams of ops.metal.
type biasParams struct{ N, Cols uint32 }

// AddBias records y ← y + 1·biasᵀ: bias (1×cols) added to every row of y
// (rows×cols), in place, as nn.Linear's Forward adds it after X·W, one
// float32 addition an entry: so MatMul and AddBias give nn.Linear's Y to the
// bit, where no subnormal arises. bias shares no float32 with y.
func (c *Context) AddBias(b *metal.Batch, y, bias Mat) {
	dense("y", y, y.Rows, y.Cols)
	dense("bias", bias, 1, y.Cols)
	n := y.Rows * y.Cols
	if n == 0 {
		return
	}
	apart("y", y, "bias", bias)
	g, t := line(n)
	b.Dispatch(c.addBias, g, t, arg(y), arg(bias), metal.Bytes(biasParams{uint32(n), uint32(y.Cols)}))
}

// GELU records y = g(x), entry by entry, GPT-2's activation in its tanh form
// (nn.GELU):
//
//	g(x) = ½·x·(1 + t),   t = tanh(u),   u = s·(x + k·x³),   s = √(2/π),   k = 0.044715
//
// computed in float32 as gelu_u and gelu say, with s and k rounded to
// float32 once. nn.GELU computes in float64 and rounds once, so the two
// differ by roundings: each entry lies within derivation 10's bound of
// nn.GELU's, which carries tanh's error, measured in ulp (TestMath), and one
// rounding an operation through those operations. y may be x itself.
func (c *Context) GELU(b *metal.Batch, y, x Mat) {
	dense("x", x, y.Rows, y.Cols)
	dense("y", y, y.Rows, y.Cols)
	n := y.Rows * y.Cols
	if n == 0 {
		return
	}
	apartOrSame("y", y, "x", x)
	g, t := line(n)
	b.Dispatch(c.gelu, g, t, arg(x), arg(y), metal.Bytes(uint32(n)))
}

// GELUBackward records dx = dy ⊙ g′(x) for GELU's input x, entry by entry
// (nn.GELU's Backward):
//
//	g′(x) = ½·(1 + t) + ½·x·(1 − t)·(1 + t)·s·(1 + 3k·x²)
//
// in float32, within derivation 10's bound of nn.GELU's, as GELU is.
// (1 − t)·(1 + t) is the CPU's 1 − t², whose factors keep their bits where
// t nears ±1. dx may be dy or x itself.
func (c *Context) GELUBackward(b *metal.Batch, dx, dy, x Mat) {
	dense("dy", dy, dx.Rows, dx.Cols)
	dense("x", x, dx.Rows, dx.Cols)
	dense("dx", dx, dx.Rows, dx.Cols)
	n := dx.Rows * dx.Cols
	if n == 0 {
		return
	}
	apartOrSame("dx", dx, "dy", dy)
	apartOrSame("dx", dx, "x", x)
	g, t := line(n)
	b.Dispatch(c.geluBackward, g, t, arg(dy), arg(x), arg(dx), metal.Bytes(uint32(n)))
}

// embedParams is the MSL struct EmbedParams of ops.metal.
type embedParams struct{ N, D, T uint32 }

// Embed records the first line of a pass, E = C[x] + P (gpt.Model's embed):
//
//	e[r][j] = tok[ids[r]][j] + pos[r mod t][j]
//
// for the n ids of windows of t (1×n, uint32s), each a row of tok (V×d), at
// the positions 0 … t−1 of its window, rows of pos (T×d). One float32
// addition an entry, as in tensor.AddInto of the two lookups, so e (n×d) has
// the CPU's bits where no subnormal arises. e shares no float32 with the
// others.
//
// It panics, beside the checks of dense and apart, unless 1 ≤ t ≤ T, n is a
// whole number of windows, and every id is below V: an id past the table
// would read past it (indices).
func (c *Context) Embed(b *metal.Batch, e, ids, tok, pos Mat, t int) {
	n, d := e.Rows, e.Cols
	dense("e", e, n, d)
	dense("tok", tok, tok.Rows, d)
	dense("pos", pos, pos.Rows, d)
	if t < 1 || t > pos.Rows || n%t != 0 {
		panic(fmt.Sprintf("gpu: Embed of %d rows in windows of t = %d, want 1 ≤ t ≤ %d and whole windows", n, t, pos.Rows))
	}
	indices("ids", ids, n, tok.Rows)
	if n*d == 0 {
		return
	}
	apartAll([]named{{"e", e}}, []named{{"ids", ids}, {"tok", tok}, {"pos", pos}})
	g, th := line(n * d)
	b.Dispatch(c.embed, g, th, arg(ids), arg(tok), arg(pos), arg(e), metal.Bytes(embedParams{uint32(n), uint32(d), uint32(t)}))
}

// gatherParams is the MSL struct GatherParams of ops.metal.
type gatherParams struct{ N, D uint32 }

// Gather records dst[k] = src[rows[k]], a copy of the chosen rows of src
// (any×d) into dst (n×d), in the order of rows (1×n, uint32s), which may
// repeat: the rows that LogitsAt sends through the head (gpt.Model's pick).
// A copy of the bits keeps them, subnormals and NaNs included. dst shares no
// float32 with the others, and a row past src panics (indices).
func (c *Context) Gather(b *metal.Batch, dst, src, rows Mat) {
	n, d := dst.Rows, dst.Cols
	dense("dst", dst, n, d)
	dense("src", src, src.Rows, d)
	indices("rows", rows, n, src.Rows)
	if n*d == 0 {
		return
	}
	apart("dst", dst, "src", src)
	apart("dst", dst, "rows", rows)
	g, t := line(n * d)
	b.Dispatch(c.gather, g, t, arg(src), arg(rows), arg(dst), metal.Bytes(gatherParams{uint32(n), uint32(d)}))
}
