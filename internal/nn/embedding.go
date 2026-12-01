package nn

import (
	"fmt"
	"math"

	"tolk/internal/tensor"
)

// Embedding is the lookup table of derivation 3 of tasks/04-mlp.md: a V×d
// table C whose row v is the vector of id v. A batch of B contexts of n ids
// each, given as B·n ids with context r at ids[r·n : (r+1)·n], becomes the
// B×(n·d) matrix E that holds the n vectors of each context side by side:
//
//	E[r, q·d + j] = C[ids[r·n+q], j]
//
// Given dE = ∂L/∂E, each block of dE is added into the row of C it was read
// from, a scatter-add:
//
//	dC[v, j] = Σ_{(r,q): ids[r·n+q] = v} dE[r, q·d + j]
//
// Block q of E is X_q·C, with X_q (B×V) the one-hot matrix of the ids at
// position q of every context, so dC = Σ_q X_qᵀ·dE_q: the lookup is the
// product without its zeros (phase 3, derivation 7). The ids are not
// differentiable, so Backward returns nothing. Forward keeps the ids for
// Backward (D3). The lookup runs in blocks of ids, and the scatter-add in
// blocks of the table's columns, each entry getting its blocks in the order of
// the ids: on every core for a large batch, to the same bits (D8 and D9 of
// tasks/08-tinystories.md).
type Embedding struct {
	Table *Param
	ids   []int          // the ids of the last Forward
	n     int            // its context length; 0 before the first Forward
	out   *tensor.Tensor // the result of Forward, kept from call to call (D10 of tasks/08-tinystories.md)
}

// NewEmbedding returns a table of v rows of d numbers drawn from N(0, 1)
// with rng (D5).
//
// Panics as NewEmbeddingStd does.
func NewEmbedding(v, d int, rng *tensor.RNG) *Embedding {
	return NewEmbeddingStd(v, d, 1, rng)
}

// NewEmbeddingStd returns a table of v rows of d numbers drawn from N(0, std²)
// with rng: NewEmbedding's draws, scaled by std (D6 of tasks/07-gpt.md).
//
// Panics unless v ≥ 1, d ≥ 1 and std is finite and above 0: a table of zeros
// is an embedding with every row the same.
func NewEmbeddingStd(v, d int, std float32, rng *tensor.RNG) *Embedding {
	if v < 1 || d < 1 || !(std > 0 && std <= math.MaxFloat32) {
		panic(fmt.Sprintf("nn: NewEmbeddingStd: v = %d, d = %d, std = %v; want v, d ≥ 1 and a finite std above 0", v, d, std))
	}
	return &Embedding{Table: NewParam(tensor.Randn(rng, v, d).Scale(std))}
}

// Forward returns E (B×(n·d)) for the B·n ids of B contexts of n ids, the
// layer's own tensor until the next Forward. Row by row, E is the rows of C for
// the ids in order, so its data is the B·n looked-up rows one after the other.
// It keeps ids, not a copy, for Backward: ids must not change until then.
//
// Panics unless n ≥ 1, len(ids) is a multiple of n and every id is in [0, V).
func (e *Embedding) Forward(ids []int, n int) *tensor.Tensor {
	v, d := e.Table.W.Shape[0], e.Table.W.Shape[1]
	if n < 1 || len(ids)%n != 0 {
		panic(fmt.Sprintf("nn: Embedding.Forward: %d ids in contexts of n = %d, want n ≥ 1 and a multiple of n", len(ids), n))
	}
	for k, id := range ids {
		if id < 0 || id >= v {
			panic(fmt.Sprintf("nn: Embedding.Forward: id %d at index %d is outside [0, %d)", id, k, v))
		}
	}
	e.out = tensor.Reuse(e.out, len(ids)/n, n*d)
	out := e.out
	byRows(len(ids), d, func(lo, hi int) {
		for k, id := range ids[lo:hi] {
			copy(out.Data[(lo+k)*d:(lo+k+1)*d], e.Table.W.Data[id*d:(id+1)*d])
		}
	})
	e.ids, e.n = ids, n
	return out
}

// Backward takes dy = ∂L/∂E (B×(n·d)) for the ids of the last Forward and adds
// block q of row r into row ids[r·n+q] of Table.Grad. The adds run in float32,
// straight into Table.Grad, in the order of the ids: an id that occurs m times
// gets m blocks, and rows of ids that did not occur are left as they were.
// Gradients accumulate (D3). A view is read through Contiguous.
//
// Panics if no Forward came before, or unless dy is B×(n·d) for the B and n of
// that Forward; both are checked before anything is added.
func (e *Embedding) Backward(dy *tensor.Tensor) {
	if e.n == 0 {
		panic("nn: Embedding.Backward: no Forward before it")
	}
	d := e.Table.W.Shape[1]
	if b := len(e.ids) / e.n; len(dy.Shape) != 2 || dy.Shape[0] != b || dy.Shape[1] != e.n*d {
		panic(fmt.Sprintf("nn: Embedding.Backward: dy has shape %v, want %d×%d", dy.Shape, b, e.n*d))
	}
	g := dy.Contiguous().Data
	byCols(len(e.ids), d, func(lo, hi int) {
		for k, id := range e.ids {
			row := e.Table.Grad.Data[id*d+lo : id*d+hi]
			for j, x := range g[k*d+lo : k*d+hi] {
				row[j] += x
			}
		}
	})
}
