package gpt

import (
	"slices"

	"llm/internal/nn"
	"llm/internal/tensor"
)

// Block is the pre-norm transformer block of derivation 6 of tasks/07-gpt.md
// (D4). X, B windows of t rows of d numbers, gives
//
//	U = X + Attn(LN₁(X))            (B·t)×d   attention communicates: a row takes from the rows before it
//	Y = U + Fc₂(GELU(Fc₁(LN₂(U))))  (B·t)×d   the MLP computes: each row alone, d → 4d → d
//
// and, given dY = ∂L/∂Y ((B·t)×d), each skip adds the gradient that came down the
// stream to the one that came back through its branch:
//
//	dU = dY + LN₂.Backward(Fc₁.Backward(GELU.Backward(Fc₂.Backward(dY))))
//	dX = dU + LN₁.Backward(Attn.Backward(dU))
//
// The skips are tensor.Add, so a block leaves its input as it was.
type Block struct {
	LN1, LN2 *nn.LayerNorm
	Attn     *nn.Attention
	Fc1, Fc2 *nn.Linear // d → 4d, 4d → d

	act nn.GELU
}

// NewBlock returns a block of the shape c (D6), drawn from rng in the order of
// the data, σ being the std of the matrices: Attn's Proj from N(0, σ²) and its
// Out at the end of the branch, then Fc₁ from N(0, σ²) and Fc₂ at the end of the
// branch, N(0, σ²/2L).
//
// Panics with the error of c.Check, if any, before anything is drawn.
func NewBlock(c Config, rng *tensor.RNG) *Block {
	if err := c.Check(); err != nil {
		panic("gpt: NewBlock: " + err.Error())
	}
	std, branch := c.matrixStd(), c.branchStd()
	return &Block{
		LN1:  nn.NewLayerNorm(c.D),
		Attn: nn.NewAttention(c.D, c.Heads, std, branch, rng),
		LN2:  nn.NewLayerNorm(c.D),
		Fc1:  nn.NewLinear(c.D, 4*c.D, std, rng),
		Fc2:  nn.NewLinear(4*c.D, c.D, branch, rng),
	}
}

// Forward returns Y ((B·t)×d) for x ((B·t)×d), B windows of t rows, a new tensor.
//
// Panics as nn.Attention.Forward does.
func (b *Block) Forward(x *tensor.Tensor, t int) *tensor.Tensor {
	u := tensor.Add(x, b.Attn.Forward(b.LN1.Forward(x, true), t)) // LayerNorm ignores the mode
	return tensor.Add(u, b.Fc2.Forward(b.act.Forward(b.Fc1.Forward(b.LN2.Forward(u, true)))))
}

// Backward takes dy = ∂L/∂Y ((B·t)×d) for the input of the last Forward, adds
// into the gradients of the block's layers, and returns dX ((B·t)×d), a new
// tensor. Gradients accumulate.
//
// Panics, in Fc₂, with nothing added, if no Forward came before, or unless dy
// has the shape of Y.
func (b *Block) Backward(dy *tensor.Tensor) *tensor.Tensor {
	du := tensor.Add(dy, b.LN2.Backward(b.Fc1.Backward(b.act.Backward(b.Fc2.Backward(dy)))))
	return tensor.Add(du, b.LN1.Backward(b.Attn.Backward(du)))
}

// Params returns the parameters in the order of the data: LN₁'s, Attn's (Proj,
// Out), LN₂'s, then the weights and biases of Fc₁ and Fc₂.
func (b *Block) Params() []*nn.Param {
	return slices.Concat(b.LN1.Params(), b.Attn.Params(), b.LN2.Params(),
		[]*nn.Param{b.Fc1.W, b.Fc1.B, b.Fc2.W, b.Fc2.B})
}
