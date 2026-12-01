package gpt

import (
	"slices"

	"tolk/internal/nn"
	"tolk/internal/tensor"
)

// Block is the pre-norm transformer block of derivation 6 of tasks/07-gpt.md
// (D4). X, B windows of t rows of d numbers, gives
//
//	U = X + R₁(Attn(LN₁(X)))            (B·t)×d   attention communicates: a row takes from the rows before it
//	Y = U + R₂(Fc₂(φ(Fc₁(LN₂(U)))))     (B·t)×d   the MLP computes: each row alone, d → w → h → d
//
// and, given dY = ∂L/∂Y ((B·t)×d), each skip adds the gradient that came down the
// stream to the one that came back through its branch:
//
//	dU = dY + LN₂.Backward(Fc₁.Backward(φ.Backward(Fc₂.Backward(R₂.Backward(dY)))))
//	dX = dU + LN₁.Backward(Attn.Backward(R₁.Backward(dU)))
//
// R is the dropout of D11, at the end of each branch. The skips are tensor.AddInto, so
// a block leaves its input as it was, and they write into the block's own buffers (D10
// of tasks/08-tinystories.md). LN₁ and LN₂ are LayerNorms, or RMSNorms with
// Config.Norm "rms" (D4 of tasks/11-modern.md). With Config.Pos "rope" Attn
// turns its queries and keys by their positions (D6 there), and with
// Config.KVHeads G its heads share G heads of keys and values (derivation 8
// there). φ is GPT-2's GELU on w = h = 4d units, or with Config.Act "swiglu"
// SwiGLU, which takes the w = 2h columns of Fc₁, a gate and a value for each
// of its h = Config.Hidden() units, to h (D5 there).
type Block struct {
	LN1, LN2 nn.Norm // *nn.LayerNorm or *nn.RMSNorm, by Config.Norm
	Attn     *nn.Attention
	Fc1, Fc2 *nn.Linear  // d → w, h → d: d → 4d → d for GELU, d → 2h → d for SwiGLU
	R1, R2   *nn.Dropout // at Config.Dropout

	act          nn.Activation  // φ: *nn.GELU or *nn.SwiGLU, by Config.Act
	u, y, du, dx *tensor.Tensor // the skips' sums, kept from call to call
}

// NewBlock returns a block of the shape c (D6), drawn from rng in the order of
// the data, σ being the std of the matrices: Attn's Proj from N(0, σ²) and its
// Out at the end of the branch, then Fc₁ from N(0, σ²) and Fc₂ at the end of the
// branch, N(0, σ²/2L), at the widths of c.Act, which SwiGLU keeps (D5 of
// tasks/11-modern.md), and Proj at c.KVHeads's width, d → d + 2·G·d_h
// (derivation 8 there), so that with G heads of keys and values Out and the
// MLP draw other numbers than GPT-2's layout's. Its norms, of the kind
// c.Norm, start at γ = 1 and draw nothing, and so does its activation. With
// c.Pos "rope" its attention turns by an nn.Rotary of its own, which draws
// nothing either (D6 there); a model's blocks share one. With c.BF16 its
// four Linears and its attention's heads read the operands of their products
// in bf16 (D12 there).
//
// Panics with the error of c.Check, if any, before anything is drawn.
func NewBlock(c Config, rng *tensor.RNG) *Block {
	if err := c.Check(); err != nil {
		panic("gpt: NewBlock: " + err.Error())
	}
	return newBlock(c, rng, c.rotary())
}

// newBlock is NewBlock for a c that passes Check, whose attention turns by
// rot, nil for GPT-2's layout: New gives every block of a model the same.
func newBlock(c Config, rng *tensor.RNG, rot *nn.Rotary) *Block {
	std, branch := c.matrixStd(), c.branchStd()
	kvHeads, _ := c.KV()
	b := &Block{
		LN1:  c.newNorm(),
		Attn: nn.NewGroupedAttention(c.D, c.Heads, kvHeads, std, branch, rng),
		LN2:  c.newNorm(),
		Fc1:  nn.NewLinear(c.D, c.Fc1Out(), std, rng),
		Fc2:  nn.NewLinear(c.Hidden(), c.D, branch, rng),
		R1:   nn.NewDropout(c.Dropout),
		R2:   nn.NewDropout(c.Dropout),
		act:  c.newActivation(),
	}
	b.Attn.Rotary = rot
	b.Attn.BF16, b.Attn.Proj.BF16, b.Attn.Out.BF16, b.Fc1.BF16, b.Fc2.BF16 = c.BF16, c.BF16, c.BF16, c.BF16, c.BF16
	return b
}

// Forward returns Y ((B·t)×d) for x ((B·t)×d), B windows of t rows, the block's own
// tensor until the next Forward or Extend. The masks come from drop, R₁'s and then
// R₂'s, and a nil drop means evaluation (D11).
//
// Panics as nn.Attention.Forward does.
func (b *Block) Forward(x *tensor.Tensor, t int, drop *tensor.RNG) *tensor.Tensor {
	return b.rest(x, b.Attn.Forward(b.LN1.Forward(x, true), t), drop) // a GPT's norms ignore the mode
}

// Extend is Forward on r new rows x (r×d) of one sequence, the positions
// n₀ … n₀+r−1 after the n₀ = c.Len() whose keys and values c holds for this
// block's attention (D6 of tasks/09-inference.md): the same layers, with
// Attn.Extend in the place of Attn.Forward, and without masks, since a sample
// is evaluation. It appends the new rows' keys and values to c, and returns Y
// (r×d), the block's own tensor until the next Forward or Extend. Every layer
// but attention works on each row alone, so Extend of a window in chunks gives
// Forward's rows, as Attn.Extend does (derivation 6).
//
// Panics as nn.Attention.Extend does, with c as it was.
func (b *Block) Extend(x *tensor.Tensor, c *nn.KV) *tensor.Tensor {
	return b.rest(x, b.Attn.Extend(b.LN1.Forward(x, true), c), nil)
}

// rest is the block after its attention, a = Attn(LN₁(X)): the two skips and the
// MLP, with the masks of drop,
//
//	U = X + R₁(a)
//	Y = U + R₂(Fc₂(φ(Fc₁(LN₂(U)))))
//
// into the block's buffers.
func (b *Block) rest(x, a *tensor.Tensor, drop *tensor.RNG) *tensor.Tensor {
	b.u = tensor.AddInto(b.u, x, b.R1.Forward(a, drop))
	b.y = tensor.AddInto(b.y, b.u, b.R2.Forward(b.Fc2.Forward(b.act.Forward(b.Fc1.Forward(b.LN2.Forward(b.u, true)))), drop))
	return b.y
}

// Backward takes dy = ∂L/∂Y ((B·t)×d) for the input of the last Forward, adds
// into the gradients of the block's layers, and returns dX ((B·t)×d), the block's
// own tensor until the next Backward. Gradients accumulate.
//
// Panics, in R₂, with nothing added, if no Forward came before, or unless dy has
// the shape of Y. After an Extend it panics in Attn, as nn.Attention.Backward
// does, once the layers after attention have added into their gradients: a
// sample never runs between a pass and its Backward.
func (b *Block) Backward(dy *tensor.Tensor) *tensor.Tensor {
	b.du = tensor.AddInto(b.du, dy, b.LN2.Backward(b.Fc1.Backward(b.act.Backward(b.Fc2.Backward(b.R2.Backward(dy))))))
	b.dx = tensor.AddInto(b.dx, b.du, b.LN1.Backward(b.Attn.Backward(b.R1.Backward(b.du))))
	return b.dx
}

// Params returns the parameters in the order of the data: LN₁'s (its gain, and
// a LayerNorm's bias), Attn's (Proj, Out), LN₂'s, then the weights and biases
// of Fc₁ and Fc₂.
func (b *Block) Params() []*nn.Param {
	return slices.Concat(b.LN1.Params(), b.Attn.Params(), b.LN2.Params(), b.Fc1.Params(), b.Fc2.Params())
}
