// Package mlp is the character language model of Bengio et al. (2003): the n
// characters before a position, each looked up as a learned vector of d
// numbers, put side by side, through a hidden layer of H tanh (or GELU) units
// and a linear layer to V logits. The plan and derivations are in
// tasks/04-mlp.md; the layers are internal/nn's.
//
// Conventions:
//   - A text is a []int of token ids in [0, V). A batch is a list of
//     positions t of the text, and position t predicts ids[t] from its context
//     ids[t−n : t], read from the whole text whatever split t is in (D1).
//   - Losses are mean negative log-likelihoods in nats.
//   - Gradients accumulate, as in internal/nn (D3): LossGrad adds into the
//     Grad of every parameter, and ZeroGrad clears them.
//   - A bad configuration, a position without a full context and an id outside
//     [0, V) are programmer errors and panic.
package mlp

import (
	"fmt"
	"math"
	"slices"

	"llm/internal/nn"
	"llm/internal/tensor"
)

// MaxContext is the longest context of the phase (D1 of tasks/04-mlp.md). New
// accepts contexts of 1 to MaxContext ids, so every position t ≥ MaxContext
// has a full context in every model. The splits drop the positions below it
// (dataset.Positions.From(MaxContext)), and every model of the phase is
// scored on the same characters.
const MaxContext = 16

// Config is the shape of a model (derivation 1): a vocabulary of V ids, a
// context of n = Context ids, embeddings of d = Emb numbers, a hidden layer of
// H = Hidden units, and their activation Act, "tanh" (the main model, D6) or
// "gelu".
type Config struct {
	V, Context, Emb, Hidden int
	Act                     string
}

// Model is the MLP of derivation 1. The B positions of a batch go through
//
//	E = [C[x_{t−n}], …, C[x_{t−1}]]   B×nd   Emb: the n rows of each context side by side
//	A = E·W₁ + b₁                     B×H    Hidden
//	H = tanh(A) or GELU(A)            B×H
//	Z = H·W₂ + b₂                     B×V    Out: the logits
//
// and Backward runs the layers' Backward in reverse order (derivation 5). Each
// layer keeps what its Backward needs (D3); the model keeps nothing of its
// own. Config is a field, not embedded: embedded, m.Hidden would name both the
// number of units and the layer, and Go would pick the layer without a word.
type Model struct {
	Config      Config
	Emb         *nn.Embedding // C: V×d
	Hidden, Out *nn.Linear    // W₁: nd×H and b₁: H; W₂: H×V and b₂: V
	act         activation    // *nn.Tanh or *nn.GELU, by Act
}

// activation is what the model calls of nn.Tanh and nn.GELU, the one layer
// that Config chooses. The other layers are called by name (D3).
type activation interface {
	Forward(x *tensor.Tensor) *tensor.Tensor
	Backward(dy *tensor.Tensor) *tensor.Tensor
}

// New returns a model of the shape cfg, initialized by D5 (derivation 10)
// from rng:
//
//	C  ~ N(0, 1)          drawn first
//	W₁ ~ N(0, 1/(n·d))    drawn second, so that a pre-activation starts with variance about 1
//	b₁ = 0,  W₂ = 0,  b₂ = 0   so every logit is 0, and the first loss is ln V
//
// The draws are tensor.Randn's, so a seed fixes the model.
//
// Panics unless V, Emb and Hidden are ≥ 1, 1 ≤ Context ≤ MaxContext, and Act
// is "tanh" or "gelu".
func New(cfg Config, rng *tensor.RNG) *Model {
	if cfg.V < 1 || cfg.Context < 1 || cfg.Context > MaxContext || cfg.Emb < 1 || cfg.Hidden < 1 {
		panic(fmt.Sprintf("mlp: New: %+v, want V, Emb, Hidden ≥ 1 and 1 ≤ Context ≤ %d", cfg, MaxContext))
	}
	var act activation
	switch cfg.Act {
	case "tanh":
		act = &nn.Tanh{}
	case "gelu":
		act = &nn.GELU{}
	default:
		panic(fmt.Sprintf("mlp: New: activation %q, want \"tanh\" or \"gelu\"", cfg.Act))
	}
	in := cfg.Context * cfg.Emb
	emb := nn.NewEmbedding(cfg.V, cfg.Emb, rng)
	hidden := nn.NewLinear(in, cfg.Hidden, float32(1/math.Sqrt(float64(in))), rng)
	return &Model{Config: cfg, Emb: emb, Hidden: hidden, Out: nn.NewLinear(cfg.Hidden, cfg.V, 0, nil), act: act}
}

// Params returns the five parameters in the order of derivation 1: C, W₁,
// b₁, W₂, b₂. They are the model's own, not copies: an update through them
// changes the model.
func (m *Model) Params() []*nn.Param {
	return []*nn.Param{m.Emb.Table, m.Hidden.W, m.Hidden.B, m.Out.W, m.Out.B}
}

// NumParams returns the number of trained numbers (derivation 1):
//
//	N = V·d + n·d·H + H + H·V + V
func (m *Model) NumParams() int {
	c := m.Config
	return c.V*c.Emb + c.Context*c.Emb*c.Hidden + c.Hidden + c.Hidden*c.V + c.V
}

// ZeroGrad sets the gradient of every parameter to 0 (D3).
func (m *Model) ZeroGrad() {
	for _, p := range m.Params() {
		p.ZeroGrad()
	}
}

// Forward returns the logits Z (B×V) of the B positions pos of the text ids, a
// new tensor: row k comes from the context ids[t−n : t] of t = pos[k]. The
// position after the text, t = len(ids), is allowed: its logits predict the
// next id, as sampling needs (D9). The layers keep what Backward needs, so a
// Backward goes with the last Forward, also one that Loss ran.
//
// Panics unless n ≤ t ≤ len(ids) for every t of pos, or if a context holds an
// id outside [0, V).
func (m *Model) Forward(ids, pos []int) *tensor.Tensor {
	e := m.Emb.Forward(m.contexts(ids, pos), m.Config.Context)
	return m.Out.Forward(m.act.Forward(m.Hidden.Forward(e)))
}

// contexts returns the contexts of the positions pos one after the other, the
// B·n ids that Embedding.Forward takes: ids[t−n : t] for every t of pos.
// Panics unless n ≤ t ≤ len(ids).
func (m *Model) contexts(ids, pos []int) []int {
	n := m.Config.Context
	ctx := make([]int, 0, len(pos)*n)
	for k, t := range pos {
		if t < n || t > len(ids) {
			panic(fmt.Sprintf("mlp: position %d (index %d of the batch) in a text of %d ids, want %d ≤ t ≤ %d",
				t, k, len(ids), n, len(ids)))
		}
		ctx = append(ctx, ids[t-n:t]...)
	}
	return ctx
}

// Backward takes dZ = ∂L/∂Z (B×V) for the last Forward and adds the gradient
// of the loss into the Grad of every parameter, through the layers in reverse
// order (derivation 5):
//
//	Out:        dW₂ += Hᵀ·dZ,  db₂ += 1ᵀ·dZ,  dH = dZ·W₂ᵀ
//	activation: dA = dH ⊙ tanh′(A) or GELU′(A)
//	Hidden:     dW₁ += Eᵀ·dA,  db₁ += 1ᵀ·dA,  dE = dA·W₁ᵀ
//	Emb:        dC += the scatter-add of dE
//
// Panics if no Forward came before, or unless dz is B×V for the B of that
// Forward; both are checked before anything is added.
func (m *Model) Backward(dz *tensor.Tensor) {
	m.Emb.Backward(m.Hidden.Backward(m.act.Backward(m.Out.Backward(dz))))
}

// LossGrad returns the mean cross-entropy of the targets ids[t] of the
// positions pos (derivation 1),
//
//	L = (1/B) Σₖ (LSE(zₖ) − zₖ[ids[tₖ]])
//
// and adds ∂L/∂θ into the Grad of every parameter θ (D3), backpropagating
// dZ = (P − Y)/B from nn.SoftmaxCrossEntropy (derivation 5). Gradients
// accumulate, so a training step calls ZeroGrad first.
//
// Panics as Forward does, if pos is empty, or unless every t < len(ids) and
// ids[t] is in [0, V); the targets are checked before anything is added.
func (m *Model) LossGrad(ids, pos []int) float64 {
	z := m.Forward(ids, pos)
	dz := tensor.New(z.Shape...)
	loss := nn.SoftmaxCrossEntropy(z, targets(ids, pos), nil, dz)
	m.Backward(dz)
	return loss
}

// lossBatch is the number of positions in one forward pass of Loss: the
// hidden layer of the main model then holds 4,096 × 256 floats, 4 MB, where
// the 111,000 positions of Shakespeare's val split at once would take 114 MB.
const lossBatch = 4096

// Loss returns the mean cross-entropy of the targets of pos, as LossGrad does,
// forward only and in batches of lossBatch positions: the batch means are
// combined as Σ (batch size · batch mean) / len(pos), in float64. Every Grad
// is left as it is. The layers keep the last batch, so a Backward after Loss
// would give that batch's gradient: evaluate only after the update (D3).
//
// Panics as LossGrad does.
func (m *Model) Loss(ids, pos []int) float64 {
	if len(pos) == 0 {
		panic("mlp: Loss: no positions, so the mean loss is undefined")
	}
	var sum float64
	for batch := range slices.Chunk(pos, lossBatch) {
		loss := nn.SoftmaxCrossEntropy(m.Forward(ids, batch), targets(ids, batch), nil, nil)
		sum += float64(len(batch)) * loss
	}
	return sum / float64(len(pos))
}

// targets returns ids[t] for every t of pos. Panics unless t < len(ids):
// the position after the text has a context but no target.
func targets(ids, pos []int) []int {
	y := make([]int, len(pos))
	for k, t := range pos {
		if t >= len(ids) {
			panic(fmt.Sprintf("mlp: position %d (index %d of the batch) has no target in a text of %d ids", t, k, len(ids)))
		}
		y[k] = ids[t]
	}
	return y
}
