// Package mlp is the character language model of Bengio et al. (2003): the n
// characters before a position, each looked up as a learned vector of d
// numbers, put side by side, through L hidden layers of H tanh (or GELU) units
// and a linear layer to V logits; its training on minibatches, sampling from
// it, and the traces of its hidden layers, which internal/diag measures
// (Inspect). The plan and derivations are in tasks/04-mlp.md, which has one
// hidden layer, and phase 5's deep model in tasks/05-deep.md; the layers are
// internal/nn's, the optimizers and the schedules of the rate internal/optim's.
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

// Config is the shape of a model (derivation 1 of tasks/04-mlp.md and of
// tasks/05-deep.md): a vocabulary of V ids, a context of n = Context ids,
// embeddings of d = Emb numbers, L = Layers hidden layers of H = Hidden units
// each, and their activation Act, "tanh" (the main model, D6 of
// tasks/04-mlp.md) or "gelu". Gain is the g of the weights W₂ … W_L, drawn
// from N(0, g²/H) (D3 of tasks/05-deep.md); 0 means the activation's own
// gain, nn.TanhGain or nn.GELUGain. Phase 4's model is Layers: 1, where Gain
// changes nothing.
type Config struct {
	V, Context, Emb, Hidden, Layers int
	Act                             string
	Gain                            float64
}

// Model is the deep MLP of derivation 1 of tasks/05-deep.md, a plain network.
// The B positions of a batch go through
//
//	E       = [C[x_{t−n}], …, C[x_{t−1}]]   B×nd   Emb: the n rows of each context side by side
//	Z₁      = E·W₁ + b₁                     B×H    Hidden[0]
//	h_l     = φ(Z_l)                        B×H    l = 1 … L; φ is tanh or GELU
//	Z_{l+1} = h_l·W_{l+1} + b_{l+1}         B×H    Hidden[l], l = 1 … L − 1
//	Z       = h_L·W_out + b_out             B×V    Out: the logits
//
// With L = 1 it is phase 4's model (its derivation 1, where W_out is W₂),
// operation for operation. Backward runs the layers' Backward in reverse
// order. Each layer keeps what its Backward needs (D3 of tasks/04-mlp.md);
// the model keeps nothing of its own. Config is a field, not embedded:
// embedded, m.Hidden would name both the number of units and the layers, and
// Go would pick the layers without a word.
type Model struct {
	Config Config
	Emb    *nn.Embedding // C: V×d
	Hidden []*nn.Linear  // W₁: nd×H, then W₂ … W_L: H×H, each with its bias b_l: H
	Out    *nn.Linear    // W_out: H×V and b_out: V
	acts   []activation  // φ of each hidden layer: *nn.Tanh or *nn.GELU, by Act
}

// activation is what the model calls of nn.Tanh and nn.GELU, the one kind of
// layer that Config chooses, one of them per hidden layer. The other layers
// are called by name (D3 of tasks/04-mlp.md).
type activation interface {
	Forward(x *tensor.Tensor) *tensor.Tensor
	Backward(dy *tensor.Tensor) *tensor.Tensor
}

// newActivation returns a new layer of the activation name and its gain
// (D3 of tasks/05-deep.md). Panics unless name is "tanh" or "gelu".
func newActivation(name string) (activation, float64) {
	switch name {
	case "tanh":
		return &nn.Tanh{}, nn.TanhGain
	case "gelu":
		return &nn.GELU{}, nn.GELUGain
	}
	panic(fmt.Sprintf("mlp: New: activation %q, want \"tanh\" or \"gelu\"", name))
}

// New returns a model of the shape cfg, initialized from rng by D5 of
// tasks/04-mlp.md and D3 of tasks/05-deep.md (derivation 2 there):
//
//	C   ~ N(0, 1)          drawn first
//	W₁  ~ N(0, 1/(n·d))    drawn second: it reads embeddings, of second moment 1, so its gain is 1
//	W_l ~ N(0, g²/H)       drawn next, l = 2 … L, in order: g = 1/√E[φ(u)²] keeps a unit variance
//	every b_l = 0,  W_out = 0,  b_out = 0   so every logit is 0, and the first loss is ln V at any depth
//
// with g the activation's gain, or cfg.Gain if it is above 0. The draws are
// tensor.Randn's, so a seed fixes the model; with Layers: 1 they are phase
// 4's, number for number.
//
// Panics unless V, Emb, Hidden and Layers are ≥ 1, 1 ≤ Context ≤ MaxContext,
// Act is "tanh" or "gelu", and Gain is finite and ≥ 0; all of it is checked
// before anything is drawn.
func New(cfg Config, rng *tensor.RNG) *Model {
	if cfg.V < 1 || cfg.Context < 1 || cfg.Context > MaxContext || cfg.Emb < 1 || cfg.Hidden < 1 || cfg.Layers < 1 {
		panic(fmt.Sprintf("mlp: New: %+v, want V, Emb, Hidden, Layers ≥ 1 and 1 ≤ Context ≤ %d", cfg, MaxContext))
	}
	if !(cfg.Gain >= 0 && cfg.Gain <= math.MaxFloat32) { // NaN is neither
		panic(fmt.Sprintf("mlp: New: gain %v, want a finite number ≥ 0", cfg.Gain))
	}
	// One activation per layer, since each keeps its last output for its
	// Backward; the first call also checks Act, before anything is drawn.
	acts := make([]activation, cfg.Layers)
	var gain float64
	for l := range acts {
		acts[l], gain = newActivation(cfg.Act)
	}
	if cfg.Gain > 0 {
		gain = cfg.Gain
	}
	m := &Model{Config: cfg, Emb: nn.NewEmbedding(cfg.V, cfg.Emb, rng), acts: acts}
	in := cfg.Context * cfg.Emb
	m.Hidden = []*nn.Linear{nn.NewLinear(in, cfg.Hidden, float32(1/math.Sqrt(float64(in))), rng)}
	for range cfg.Layers - 1 {
		m.Hidden = append(m.Hidden, nn.NewLinear(cfg.Hidden, cfg.Hidden, float32(gain/math.Sqrt(float64(cfg.Hidden))), rng))
	}
	m.Out = nn.NewLinear(cfg.Hidden, cfg.V, 0, nil)
	return m
}

// Params returns the parameters in the order of derivation 1: C, then W_l and
// b_l layer by layer, then W_out and b_out; with L = 1, phase 4's five. They
// are the model's own, not copies: an update through them changes the model.
func (m *Model) Params() []*nn.Param {
	ps := []*nn.Param{m.Emb.Table}
	for _, layer := range m.Hidden {
		ps = append(ps, layer.W, layer.B)
	}
	return append(ps, m.Out.W, m.Out.B)
}

// NumParams returns the number of trained numbers (derivation 1):
//
//	N = V·d + (n·d·H + H) + (L − 1)·(H² + H) + (H·V + V)
func (m *Model) NumParams() int {
	c := m.Config
	return c.V*c.Emb + (c.Context*c.Emb*c.Hidden + c.Hidden) + (c.Layers-1)*(c.Hidden*c.Hidden+c.Hidden) + (c.Hidden*c.V + c.V)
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
func (m *Model) Forward(ids, pos []int) *tensor.Tensor { return m.forward(ids, pos, nil) }

// forward is Forward, and when trace is not nil, one Trace per hidden layer,
// it also puts the input and the output of every activation into it.
func (m *Model) forward(ids, pos []int, trace []Trace) *tensor.Tensor {
	h := m.Emb.Forward(m.contexts(ids, pos), m.Config.Context)
	for l, layer := range m.Hidden {
		z := layer.Forward(h)
		h = m.acts[l].Forward(z)
		if trace != nil {
			trace[l].In, trace[l].Out = z, h
		}
	}
	return m.Out.Forward(h)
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
// order (derivation 5 of tasks/04-mlp.md, layer by layer):
//
//	Out:         dW_out += h_Lᵀ·dZ,  db_out += 1ᵀ·dZ,  dh_L = dZ·W_outᵀ
//	then for l = L … 1:
//	  φ:         dZ_l = dh_l ⊙ φ′(Z_l)
//	  Hidden:    dW_l += h_{l−1}ᵀ·dZ_l,  db_l += 1ᵀ·dZ_l,  dh_{l−1} = dZ_l·W_lᵀ   (h₀ = E)
//	Emb:         dC += the scatter-add of dh₀ = dE
//
// Panics if no Forward came before, or unless dz is B×V for the B of that
// Forward; both are checked before anything is added.
func (m *Model) Backward(dz *tensor.Tensor) { m.backward(dz, nil) }

// backward is Backward, and when trace is not nil, one Trace per hidden
// layer, it also puts the gradient that reaches every activation's output
// into it.
func (m *Model) backward(dz *tensor.Tensor, trace []Trace) {
	dh := m.Out.Backward(dz)
	for l := len(m.Hidden) - 1; l >= 0; l-- {
		if trace != nil {
			trace[l].Grad = dh
		}
		dh = m.Hidden[l].Backward(m.acts[l].Backward(dh))
	}
	m.Emb.Backward(dh)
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
func (m *Model) LossGrad(ids, pos []int) float64 { return m.lossGrad(ids, pos, nil) }

// lossGrad is LossGrad, and when trace is not nil it fills it, through
// forward and backward.
func (m *Model) lossGrad(ids, pos []int, trace []Trace) float64 {
	z := m.forward(ids, pos, trace)
	dz := tensor.New(z.Shape...)
	loss := nn.SoftmaxCrossEntropy(z, targets(ids, pos), nil, dz)
	m.backward(dz, trace)
	return loss
}

// Trace is what Inspect sees of one hidden layer l (D4 of tasks/05-deep.md),
// for the B positions of its batch, each B×H:
//
//	In   = Z_l          the input of the activation
//	Out  = h_l = φ(In)  its output
//	Grad = ∂L/∂h_l      the gradient of the batch's mean loss at that output
//
// They are the tensors of the pass, not copies; nothing changes them
// afterwards, since every pass makes new ones.
type Trace struct{ In, Out, Grad *tensor.Tensor }

// Inspect returns the loss of the positions pos and the Trace of every hidden
// layer, from the first up (D4): what each activation took in and gave out,
// and the gradient that came back to it. It sets every Grad to 0 first and
// leaves the gradient of this batch in it, as LossGrad would leave it, so
// that the gradient of every weight can be read too. Inside a training run
// it would replace the gradient of a step, so it is called between runs: a
// run of 100 steps is the start of a longer run with the same seeds (D4).
//
// Panics as LossGrad does.
func (m *Model) Inspect(ids, pos []int) (loss float64, layers []Trace) {
	layers = make([]Trace, len(m.Hidden))
	m.ZeroGrad()
	return m.lossGrad(ids, pos, layers), layers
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

// Sample continues the text prompt by n ids drawn from the model (D9), and
// returns them without the prompt. Each id is drawn by nn.Draw from the
// softmax, computed in float64 (nn.Softmax), of the logits of the c = Context
// ids before it, and then joins them (n here is the length of the sample,
// not of the context):
//
//	x_t ~ softmax(Z(x_{t−c}, …, x_{t−1})),   t = len(prompt), …, len(prompt) + n − 1
//
// The context starts as the last Context ids of prompt. Padding a shorter
// prompt is the caller's: D9 pads with the id of "\n", which only the
// tokenizer knows.
//
// Contract:
//   - only the last Context ids of prompt matter
//   - the same model, prompt, seed and n give the same sample; the draws
//     consume n values of rng.Float64, one per id
//   - n = 0 gives an empty sample
//   - like Loss, it runs Forward, so the layers keep its last context (D3)
//
// Panics unless len(prompt) ≥ Context and n ≥ 0, as Forward does for an id
// outside [0, V), or if the logits of a context are NaN or +Inf, as a model
// that diverged (Point.Diverged) may give: their softmax has no positive
// probability to draw.
func (m *Model) Sample(rng *tensor.RNG, prompt []int, n int) []int {
	ctx := m.Config.Context
	if len(prompt) < ctx || n < 0 {
		panic(fmt.Sprintf("mlp: Sample: a prompt of %d ids and n = %d, want at least Context = %d ids and n ≥ 0",
			len(prompt), n, ctx))
	}
	text := append(make([]int, 0, ctx+n), prompt[len(prompt)-ctx:]...)
	for range n {
		p := nn.Softmax(m.Forward(text, []int{len(text)}))
		text = append(text, nn.Draw(p.Data, rng.Float64()))
	}
	return text[ctx:]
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
