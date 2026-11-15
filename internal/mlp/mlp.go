// Package mlp is the character language model of Bengio et al. (2003): the n
// characters before a position, each looked up as a learned vector of d
// numbers, put side by side, through L hidden layers of H tanh (or GELU) units,
// each with or without a LayerNorm or a BatchNorm before its activation, with
// or without residual connections between them, and a linear layer to V
// logits; sampling from it, and the traces of its hidden layers, which
// internal/diag measures (Inspect). The plan and derivations are in
// tasks/04-mlp.md, which has one hidden layer, and phase 5's deep model in
// tasks/05-deep.md; the layers are internal/nn's, the optimizers, the schedules
// of the rate and the clipping of the gradient internal/optim's, and the loop
// that trains it internal/trainer's (D9 of tasks/07-gpt.md). The loss of each
// position (Losses) is phase 5b's, tasks/05b-studio.md, and generation one id
// at a time through a sampler (Generate) phase 9's, tasks/09-inference.md.
// Since step 6c of tasks/10-gpt2.md, a batch's losses come from one call of
// nn.CrossEntropy, to the bit of each row's alone.
//
// Conventions:
//   - A text is a []uint16 of token ids in [0, V) (D5 of
//     tasks/08-tinystories.md). A batch is a list of positions t of the text,
//     and position t predicts ids[t] from its context ids[t−n : t], read from
//     the whole text whatever split t is in (D1). The contexts that reach the
//     embedding, and the targets, are ints, copied out of the text.
//   - Losses are negative log-likelihoods in nats: the mean over a batch's
//     positions, or one per position (Losses).
//   - Gradients accumulate, as in internal/nn (D3): LossGrad adds into the
//     Grad of every parameter, and ZeroGrad clears them.
//   - A bad configuration, a position without a full context and an id outside
//     [0, V) are programmer errors and panic.
package mlp

import (
	"fmt"
	"iter"
	"math"
	"slices"

	"llm/internal/dataset"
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
// tasks/04-mlp.md) or "gelu". Norm is the normalization N_l of every hidden
// layer, "none", "layer" (nn.LayerNorm) or "batch" (nn.BatchNorm, which
// trains only on batches of B ≥ 2; D1, D2 and D6 of tasks/05-deep.md),
// required as Act is. Residual adds the skips of derivation 7, R = 1: the
// network is plain without it, R = 0. Gain is the g of the weights W₂ … W_L,
// drawn from N(0, g²/H) (D3 of tasks/05-deep.md); 0 means the activation's
// own gain, nn.TanhGain or nn.GELUGain. Phase 4's model is Layers: 1 and
// Norm: "none", where Residual and Gain change nothing: one layer has no skip,
// and no W₂ … W_L.
type Config struct {
	V, Context, Emb, Hidden, Layers int
	Act, Norm                       string
	Residual                        bool
	Gain                            float64
}

// Check returns an error unless New can build a model of the shape cfg: V from 1
// to dataset.MaxVocab, whose ids a text holds, Emb, Hidden and Layers ≥ 1,
// 1 ≤ Context ≤ MaxContext, Act "tanh" or "gelu", Norm "none", "layer" or
// "batch", and Gain a number from 0 to the largest float32 (D5 of
// tasks/05b-studio.md). It names the first field that
// fails as cmd/mlp's flags do, "context = 17, want 1 to 16", so that a
// program can pass its message on. The depth of Residual and Gain is a
// program's to check: with one layer they change nothing.
func (cfg Config) Check() error {
	switch {
	case cfg.V < 1:
		return fmt.Errorf("V = %d, want ≥ 1", cfg.V)
	case cfg.V > dataset.MaxVocab:
		return fmt.Errorf("V = %d, want at most %d: a text holds its ids as uint16", cfg.V, dataset.MaxVocab)
	case cfg.Context < 1 || cfg.Context > MaxContext:
		return fmt.Errorf("context = %d, want 1 to %d", cfg.Context, MaxContext)
	case cfg.Emb < 1:
		return fmt.Errorf("emb = %d, want ≥ 1", cfg.Emb)
	case cfg.Hidden < 1:
		return fmt.Errorf("hidden = %d, want ≥ 1", cfg.Hidden)
	case cfg.Layers < 1:
		return fmt.Errorf("layers = %d, want ≥ 1", cfg.Layers)
	case cfg.Act != "tanh" && cfg.Act != "gelu":
		return fmt.Errorf("unknown activation %q: want tanh or gelu", cfg.Act)
	case cfg.Norm != "none" && cfg.Norm != "layer" && cfg.Norm != "batch":
		return fmt.Errorf("unknown normalization %q: want none, layer or batch", cfg.Norm)
	case !(cfg.Gain >= 0 && cfg.Gain <= math.MaxFloat32): // NaN is neither
		return fmt.Errorf("gain = %v, want a number from 0 to %g", cfg.Gain, math.MaxFloat32)
	}
	return nil
}

// Model is the deep MLP of derivation 1 of tasks/05-deep.md. The B positions
// of a batch go through
//
//	E       = [C[x_{t−n}], …, C[x_{t−1}]]     B×nd   Emb: the n rows of each context side by side
//	Z₁      = E·W₁ + b₁                       B×H    Hidden[0]
//	h_l     = φ(N_l(Z_l))                     B×H    l = 1 … L; N_l the identity, a LayerNorm or a BatchNorm, φ tanh or GELU
//	Z_{l+1} = R·Z_l + h_l·W_{l+1} + b_{l+1}   B×H    Hidden[l], l = 1 … L − 1; R = 1 if Residual, else 0
//	Z       = h_L·W_out + b_out               B×V    Out: the logits
//
// Every hidden layer normalizes the input of its activation, the last one's
// included, which the head reads (D2). In a residual network Z_l is the
// stream, every branch F_l(Z_l) = h_l·W_{l+1} + b_{l+1} reads it through its
// own norm and adds into it, and the skip is the identity: L − 1 skips, none
// into the first layer, whose input has nd numbers, nor into the head (D2,
// D7). With L = 1 and no norm it is phase 4's model (its derivation 1, where
// W_out is W₂), operation for operation. Backward runs the layers' Backward
// in reverse order. Each layer keeps what its Backward needs (D3 of
// tasks/04-mlp.md); the model keeps nothing of its own but buffers. Config is
// a field, not embedded: embedded, m.Hidden would name both the number of
// units and the layers, and Go would pick the layers without a word.
//
// Every layer keeps its results from one pass to the next, and so does the
// model (D10 of tasks/08-tinystories.md): a training step allocates no tensor
// after its first. The logits that Forward returns are the Out layer's, valid
// until the model's next pass.
type Model struct {
	Config Config
	Emb    *nn.Embedding // C: V×d
	Hidden []*nn.Linear  // W₁: nd×H, then W₂ … W_L: H×H, each with its bias b_l: H
	Out    *nn.Linear    // W_out: H×V and b_out: V
	norms  []norm        // N_l of each hidden layer: identity, or *nn.LayerNorm or *nn.BatchNorm with γ_l and β_l: H, by Norm
	acts   []activation  // φ of each hidden layer: *nn.Tanh or *nn.GELU, by Act

	// The buffers of D10 of tasks/08-tinystories.md, kept from pass to pass.
	ctx, tgt []int          // the contexts and the targets of a batch
	dz       *tensor.Tensor // ∂L/∂Z of LossGrad
	ce       nn.CrossEntropy
}

// activation is what the model calls of nn.Tanh and nn.GELU, the one kind of
// layer that Config chooses, one of them per hidden layer. The other layers
// are called by name (D3 of tasks/04-mlp.md).
type activation interface {
	Forward(x *tensor.Tensor) *tensor.Tensor
	Backward(dy *tensor.Tensor) *tensor.Tensor
}

// norm is what the model calls of a normalization, one per hidden layer
// (D5, D6): the identity, *nn.LayerNorm or *nn.BatchNorm. Forward takes the
// mode, training or evaluation, which only a BatchNorm tells apart. Params are
// its γ and β.
type norm interface {
	Forward(x *tensor.Tensor, train bool) *tensor.Tensor
	Backward(dy *tensor.Tensor) *tensor.Tensor
	Params() []*nn.Param
}

// identity is the norm of Norm: "none", N(Z) = Z: it returns the tensor it is
// given, forward and backward, and has no parameters, so a model without a norm
// performs phase 4's operations and no others.
type identity struct{}

func (identity) Forward(x *tensor.Tensor, _ bool) *tensor.Tensor { return x }
func (identity) Backward(dy *tensor.Tensor) *tensor.Tensor       { return dy }
func (identity) Params() []*nn.Param                             { return nil }

// newNorm returns a new norm of the name, which Check has accepted, for rows
// of h units: a LayerNorm for "layer" and a BatchNorm for "batch", with γ = 1
// and β = 0 (D3), and the identity for "none".
func newNorm(name string, h int) norm {
	switch name {
	case "layer":
		return nn.NewLayerNorm(h)
	case "batch":
		return nn.NewBatchNorm(h)
	}
	return identity{}
}

// newActivation returns a new layer of the activation name, which Check has
// accepted, and its gain (D3 of tasks/05-deep.md): GELU for "gelu", tanh for
// "tanh".
func newActivation(name string) (activation, float64) {
	if name == "gelu" {
		return &nn.GELU{}, nn.GELUGain
	}
	return &nn.Tanh{}, nn.TanhGain
}

// New returns a model of the shape cfg, initialized from rng by D5 of
// tasks/04-mlp.md and D3 of tasks/05-deep.md (derivation 2 there):
//
//	C   ~ N(0, 1)          drawn first
//	W₁  ~ N(0, 1/(n·d))    drawn second: it reads embeddings, of second moment 1, so its gain is 1
//	W_l ~ N(0, g²/H)       drawn next, l = 2 … L, in order: g = 1/√E[φ(u)²] keeps a unit variance
//	every b_l = 0,  W_out = 0,  b_out = 0   so every logit is 0, and the first loss is ln V at any depth
//	every γ_l = 1,  β_l = 0                 drawn from nothing; a BatchNorm's running mean 0 and variance 1
//
// with g the activation's gain, or cfg.Gain if it is above 0, and the same
// rule for the branches of a residual network (D3, D7). The draws are
// tensor.Randn's, so a seed fixes the model, whatever its norm and its skips;
// with Layers: 1 they are phase 4's, number for number.
//
// Panics with the error of cfg.Check, if any, before anything is drawn.
func New(cfg Config, rng *tensor.RNG) *Model {
	if err := cfg.Check(); err != nil {
		panic("mlp: New: " + err.Error())
	}
	// One norm and one activation per layer, since each keeps what its
	// Backward needs.
	norms, acts := make([]norm, cfg.Layers), make([]activation, cfg.Layers)
	var gain float64
	for l := range acts {
		norms[l] = newNorm(cfg.Norm, cfg.Hidden)
		acts[l], gain = newActivation(cfg.Act)
	}
	if cfg.Gain > 0 {
		gain = cfg.Gain
	}
	m := &Model{Config: cfg, Emb: nn.NewEmbedding(cfg.V, cfg.Emb, rng), norms: norms, acts: acts}
	in := cfg.Context * cfg.Emb
	m.Hidden = []*nn.Linear{nn.NewLinear(in, cfg.Hidden, float32(1/math.Sqrt(float64(in))), rng)}
	for range cfg.Layers - 1 {
		m.Hidden = append(m.Hidden, nn.NewLinear(cfg.Hidden, cfg.Hidden, float32(gain/math.Sqrt(float64(cfg.Hidden))), rng))
	}
	m.Out = nn.NewLinear(cfg.Hidden, cfg.V, 0, nil)
	return m
}

// Params returns the parameters in the order of derivation 1: C, then W_l and
// b_l layer by layer, each followed by γ_l and β_l if the layer has a norm,
// then W_out and b_out; with L = 1 and no norm, phase 4's five.
// They are the model's own, not copies: an update through them changes the
// model.
func (m *Model) Params() []*nn.Param {
	ps := []*nn.Param{m.Emb.Table}
	for l, layer := range m.Hidden {
		ps = append(ps, layer.Params()...)
		ps = append(ps, m.norms[l].Params()...)
	}
	return append(ps, m.Out.Params()...)
}

// Running returns the running averages of every BatchNorm (D6 of
// tasks/05-deep.md): the mean μ̄ and then the variance σ̄² of each layer that
// has one, in order, H numbers each; nil without BatchNorm. They are the
// model's state that is not a parameter: LossGrad moves them and Loss reads
// them, so a checkpoint saves them with the weights (D12 of
// tasks/08-tinystories.md). They are the model's own slices, so writing into
// them changes the model.
func (m *Model) Running() [][]float64 {
	var r [][]float64
	for _, n := range m.norms {
		if bn, ok := n.(*nn.BatchNorm); ok {
			r = append(r, bn.Mean, bn.Var)
		}
	}
	return r
}

// NumParams returns the number of trained numbers (derivation 1):
//
//	N = V·d + (n·d·H + H) + (L − 1)·(H² + H) + (H·V + V) + 2H·L
//
// with the last term, γ_l and β_l of every layer, only with a norm.
func (m *Model) NumParams() int {
	c := m.Config
	n := c.V*c.Emb + (c.Context*c.Emb*c.Hidden + c.Hidden) + (c.Layers-1)*(c.Hidden*c.Hidden+c.Hidden) + (c.Hidden*c.V + c.V)
	if c.Norm != "none" {
		n += 2 * c.Hidden * c.Layers
	}
	return n
}

// ZeroGrad sets the gradient of every parameter to 0 (D3).
func (m *Model) ZeroGrad() {
	for _, p := range m.Params() {
		p.ZeroGrad()
	}
}

// Forward returns the logits Z (B×V) of the B positions pos of the text ids,
// the model's own tensor until its next pass: row k comes from the context
// ids[t−n : t] of t = pos[k]. The
// position after the text, t = len(ids), is allowed: its logits predict the
// next id, as sampling needs (D9). The layers keep what Backward needs, so a
// Backward goes with the last Forward, also one that Loss ran. It runs the
// norms in training mode, as LossGrad does: a BatchNorm normalizes with the
// statistics of the batch, and moves its running averages. Loss and Sample
// evaluate (D6 of tasks/05-deep.md).
//
// Panics unless n ≤ t ≤ len(ids) for every t of pos, if a context holds an id
// outside [0, V), or with BatchNorm if pos holds a single position, whose
// batch has no variance (D6).
func (m *Model) Forward(ids []uint16, pos []int) *tensor.Tensor {
	return m.forward(ids, pos, true, nil)
}

// forward is Forward in the mode train, and when trace is not nil, one Trace
// per hidden layer, it also puts the input of every norm and the input and
// the output of every activation into it.
func (m *Model) forward(ids []uint16, pos []int, train bool, trace []Trace) *tensor.Tensor {
	h := m.Emb.Forward(m.contexts(ids, pos), m.Config.Context)
	var z *tensor.Tensor // Z_l
	for l, layer := range m.Hidden {
		f := layer.Forward(h) // Z₁, or the branch's h_l·W_{l+1} + b_{l+1}
		if m.Config.Residual && l > 0 {
			addInto(f, z) // the skip: Z_{l+1} = Z_l + F_l(Z_l)
		}
		z = f
		in := m.norms[l].Forward(z, train)
		h = m.acts[l].Forward(in)
		if trace != nil {
			trace[l].Z, trace[l].In, trace[l].Out = z, in, h
		}
	}
	return m.Out.Forward(h)
}

// addInto adds x into y, entry by entry, in place: the skip of a residual
// network (D7), forward and backward. y is the result of a layer's Forward or
// Backward, of x's shape, which nothing reads before the layer's next call
// but the model.
func addInto(y, x *tensor.Tensor) {
	for i, v := range x.Data {
		y.Data[i] += v
	}
}

// contexts returns the contexts of the positions pos one after the other, the
// B·n ids that Embedding.Forward takes: ids[t−n : t] for every t of pos, as ints
// in the model's buffer until its next pass. Panics unless n ≤ t ≤ len(ids).
func (m *Model) contexts(ids []uint16, pos []int) []int {
	n := m.Config.Context
	ctx := m.ctx[:0]
	for k, t := range pos {
		if t < n || t > len(ids) {
			panic(fmt.Sprintf("mlp: position %d (index %d of the batch) in a text of %d ids, want %d ≤ t ≤ %d",
				t, k, len(ids), n, len(ids)))
		}
		ctx = dataset.AppendInts(ctx, ids[t-n:t])
	}
	m.ctx = ctx
	return ctx
}

// Backward takes dZ = ∂L/∂Z (B×V) for the last Forward and adds the gradient
// of the loss into the Grad of every parameter, through the layers in reverse
// order (derivation 5 of tasks/04-mlp.md, layer by layer):
//
//	Out:         dW_out += h_Lᵀ·dZ,  db_out += 1ᵀ·dZ,  dh_L = dZ·W_outᵀ
//	then for l = L … 1:
//	  φ:         dN_l = dh_l ⊙ φ′(N_l(Z_l))
//	  N_l:       dZ_l = dN_l, or the norm's backward (derivations 5 and 6 of tasks/05-deep.md), adding dγ_l and dβ_l
//	  skip:      dZ_l += dZ_{l+1}, if Residual and l < L (derivation 7)
//	  Hidden:    dW_l += h_{l−1}ᵀ·dZ_l,  db_l += 1ᵀ·dZ_l,  dh_{l−1} = dZ_l·W_lᵀ   (h₀ = E)
//	Emb:         dC += the scatter-add of dh₀ = dE
//
// In a residual network the gradient reaches Z_l twice, through its own
// branch and through the identity from Z_{l+1}, and the sum is what flows
// into W_l, the branch below that wrote into the stream.
//
// Panics if no Forward came before, or unless dz is B×V for the B of that
// Forward; both are checked before anything is added.
func (m *Model) Backward(dz *tensor.Tensor) { m.backward(dz, nil) }

// backward is Backward, and when trace is not nil, one Trace per hidden
// layer, it also puts the gradient that reaches every activation's output
// into it.
func (m *Model) backward(dz *tensor.Tensor, trace []Trace) {
	dh := m.Out.Backward(dz)
	var up *tensor.Tensor // dZ_{l+1}, the stream's gradient from above
	for l := len(m.Hidden) - 1; l >= 0; l-- {
		if trace != nil {
			trace[l].Grad = dh
		}
		d := m.norms[l].Backward(m.acts[l].Backward(dh))
		if m.Config.Residual && up != nil {
			addInto(d, up)
		}
		up = d
		dh = m.Hidden[l].Backward(d)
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
func (m *Model) LossGrad(ids []uint16, pos []int) float64 { return m.lossGrad(ids, pos, nil) }

// lossGrad is LossGrad, and when trace is not nil it fills it, through
// forward and backward.
func (m *Model) lossGrad(ids []uint16, pos []int, trace []Trace) float64 {
	z := m.forward(ids, pos, true, trace)
	m.dz = tensor.Reuse(m.dz, z.Shape...) // every entry written by the loss
	loss := m.ce.Loss(z, m.targets(ids, pos), nil, m.dz)
	m.backward(m.dz, trace)
	return loss
}

// Trace is what Inspect sees of one hidden layer l (D4 of tasks/05-deep.md),
// for the B positions of its batch, each B×H:
//
//	Z    = Z_l          the input of the norm: the stream of a residual network (derivation 7)
//	In   = N_l(Z_l)     the input of the activation, Z_l itself without a norm
//	Out  = h_l = φ(In)  its output
//	Grad = ∂L/∂h_l      the gradient of the batch's mean loss at that output
//
// Inspect's are copies, the caller's own: the next pass of the model writes
// into the tensors of this one (D10 of tasks/08-tinystories.md). Without a
// norm, In is Z itself, one copy.
type Trace struct{ Z, In, Out, Grad *tensor.Tensor }

// Inspect returns the loss of the positions pos and the Trace of every hidden
// layer, from the first up (D4): what each norm took in, what each activation
// took in and gave out, and the gradient that came back to it. It sets every
// Grad to 0 first and leaves the gradient of this batch in it, as LossGrad
// would leave it, so that the gradient of every weight can be read too.
// Inside a training run it would replace the gradient of a step, so it is
// called between runs: a run of 100 steps is the start of a longer run with
// the same seeds (D4).
// With BatchNorm it moves the running averages, as LossGrad does: an
// inspection is a training step without the update (D6).
//
// Panics as LossGrad does.
func (m *Model) Inspect(ids []uint16, pos []int) (loss float64, layers []Trace) {
	layers = make([]Trace, len(m.Hidden))
	m.ZeroGrad()
	loss = m.lossGrad(ids, pos, layers)
	for l, tr := range layers {
		c := Trace{Z: tensor.CopyInto(nil, tr.Z), Out: tensor.CopyInto(nil, tr.Out), Grad: tensor.CopyInto(nil, tr.Grad)}
		c.In = c.Z // Z itself without a norm
		if tr.In != tr.Z {
			c.In = tensor.CopyInto(nil, tr.In)
		}
		layers[l] = c
	}
	return loss, layers
}

// lossBatch is the number of positions in one forward pass of Loss: the
// hidden layer of the main model then holds 4,096 × 256 floats, 4 MB, where
// the 111,000 positions of Shakespeare's val split at once would take 114 MB.
const lossBatch = 4096

// Loss returns the mean cross-entropy of the targets of pos, as LossGrad does,
// forward only, in evaluation mode, and in batches of lossBatch positions:
// the batch means are combined as Σ (batch size · batch mean) / len(pos), in
// float64. A BatchNorm normalizes with its running averages and leaves them
// as they are, so the loss of a position does not depend on the batch it is
// in (D6). Every Grad is left as it is. The layers keep the last batch, so a
// Backward after Loss would give that batch's gradient, or panic in a
// BatchNorm, which keeps nothing in evaluation: evaluate only after the
// update (D3).
//
// Panics as LossGrad does.
func (m *Model) Loss(ids []uint16, pos []int) float64 {
	if len(pos) == 0 {
		panic("mlp: Loss: no positions, so the mean loss is undefined")
	}
	var sum float64
	for batch := range slices.Chunk(pos, lossBatch) {
		loss := m.ce.Loss(m.forward(ids, batch, false, nil), m.targets(ids, batch), nil, nil)
		sum += float64(len(batch)) * loss
	}
	return sum / float64(len(pos))
}

// Losses returns the loss of every position of pos, in order: the
// cross-entropy of its target, the surprise of the model at it (D18 of
// tasks/05b-studio.md),
//
//	ℓ_t = −ln p(ids[t] | ids[t−n : t]) = LSE(Z_t) − Z_t,ids[t]   (nats)
//
// whose mean Loss returns. It runs forward as Loss does, in evaluation mode
// and in batches of lossBatch positions, and each ℓ_t is
// nn.SoftmaxCrossEntropy of its row alone, to the bit, though a batch's rows
// go through the model's nn.CrossEntropy in one call.
//
// Contract:
//   - a position's loss does not depend on the others of pos: it is the same
//     to the bit alone, as MatMul's sums do not depend on the rows beside
//     them and evaluation normalizes each row by itself
//   - the mean of the losses is Loss, up to the order of the sums
//   - finite logits give a finite ℓ_t ≥ 0; logits that are not finite, as a
//     model that diverged may give, give NaN or +Inf, without a panic
//   - no positions give none
//   - like Loss, it leaves every Grad and a BatchNorm's running averages as
//     they are, and the layers keep the last batch (D3)
//
// Panics as Loss does, for a position outside n ≤ t < len(ids) or an id
// outside [0, V).
func (m *Model) Losses(ids []uint16, pos []int) []float64 {
	losses := make([]float64, 0, len(pos))
	for batch := range slices.Chunk(pos, lossBatch) {
		losses = m.ce.AppendLosses(losses, m.forward(ids, batch, false, nil), m.targets(ids, batch))
	}
	return losses
}

// Sample continues the text prompt by n ids drawn from the model by s (D9, and
// D3 of tasks/09-inference.md), and returns them without the prompt: the first
// n ids of Generate. Each id is drawn by s from the logits of the c = Context
// ids before it in evaluation mode, and then joins them (n here is the length
// of the sample, not of the context):
//
//	x_t ~ s(Z(x_{t−c}, …, x_{t−1})),   t = len(prompt), …, len(prompt) + n − 1
//
// A nil s is plain sampling, softmax(Z): s.Draw is then nn.Draw of
// nn.Softmax, to the bit, so a nil s draws phase 4's ids. The context starts as
// the last Context ids of prompt. Padding a shorter prompt is the caller's: D9
// pads with the id of "\n", which only the tokenizer knows.
//
// Contract:
//   - only the last Context ids of prompt matter
//   - the same model, prompt, seed, n and setting give the same sample; the
//     draws consume n values of rng.Float64, one per id, at every setting
//   - n = 0 gives an empty sample
//   - like Loss, it runs Forward, so the layers keep its last context (D3)
//
// Panics unless len(prompt) ≥ Context and n ≥ 0, or if s fails Check, before
// anything is drawn; as Forward does for an id outside [0, V); or as s.Draw
// does if the logits of a context are NaN or +Inf, as a model that diverged
// (Point.Diverged) may give: they have no distribution to draw from.
func (m *Model) Sample(rng *tensor.RNG, prompt []uint16, n int, s *nn.Sampler) []uint16 {
	if len(prompt) < m.Config.Context || n < 0 {
		panic(fmt.Sprintf("mlp: Sample: a prompt of %d ids and n = %d, want at least Context = %d ids and n ≥ 0",
			len(prompt), n, m.Config.Context))
	}
	if err := s.Check(); err != nil {
		panic("mlp: Sample: " + err.Error())
	}
	return nn.Take(m.Generate(rng, prompt, s), n)
}

// Generate continues the text prompt by ids drawn from the model by s, one at
// a time, for as long as the caller ranges (D3 of tasks/09-inference.md), as
// Sample describes them. A pass of the MLP is one row per id already, so
// nothing is cached: the context is the last Context ids, which slide by one
// at each id. Each range of the sequence starts again after prompt, drawing
// from rng where it stands. It draws through one nn.Plain for a nil s, so that
// a plain sample does not allocate the sampler's scratch at every id.
//
// Contract:
//   - prompt is copied when Generate is called, so the caller may change it
//   - each id yielded has consumed one value of rng.Float64, and the range
//     draws none after the id at which the caller stops
//   - while a range runs, it holds the layers' buffers: a pass of any kind, or
//     a change to the weights, in between two ids makes the rest of the
//     sample undefined
//
// Panics unless len(prompt) ≥ Context, or if s fails Check, when it is
// called; and in the range as Sample does.
func (m *Model) Generate(rng *tensor.RNG, prompt []uint16, s *nn.Sampler) iter.Seq[uint16] {
	ctx := m.Config.Context
	if len(prompt) < ctx {
		panic(fmt.Sprintf("mlp: Generate: a prompt of %d ids, want at least Context = %d", len(prompt), ctx))
	}
	if err := s.Check(); err != nil {
		panic("mlp: Generate: " + err.Error())
	}
	if s == nil {
		s = nn.Plain()
	}
	start := slices.Clone(prompt[len(prompt)-ctx:])
	return func(yield func(uint16) bool) {
		context := slices.Clone(start)
		for {
			z := m.forward(context, []int{ctx}, false, nil) // the position after the context, which has no target
			id := uint16(s.Draw(z.Data, rng.Float64()))     // an id below V ≤ dataset.MaxVocab
			if !yield(id) {
				return
			}
			copy(context, context[1:])
			context[ctx-1] = id
		}
	}
}

// targets returns ids[t] for every t of pos, as ints in the model's buffer until
// its next pass. Panics unless t < len(ids): the position after the text has a
// context but no target.
func (m *Model) targets(ids []uint16, pos []int) []int {
	y := m.tgt[:0]
	for k, t := range pos {
		if t >= len(ids) {
			panic(fmt.Sprintf("mlp: position %d (index %d of the batch) has no target in a text of %d ids", t, k, len(ids)))
		}
		y = append(y, int(ids[t]))
	}
	m.tgt = y
	return y
}
