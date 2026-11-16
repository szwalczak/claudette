package gpu

import (
	"fmt"
	"math"
	"slices"
	"time"

	"llm/internal/gpt"
	"llm/internal/metal"
	"llm/internal/nn"
	"llm/internal/tensor"
)

// Model is a gpt.Model on the GPU (D7, D8 of tasks/10b-gpu.md). NewModel
// moves the model's parameters into two buffers of the device, one for the
// weights and one for the gradients, and points each W.Data and Grad.Data at
// its place in them. So the GPU's passes read the very numbers of the CPU's
// model, which keeps computing on them as before, to the bit: AdamW,
// clipping, checkpoints and sampling need no copy and no sync (D8).
//
// Step 6 gives the passes of an evaluation: Forward, LogitsAt, and the losses
// of LossAt, LossesAt and Loss, which score the rows of the batches of
// gpt.Config.Batches, as the CPU's model does. Step 7 gives the pass of
// training, LossGrad, which adds the gradient into the gradients' buffer,
// with ZeroGrad and Params: so the model is a trainer.Model. Each pass:
//   - checks first, by pointer, that every parameter still lies in the
//     buffers, and panics otherwise (D8): code that replaced a W.Data would
//     leave the GPU on numbers that the CPU no longer reads;
//   - checks its arguments as gpt.Model does, before the GPU sees them;
//   - records every kernel into one batch, which it ends and waits for (D9).
//
// The matrices of a pass lie in one buffer, the arena, which grows to the
// largest pass, as the CPU's layers keep theirs (layout). In evaluation the
// blocks share one set of them, since no backward pass reads them
// (derivation 9); in training each block keeps its own. The tensors that a
// pass returns lie in the arena, the model's own until its next pass, as
// gpt.Model's are.
//
// Each kernel is within its contract of the CPU op it replaces (step 5), so
// the model's outputs and gradients lie within derivation 6's noise floor of
// the CPU's, and two runs give the same bits. A window's rows read that
// window alone, and row i reads rows ≤ i, to the bit (causality, derivation
// 5). A Model is used from one goroutine at a time, as the CPU's is.
type Model struct {
	ctx            *Context
	m              *gpt.Model
	offs           []int         // the offset of each of m.Params() in both buffers, in float32s, and the total last
	weights, grads *metal.Buffer // every W and every Grad, in the order of m.Params()

	tok, pos, head Mat     // C (V×d), P (T×d), and H (V×d): C itself unless untied
	alpha          float32 // attention's α = 1/√d_h, as nn.Attention rounds it
	blocks         []block
	lnf            norm // LN_f

	arena grown     // the matrices of a pass (layout)
	batch gpt.Batch // the batch of an evaluation (gpt.Config.Batches)
	keys  []uint32  // the position of each row of a training pass, the keys of dP's scatter

	// A profile's (step 8): what each pass records, by metal.Batch.Only, nil
	// for all; and what the last pass took.
	only func(name string, groups [3]int) bool
	last passTime
}

// passTime is what a pass took, which a profile reads (step 8): the CPU's
// time to record its batch, from Begin, and End's, which commits the batch
// and waits for it; and the GPU's time within End, by its clock.
type passTime struct{ record, end, gpu time.Duration }

// linear is an nn.Linear's parameters as matrices of the weights' buffer:
// W (in×out) and b (1×out).
type linear struct{ w, b Mat }

// norm is an nn.LayerNorm's: γ and β (1×d).
type norm struct{ g, b Mat }

// block is a gpt.Block's.
type block struct {
	ln1, ln2            norm
	proj, out, fc1, fc2 linear
}

// NewModel moves the parameters of m into two buffers of c's device, the
// weights and the gradients, each value copied once, and returns the model
// that runs m on the GPU over them (D8). Afterwards m computes exactly as
// before, since its numbers are the same.
//
// It returns an error, and moves nothing:
//   - for a dropout above 0: the GPU runs without dropout (D7);
//   - for parameters too many for one buffer of the device (MaxBuffer).
//
// The model holds the device's buffers until Release. A second NewModel of m
// moves the parameters again, into buffers of its own, and the first model's
// passes then panic (D8).
func NewModel(c *Context, m *gpt.Model) (*Model, error) {
	if p := m.Config.Dropout; p > 0 {
		return nil, fmt.Errorf("gpu: a dropout of %v: the GPU runs without dropout (D7 of tasks/10b-gpu.md)", p)
	}
	ps := m.Params()
	offs := make([]int, len(ps)+1)
	for i, p := range ps {
		offs[i+1] = offs[i] + len(p.W.Data)
	}
	total := offs[len(ps)]
	if limit := c.dev.MaxBuffer(); 4*total > limit {
		return nil, fmt.Errorf("gpu: %d parameters, more than a buffer of the device holds (%d bytes)", total, limit)
	}
	g := &Model{ctx: c, m: m, offs: offs, alpha: float32(1 / math.Sqrt(float64(m.Config.D/m.Config.Heads))),
		weights: c.dev.NewBuffer(4 * total), grads: c.dev.NewBuffer(4 * total)}
	w, gr := g.weights.Floats(), g.grads.Floats()
	at := make(map[*nn.Param]int, len(ps))
	for i, p := range ps {
		o, n := offs[i], offs[i+1]-offs[i]
		copy(w[o:o+n], p.W.Data)
		copy(gr[o:o+n], p.Grad.Data)
		p.W.Data, p.Grad.Data = w[o:o+n:o+n], gr[o:o+n:o+n] // capped, as a tensor that owns its Data is (tensor.Reuse)
		at[p] = o
	}
	d := m.Config.D
	mat := func(p *nn.Param, rows, cols int) Mat { return Dense(g.weights, at[p], rows, cols) }
	lin := func(l *nn.Linear) linear {
		in, out := l.W.W.Shape[0], l.W.W.Shape[1]
		return linear{mat(l.W, in, out), mat(l.B, 1, out)}
	}
	ln := func(l *nn.LayerNorm) norm { return norm{mat(l.Gain, 1, d), mat(l.Bias, 1, d)} }
	g.tok, g.pos = mat(m.Tok.Table, m.Config.V, d), mat(m.Pos.Table, m.Config.T, d)
	g.head = mat(m.Head, m.Config.V, d)
	for _, b := range m.Blocks {
		g.blocks = append(g.blocks, block{ln1: ln(b.LN1), ln2: ln(b.LN2),
			proj: lin(b.Attn.Proj), out: lin(b.Attn.Out), fc1: lin(b.Fc1), fc2: lin(b.Fc2)})
	}
	g.lnf = ln(m.Norm)
	return g, nil
}

// Shape returns the shape of the model, the gpt.Model's Config.
func (g *Model) Shape() gpt.Config { return g.m.Config }

// Device returns where the model runs, as a report names it: "Apple M3's
// GPU".
func (g *Model) Device() string { return g.ctx.dev.Name() + "'s GPU" }

// Params returns the parameters of the gpt.Model, m.Params(), whose W.Data
// and Grad.Data lie in the GPU's buffers (D8): AdamW and the clipped norm
// read and update them there, on the CPU, between passes, and the next pass
// reads what they wrote (derivation 3).
func (g *Model) Params() []*nn.Param { return g.m.Params() }

// ZeroGrad sets the gradient of every parameter to 0: the gradients' buffer,
// cleared by the CPU between passes. It panics as a pass does (check), so a
// Grad.Data replaced since NewModel is not left with what it held.
func (g *Model) ZeroGrad() {
	g.check()
	clear(g.grads.Floats())
}

// Release gives up the model's buffers of the device. The memory of the
// weights and gradients stays the gpt.Model's, which keeps computing on it
// on the CPU (D4: Release drops only Metal's object). A pass after Release
// panics, and so does a second Release.
func (g *Model) Release() {
	if g.weights == nil {
		panic("gpu: Release of a released model")
	}
	g.weights.Release()
	g.grads.Release()
	g.weights, g.grads = nil, nil
	g.arena.release()
}

// Forward returns the logits Z ((B·t)×V) of the B windows of t ids in ids,
// gpt.Model.Forward on the GPU, within derivation 6's floor of the CPU's: a
// tensor over the model's buffer, its own until its next pass.
//
// Panics as gpt.Model.Forward does: unless 1 ≤ t ≤ T, ids holds B ≥ 1
// windows of t, and every id is in [0, V).
func (g *Model) Forward(ids []uint16, t int) *tensor.Tensor {
	g.windows("Forward", ids, t)
	a := g.eval(ids, t, len(ids))
	g.run(func(b *metal.Batch) { g.ctx.MatMul(b, a.z, g.stream(b, a, t), false, g.head, true, 1, 0) })
	return a.logits()
}

// LogitsAt returns the given rows of Forward(ids, t), a len(rows)×V tensor,
// the model's own until its next pass, as gpt.Model.LogitsAt gives them:
// every row of the windows goes through the blocks, and only the given rows
// through the head. Row k is Forward's row rows[k], to the bit. rows may
// repeat, come in any order, or be empty.
//
// Panics as Forward does, or unless every row is in [0, len(ids)).
func (g *Model) LogitsAt(ids []uint16, t int, rows []int) *tensor.Tensor {
	g.windows("LogitsAt", ids, t)
	below("LogitsAt", "row", rows, len(ids))
	a := g.eval(ids, t, len(rows))
	g.run(func(b *metal.Batch) { g.rows(b, a, t, rows, nil) })
	return a.logits()
}

// LossAt returns the mean cross-entropy of the positions pos, each scored
// once at the stride s, as gpt.Model.LossAt does: the mean of LossesAt,
// summed in float64 in the order of pos. It lies within derivation 6's floor
// of the CPU's, taken over the rows' losses.
//
// Panics as gpt.Model.LossAt does: unless pos is not empty, ascending and
// within [1, len(ids)), and 1 ≤ s ≤ T, or for an id outside [0, V).
func (g *Model) LossAt(ids []uint16, pos []int, s int) float64 {
	if len(pos) == 0 {
		panic("gpu: LossAt: no positions, so the mean loss is undefined")
	}
	return mean(g.LossesAt(ids, pos, s))
}

// LossesAt returns the loss of every position of pos, in order, as
// gpt.Model.LossesAt scores them at the stride s: the windows of each batch
// of gpt.Config.Batches forward, the rows they score through the head, and
// each row's loss by the cross-entropy kernel, in float32 (step 5). No
// positions give none. Panics as LossAt does, but for an empty pos.
func (g *Model) LossesAt(ids []uint16, pos []int, s int) []float64 {
	losses := make([]float64, 0, len(pos))
	for b := range g.m.Config.Batches(&g.batch, ids, pos, s) {
		for _, l := range g.losses(b) {
			losses = append(losses, float64(l))
		}
	}
	return losses
}

// Loss returns the loss of the log, LossAt at the stride of gpt.Model.Loss,
// Config.LogStride. Panics as LossAt does.
func (g *Model) Loss(ids []uint16, pos []int) float64 {
	return g.LossAt(ids, pos, g.m.Config.LogStride())
}

// LossGrad returns the mean cross-entropy over every row of the windows of T
// ids that end at ends, as gpt.Model.LossGrad does (D7 of tasks/07-gpt.md),
// and adds its gradient into the Grad of every parameter, in the gradients'
// buffer: gpt.Model.LossGrad on the GPU (D7, D8), with the forward pass, the
// loss and the backward pass in one batch (D9). Each row's loss is the
// cross-entropy kernel's, in float32, and their mean is summed in float64,
// as LossAt's. So the loss lies within derivation 6's floor of the CPU's,
// taken over the rows' losses, and each gradient within its own, taken over
// its entries. Gradients accumulate, so a training step calls ZeroGrad
// first. Two calls on the same numbers give the same bits.
//
// Panics as gpt.Model.LossGrad does, all of it before the GPU sees the batch:
// if ends is empty, unless T ≤ e < len(ids) for every end e, and unless every
// id of the windows and of their targets is in [0, V). A model whose numbers
// are not finite gives a loss that is not finite, without a panic, which is
// what stops trainer.Run.
func (g *Model) LossGrad(ids []uint16, ends []int) float64 { return g.lossGrad(ids, ends, true) }

// lossGrad is LossGrad, and without the backward pass unless grad: the loss
// alone, which a gradient check reads, as gpt's lossOf does on the CPU. It
// lays out an evaluation's pass then, whose blocks share their matrices.
func (g *Model) lossGrad(ids []uint16, ends []int, grad bool) float64 {
	c := g.m.Config
	if len(ends) == 0 {
		panic("gpu: LossGrad: no windows, so the mean loss is undefined")
	}
	for k, e := range ends {
		if e < c.T || e >= len(ids) {
			panic(fmt.Sprintf("gpu: LossGrad: window end %d (index %d of the batch) in a text of %d ids, want %d ≤ e < %d", e, k, len(ids), c.T, len(ids)))
		}
		for i, id := range ids[e-c.T : e+1] {
			if int(id) >= c.V {
				panic(fmt.Sprintf("gpu: LossGrad: id %d at %d, in the window that ends at %d, want one in [0, V = %d)", id, e-c.T+i, e, c.V))
			}
		}
	}
	n := len(ends) * c.T
	a := g.pass(n, c.T, n, grad)
	inputs, targets := a.ids.uint32s(), a.targets.uint32s()
	for k, e := range ends {
		for i := range c.T {
			inputs[k*c.T+i], targets[k*c.T+i] = uint32(ids[e-c.T+i]), uint32(ids[e-c.T+i+1])
		}
	}
	if grad {
		g.order(a, n, c.T)
	}
	g.run(func(b *metal.Batch) {
		g.ctx.MatMul(b, a.z, g.stream(b, a, c.T), false, g.head, true, 1, 0)
		if !grad {
			g.ctx.CrossEntropy(b, a.loss, a.z, a.targets)
			return
		}
		g.ctx.CrossEntropyGrad(b, a.loss, a.z, a.z, a.targets, a.coef)
		g.backward(b, a, c.T)
	})
	return mean(a.loss.floats())
}

// order writes what the backward pass of the training pass a, of n rows in
// windows of t, reads beside its ids: each row's coefficient in the mean
// loss, 1/n rounded to float32 (CrossEntropyGrad), and the orders of the
// scatters of dC and dP (SortRows), by the rows' ids and by their positions.
func (g *Model) order(a acts, n, t int) {
	coef := a.coef.floats()
	for k := range coef {
		coef[k] = float32(1 / float64(n))
	}
	SortRows(a.orderC.uint32s(), a.ids.uint32s(), g.m.Config.V)
	g.keys = g.keys[:0]
	for r := range n {
		g.keys = append(g.keys, uint32(r%t))
	}
	SortRows(a.orderP.uint32s(), g.keys, t)
}

// losses runs the windows of the batch b forward and returns the loss of
// each row it scores, in the order of its rows, a view of the model's buffer
// until its next pass. Panics for a window or a target outside [0, V).
func (g *Model) losses(b *gpt.Batch) []float32 {
	g.windows("evaluation", b.IDs, b.T)
	below("evaluation", "target", b.Targets, g.m.Config.V)
	a := g.eval(b.IDs, b.T, len(b.Rows))
	g.run(func(bt *metal.Batch) { g.rows(bt, a, b.T, b.Rows, b.Targets) })
	return a.loss.floats()
}

// mean is the mean of xs, summed in float64 in order.
func mean[F float32 | float64](xs []F) float64 {
	var sum float64
	for _, x := range xs {
		sum += float64(x)
	}
	return sum / float64(len(xs))
}

// run records a pass into one batch by record, and runs it (D9), keeping
// what it took in g.last. A failed batch, which no kernel of the package
// makes, panics with Metal's error. If record panics, the batch still ends,
// running what it recorded, so that the goroutine's thread and pool are left
// as Begin found them. Under a profile's g.only the batch records only the
// dispatches it keeps (metal.Batch.Only).
func (g *Model) run(record func(b *metal.Batch)) {
	start := time.Now()
	b := g.ctx.dev.Begin()
	b.Only(g.only)
	ended := false
	defer func() {
		if !ended {
			b.End()
		}
	}()
	record(b)
	ended = true
	recorded := time.Now()
	gpu, err := b.End()
	if err != nil {
		panic("gpu: a pass of the model failed: " + err.Error())
	}
	g.last = passTime{record: recorded.Sub(start), end: time.Since(recorded), gpu: gpu}
}

// check panics after Release, and unless every parameter of the gpt.Model
// still lies where NewModel put it (D8): as many parameters as it moved,
// whose W.Data and Grad.Data are the slices of the two buffers at their
// offsets, of the lengths it moved. A slice cut short, or nil, fails as one
// moved elsewhere does. A parameter replaced by one over the same slices
// passes, since the GPU reads the numbers the CPU does, which is all D8 asks.
func (g *Model) check() {
	if g.weights == nil {
		panic("gpu: a pass of the model after its Release")
	}
	w, gr := g.weights.Floats(), g.grads.Floats()
	ps := g.m.Params()
	if moved := len(g.offs) - 1; len(ps) != moved {
		panic(fmt.Sprintf("gpu: parameter count %d, and %d when NewModel moved them (D8)", len(ps), moved))
	}
	for i, p := range ps {
		o, n := g.offs[i], g.offs[i+1]-g.offs[i]
		if len(p.W.Data) != n || len(p.Grad.Data) != n ||
			&p.W.Data[0] != &w[o] || &p.Grad.Data[0] != &gr[o] {
			panic(fmt.Sprintf("gpu: parameter %d of the model no longer lies in the GPU's buffers: replaced, or its W.Data or Grad.Data (D8)", i))
		}
	}
}

// windows panics, naming the caller what, unless ids holds B ≥ 1 windows of
// 1 ≤ t ≤ T ids, each in [0, V), as gpt.Model's passes do.
func (g *Model) windows(what string, ids []uint16, t int) {
	c := g.m.Config
	if t < 1 || t > c.T || len(ids) == 0 || len(ids)%t != 0 {
		panic(fmt.Sprintf("gpu: %s: %d ids in windows of t = %d, want B ≥ 1 windows and 1 ≤ t ≤ %d", what, len(ids), t, c.T))
	}
	for k, id := range ids {
		if int(id) >= c.V {
			panic(fmt.Sprintf("gpu: %s: id %d at %d, want one in [0, V = %d)", what, id, k, c.V))
		}
	}
}

// below panics, naming the caller and the kind of index, unless every index
// of xs is in [0, limit).
func below(what, kind string, xs []int, limit int) {
	for k, x := range xs {
		if x < 0 || x >= limit {
			panic(fmt.Sprintf("gpu: %s: %s %d at index %d, want one in [0, %d)", what, kind, x, k, limit))
		}
	}
}

// stream records the pass of the windows of t ids in a.ids through the
// embedding, the blocks and LN_f (gpt.Model's stream, derivation 1 of
// tasks/07-gpt.md), and returns Y (n×d), in a.yf. Every block reads and
// writes the stream x in place, through the matrices of its layer:
//
//	y₁ = LN₁(x);  qkv = y₁·W + b;  S = α·Q·Kᵀ;  P = softmax(S);  O = P·V
//	x = x + (O·W + b)
//	y₂ = LN₂(x);  h = y₂·W + b;  f = GELU(h);  x = x + (f·W + b)
//
// with Q, K and V read in place from qkv by window and head, and O written in
// place into o (split), and α = 1/√d_h as nn.Attention rounds it. A branch's
// output goes into a.branch before the stream adds it.
func (g *Model) stream(b *metal.Batch, a acts, t int) Mat {
	c, ctx := g.m.Config, g.ctx
	ctx.Embed(b, a.x, a.ids, g.tok, g.pos, t)
	for i, w := range g.blocks {
		l := a.layers[i]
		q, k, v, s, o := split(l.qkv, l.s, l.o, t, c.Heads)
		ctx.LayerNorm(b, l.y1, l.xhat1, l.r1, a.x, w.ln1.g, w.ln1.b)
		g.linear(b, l.qkv, l.y1, w.proj)
		ctx.MatMul(b, s, q, false, k, true, g.alpha, 0)
		ctx.Softmax(b, l.s)
		ctx.MatMul(b, o, s, false, v, false, 1, 0)
		g.linear(b, a.branch, l.o, w.out)
		ctx.Add(b, a.x, a.x, a.branch)
		ctx.LayerNorm(b, l.y2, l.xhat2, l.r2, a.x, w.ln2.g, w.ln2.b)
		g.linear(b, l.h, l.y2, w.fc1)
		ctx.GELU(b, l.f, l.h)
		g.linear(b, a.branch, l.f, w.fc2)
		ctx.Add(b, a.x, a.x, a.branch)
	}
	ctx.LayerNorm(b, a.yf, a.xhatf, a.rf, a.x, g.lnf.g, g.lnf.b)
	return a.yf
}

// backward records the backward pass of the training pass a, of windows of
// t, from dZ, which CrossEntropyGrad has written in a.z's place, into the
// gradients' buffer: gpt.Model's backward (derivations 6 and 7 of
// tasks/07-gpt.md), each layer as the CPU's,
//
//	dH += dZᵀ·Y;  dY = dZ·H;  dX = LN_f′(dY)
//	each block, from the last: dU = dX + LN₂′(Fc₁′(GELU′(Fc₂′(dX))));  dX = dU + LN₁′(Attn′(dU))
//	dC += the scatter of dE = dX over the ids;  dP += its scatter over the positions
//
// A Linear's dW += Xᵀ·dY is a product into its gradient at β = 1, recorded
// before its dX = dY·Wᵀ, which may then take X's place: the gradients of
// LN₁'s and LN₂'s outputs, of GELU's and of Fc₁'s, and dO go into the
// matrices of the activations they come from, which nothing after them reads.
// Attention's four products and its softmax run by window and head (split,
// derivation 7). The tied head's dH goes into C's gradient before the
// scatter, as on the CPU.
//
// Every column sum, of the biases' gradients and of dγ and dβ, waits to the
// end, in one dispatch (SumColumns): the matrices they read are their
// blocks' own, which nothing after writes, and their gradients are read by
// nothing in the pass. The products, the sums and the scatters give the
// CPU's bits on the same inputs (derivation 8); LayerNorm's, GELU's and the
// softmax's gradients lie within derivation 10's bounds of the CPU's.
func (g *Model) backward(b *metal.Batch, a acts, t int) {
	c, ctx := g.m.Config, g.ctx
	dxs := []Mat{a.de} // the stream's gradient below each block, and above the last: dE, then each layer's dy
	for _, l := range a.layers {
		dxs = append(dxs, l.dy)
	}
	ctx.MatMul(b, g.grad(g.head), a.z, true, a.yf, false, 1, 1)
	ctx.MatMul(b, a.dyf, a.z, false, g.head, false, 1, 0)
	ctx.layerNormDx(b, dxs[len(g.blocks)], a.dyf, a.xhatf, a.rf, g.lnf.g)
	sums := []Sum{{Dst: g.grad(g.lnf.g), X: a.dyf, Y: a.xhatf}, {Dst: g.grad(g.lnf.b), X: a.dyf}}
	for i, w := range slices.Backward(g.blocks) {
		l, dx := a.layers[i], dxs[i]
		// The MLP's branch, from the block's dY in l.dy: Fc₂, GELU, Fc₁, LN₂.
		ctx.MatMul(b, g.grad(w.fc2.w), l.f, true, l.dy, false, 1, 1)
		ctx.MatMul(b, l.f, l.dy, false, w.fc2.w, true, 1, 0)
		ctx.GELUBackward(b, l.h, l.f, l.h)
		ctx.MatMul(b, g.grad(w.fc1.w), l.y2, true, l.h, false, 1, 1)
		ctx.MatMul(b, l.y2, l.h, false, w.fc1.w, true, 1, 0)
		ctx.layerNormDx(b, l.du, l.y2, l.xhat2, l.r2, w.ln2.g)
		ctx.Add(b, l.du, l.dy, l.du)
		// Attention's branch, from dU: Out, the heads, Proj, LN₁.
		ctx.MatMul(b, g.grad(w.out.w), l.o, true, l.du, false, 1, 1)
		ctx.MatMul(b, l.o, l.du, false, w.out.w, true, 1, 0)
		q, k, v, p, do := split(l.qkv, l.s, l.o, t, c.Heads)
		dq, dk, dv, da, _ := split(l.dqkv, a.da, l.o, t, c.Heads)
		ctx.MatMul(b, dv, p, true, do, false, 1, 0)
		ctx.MatMul(b, da, do, false, v, true, 1, 0)
		ctx.SoftmaxBackward(b, a.da, l.s)
		ctx.MatMul(b, dq, da, false, k, false, g.alpha, 0)
		ctx.MatMul(b, dk, da, true, q, false, g.alpha, 0)
		ctx.MatMul(b, g.grad(w.proj.w), l.y1, true, l.dqkv, false, 1, 1)
		ctx.MatMul(b, l.y1, l.dqkv, false, w.proj.w, true, 1, 0)
		ctx.layerNormDx(b, dx, l.y1, l.xhat1, l.r1, w.ln1.g)
		ctx.Add(b, dx, l.du, dx)
		sums = append(sums,
			Sum{Dst: g.grad(w.proj.b), X: l.dqkv}, Sum{Dst: g.grad(w.out.b), X: l.du},
			Sum{Dst: g.grad(w.fc1.b), X: l.h}, Sum{Dst: g.grad(w.fc2.b), X: l.dy},
			Sum{Dst: g.grad(w.ln1.g), X: l.y1, Y: l.xhat1}, Sum{Dst: g.grad(w.ln1.b), X: l.y1},
			Sum{Dst: g.grad(w.ln2.g), X: l.y2, Y: l.xhat2}, Sum{Dst: g.grad(w.ln2.b), X: l.y2})
	}
	ctx.ScatterAdd(b, g.grad(g.tok), a.de, a.orderC)
	ctx.ScatterAdd(b, g.grad(g.pos), a.de, a.orderP)
	ctx.SumColumns(b, sums...)
}

// grad is the matrix of the gradient of m, a parameter's matrix in the
// weights' buffer: the same place in the gradients' (D8).
func (g *Model) grad(m Mat) Mat {
	m.Buf = g.grads
	return m
}

// split returns attention's matrices by window and head (derivation 7),
// each n/t windows × heads matrices read in place: Q, K and V, t×d_h, the
// columns of each head in qkv (n×3d) from 0, d and 2d; S, t×t, those of s
// ((n·heads)×t), one after another; and O, t×d_h, the columns of each head
// in o (n×d). The backward pass reads dQ, dK, dV, dA and dO by the same
// views of its matrices.
func split(qkv, s, o Mat, t, heads int) (q, k, v, sv, ov Mat) {
	n, d := o.Rows, o.Cols
	windows, dh := n/t, d/heads
	q = Mat{Buf: qkv.Buf, Off: qkv.Off, Rows: t, Cols: dh, LD: 3 * d, N1: windows, S1: t * 3 * d, N2: heads, S2: dh}
	k, v = q, q
	k.Off, v.Off = q.Off+d, q.Off+2*d
	sv = Mat{Buf: s.Buf, Off: s.Off, Rows: t, Cols: t, LD: t, N1: windows, S1: heads * t * t, N2: heads, S2: t * t}
	ov = Mat{Buf: o.Buf, Off: o.Off, Rows: t, Cols: dh, LD: d, N1: windows, S1: t * d, N2: heads, S2: dh}
	return q, k, v, sv, ov
}

// linear records y = x·W + b, nn.Linear's Forward, whose bits MatMul and
// AddBias give (step 5).
func (g *Model) linear(b *metal.Batch, y, x Mat, l linear) {
	g.ctx.MatMul(b, y, x, false, l.w, false, 1, 0)
	g.ctx.AddBias(b, y, l.b)
}

// rows records the pass of the windows of t ids in a.ids, and the given
// rows of Y through the head into a.z (k×V), and, if targets is not nil,
// each row's loss into a.loss (1×k). The rows and targets go into the
// model's buffers here, before the kernels that read them are recorded.
func (g *Model) rows(b *metal.Batch, a acts, t int, rows, targets []int) {
	put(a.rows, rows)
	y := g.stream(b, a, t)
	g.ctx.Gather(b, a.picked, y, a.rows)
	g.ctx.MatMul(b, a.z, a.picked, false, g.head, true, 1, 0)
	if targets != nil {
		put(a.targets, targets)
		g.ctx.CrossEntropy(b, a.loss, a.z, a.targets)
	}
}

// put writes the indices xs, each in [0, 2³²), as the uint32s of the 1×n
// matrix m.
func put(m Mat, xs []int) {
	u := m.uint32s()
	for i, x := range xs {
		u[i] = uint32(x)
	}
}

// floats is the float32s of the dense m, a view of its buffer.
func (m Mat) floats() []float32 { return m.Buf.Floats()[m.Off : m.Off+m.Rows*m.Cols] }

// uint32s is the uint32s of the dense m, over the same memory as floats.
func (m Mat) uint32s() []uint32 { return m.Buf.Uint32s()[m.Off : m.Off+m.Rows*m.Cols] }

// acts are the matrices of a pass of n rows in windows of t, k of them
// through the head, in the model's arena (layout). ids, rows, targets and
// the orders hold uint32s.
type acts struct {
	ids                 Mat     // 1×n: the windows' ids
	x, branch           Mat     // n×d: the stream, and a branch's output before the stream adds it
	layers              []layer // each block's
	xhatf, yf           Mat     // n×d: LN_f's x̂ and Y
	rf                  Mat     // 1×n: LN_f's r
	rows, targets, loss Mat     // 1×k: the rows through the head, their targets and their losses
	picked, z           Mat     // k×d and k×V: the rows of Y through the head, and their logits; dZ in z's place in training

	// The backward pass's, in training only.
	coef           Mat // 1×n: each row's coefficient in the mean loss
	orderC, orderP Mat // 1×2n: the orders of the scatters of dC and dP (SortRows)
	da             Mat // as a layer's s: dA, then dS in its place
	dyf, de        Mat // n×d: dY = dZ·H, LN_f's output gradient, and dE, the embedding's
}

// layer is the matrices of one block of a pass, which its backward pass
// reads; in training each gradient of an activation that nothing after it
// reads goes into its place (backward).
type layer struct {
	xhat1, y1, xhat2, y2 Mat // n×d: LN₁'s and LN₂'s x̂ and outputs; dy₁ and dy₂ in the outputs' places
	r1, r2               Mat // 1×n: their r
	qkv                  Mat // n×3d: Proj's output
	s                    Mat // (n·heads)×t: the scores of each window and head, then the weights P
	o                    Mat // n×d: attention's output O, Out's input; dO in its place
	h, f                 Mat // n×4d: Fc₁'s output and GELU's of it; dh and df in their places

	// The backward pass's, in training only, which its column sums read at
	// its end.
	dqkv Mat // n×3d: Proj's output gradient, dQ, dK and dV
	du   Mat // n×d: dU, the stream's gradient between the branches, Out's output gradient
	dy   Mat // n×d: the block's output gradient, Fc₂'s
}

// lineFloats is the float32s that layout rounds each matrix up to: 32, 128
// bytes, the M3's line of cache.
const lineFloats = 32

// layout lays out the matrices of a pass of n rows in windows of t, k of
// them through the head, one after another from the start of buf, each at a
// multiple of lineFloats, and returns them and the float32s they take. With
// a nil buf it only measures, as pass does first.
//
// In evaluation the blocks share one layer, since no backward pass reads it
// (derivation 9). Its x̂, r and outputs are LN_f's, as is a.branch: each
// matrix is read before the next of them writes it. Its h is f: GELU works in
// place. In training each block has a layer of its own, with the backward
// pass's matrices.
func (g *Model) layout(buf *metal.Buffer, n, t, k int, train bool) (acts, int) {
	c := g.m.Config
	d := c.D
	end := 0
	mat := func(rows, cols int) Mat {
		m := Dense(buf, end, rows, cols)
		end += ceilDiv(rows*cols, lineFloats) * lineFloats
		return m
	}
	a := acts{
		ids: mat(1, n), x: mat(n, d), xhatf: mat(n, d), yf: mat(n, d), rf: mat(1, n),
		rows: mat(1, k), targets: mat(1, k), loss: mat(1, k), picked: mat(k, d), z: mat(k, c.V),
	}
	if !train {
		f := mat(n, 4*d)
		l := layer{xhat1: a.xhatf, y1: a.yf, xhat2: a.xhatf, y2: a.yf, r1: a.rf, r2: a.rf,
			qkv: mat(n, 3*d), s: mat(n*c.Heads, t), o: mat(n, d), h: f, f: f}
		a.branch = a.yf
		for range c.L {
			a.layers = append(a.layers, l)
		}
		return a, end
	}
	a.branch = mat(n, d)
	for range c.L {
		a.layers = append(a.layers, layer{
			xhat1: mat(n, d), y1: mat(n, d), xhat2: mat(n, d), y2: mat(n, d), r1: mat(1, n), r2: mat(1, n),
			qkv: mat(n, 3*d), s: mat(n*c.Heads, t), o: mat(n, d), h: mat(n, 4*d), f: mat(n, 4*d),
			dqkv: mat(n, 3*d), du: mat(n, d), dy: mat(n, d),
		})
	}
	a.coef, a.orderC, a.orderP = mat(1, n), mat(1, 2*n), mat(1, 2*n)
	a.da, a.dyf, a.de = mat(n*c.Heads, t), mat(n, d), mat(n, d)
	return a, end
}

// pass returns the matrices of a pass of n rows in windows of t, k of them
// through the head, in training if train, laid out in the arena, which it
// first grows to hold them, once check has passed: every pass begins here,
// so nothing is made for a model that would panic.
func (g *Model) pass(n, t, k int, train bool) acts {
	g.check()
	_, size := g.layout(nil, n, t, k, train)
	a, _ := g.layout(g.arena.get(g.ctx.dev, size), n, t, k, train)
	return a
}

// eval is pass for an evaluation of the windows of t ids in ids, k rows of
// which go through the head, with the ids written into a.ids as uint32s.
func (g *Model) eval(ids []uint16, t, k int) acts {
	a := g.pass(len(ids), t, k, false)
	u := a.ids.uint32s()
	for i, id := range ids {
		u[i] = uint32(id)
	}
	return a
}

// logits is a.z as a tensor over its buffer, k×V.
func (a acts) logits() *tensor.Tensor {
	z := a.z.floats()
	return tensor.FromSlice(z[:len(z):len(z)], a.z.Rows, a.z.Cols)
}

// grown is a buffer of the device that the passes reuse, which grows to the
// largest of them.
type grown struct{ buf *metal.Buffer }

// get returns the buffer, which holds n ≥ 1 float32s at least: if it holds
// fewer, or there is none, it first makes one of n, and releases the old. A
// tensor of an earlier pass over the old buffer stays valid memory, since
// Release drops only Metal's object (D4).
func (s *grown) get(dev *metal.Device, n int) *metal.Buffer {
	if s.buf == nil || s.buf.Len() < 4*n {
		s.release()
		s.buf = dev.NewBuffer(4 * n)
	}
	return s.buf
}

// release gives up the buffer, if any.
func (s *grown) release() {
	if s.buf != nil {
		s.buf.Release()
		s.buf = nil
	}
}
