package gpu

import (
	"fmt"
	"math"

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
// gpt.Config.Batches, as the CPU's model does. Each pass:
//   - checks first, by pointer, that every parameter still lies in the
//     buffers, and panics otherwise (D8): code that replaced a W.Data would
//     leave the GPU on numbers that the CPU no longer reads;
//   - checks its arguments as gpt.Model does, before the GPU sees them;
//   - records every kernel into one batch, which it ends and waits for (D9).
//
// In evaluation the blocks share one set of buffers, since no backward pass
// reads them (derivation 9). Those buffers grow to the largest pass, as the
// CPU's layers keep theirs. The tensors that a pass returns lie in them, the
// model's own until its next pass, as gpt.Model's are.
//
// Each kernel is within its contract of the CPU op it replaces (step 5), so
// the model's outputs lie within derivation 6's noise floor of the CPU's,
// and two runs give the same bits. A window's rows read that window alone,
// and row i reads rows ≤ i, to the bit (causality, derivation 5). A Model is
// used from one goroutine at a time, as the CPU's is.
type Model struct {
	ctx            *Context
	m              *gpt.Model
	offs           []int         // the offset of each of m.Params() in both buffers, in float32s, and the total last
	weights, grads *metal.Buffer // every W and every Grad, in the order of m.Params()

	tok, pos, head Mat // C (V×d), P (T×d), and H (V×d): C itself unless untied
	blocks         []block
	lnf            norm // LN_f

	scratch scratch   // the activations of a pass, every block's
	batch   gpt.Batch // the batch of an evaluation (gpt.Config.Batches)
}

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
	g := &Model{ctx: c, m: m, offs: offs,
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
	g.scratch.release()
}

// Forward returns the logits Z ((B·t)×V) of the B windows of t ids in ids,
// gpt.Model.Forward on the GPU, within derivation 6's floor of the CPU's: a
// tensor over the model's buffer, its own until its next pass.
//
// Panics as gpt.Model.Forward does: unless 1 ≤ t ≤ T, ids holds B ≥ 1
// windows of t, and every id is in [0, V).
func (g *Model) Forward(ids []uint16, t int) *tensor.Tensor {
	g.windows("Forward", ids, t)
	a := g.pass(ids, t, len(ids))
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
	a := g.pass(ids, t, len(rows))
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
	var sum float64
	for _, l := range g.LossesAt(ids, pos, s) {
		sum += l
	}
	return sum / float64(len(pos))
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

// losses runs the windows of the batch b forward and returns the loss of
// each row it scores, in the order of its rows, a view of the model's buffer
// until its next pass. Panics for a window or a target outside [0, V).
func (g *Model) losses(b *gpt.Batch) []float32 {
	g.windows("evaluation", b.IDs, b.T)
	below("evaluation", "target", b.Targets, g.m.Config.V)
	a := g.pass(b.IDs, b.T, len(b.Rows))
	g.run(func(bt *metal.Batch) { g.rows(bt, a, b.T, b.Rows, b.Targets) })
	return a.loss.Buf.Floats()[:len(b.Rows)]
}

// run records a pass into one batch by record, and runs it (D9). A failed
// batch, which no kernel of the package makes, panics with Metal's error. If
// record panics, the batch still ends, running what it recorded, so that the
// goroutine's thread and pool are left as Begin found them.
func (g *Model) run(record func(b *metal.Batch)) {
	b := g.ctx.dev.Begin()
	ended := false
	defer func() {
		if !ended {
			b.End()
		}
	}()
	record(b)
	ended = true
	if _, err := b.End(); err != nil {
		panic("gpu: a pass of the model failed: " + err.Error())
	}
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
// tasks/07-gpt.md), and returns Y (n×d), in a.y. Every block reads and
// writes the stream x in place, and the others of a are its scratch:
//
//	h = LN₁(x);  qkv = h·W + b;  S = α·Q·Kᵀ;  P = softmax(S);  O = P·V
//	h = O·W + b;  x = x + h
//	h = LN₂(x);  f = GELU(h·W + b);  h = f·W + b;  x = x + h
//
// with Q, K and V read in place from qkv by window and head, and O written in
// place into o (derivation 7), and α = 1/√d_h as nn.Attention rounds it.
func (g *Model) stream(b *metal.Batch, a acts, t int) Mat {
	c, ctx := g.m.Config, g.ctx
	n, d, heads := a.x.Rows, c.D, c.Heads
	windows, dh := n/t, d/heads
	q := Mat{Buf: a.qkv.Buf, Off: a.qkv.Off, Rows: t, Cols: dh, LD: 3 * d, N1: windows, S1: t * 3 * d, N2: heads, S2: dh}
	k, v := q, q
	k.Off, v.Off = q.Off+d, q.Off+2*d
	s := Mat{Buf: a.s.Buf, Off: a.s.Off, Rows: t, Cols: t, LD: t, N1: windows, S1: heads * t * t, N2: heads, S2: t * t}
	o := Mat{Buf: a.o.Buf, Off: a.o.Off, Rows: t, Cols: dh, LD: d, N1: windows, S1: t * d, N2: heads, S2: dh}
	alpha := float32(1 / math.Sqrt(float64(dh)))
	ctx.Embed(b, a.x, a.ids, g.tok, g.pos, t)
	for _, l := range g.blocks {
		ctx.LayerNorm(b, a.y, a.xhat, a.r, a.x, l.ln1.g, l.ln1.b)
		g.linear(b, a.qkv, a.y, l.proj)
		ctx.MatMul(b, s, q, false, k, true, alpha, 0)
		ctx.Softmax(b, a.s)
		ctx.MatMul(b, o, s, false, v, false, 1, 0)
		g.linear(b, a.y, a.o, l.out)
		ctx.Add(b, a.x, a.x, a.y)
		ctx.LayerNorm(b, a.y, a.xhat, a.r, a.x, l.ln2.g, l.ln2.b)
		g.linear(b, a.f, a.y, l.fc1)
		ctx.GELU(b, a.f, a.f)
		g.linear(b, a.y, a.f, l.fc2)
		ctx.Add(b, a.x, a.x, a.y)
	}
	ctx.LayerNorm(b, a.y, a.xhat, a.r, a.x, g.lnf.g, g.lnf.b)
	return a.y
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
	u := m.Buf.Uint32s()[m.Off : m.Off+len(xs)]
	for i, x := range xs {
		u[i] = uint32(x)
	}
}

// acts are the matrices of a pass of n rows in windows of t, k of them
// through the head, in the scratch's buffers. The blocks share them
// (derivation 9). ids, rows and targets hold uint32s.
type acts struct {
	ids                 Mat // 1×n
	x, y, xhat, o       Mat // n×d: the stream, a layer's output, LayerNorm's x̂, and attention's O
	r                   Mat // 1×n, LayerNorm's r
	qkv, f              Mat // n×3d and n×4d: Proj's and Fc₁'s outputs
	s                   Mat // (B·H·t)×t: the scores, and then the weights, of each window and head
	rows, targets, loss Mat // 1×k
	picked, z           Mat // k×d and k×V
}

// scratch is the buffers of acts, each of which grows to the largest pass
// it has served.
type scratch struct {
	ids, x, y, xhat, o, r, qkv, f, s, rows, targets, loss, picked, z grown
}

// pass returns the matrices of a pass of the windows of t ids in ids, k rows
// of which go through the head, in the scratch's buffers, with the ids
// written into a.ids as uint32s, once check has passed: every pass begins
// here, so nothing is made for a model that would panic.
func (g *Model) pass(ids []uint16, t, k int) acts {
	g.check()
	a := g.scratch.size(g, len(ids), t, k)
	u := a.ids.Buf.Uint32s()
	for i, id := range ids {
		u[i] = uint32(id)
	}
	return a
}

// logits is a.z as a tensor over its buffer, k×V.
func (a acts) logits() *tensor.Tensor {
	n := a.z.Rows * a.z.Cols
	return tensor.FromSlice(a.z.Buf.Floats()[:n:n], a.z.Rows, a.z.Cols)
}

// size returns the matrices of a pass of n rows of g, in windows of t, k of
// them through the head, growing the buffers that hold fewer. It writes
// nothing into them: a pass writes every entry before it reads it.
func (s *scratch) size(g *Model, n, t, k int) acts {
	c, dev := g.m.Config, g.ctx.dev
	d := c.D
	return acts{
		ids: s.ids.mat(dev, 1, n),
		x:   s.x.mat(dev, n, d), y: s.y.mat(dev, n, d), xhat: s.xhat.mat(dev, n, d), o: s.o.mat(dev, n, d),
		r:   s.r.mat(dev, 1, n),
		qkv: s.qkv.mat(dev, n, 3*d), f: s.f.mat(dev, n, 4*d),
		s:    s.s.mat(dev, n/t*c.Heads*t, t),
		rows: s.rows.mat(dev, 1, k), targets: s.targets.mat(dev, 1, k), loss: s.loss.mat(dev, 1, k),
		picked: s.picked.mat(dev, k, d), z: s.z.mat(dev, k, c.V),
	}
}

// release gives up every buffer of s.
func (s *scratch) release() {
	for _, b := range []*grown{&s.ids, &s.x, &s.y, &s.xhat, &s.o, &s.r, &s.qkv, &s.f, &s.s,
		&s.rows, &s.targets, &s.loss, &s.picked, &s.z} {
		b.release()
	}
}

// grown is a buffer of the device that the passes reuse, which grows to the
// largest of them.
type grown struct{ buf *metal.Buffer }

// mat returns a dense rows×cols matrix at the start of the buffer. If the
// buffer holds fewer float32s, or there is none, it first makes one that
// holds them, one at least, and releases the old. A tensor of an earlier pass
// over the old buffer stays valid memory, since Release drops only Metal's
// object (D4).
func (s *grown) mat(dev *metal.Device, rows, cols int) Mat {
	if n := max(rows*cols, 1); s.buf == nil || s.buf.Len() < 4*n {
		s.release()
		s.buf = dev.NewBuffer(4 * n)
	}
	return Dense(s.buf, 0, rows, cols)
}

// release gives up the buffer, if any.
func (s *grown) release() {
	if s.buf != nil {
		s.buf.Release()
		s.buf = nil
	}
}
