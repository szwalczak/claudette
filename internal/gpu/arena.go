package gpu

import (
	"tolk/internal/gpt"
	"tolk/internal/metal"
	"tolk/internal/tensor"
)

// The arena: the matrices of a pass of the Model, one after another in one
// buffer of the device that grows to the largest pass (derivation 9). In
// evaluation the blocks share one layer of them; in training each keeps its
// own, with the backward pass's (layout).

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
	orderC, orderP Mat // 1×2n: the orders of the scatters of dC and dP (SortRows); no orderP with RoPE, which has no P
	da             Mat // as a layer's s: dA, then dS in its place
	dyf, de        Mat // n×d: dY = dZ·H, LN_f's output gradient, and dE, the embedding's
	dlora          Mat // n×r with Config.LoRA: a LoRA's dU, of the Linear whose backward runs
}

// layer is the matrices of one block of a pass, which its backward pass
// reads; in training each gradient of an activation that nothing after it
// reads goes into its place (backward).
type layer struct {
	xhat1, y1, xhat2, y2 Mat // n×d: LN₁'s and LN₂'s x̂ and outputs; dy₁ and dy₂ in the outputs' places
	r1, r2               Mat // 1×n: their r
	qkv                  Mat // n×(d + 2·G·d_h), n×3d in GPT-2's layout: Proj's output
	s                    Mat // (n·heads)×t: the scores of each window and head, then the weights P
	o                    Mat // n×d: attention's output O, Out's input; dO in its place
	h                    Mat // n×w: Fc₁'s output, the activation's input, w = Config.Fc1Out(); dh in its place
	f                    Mat // n×Config.Hidden(): the activation's output, Fc₂'s input; df in its place
	uproj, uout          Mat // n×r with Config.LoRA: the u = x·A of Proj's LoRA and of Out's

	// The backward pass's, in training only, which its column sums read at
	// its end.
	dqkv Mat // n×(d + 2·G·d_h): Proj's output gradient, dQ, dK and dV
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
// matrix is read before the next of them writes it. Its h is f for GELU,
// which works in place; SwiGLU takes each row of h to one half as wide, so
// its f is a matrix of its own. In training each block has a layer of its
// own, with the backward pass's matrices. With LoRA, the u of Proj's LoRA and
// of Out's are one matrix in evaluation, where each is read before the other
// writes it, and two of each block's own in training, which dB reads, with
// one dU that each Linear's backward uses in turn.
func (g *Model) layout(buf *metal.Buffer, n, t, k int, train bool) (acts, int) {
	c := g.m.Config
	d, w, hidden := c.D, c.Fc1Out(), c.Hidden()
	_, kv := c.KV()
	qkv := d + 2*kv // Proj's output (derivation 8 of tasks/11-modern.md)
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
		h := mat(n, w)
		f := h
		if c.Act == gpt.ActSwiGLU {
			f = mat(n, hidden)
		}
		l := layer{xhat1: a.xhatf, y1: a.yf, xhat2: a.xhatf, y2: a.yf, r1: a.rf, r2: a.rf,
			qkv: mat(n, qkv), s: mat(n*c.Heads, t), o: mat(n, d), h: h, f: f}
		if c.LoRA > 0 {
			l.uproj = mat(n, c.LoRA)
			l.uout = l.uproj
		}
		a.branch = a.yf
		for range c.L {
			a.layers = append(a.layers, l)
		}
		return a, end
	}
	a.branch = mat(n, d)
	for range c.L {
		l := layer{
			xhat1: mat(n, d), y1: mat(n, d), xhat2: mat(n, d), y2: mat(n, d), r1: mat(1, n), r2: mat(1, n),
			qkv: mat(n, qkv), s: mat(n*c.Heads, t), o: mat(n, d), h: mat(n, w), f: mat(n, hidden),
			dqkv: mat(n, qkv), du: mat(n, d), dy: mat(n, d),
		}
		if c.LoRA > 0 {
			l.uproj, l.uout = mat(n, c.LoRA), mat(n, c.LoRA)
		}
		a.layers = append(a.layers, l)
	}
	if c.LoRA > 0 {
		a.dlora = mat(n, c.LoRA)
	}
	a.coef, a.orderC = mat(1, n), mat(1, 2*n)
	if g.rope == nil {
		a.orderP = mat(1, 2*n)
	}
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
