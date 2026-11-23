package gpt

import (
	"fmt"
	"iter"
	"maps"
	"slices"

	"llm/internal/dataset"
	"llm/internal/nn"
	"llm/internal/tensor"
)

// lossBatch is the most windows of an evaluation that run at once (D8 of
// tasks/07-gpt.md): as many as a training batch. EvalWindows gives fewer when
// they would keep more than evalBudget.
const lossBatch = 32

// evalBudget is the most memory, in bytes, that the blocks may keep for one
// batch of an evaluation (D8 of tasks/10-gpt2.md): 2.75 GiB. That keeps every
// model of phases 7 to 9 at lossBatch windows, the Polish M's 32 at 2.56 GiB,
// and GPT-2 at one window of 1024, since two keep 2.88 GiB. Step 6 set it at
// 3 GiB, which gave GPT-2 two windows; step 6c lowered it. It is an int64, so
// that the count fits on a platform of 32 bits.
const evalBudget int64 = 11 << 28

// keptPerRow returns how many numbers a block keeps for each row of a pass,
// besides attention's matrices A (derivation 7 of tasks/10-gpt2.md): the
// buffers of D10 of tasks/08-tinystories.md that a Forward fills, each its
// layer's own until the next one, in numbers of d but for Proj's and the
// MLP's, whose widths are d + 2·G·d_h (derivation 8 of tasks/11-modern.md),
// w = Fc1Out() and h = Hidden():
//
//	LN₁'s output and x̂                                      2
//	Proj's output                                            d + 2·G·d_h
//	each head's copies of Q, K and V                         3
//	each head's Kᵀ and O, and the O that Out reads           3
//	Out's output, and the first skip's sum U                 2
//	LN₂'s output and x̂                                      2
//	Fc₁'s output, w, and the activation's, h                 w + h
//	Fc₂'s output, and the second skip's sum Y                2
//
// that is 15d + 2·G·d_h + w + h: 25d in GPT-2's layout, where G·d_h = d and
// w = h = 4d, and 17d + 3h with SwiGLU (step 5 of tasks/11-modern.md), 24.9d
// at d = 128 and 25.1d at d = 256. Each head copies its group's K and V, so
// fewer heads of keys and values shrink Proj's output alone: 23.5d at G = 1
// and H = 4. An RMSNorm keeps x̂ as a LayerNorm does. An evaluation draws no
// masks, so the dropouts pass their input on and keep nothing.
// TestKeptPerRow measures the count.
func (c Config) keptPerRow() int {
	_, kv := c.KV()
	return 15*c.D + 2*kv + c.Fc1Out() + c.Hidden()
}

// windowBytes returns the bytes that the blocks keep for one window of t rows
// of an evaluation (derivation 7 of tasks/10-gpt2.md): in each of the L blocks,
// the matrix A of each head, t×t, and keptPerRow numbers for each row, in
// float32:
//
//	windowBytes = 4·L·t·(H·t + keptPerRow)
//
// The rest is not counted: the weights, their gradients and Hᵀ, which do not
// grow with the batch, and the model's buffers of a batch, the embedding, LN_f
// and the logits of the rows it scores. At GPT-2's shape those are 0.12 GB for
// a window that scores 512 rows, a thirteenth of its blocks' 1.55 GB, most of
// it the logits. It is an int64, as evalBudget is: a window of GPT-2's large
// model is 7.7 GB.
func (c Config) windowBytes(t int) int64 {
	return 4 * int64(c.L) * int64(t) * int64(c.Heads*t+c.keptPerRow())
}

// EvalWindows returns how many windows of t ids an evaluation runs at once
// (D8 of tasks/10-gpt2.md): as many as keep what the blocks hold for a batch
// within evalBudget, at least one and at most lossBatch,
//
//	windows = min(lossBatch, max(1, ⌊evalBudget / windowBytes(t)⌋)).
//
// So GPT-2 runs one window a batch, and every model of phases 7 to 9 its 32.
// t is the length of the windows, 1 ≤ t ≤ T. A caller that batches windows of
// its own through LogitsAt reads it too: LAMBADA's passages, padded to the
// longest of their batch, 32 up to 94 ids and 12 at 224 (D9).
func (c Config) EvalWindows(t int) int {
	return int(min(lossBatch, max(1, evalBudget/c.windowBytes(t))))
}

// Windows returns the ends of the windows whose t targets are all in pos (D7 of
// tasks/07-gpt.md): every e ≥ t with e−t+1 … e in pos. They are the positions of
// LossGrad, so trainer.Run's uniform draw over them trains on pos alone. e ≥ t is
// the start of the text: the window's inputs begin at ids[e−t], and no earlier
// end has t ids before it. A pos with no such run gives none.
//
// The runs of pos are as long as they can be, so a run [a, b) gives the ends
// [max(a + t − 1, t), b), one run of ends, and none if that is empty (D6 of
// tasks/08-tinystories.md): no list of positions is made.
//
// Panics unless t ≥ 1.
func Windows(pos dataset.Ranges, t int) dataset.Ranges {
	if t < 1 {
		panic(fmt.Sprintf("gpt: Windows: t = %d, want ≥ 1", t))
	}
	var ends []dataset.Range
	for _, run := range pos.Runs() {
		if lo := max(run.Lo+t-1, t); lo < run.Hi {
			ends = append(ends, dataset.Range{Lo: lo, Hi: run.Hi})
		}
	}
	return dataset.NewRanges(ends...)
}

// Runs returns the train column's positions of a log (D9 of tasks/07-gpt.md): it
// draws window ends from ends, without replacement, and takes the last s targets
// of each, e−s+1 … e, until it holds n distinct positions, or all that the runs
// of ends hold if that is fewer. With ends from Windows(train, t) and s ≤ t every
// position is in train, and at Loss's stride a run costs one window, as a
// stretch of val does. The last run may stop short of s, keeping its latest
// positions.
//
// Contract:
//   - the result is ascending, without repeats
//   - the same arguments give the same result
//   - the draws are the first of a Fisher–Yates shuffle of the list of ends, from
//     tensor.NewRNG(seed)
//
// It lists ends, so it is for the corpora of phases 4 to 7, whose ends number
// some hundred thousand (D6 of tasks/08-tinystories.md). Panics unless s, n ≥ 1
// and ends holds an end, the first at s or later: an end below s would run to
// position 0, which has no context.
func Runs(ends dataset.Ranges, s, n int, seed uint64) []int {
	if s < 1 || n < 1 || ends.Len() == 0 || ends.At(0) < s {
		panic(fmt.Sprintf("gpt: Runs: s = %d, n = %d and %d ends, want s, n ≥ 1 and ends from s on", s, n, ends.Len()))
	}
	rng := tensor.NewRNG(seed)
	drawn := ends.List()
	seen := make(map[int]bool)
	for i := 0; i < len(drawn) && len(seen) < n; i++ {
		j := i + rng.IntN(len(drawn)-i)
		drawn[i], drawn[j] = drawn[j], drawn[i]
		e := drawn[i]
		for p := e; p > e-s && len(seen) < n; p-- {
			seen[p] = true
		}
	}
	return slices.Sorted(maps.Keys(seen))
}

// window is one window of an evaluation: it ends at e and scores pos[from:to].
type window struct{ e, from, to int }

// walk returns the windows of t rows that score each position of pos once at the
// stride s, in a text of n ids (D8 of tasks/07-gpt.md). For the first position p
// not scored yet, the window ends at
//
//	e = max(min(p + s − 1, n − 1), t)
//
// and scores every position of pos up to e. Its row for a position q reads a
// context of q − e + t ids, so at least t − s + 1, and exactly t at s = 1. The one
// exception is the first window, at e = t, whose row for q has the context q.
//
// pos is ascending within [1, n), 1 ≤ s ≤ T, and t = min(T, n − 1), as Batches
// checks and sets. That keeps every p inside its window, whichever clamp holds: at
// the first min, s ≤ T makes p at least e − t + 1, and t = n − 1 at a short text
// leaves only e = t, which starts at 1.
func walk(pos []int, n, t, s int) []window {
	var ws []window
	for from := 0; from < len(pos); {
		e := max(min(pos[from]+s-1, n-1), t)
		to, _ := slices.BinarySearch(pos, e+1) // the first position past e
		ws = append(ws, window{e, from, to})
		from = to
	}
	return ws
}

// Batch is one batch of an evaluation, as Batches cuts it (D8 of
// tasks/07-gpt.md): windows of T ids, one after the other in IDs, and the
// rows of them that it scores, in the order of the positions, with their
// targets. Row b·T + i is position i of window b, as in a pass of the model.
type Batch struct {
	IDs     []uint16
	T       int
	Rows    []int
	Targets []int
}

// Batches returns the batches in which an evaluation scores each position of
// pos once at the stride s: the windows of walk, EvalWindows(t) at a time, with
// t = min(T, len(ids) − 1). LossAt and LossesAt run through it, and so does the
// GPU's model (tasks/10b-gpu.md), so both score the same rows of the same
// windows. Each batch is buf itself, its slices reused from one batch to the
// next and from one call to the next, so a caller that keeps buf allocates
// none of them after its first evaluation (D10 of tasks/08-tinystories.md). A
// batch is valid until the next.
//
// Panics, when called, unless pos is ascending within [1, len(ids)) and
// 1 ≤ s ≤ T. An empty pos gives no batch.
func (c Config) Batches(buf *Batch, ids []uint16, pos []int, s int) iter.Seq[*Batch] {
	if s < 1 || s > c.T {
		panic(fmt.Sprintf("gpt: evaluation: stride %d, want 1 ≤ S ≤ T = %d", s, c.T))
	}
	if !slices.IsSorted(pos) {
		panic("gpt: evaluation: positions out of order, want them ascending")
	}
	if len(pos) == 0 {
		return func(func(*Batch) bool) {}
	}
	if pos[0] < 1 || pos[len(pos)-1] >= len(ids) {
		panic(fmt.Sprintf("gpt: evaluation: positions from %d to %d in a text of %d ids, want 1 ≤ p < %d",
			pos[0], pos[len(pos)-1], len(ids), len(ids)))
	}
	t := min(c.T, len(ids)-1)
	ws := walk(pos, len(ids), t, s)
	return func(yield func(*Batch) bool) {
		for batch := range slices.Chunk(ws, c.EvalWindows(t)) {
			buf.IDs, buf.T, buf.Rows, buf.Targets = buf.IDs[:0], t, buf.Rows[:0], buf.Targets[:0]
			for b, w := range batch {
				buf.IDs = append(buf.IDs, ids[w.e-t:w.e]...)
				for _, p := range pos[w.from:w.to] {
					buf.Rows = append(buf.Rows, b*t+p-(w.e-t+1))
					buf.Targets = append(buf.Targets, int(ids[p]))
				}
			}
			if !yield(buf) {
				return
			}
		}
	}
}

// scored runs the batches of Batches forward, in evaluation mode, and calls
// score with the logits z (R×V) of the R rows each batch scores and their R
// targets, the positions in the order of pos. Only those rows go through the
// head (D8). z and the targets are the model's buffers, valid until the next
// batch. A window's logits do not depend on the other windows of its batch, to
// the bit, so the size of a batch changes no loss of LossesAt, and only the
// rounding of LossAt's sum. It panics as LossAt does, but on an empty pos it
// calls nothing.
func (m *Model) scored(ids []uint16, pos []int, s int, score func(z *tensor.Tensor, y []int)) {
	for b := range m.Config.Batches(&m.batch, ids, pos, s) {
		score(m.logits(m.stream(m.ints(b.IDs), b.T, nil, nil), b.Rows), b.Targets)
	}
}

// LossAt returns the mean cross-entropy of the positions pos, each scored once,
// from the windows of walk at the stride s (D8 of tasks/07-gpt.md), forward only:
// the batches' means are combined as Σ (rows · batch mean) / len(pos), in float64.
// The positions of a window share its pass, so an evaluation of n positions costs
// about (n/s)·T tokens, and a position's context is T − s + 1 … T (derivation 9).
// It leaves every Grad as it is. The layers and the model keep the last batch, so
// a Backward after it would give that batch's gradient: evaluate only after the
// update, as in internal/mlp. Positions may repeat, and count each time.
//
// A row of a position p < T is the row of a window cut at p, by causality, with a
// context of p. A text shorter than T has one window of its own length.
//
// Panics unless pos is not empty, ascending and within [1, len(ids)), and
// 1 ≤ s ≤ T, or as Forward does for an id outside [0, V), or
// nn.SoftmaxCrossEntropy for such a target.
func (m *Model) LossAt(ids []uint16, pos []int, s int) float64 {
	if len(pos) == 0 {
		panic("gpt: LossAt: no positions, so the mean loss is undefined")
	}
	var sum float64
	m.scored(ids, pos, s, func(z *tensor.Tensor, y []int) {
		sum += float64(len(y)) * m.ce.Loss(z, y, nil, nil)
	})
	return sum / float64(len(pos))
}

// LogStride returns the stride of the log, T/2, or 1 at T = 1 (D8 of
// tasks/07-gpt.md).
func (c Config) LogStride() int { return max(c.T/2, 1) }

// Loss returns the loss of the log, LossAt at Config.LogStride: 2·|pos| tokens
// through the network, at contexts of T/2 + 1 … T (D8 of tasks/07-gpt.md). Panics
// as LossAt does.
func (m *Model) Loss(ids []uint16, pos []int) float64 {
	return m.LossAt(ids, pos, m.Config.LogStride())
}

// Losses returns the loss of every position of pos, in order, at S = 1 (D8 of
// tasks/07-gpt.md): the cross-entropy of its target, read from the T ids before
// it, or from all of them below T,
//
//	ℓ_p = −ln p(ids[p] | ids[p−T : p]) = LSE(Z_p) − Z_p,ids[p]   (nats)
//
// It is LossesAt at S = 1, whose contract it has, and at S = 1 more:
//   - a position's loss does not depend on the others of pos, to the bit: its
//     window is its own at S = 1, or the first, and nothing else of a batch
//     reaches a row
func (m *Model) Losses(ids []uint16, pos []int) []float64 { return m.LossesAt(ids, pos, 1) }

// LossesAt returns the loss of every position of pos, in order, as LossAt scores
// them at the stride s: ℓ_p = LSE(Z_p) − Z_p,ids[p] of the row of p in its window
// of walk, whose context is T − s + 1 … T ids (D8 of tasks/07-gpt.md). A log's
// losses by position say how the error of a point is made up, story by story
// (derivation 6 of tasks/08-tinystories.md). Each ℓ_p is nn.SoftmaxCrossEntropy of
// its row alone, to the bit, though each batch's rows go through the model's
// nn.CrossEntropy in one call, on every core for large logits (step 6c of
// tasks/10-gpt2.md).
//
// Contract:
//   - the mean of the losses is LossAt at s, up to the order of the sums
//   - finite logits give a finite ℓ_p ≥ 0; logits that are not finite give NaN or
//     +Inf, without a panic
//   - no positions give none
//   - like LossAt, it leaves every Grad as it is, and the last batch is kept
//
// Panics as LossAt does, but for an empty pos.
func (m *Model) LossesAt(ids []uint16, pos []int, s int) []float64 {
	losses := make([]float64, 0, len(pos))
	m.scored(ids, pos, s, func(z *tensor.Tensor, y []int) {
		losses = m.ce.AppendLosses(losses, z, y)
	})
	return losses
}

// Sample continues the text prompt by n ids drawn from the model by s (D14 of
// tasks/07-gpt.md, D3 of tasks/09-inference.md), and returns them without the
// prompt. Each id is drawn by s from the logits of the last row of the window
// of the last min(T, length so far) ids, and then joins them. Only that row
// goes through the head, whose Hᵀ the sample makes once, at its start (D6 of
// tasks/09-inference.md). A prompt shorter than T needs no padding, since the
// positions run from 0 in every pass. A nil s is plain sampling: s.Draw is then
// nn.Draw of nn.Softmax, to the bit, so a nil s draws phase 7's ids.
//
// The window is computed again for every id: Sample is the reference that the
// cache of Generate is tested against (D3).
//
// Contract:
//   - only the last T ids of prompt matter, and prompt is left as it is
//   - the same model, prompt, seed, n and setting give the same sample; the
//     draws consume n values of rng.Float64, one per id, at every setting
//   - n = 0 gives an empty sample
//   - like Loss, it runs forward, so the last window is kept
//
// Panics unless prompt holds at least one id and n ≥ 0, or if s fails Check,
// before anything is drawn; as Forward does for an id outside [0, V); or as
// s.Draw does if the logits of a window are NaN or +Inf, as a model that
// diverged (trainer.Point.Diverged) may give: they have no distribution to
// draw from.
func (m *Model) Sample(rng *tensor.RNG, prompt []uint16, n int, s *nn.Sampler) []uint16 {
	if len(prompt) == 0 || n < 0 {
		panic(fmt.Sprintf("gpt: Sample: a prompt of %d ids and n = %d, want at least 1 id and n ≥ 0", len(prompt), n))
	}
	if err := s.Check(); err != nil {
		panic("gpt: Sample: " + err.Error())
	}
	return nn.Take(m.windows(rng, prompt, s), n)
}

// Generate continues the text prompt by ids drawn from the model by s, one at
// a time, for as long as the caller ranges (D3 of tasks/09-inference.md),
// through a cache of the keys and values of every block (D5–D7 there). Each
// range starts again after prompt, drawing from rng where it stands:
//   - the prefill: the last T ids of prompt run through every block's Extend as
//     one chunk, and the first id is drawn from the logits of its last row
//   - a step: each id drawn runs through them as one row, at the next position
//     of the window, and the next id is drawn from its logits
//   - a shift: when an id is drawn from a full window of T ids, the window
//     becomes its last T − S ids and that id, S = T/2 (1 at T = 1), and a
//     prefill of those T − S + 1 ids fills the cache again. A learned table of
//     positions leaves nothing of the cache valid when the window moves
//     (derivation 8), so past T an id's context is T − S + 1 to T ids, where
//     Sample's is T (D7). With RoPE the keys of the first block would stay
//     valid, but not those of the blocks after it, which read ids that left
//     the window (derivation 9 of tasks/11-modern.md), so a shift works the
//     same, from position 0 again
//
// Contract:
//   - the logits of each id are the last row of Forward over its window, to the
//     bit (derivation 6). So while the text fits in T Generate is Sample: for a
//     prompt of l ids its first max(T − l, 0) + 1 ids are Sample's from the
//     same seed, and after them it draws as Sample's loop over the shifted
//     windows would
//   - H is transposed once, at the start of each range, which then reads the
//     weights as they were when it started
//   - prompt is copied when Generate is called, so the caller may change it
//   - each id yielded has consumed one value of rng.Float64, and the range
//     draws none after the id at which the caller stops
//   - while a range runs, it holds the model's buffers and its caches: a pass
//     of any kind, or a change to the weights, in between two ids makes the
//     rest of the sample undefined. A Backward after a range panics until the
//     next Forward
//   - once a range has filled its window and shifted once, a step and a shift
//     allocate no tensor: what is left is the closures of the parallel loops
//     (D10 of tasks/08-tinystories.md)
//
// Panics unless prompt holds at least one id, or if s fails Check, when it is
// called; and in the range as Sample does.
func (m *Model) Generate(rng *tensor.RNG, prompt []uint16, s *nn.Sampler) iter.Seq[uint16] {
	if len(prompt) == 0 {
		panic("gpt: Generate: a prompt of 0 ids, want at least 1")
	}
	if err := s.Check(); err != nil {
		panic("gpt: Generate: " + err.Error())
	}
	return m.generate(rng, prompt, s, max(m.Config.T/2, 1))
}

// generate is the loop of Generate, for a prompt of at least one id and an s
// that passes Check, whose window moves by shift ids, 1 ≤ shift ≤ T, each time
// it is full (D7 of tasks/09-inference.md). At shift = 1 every window past T is
// Sample's, so its ids are Sample's at any length. It copies the last T ids of
// prompt, and draws through one nn.Plain for a nil s, as windows does. The
// window of ids is each range's own: the ids whose keys and values the caches
// hold.
func (m *Model) generate(rng *tensor.RNG, prompt []uint16, s *nn.Sampler, shift int) iter.Seq[uint16] {
	t := m.Config.T
	start := slices.Clone(prompt[max(len(prompt)-t, 0):])
	if s == nil {
		s = nn.Plain()
	}
	return func(yield func(uint16) bool) {
		window := append(make([]uint16, 0, t), start...)
		m.transposeHead()
		m.restart()
		z := m.next(m.extend(window)) // the prefill
		for {
			id := uint16(s.Draw(z.Data, rng.Float64())) // an id below V ≤ dataset.MaxVocab
			if !yield(id) {
				return
			}
			if len(window) < t { // a step
				window = append(window, id)
				z = m.next(m.extend(window[len(window)-1:]))
				continue
			}
			window = append(append(window[:0], window[shift:]...), id) // a shift
			m.restart()
			z = m.next(m.extend(window))
		}
	}
}

// restart empties the caches for a new window. The model's first sample makes
// them, one per block, of capacity T, each of the G heads of keys and values
// of the block's attention (derivation 8 of tasks/11-modern.md):
// 2·L·T·G·d_h numbers in all.
func (m *Model) restart() {
	if m.kv == nil {
		heads, cols := m.Config.KV()
		for range m.Blocks {
			m.kv = append(m.kv, nn.NewKV(cols, heads, m.Config.T))
		}
	}
	for _, c := range m.kv {
		c.Reset()
	}
}

// extend runs r ids of one sequence through the model at the positions
// n₀ … n₀+r−1 after the n₀ whose keys and values the caches hold, n₀ + r ≤ T,
// and returns their Y (r×d), LN_f's tensor (D6 of tasks/09-inference.md): stream
// a few rows at a time, with every block's Extend and without masks. The
// embedding adds P[n₀ …], the rows' places in the window, or with RoPE each
// attention turns its rows at them. It leaves no Forward to go back through,
// as Attention.Extend does, so Backward panics until the next Forward.
func (m *Model) extend(ids []uint16) *tensor.Tensor {
	n0 := m.kv[0].Len()
	m.pos = m.pos[:0]
	for k := range ids {
		m.pos = append(m.pos, n0+k)
	}
	x := m.embed(m.ints(ids), m.pos)
	for l, b := range m.Blocks {
		x = b.Extend(x, m.kv[l])
	}
	m.y = nil
	return m.Norm.Forward(x, true) // a GPT's norms ignore the mode
}

// windows is the loop of Sample, for a prompt of at least one id and an s that
// passes Check: the window of the last min(T, length so far) ids, all of it
// through stream and its last row through the head, for every id. H is
// transposed once, at the start of each range (D6 of tasks/09-inference.md). It
// copies the last T ids of prompt, and draws through one nn.Plain for a nil s,
// so that a plain sample does not allocate the sampler's scratch at every id.
func (m *Model) windows(rng *tensor.RNG, prompt []uint16, s *nn.Sampler) iter.Seq[uint16] {
	t := m.Config.T
	start := slices.Clone(prompt[max(len(prompt)-t, 0):])
	if s == nil {
		s = nn.Plain()
	}
	return func(yield func(uint16) bool) {
		window := append(make([]uint16, 0, t), start...)
		m.transposeHead()
		for {
			z := m.next(m.stream(m.ints(window), len(window), nil, nil))
			id := uint16(s.Draw(z.Data, rng.Float64())) // an id below V ≤ dataset.MaxVocab
			if !yield(id) {
				return
			}
			if len(window) == t {
				window = append(window[:0], window[1:]...)
			}
			window = append(window, id)
		}
	}
}
