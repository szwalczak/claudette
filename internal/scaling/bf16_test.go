package scaling

import (
	"errors"
	"fmt"
	"io/fs"
	"math"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"tolk/internal/dataset"
	"tolk/internal/gpt"
	"tolk/internal/gpt2"
	"tolk/internal/nn"
	"tolk/internal/recipe"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// The experiments of step 9 of tasks/11-modern.md that read trained models,
// on the CPU: what bf16 does to GPT-2's and the wider M's evaluation (D13),
// and how much of a gradient fp16's range keeps, by the scale of the loss
// (derivation 7).

// streamStats are the residual stream's root mean square and largest |x|
// after the embedding (index 0) and after each block ℓ (index ℓ), over every
// row of the windows that a walk ran. A nil *streamStats keeps nothing.
type streamStats struct {
	squares, largest []float64
	n                []int64
}

// newStreamStats returns the stats of a walk through l blocks.
func newStreamStats(l int) *streamStats {
	return &streamStats{squares: make([]float64, l+1), largest: make([]float64, l+1), n: make([]int64, l+1)}
}

// add counts the numbers of x as the stream after layer l.
func (s *streamStats) add(l int, x *tensor.Tensor) {
	if s == nil {
		return
	}
	for _, v := range x.Data {
		a := math.Abs(float64(v))
		s.squares[l] += a * a
		s.largest[l] = max(s.largest[l], a)
	}
	s.n[l] += int64(len(x.Data))
}

// rms returns the root mean square of the stream after layer l.
func (s *streamStats) rms(l int) float64 { return math.Sqrt(s.squares[l] / float64(s.n[l])) }

// walkedLosses returns the loss of each position of pos, in order, as
// m.LossesAt(ids, pos, s) scores them, by walking the model's layers by hand on
// the batches of Batches, as the planning prototype did (D13):
//
//	E = C[x] + P[the places in the window]    C[x] alone with RoPE
//	X_ℓ = Block_ℓ(X_{ℓ−1})                     ℓ = 1 … L
//	Z = LN_f(X_L)[the rows scored]·Hᵀ          ℓ_p = LSE(Z_p) − Z_p,ids[p]
//
// With stream, the stream is stored in bf16 between the layers: E and each
// X_ℓ are rounded to bf16 (tensor.RoundBF16Into) before the next layer reads
// them, the last before LN_f. Without it, every operation is the model's own,
// so the losses are LossesAt's to the bit (TestWalkedLosses). The weights are
// the model's as they are, rounded or not (roundWeights). stats, if not nil,
// gathers the stream before it is rounded. It leaves every Grad as it is.
func walkedLosses(m *gpt.Model, ids []uint16, pos []int, s int, stream bool, stats *streamStats) []float64 {
	var (
		buf          gpt.Batch
		ce           nn.CrossEntropy
		x, at        []int
		e, picked, z *tensor.Tensor
		rounded      = make([]*tensor.Tensor, len(m.Blocks)+1)
	)
	d, hT := m.Config.D, tensor.TransposeInto(nil, m.Head.W)
	losses := make([]float64, 0, len(pos))
	for b := range m.Config.Batches(&buf, ids, pos, s) {
		x, at = dataset.AppendInts(x[:0], b.IDs), at[:0]
		for k := range x {
			at = append(at, k%b.T)
		}
		h := m.Tok.Forward(x, 1)
		if m.Pos != nil {
			e = tensor.AddInto(e, h, m.Pos.Forward(at, 1))
			h = e
		}
		for l := 0; ; l++ {
			stats.add(l, h)
			if stream {
				rounded[l] = tensor.RoundBF16Into(rounded[l], h)
				h = rounded[l]
			}
			if l == len(m.Blocks) {
				break
			}
			h = m.Blocks[l].Forward(h, b.T, nil)
		}
		y := m.Norm.Forward(h, true)
		picked = tensor.Reuse(picked, len(b.Rows), d)
		for k, r := range b.Rows {
			copy(picked.Data[k*d:(k+1)*d], y.Data[r*d:(r+1)*d])
		}
		z = tensor.MatMulInto(z, picked, hT)
		losses = ce.AppendLosses(losses, z, b.Targets)
	}
	return losses
}

// roundWeights rounds every parameter of m to bf16 in place, to nearest
// (tensor.RoundBF16Into), and returns the function that puts back the
// float32 weights it found, bit for bit. A tied head is the table, rounded
// and put back with it.
func roundWeights(m *gpt.Model) (restore func()) {
	ps := m.Params()
	saved := make([][]float32, len(ps))
	for i, p := range ps {
		saved[i] = slices.Clone(p.W.Data)
		tensor.RoundBF16Into(p.W, p.W)
	}
	return func() {
		for i, p := range ps {
			copy(p.W.Data, saved[i])
		}
	}
}

// TestWalkedLosses: walkedLosses without rounding gives LossesAt's losses to
// the bit, at S = 1 and at T/2, in GPT-2's layout and with the three options
// of phase 11; with the stream in bf16 it gives other losses, close to them.
// roundWeights leaves every weight a bf16 number, its low 16 bits 0, and puts
// the float32 weights back to the bit.
func TestWalkedLosses(t *testing.T) {
	for _, c := range []gpt.Config{
		{V: 11, T: 8, D: 8, Heads: 2, L: 2},
		{V: 11, T: 8, D: 8, Heads: 2, L: 2, Norm: "rms", Act: "swiglu", Pos: "rope", Untied: true},
	} {
		m := gpt.New(c, tensor.NewRNG(1))
		ids := testutil.RandomText(tensor.NewRNG(2), 40, c.V)
		pos := testutil.Span(1, len(ids))
		for _, s := range []int{1, c.T / 2} {
			want := m.LossesAt(ids, pos, s)
			stats := newStreamStats(c.L)
			if got := walkedLosses(m, ids, pos, s, false, stats); !slices.Equal(got, want) {
				t.Errorf("%+v, S = %d: walked losses %v, want LossesAt's %v", c, s, got, want)
			}
			if stats.n[0] == 0 || stats.n[c.L] != stats.n[0] || !(stats.rms(c.L) > 0) {
				t.Errorf("%+v, S = %d: the stream's stats saw %v numbers, rms %g, want every layer's", c, s, stats.n, stats.rms(c.L))
			}
			got := walkedLosses(m, ids, pos, s, true, nil)
			var diff float64
			for i := range got {
				diff = max(diff, math.Abs(got[i]-want[i]))
			}
			if diff == 0 || !(diff < 0.05) {
				t.Errorf("%+v, S = %d: the stream in bf16 moved a loss by up to %g, want more than 0 and less than 0.05", c, s, diff)
			}
		}
		var before [][]float32
		for _, p := range m.Params() {
			before = append(before, slices.Clone(p.W.Data))
		}
		restore := roundWeights(m)
		for _, p := range m.Params() {
			for _, w := range p.W.Data {
				if math.Float32bits(w)&0xFFFF != 0 {
					t.Fatalf("%+v: after roundWeights, a weight %g has the low bits %#04x, want 0", c, w, math.Float32bits(w)&0xFFFF)
				}
			}
		}
		restore()
		for i, p := range m.Params() {
			if !testutil.SameBits(p.W.Data, before[i]) {
				t.Errorf("%+v: parameter %d is not back to its float32 bits", c, i)
			}
		}
	}
}

// bf16Ways are D13's four ways to score a model: as it is, with every weight
// rounded to bf16, with its stream stored in bf16 between the layers, and
// with both.
var bf16Ways = []struct {
	name            string
	weights, stream bool
}{
	{"float32", false, false},
	{"weights in bf16", true, false},
	{"stream in bf16", false, true},
	{"both", true, true},
}

// bf16Scores scores the positions pos of c by m at the stride s in each of
// bf16Ways, and logs, for each, the mean loss in nats and in bits a byte, its
// difference from float32's paired by position, with that difference's
// standard error by segments (recipe.Corpus.MeanError), and the time; and the
// stream's root mean square and largest |x| after each layer, with a bf16 ulp
// there, from the float32 way.
func bf16Scores(t *testing.T, m *gpt.Model, c *recipe.Corpus, pos []int, s int) {
	bpn := c.BitsPerNat(pos)
	stats := newStreamStats(m.Config.L)
	var base []float64
	for _, w := range bf16Ways {
		start := time.Now()
		restore := func() {}
		if w.weights {
			restore = roundWeights(m)
		}
		var st *streamStats
		if !w.weights && !w.stream {
			st = stats
		}
		losses := walkedLosses(m, c.IDs, pos, s, w.stream, st)
		restore()
		mean, _ := c.MeanError(pos, losses)
		if base == nil {
			base = losses
			t.Logf("%-16s %.5f nats, %.5f bits a byte, in %v", w.name, mean, mean*bpn, time.Since(start).Round(time.Second))
			continue
		}
		diffs := make([]float64, len(losses))
		for i := range losses {
			diffs[i] = losses[i] - base[i]
		}
		d, se := c.MeanError(pos, diffs)
		t.Logf("%-16s %.5f nats, %.5f bits a byte; %+.6f nats from float32 (SE %.6f, %+.1f SE), in %v",
			w.name, mean, mean*bpn, d, se, d/se, time.Since(start).Round(time.Second))
	}
	for l := range m.Config.L + 1 {
		where := "the embedding"
		if l > 0 {
			where = fmt.Sprintf("block %d", l)
		}
		ulp := math.Ldexp(1, int(math.Floor(math.Log2(stats.largest[l])))-7)
		t.Logf("  the stream after %-13s rms %8.3f, largest |x| %9.2f, where a bf16 ulp is %.4g", where, stats.rms(l), stats.largest[l], ulp)
	}
}

// TestBF16Inference is D13's experiment: GPT-2 on Shakespeare's val in its
// tokens, at phase 10's stride of 512, and the wider M (mw85.ckpt) on all of
// TinyStories' val, at its log's stride of 128, each scored in bf16Ways on the
// CPU by walkedLosses. Its float32 way is phase 10's 4.1135 nats for GPT-2
// and phase 8's 1.5326 for M. It logs each way and the stream (bf16Scores),
// against the planning prototype's numbers on 8,192 and 16,384 targets: M
// within 0.0002 nats in every way, GPT-2's stream within 0.0004, and GPT-2's
// weights in bf16 0.018 nats lower. Each model skips without its files. About
// 6 minutes for GPT-2 and 15 for M:
//
//	LLM_LONG=1 go test -v -timeout 0 -run 'TestBF16Inference$' ./internal/scaling
func TestBF16Inference(t *testing.T) {
	testutil.LongExperiment(t)
	t.Run("GPT-2", func(t *testing.T) {
		m, _, err := gpt2.Load(testutil.DataDir)
		if errors.Is(err, fs.ErrNotExist) {
			t.Skip(err)
		}
		if err != nil {
			t.Fatal(err)
		}
		c, err := recipe.LoadTokens(testutil.DataDir, "shakespeare", recipe.GPT2Tokens)
		if errors.Is(err, fs.ErrNotExist) {
			t.Skip(err)
		}
		if err != nil {
			t.Fatal(err)
		}
		pos := c.Split.Val.List()
		t.Logf("GPT-2 on Shakespeare's val: %d positions at S = %d", len(pos), m.Config.T/2)
		bf16Scores(t, m, c, pos, m.Config.T/2)
	})
	t.Run("M", func(t *testing.T) {
		x, c, err := recipe.Resume(filepath.Join(testutil.CheckpointDir, "mw85.ckpt"), testutil.DataDir)
		if errors.Is(err, fs.ErrNotExist) {
			t.Skipf("%v; phase 8's run writes mw85.ckpt (tasks/08-tinystories.md)", err)
		}
		if err != nil {
			t.Fatal(err)
		}
		m := x.Model.(*gpt.Model)
		pos := c.Split.Val.List()
		t.Logf("the wider M on TinyStories' val: %d positions at S = %d", len(pos), m.Config.LogStride())
		bf16Scores(t, m, c, pos, m.Config.LogStride())
	})
}

// fp16's limits (derivation 7): its smallest subnormal, its smallest normal
// and its largest finite number.
const (
	fp16Tiny    = 0x1p-24
	fp16Normal  = 0x1p-14
	fp16Largest = 65504
)

// fp16Count is what fp16's range does to the entries of a gradient, each
// multiplied by a scale 2^s, as a scale of the loss multiplies them:
//
//	zero        0 already, which no scale moves
//	flushed     0 < |g|·2^s ≤ 2⁻²⁵: it rounds to 0, a tie at 2⁻²⁵ to the even 0
//	smallest    2⁻²⁵ < |g|·2^s < 2⁻²⁴: it rounds to 2⁻²⁴, off by up to a factor of 2
//	subnormal   2⁻²⁴ ≤ |g|·2^s < 2⁻¹⁴: it keeps fewer bits than a normal
//	over        |g|·2^s > 65,504, the largest fp16; from 65,520 on, half an
//	            ulp past it, it rounds to Inf
//
// largest is the largest |g|·2^s.
type fp16Count struct {
	zero, flushed, smallest, subnormal, over int
	largest                                  float64
}

// countFP16 returns the fp16Count of the gradients gs at the scale 2^s.
func countFP16(gs [][]float32, s int) fp16Count {
	var c fp16Count
	scale := math.Ldexp(1, s)
	for _, g := range gs {
		for _, v := range g {
			a := math.Abs(float64(v)) * scale // exact: a scaling by a power of two
			c.largest = max(c.largest, a)
			switch {
			case a == 0:
				c.zero++
			case a <= fp16Tiny/2:
				c.flushed++
			case a < fp16Tiny:
				c.smallest++
			case a < fp16Normal:
				c.subnormal++
			case a > fp16Largest:
				c.over++
			}
		}
	}
	return c
}

// TestCountFP16: each category of fp16Count on numbers at and next to its
// edges, at two scales, and the largest, which is not the last.
func TestCountFP16(t *testing.T) {
	g := [][]float32{{0, 0x1p-26, 0x1p-25, 0x1.8p-25}, {-0x1p-24, 0x1p20, 0x1p-15, 0x1p-14, 65504, -65505}}
	got := countFP16(g, 0)
	if want := (fp16Count{zero: 1, flushed: 2, smallest: 1, subnormal: 2, over: 2, largest: 0x1p20}); got != want {
		t.Errorf("at 2⁰: %+v, want %+v", got, want)
	}
	got = countFP16(g, 2)
	if want := (fp16Count{zero: 1, subnormal: 4, over: 3, largest: 0x1p22}); got != want {
		t.Errorf("at 2²: %+v, want %+v", got, want)
	}
}

// TestFP16Gradient is derivation 7's measurement of fp16's range on a
// gradient: the wider M's (mw85.ckpt) and S's (s27.ckpt), each by gpt's
// Inspect on 8 windows of T whose targets are all val positions, the first
// of each of the first 8 runs of val long enough, as the planning prototype
// took them. For the scales 2⁰ to 2¹⁶ of the loss it logs the counts of
// fp16Count, with the share below 2⁻²⁴, flushed or not, against the
// prototype's 2.9% of M and 3.7% of S at 2⁰, the least and the largest
// entry, and the largest scale that leaves every entry finite. A larger scale
// moves entries only upward: the entries below 2⁻²⁴ never grow in number as
// the scale does, which the test checks. Each model skips without its
// checkpoint.
func TestFP16Gradient(t *testing.T) {
	testutil.Experiment(t)
	for _, name := range []string{"mw85.ckpt", "s27.ckpt"} {
		t.Run(name, func(t *testing.T) {
			x, c, err := recipe.Resume(filepath.Join(testutil.CheckpointDir, name), testutil.DataDir)
			if errors.Is(err, fs.ErrNotExist) {
				t.Skipf("%v; phase 8's run writes %s (tasks/08-tinystories.md)", err, name)
			}
			if err != nil {
				t.Fatal(err)
			}
			m := x.Model.(*gpt.Model)
			var ends []int
			for _, r := range c.Split.Val.Runs() {
				if r.Hi-r.Lo >= m.Config.T+1 && len(ends) < 8 {
					ends = append(ends, r.Lo+m.Config.T)
				}
			}
			loss, _ := m.Inspect(c.IDs, ends)
			var gs [][]float32
			var n int
			for _, p := range m.Params() {
				gs, n = append(gs, p.Grad.Data), n+len(p.Grad.Data)
			}
			t.Logf("%s: the loss %.4f of %d windows of %d; %d entries", name, loss, len(ends), m.Config.T, n)
			t.Logf("  scale  flushed  to 2⁻²⁴  below 2⁻²⁴        subnormal         above 65,504  largest")
			last := n
			for s := 0; s <= 16; s += 2 {
				k := countFP16(gs, s)
				below := k.flushed + k.smallest
				if below > last {
					t.Errorf("at 2^%d: %d entries below 2⁻²⁴, more than %d at a smaller scale", s, below, last)
				}
				last = below
				t.Logf("  2^%-2d  %7d  %7d  %7d %6.3f%%  %8d %6.2f%%  %d  %9.4g",
					s, k.flushed, k.smallest, below, 100*float64(below)/float64(n), k.subnormal, 100*float64(k.subnormal)/float64(n), k.over, k.largest)
			}
			k, least := countFP16(gs, 0), math.Inf(1)
			for _, g := range gs {
				for _, v := range g {
					if a := math.Abs(float64(v)); a > 0 {
						least = min(least, a)
					}
				}
			}
			top := int(math.Floor(math.Log2(fp16Largest / k.largest)))
			at := countFP16(gs, top)
			t.Logf("  zero %d; the least entry not 0 %.3g = 2^%.1f, the largest %.3g = 2^%.1f", k.zero, least, math.Log2(least), k.largest, math.Log2(k.largest))
			t.Logf("  the largest scale that leaves every entry finite 2^%d: %d entries below 2⁻²⁴ there, the largest %.4g",
				top, at.flushed+at.smallest, at.largest)
		})
	}
}
