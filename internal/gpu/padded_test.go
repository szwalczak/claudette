package gpu

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"tolk/internal/gpt"
	"tolk/internal/nn"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// The masked pass on the GPU: step 6 of tasks/12-finetune.md (D9, derivation
// 8 there), gpt's padded_test.go on the GPU's model.

// padder is what a model offers a fine-tune's adapter (D9 of
// tasks/12-finetune.md): the CPU's model and the GPU's both.
type padder interface {
	LossGradPadded(p gpt.Padded) float64
	LossPadded(p gpt.Padded) (mean, weight float64)
}

var (
	_ padder = (*gpt.Model)(nil)
	_ padder = (*Model)(nil)
)

// conversations is gpt's test helper of that name: a Padded of windows of the
// given lengths at T = t, each cut from a random text of v ids drawn from
// seed and padded on the right with the id v − 1, and each window alone, a
// Padded of T = lens[b] without pads. Row i of a window weighs 0 where
// i%3 = 1, as a user's id would, and 1 elsewhere; a pad weighs 0.
func conversations(seed uint64, v, t int, lens []int) (batch gpt.Padded, alone []gpt.Padded) {
	rng := tensor.NewRNG(seed)
	pad := uint16(v - 1)
	batch.T = t
	for _, n := range lens {
		ids := testutil.RandomText(rng, n+1, v)
		w := make([]float32, n)
		for i := range w {
			if i%3 != 1 {
				w[i] = 1
			}
		}
		alone = append(alone, gpt.Padded{X: ids[:n], Y: ids[1:], T: n, W: w})
		batch.X = append(append(batch.X, ids[:n]...), slices.Repeat([]uint16{pad}, t-n)...)
		batch.Y = append(append(batch.Y, ids[1:]...), slices.Repeat([]uint16{pad}, t-n)...)
		batch.W = append(append(batch.W, w...), make([]float32, t-n)...)
	}
	return batch, alone
}

// only returns p with the weights of every window but window b at 0.
func only(p gpt.Padded, b int) gpt.Padded {
	w := make([]float32, len(p.W))
	copy(w[b*p.T:(b+1)*p.T], p.W[b*p.T:(b+1)*p.T])
	p.W = w
	return p
}

// spread returns p with each weight w_r times 0.5·(1 + r%4): weights of 0
// and of 0.5 to 2, each row's coefficient w_r/W its own (derivation 8 of
// tasks/12-finetune.md).
func spread(p gpt.Padded) gpt.Padded {
	w := slices.Clone(p.W)
	for r := range w {
		w[r] *= 0.5 * float32(1+r%4)
	}
	p.W = w
	return p
}

// scoredRows returns the rows of p of weight > 0, those LossPadded sends
// through the head.
func scoredRows(p gpt.Padded) []int {
	var rows []int
	for r, w := range p.W {
		if w > 0 {
			rows = append(rows, r)
		}
	}
	return rows
}

// scoredLosses returns the CPU's loss of every row of p of weight > 0, the
// terms whose weighted mean LossGradPadded returns, through LogitsAt and
// AppendLosses.
func scoredLosses(m *gpt.Model, p gpt.Padded) []float64 {
	rows := scoredRows(p)
	targets := make([]int, len(rows))
	for k, r := range rows {
		targets[k] = int(p.Y[r])
	}
	var ce nn.CrossEntropy
	return ce.AppendLosses(nil, m.LogitsAt(p.X, p.T, rows), targets)
}

// paddedLens returns the lengths of s's b windows: t, then a third less each,
// at least 1, so that every batch of more than one window has pads.
func paddedLens(s modelShape) []int {
	lens := make([]int, s.b)
	for k := range lens {
		lens[k] = max(1, s.t-k*s.t/3)
	}
	return lens
}

// TestModelPadded: step 6 of tasks/12-finetune.md, the floor test against the
// CPU (derivation 8 there, derivation 6 of tasks/10b-gpu.md). On each small
// model (modelShapes), a padded batch of its b windows of t, 2t/3 and t/3
// rows padded to t, every third row of weight 0, the others of weight 1, the
// fine-tune's, or of 0.5 to 2 (spread), with each floor measured on the CPU
// first:
//   - every entry of every gradient of the GPU's LossGradPadded lies within
//     10·Δ of the CPU's, Δ the floor of that parameter's gradient through the
//     CPU's LossGradPadded; the loss lies within 10·Δ of the CPU's, Δ the
//     floor of the scored rows' losses;
//   - LossPadded gives LossGradPadded's loss to the bit, and the CPU's W to
//     the bit, sends only the rows of weight > 0 through the head, and adds
//     no gradient;
//   - two runs from ZeroGrad give the same bits.
//
// It logs the largest ratios of an error to 10·Δ.
func TestModelPadded(t *testing.T) {
	ctx := testContext(t)
	for _, s := range modelShapes {
		for _, spreads := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s_spread%v", s.name(s.t), spreads), func(t *testing.T) {
				m := s.model()
				p, _ := conversations(2, s.c.V, s.t, paddedLens(s))
				if spreads {
					p = spread(p)
				}
				cpuGrads, deltas := passFloor(m, []uint64{3}, func() { m.LossGradPadded(p) })
				_, lossDelta := floor(m, func() []float64 { return scoredLosses(m, p) })
				cpuLoss := m.LossGradPadded(p)
				m.ZeroGrad()
				_, cpuWeight := m.LossPadded(p)

				g := gpuModel(t, ctx, m)
				loss := g.LossGradPadded(p)
				once := grads(m)
				ratio := gradsWithin(t, once, cpuGrads, deltas)
				if err := math.Abs(loss - cpuLoss); !(err <= testutil.FloorFactor*lossDelta) {
					t.Errorf("loss: the GPU's %.9f, the CPU's %.9f, past 10·Δ = %.3g", loss, cpuLoss, testutil.FloorFactor*lossDelta)
				}
				t.Logf("the gradients' Δ: %.3g to %.3g; the largest error is %.3f of 10·Δ. The rows' losses: Δ = %.3g, the mean %.3f of 10·Δ",
					slices.Min(deltas), slices.Max(deltas), ratio, lossDelta, math.Abs(loss-cpuLoss)/(testutil.FloorFactor*lossDelta))

				mean, weight := g.LossPadded(p)
				if mean != loss || weight != cpuWeight {
					t.Errorf("LossPadded: %v of weight %v; want LossGradPadded's %v, and the CPU's weight %v", mean, weight, loss, cpuWeight)
				}
				if want := scoredRows(p); !slices.Equal(g.batch.Rows, want) {
					t.Errorf("LossPadded sent the rows %v through the head, want those of weight > 0, %v", g.batch.Rows, want)
				}
				for i, gr := range grads(m) {
					sameFloats(t, fmt.Sprintf("gradient %d after LossPadded", i), gr, once[i])
				}

				g.ZeroGrad()
				if again := g.LossGradPadded(p); again != loss {
					t.Errorf("two runs: losses %v and %v", loss, again)
				}
				for i, gr := range grads(m) {
					sameFloats(t, fmt.Sprintf("two runs, gradient %d", i), gr, once[i])
				}
			})
		}
	}
}

// TestModelPaddedIsLossGrad: gpt's TestPaddedIsLossGrad on the GPU, on each
// small model (modelShapes). LossGrad's windows, given whole at T = Config.T
// with every weight 1, give LossGradPadded LossGrad's loss and gradient, to
// the bit: W = n exactly, so each coefficient is LossGrad's float32(1/n),
// the pass is LossGrad's, and the loss adds the same terms 1·ℓ_r in the same
// order (train).
func TestModelPaddedIsLossGrad(t *testing.T) {
	ctx := testContext(t)
	for _, s := range modelShapes {
		t.Run(s.name(s.c.T), func(t *testing.T) {
			ids, ends := ends(2, s.c, s.b)
			p := gpt.Padded{T: s.c.T}
			for _, e := range ends {
				p.X = append(p.X, ids[e-s.c.T:e]...)
				p.Y = append(p.Y, ids[e-s.c.T+1:e+1]...)
			}
			p.W = slices.Repeat([]float32{1}, len(p.X))
			m := s.model()
			g := gpuModel(t, ctx, m)
			loss := g.LossGrad(ids, ends)
			want := grads(m)
			g.ZeroGrad()
			if padded := g.LossGradPadded(p); padded != loss {
				t.Errorf("LossGrad %v, LossGradPadded %v", loss, padded)
			}
			for i, gr := range grads(m) {
				sameFloats(t, fmt.Sprintf("gradient %d", i), gr, want[i])
			}
		})
	}
}

// TestModelPaddedAlone: derivation 3 of tasks/12-finetune.md on the GPU,
// done-when 3, at gpt's TestPaddedAlone's shape and windows: five windows of
// 27, 1, 14, 22 and 5 rows padded to t = 27 < T = 32, on randomModel's
// weights.
//   - Each window's loss in the batch, its weights alone kept, is its loss
//     alone, at its own length, to the bit, from LossPadded and from
//     LossGradPadded, with its weight: a row reads its own window alone, and
//     no kernel's order of sums depends on t (TestModelCausality).
//   - The batch's mean is Σ_b W_b·L_b / Σ_b W_b within 10⁻¹², and its weight
//     Σ_b W_b exactly.
//   - Its gradient is Σ_b (W_b/W)·g_b, the windows' own on the GPU, every
//     entry within 10·Δ, Δ the floor of the CPU's gradient of the batch.
func TestModelPaddedAlone(t *testing.T) {
	ctx := testContext(t)
	c := gpt.Config{V: 50, T: 32, D: 32, Heads: 4, L: 2}
	lens := []int{27, 1, 14, 22, 5}
	p, alone := conversations(3, c.V, 27, lens)
	m := randomModel(c)
	_, deltas := passFloor(m, []uint64{3}, func() { m.LossGradPadded(p) })
	g := gpuModel(t, ctx, m)

	var sum, total float64 // Σ_b W_b·L_b, Σ_b W_b
	gs, wb := make([][][]float32, len(alone)), make([]float64, len(alone))
	for b, a := range alone {
		mean, weight := g.LossPadded(a)
		wb[b] = weight
		if got, w := g.LossPadded(only(p, b)); got != mean || w != weight {
			t.Errorf("window %d of %d rows: in the batch %v of weight %v, alone %v of %v", b, lens[b], got, w, mean, weight)
		}
		if got := g.LossGradPadded(only(p, b)); got != mean {
			t.Errorf("window %d of %d rows: LossGradPadded in the batch %v, alone %v", b, lens[b], got, mean)
		}
		g.ZeroGrad()
		g.LossGradPadded(a)
		gs[b] = grads(m)
		g.ZeroGrad()
		sum, total = sum+weight*mean, total+weight
	}
	mean, weight := g.LossPadded(p)
	if want := sum / total; weight != total || !(math.Abs(mean-want) <= 1e-12*want) {
		t.Errorf("the batch's mean %.17g of weight %v, Σ W_b·L_b / Σ W_b = %.17g of %v", mean, weight, want, total)
	}

	g.LossGradPadded(p)
	want := make([][]float64, len(deltas))
	for i := range want {
		want[i] = make([]float64, len(gs[0][i]))
		for j := range want[i] {
			for b, gb := range gs {
				want[i][j] += wb[b] / total * float64(gb[i][j])
			}
		}
	}
	t.Logf("the gradients: the largest error is %.3g of 10·Δ", gradsWithin(t, grads(m), want, deltas))
}

// TestModelPaddedKeepsIDs: LossPadded leaves the caller's batch as it was,
// though an evaluation after it fills the model's own batch again (the phase
// review of tasks/12-finetune.md): the batch's ids are the same after a
// LossAt, and a second LossPadded gives the first's loss, to the bit.
func TestModelPaddedKeepsIDs(t *testing.T) {
	ctx := testContext(t)
	c := gpt.Config{V: 50, T: 32, D: 32, Heads: 4, L: 2}
	p, _ := conversations(5, c.V, 27, []int{27, 9, 14})
	g := gpuModel(t, ctx, randomModel(c))
	ids := slices.Clone(p.X)
	mean, _ := g.LossPadded(p)
	text := make([]uint16, 3*c.T)
	rng := tensor.NewRNG(6)
	for i := range text {
		text[i] = uint16(rng.IntN(c.V))
	}
	pos := make([]int, len(text)-1)
	for i := range pos {
		pos[i] = i + 1
	}
	g.LossAt(text, pos, c.T/2)
	if !slices.Equal(p.X, ids) {
		t.Fatalf("an evaluation after LossPadded changed the batch's ids")
	}
	if again, _ := g.LossPadded(p); again != mean {
		t.Errorf("LossPadded after an evaluation = %v, before it %v", again, mean)
	}
}

// TestModelPaddedZeroWeights: derivations 1 and 3 of tasks/12-finetune.md on
// the GPU, on each small model. Other targets on the rows of weight 0, and
// other inputs on the pads, give LossGradPadded the same loss and gradient,
// to the bit: a row of weight 0 gets a coefficient of exactly 0, and a pad
// on the right reaches no row before it.
func TestModelPaddedZeroWeights(t *testing.T) {
	ctx := testContext(t)
	for _, s := range modelShapes {
		t.Run(s.name(s.t), func(t *testing.T) {
			lens := paddedLens(s)
			p, _ := conversations(2, s.c.V, s.t, lens)
			q := gpt.Padded{X: slices.Clone(p.X), Y: slices.Clone(p.Y), T: p.T, W: p.W}
			moved := 0
			for r, w := range p.W {
				if w == 0 {
					q.Y[r] = (q.Y[r] + 1) % uint16(s.c.V)
					moved++
				}
				if r%p.T >= lens[r/p.T] {
					q.X[r] = (q.X[r] + 2) % uint16(s.c.V)
					moved++
				}
			}
			if moved == 0 {
				t.Fatal("no target of weight 0 and no pad to move")
			}
			m := s.model()
			g := gpuModel(t, ctx, m)
			loss := g.LossGradPadded(p)
			want := grads(m)
			g.ZeroGrad()
			if other := g.LossGradPadded(q); other != loss {
				t.Errorf("loss %v, with other targets of weight 0 and other pads %v", loss, other)
			}
			for i, gr := range grads(m) {
				sameFloats(t, fmt.Sprintf("gradient %d with other targets of weight 0 and other pads", i), gr, want[i])
			}
		})
	}
}

// TestModelPaddedGradCheck: gpt's gradient check (derivation 11 of
// tasks/07-gpt.md) through the GPU's LossGradPadded (D9 of
// tasks/12-finetune.md), as gpt's TestPaddedGradCheck runs it on the CPU:
// windows of 4, 2 and 3 rows padded to t = 4 < T = 5, with rows of weight 0,
// at gpt.New's weights, L = 2, tied and untied, with RoPE, whose positions
// start again in every window, and grown by three rows (gpt.Model.Grow), as
// a fine-tune's model is. The loss differentiated is LossPadded's, which
// gives LossGradPadded's loss to the bit. Under -short only the first two
// run, at L = 1. No gradient is 0.
func TestModelPaddedGradCheck(t *testing.T) {
	ctx := testContext(t)
	small := gpt.Config{V: 7, T: 5, D: 12, Heads: 3, L: 2}
	untied, rope := small, small
	untied.Untied, rope.Pos = true, "rope"
	cases := []struct {
		c    gpt.Config
		grow int
	}{{small, 0}, {untied, 0}, {rope, 0}, {small, 3}}
	if testing.Short() {
		cases = cases[:2]
		for i := range cases {
			cases[i].c.L = 1
		}
	}
	for _, tt := range cases {
		name := shapeName(tt.c, 3, 4)
		if tt.grow > 0 {
			name += fmt.Sprintf("_grown%d", tt.grow)
		}
		t.Run(name, func(t *testing.T) {
			m := gpt.New(tt.c, tensor.NewRNG(1))
			if tt.grow > 0 {
				m.Grow(tt.grow)
			}
			g := gpuModel(t, ctx, m)
			p, _ := conversations(2, m.Config.V, 4, []int{4, 2, 3})
			f := func() float64 {
				mean, _ := g.LossPadded(p)
				return mean
			}
			if loss, alone := g.LossGradPadded(p), f(); loss != alone {
				t.Fatalf("LossGradPadded's loss %v, and LossPadded's %v", loss, alone)
			}
			var worst float64
			for i, q := range m.Params() {
				err := testutil.GradCheck(f, q.W.Data, q.Grad.Data, testutil.GradStepGPT)
				if testutil.Larger(err, worst) {
					worst = err
				}
				if testutil.IsZero(q.Grad.Data) {
					t.Errorf("the gradient of parameter %d is 0", i)
				}
			}
			t.Logf("largest error %.1e", worst)
			if !(worst <= testutil.GradTolDeep) {
				t.Errorf("largest error %v, want ≤ %v", worst, testutil.GradTolDeep)
			}
		})
	}
}
