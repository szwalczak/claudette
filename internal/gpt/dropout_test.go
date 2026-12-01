package gpt

import (
	"fmt"
	"slices"
	"testing"

	"tolk/internal/dataset"
	"tolk/internal/nn"
	"tolk/internal/optim"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
	"tolk/internal/trainer"
)

// dropped returns c at the p of the plan's gradient checks, 0.2, the larger of D12's.
func dropped(c Config) Config {
	c.Dropout = 0.2
	return c
}

// hold gives m a fresh RNG of one seed, so that the next pass has the masks of the
// last one, which a gradient check needs (derivation 11). At p = 0 nothing draws from it.
func hold(m *Model) { m.drop = tensor.NewRNG(9) }

// train runs a few steps of AdamW on m and returns its log.
func train(m *Model, ids []uint16) []trainer.Point {
	ends := Windows(testutil.SpanRanges(1, len(ids)), m.Config.T)
	tc := trainer.Config{Batch: 2, Steps: 6, Every: 2, LR: optim.Constant(1e-3), Seed: 3}
	return trainer.Run(m, ids, ends, ends.List()[:5], optim.NewAdamW(m.Params(), optim.AdamBeta1, optim.AdamBeta2, 0.01), tc)
}

// TestDropoutDraws: D11. New's last draw seeds the masks and moves no draw of the
// weights, so the weights of one seed are the same at any p, to the bit. At p = 0
// New draws nothing more and the model has no RNG. Masks is that RNG, the model's
// own, which a checkpoint restores in place (D12 of tasks/08-tinystories.md).
func TestDropoutDraws(t *testing.T) {
	for _, c := range []Config{small(2), untied(small(2))} {
		a, b := tensor.NewRNG(1), tensor.NewRNG(1)
		plain, thinned := New(c, a), New(dropped(c), b)
		for i, p := range plain.Params() {
			if !slices.Equal(p.W.Data, thinned.Params()[i].W.Data) {
				t.Errorf("parameter %d differs with dropout", i)
			}
		}
		if plain.drop != nil || thinned.drop == nil {
			t.Fatalf("p = 0 has the RNG %v, p > 0 %v", plain.drop, thinned.drop)
		}
		if plain.Masks() != nil || thinned.Masks() != thinned.drop {
			t.Errorf("Masks is %p at p = 0 and %p at p > 0, want nil and the model's own %p", plain.Masks(), thinned.Masks(), thinned.drop)
		}
		seed := tensor.NewRNG(uint64(a.IntN(1 << 53)))
		if got, want := thinned.drop.Float64(), seed.Float64(); got != want {
			t.Errorf("the masks draw %v first, want %v, from New's next draw", got, want)
		}
		if got, want := b.Float64(), a.Float64(); got != want {
			t.Errorf("New with dropout left the rng at %v, want one draw past the weights, %v", got, want)
		}
	}
}

// TestDropoutForward: the passes of derivation 1 by hand. R on E at the p of the
// config, then each block's, all from one RNG in that order, and the gradient of the
// loss comes back through the same masks: LossGrad's numbers are those of a Forward
// and a Backward by hand, to the bit, and they are not the numbers of a pass without
// masks.
func TestDropoutForward(t *testing.T) {
	c := dropped(small(2))
	ids, ends := batch(2, c, 3)
	m, byHand := New(c, tensor.NewRNG(1)), New(c, tensor.NewRNG(1))
	hold(m)
	loss := m.LossGrad(ids, ends)

	x, y := byHand.cut(ids, ends)
	drop := tensor.NewRNG(9)
	pos := make([]int, len(x))
	for k := range pos {
		pos[k] = k % c.T
	}
	byHand.R = nn.NewDropout(c.Dropout)
	h := byHand.R.Forward(tensor.Add(byHand.Tok.Forward(x, 1), byHand.Pos.Forward(pos, 1)), drop)
	for _, b := range byHand.Blocks {
		h = b.Forward(h, c.T, drop)
	}
	byHand.y = byHand.Norm.Forward(h, true)
	z := tensor.MatMul(byHand.y, byHand.Head.W.Transpose(0, 1))
	dz := tensor.New(z.Shape...)
	want := nn.SoftmaxCrossEntropy(z, y, nil, dz)
	byHand.Backward(dz)
	if loss != want {
		t.Errorf("loss %v, by hand %v", loss, want)
	}
	if !slices.EqualFunc(grads(m), grads(byHand), slices.Equal) {
		t.Error("the gradient differs from the one by hand")
	}
	whole := New(c, tensor.NewRNG(1))
	whole.drop = nil
	if whole.LossGrad(ids, ends) == loss {
		t.Error("a pass without masks has the same loss")
	}
}

// TestBlockDropout: R₁ and R₂ sit at the ends of the branches, each of them over
// its branch alone and in that order: Y by hand, to the bit, with the stream between
// them untouched.
func TestBlockDropout(t *testing.T) {
	const p, n = 0.5, 5
	c := small(2)
	c.Dropout = p
	block := NewBlock(c, tensor.NewRNG(1))
	x := tensor.Randn(tensor.NewRNG(2), 2*n, c.D).Scale(0.03)
	y := block.Forward(x, n, tensor.NewRNG(3))

	byHand, drop := NewBlock(small(2), tensor.NewRNG(1)), tensor.NewRNG(3)
	u := tensor.Add(x, nn.NewDropout(p).Forward(byHand.Attn.Forward(byHand.LN1.Forward(x, true), n), drop))
	branch := byHand.Fc2.Forward(byHand.act.Forward(byHand.Fc1.Forward(byHand.LN2.Forward(u, true))))
	if want := tensor.Add(u, nn.NewDropout(p).Forward(branch, drop)); !slices.Equal(y.Data, want.Data) {
		t.Error("Y differs from the one by hand")
	}
}

// TestCausalMasks: changing token p of a window under one mask changes no row
// before p, as in TestCausal, since a mask works entry by entry, and the masks do not
// depend on the data.
func TestCausalMasks(t *testing.T) {
	c := dropped(small(2))
	m := New(c, tensor.NewRNG(1))
	ids := testutil.RandomText(tensor.NewRNG(2), c.T, c.V)
	pass := func(ids []uint16) []float32 { return m.forward(m.ints(ids), c.T, tensor.NewRNG(3), nil).Data }
	base := slices.Clone(pass(ids))
	for p := range c.T {
		changed := slices.Clone(ids)
		changed[p] = (ids[p] + 1) % uint16(c.V)
		if !slices.Equal(pass(changed)[:p*c.V], base[:p*c.V]) {
			t.Errorf("token %d changed a row before it", p)
		}
	}
}

// TestEvaluationHasNoMasks: an evaluation sees the whole network. Forward, Loss,
// Losses and Sample of a model at p > 0 are those of the model of p = 0 of one seed,
// to the bit, and they draw no mask, so they read the same before and after a
// LossGrad, whose masks they leave no trace of.
func TestEvaluationHasNoMasks(t *testing.T) {
	c := small(2)
	ids := testutil.RandomText(tensor.NewRNG(2), 30, c.V)
	pos := testutil.Span(1, len(ids))
	plain, m, untouched := New(c, tensor.NewRNG(1)), New(dropped(c), tensor.NewRNG(1)), New(dropped(c), tensor.NewRNG(1))

	if !slices.Equal(m.Forward(ids[:10], c.T).Data, plain.Forward(ids[:10], c.T).Data) {
		t.Error("Forward differs from the model without dropout")
	}
	loss := m.Loss(ids, pos)
	if want := plain.Loss(ids, pos); loss != want {
		t.Errorf("Loss = %v, without dropout %v", loss, want)
	}
	if !slices.Equal(m.Losses(ids, pos), plain.Losses(ids, pos)) {
		t.Error("Losses differ from the model without dropout")
	}
	sample := m.Sample(tensor.NewRNG(4), ids[:3], 10, nil)
	if !slices.Equal(sample, plain.Sample(tensor.NewRNG(4), ids[:3], 10, nil)) {
		t.Error("Sample differs from the model without dropout")
	}
	if got, want := m.drop.Float64(), untouched.drop.Float64(); got != want {
		t.Errorf("an evaluation drew from the masks' RNG: the next draw is %v, want %v", got, want)
	}

	m.LossGrad(ids, Windows(dataset.RangesOf(pos), c.T).List()[:2])
	if got := m.Loss(ids, pos); got != loss {
		t.Errorf("Loss = %v after a LossGrad, %v before", got, loss)
	}
	if !slices.Equal(m.Sample(tensor.NewRNG(4), ids[:3], 10, nil), sample) {
		t.Error("Sample differs after a LossGrad")
	}
}

// TestDropoutOffIsTheModel: step 4's model is the model at p = 0 to the bit: with no
// RNG every R is not there, so a model built at p > 0 whose RNG is taken away logs
// what the model of p = 0 logs, and its weights end the same.
func TestDropoutOffIsTheModel(t *testing.T) {
	c := small(2)
	ids := testutil.RandomText(tensor.NewRNG(2), 60, c.V)
	plain, off := New(c, tensor.NewRNG(1)), New(dropped(c), tensor.NewRNG(1))
	off.drop = nil
	if a, b := fmt.Sprint(train(plain, ids)), fmt.Sprint(train(off, ids)); a != b {
		t.Errorf("the logs differ:\n%s\n%s", a, b)
	}
	for i, p := range plain.Params() {
		if !slices.Equal(p.W.Data, off.Params()[i].W.Data) {
			t.Errorf("parameter %d differs", i)
		}
	}
}

// TestDropoutLog: one seed gives one sequence of masks, and a log to the byte; p > 0
// gives another log than p = 0, and another seed another, from the first step, while
// step 0, which is an evaluation of the same weights, stays.
func TestDropoutLog(t *testing.T) {
	c := dropped(small(2))
	ids := testutil.RandomText(tensor.NewRNG(2), 60, c.V)
	run := func(c Config, seed uint64) []trainer.Point {
		m := New(c, tensor.NewRNG(1))
		m.drop = tensor.NewRNG(seed)
		return train(m, ids)
	}
	log := run(c, 5)
	if fmt.Sprint(log) != fmt.Sprint(run(c, 5)) {
		t.Error("two runs of one seed differ")
	}
	for name, other := range map[string][]trainer.Point{"another seed": run(c, 6), "p = 0": run(small(2), 5)} {
		if fmt.Sprint(other[0]) != fmt.Sprint(log[0]) {
			t.Errorf("%s: step 0 is %+v, want %+v", name, other[0], log[0])
		}
		if other[1].Batch == log[1].Batch {
			t.Errorf("%s: the same batch loss %v at step %d", name, log[1].Batch, log[1].Step)
		}
	}
	m, again := New(c, tensor.NewRNG(1)), New(c, tensor.NewRNG(1))
	if fmt.Sprint(train(m, ids)) != fmt.Sprint(train(again, ids)) {
		t.Error("two models of one seed differ: New does not fix the masks")
	}
}

// TestDropoutThins: at p > 0 the batch's loss is that of a thinned network, higher
// than the whole one's on a model that has learned one batch, and each call of
// LossGrad has masks of its own.
func TestDropoutThins(t *testing.T) {
	c := dropped(small(2))
	m := New(c, tensor.NewRNG(1))
	ids, ends := batch(2, c, 2)
	opt := optim.NewAdamW(m.Params(), optim.AdamBeta1, optim.AdamBeta2, 0)
	var loss float64
	for range 300 {
		m.ZeroGrad()
		loss = m.LossGrad(ids, ends)
		opt.Step(3e-3)
	}
	if again := m.LossGrad(ids, ends); again == loss {
		t.Errorf("two LossGrads gave the same loss %v: the same masks", loss)
	}
	x, y := m.cut(ids, ends)
	if whole := nn.SoftmaxCrossEntropy(m.forward(x, c.T, nil, nil), y, nil, nil); !(whole < loss) {
		t.Errorf("the whole network's loss %v, the thinned one's %v, want it below", whole, loss)
	}
}
