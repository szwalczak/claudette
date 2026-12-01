package gpt

import (
	"fmt"
	"slices"
	"testing"

	"tolk/internal/nn"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// lora returns c with a LoRA of rank r beside each Proj and Out (derivation 7
// of tasks/12-finetune.md).
func lora(c Config, r int) Config {
	c.LoRA = r
	return c
}

// trained draws every B of m's LoRAs from N(0, (std/s)²) with seed, so that
// s·B has the std std at any rank, as if a fine-tune had moved them: at New's
// B = 0 a LoRA changes nothing, and A has no gradient.
func trained(m *Model, seed uint64, std float32) {
	rng := tensor.NewRNG(seed)
	for _, b := range m.Blocks {
		for _, l := range []*nn.Linear{b.Attn.Proj, b.Attn.Out} {
			copy(l.LoRA.B.W.Data, tensor.Randn(rng, l.LoRA.B.W.Shape...).Scale(std/l.LoRA.Scale).Data)
		}
	}
}

// TestLoRAStart (derivation 7 of tasks/12-finetune.md): New's model with LoRA
// is New's model without it at the same seed, to the bit: its Params start
// with the other's weights, in the same order, and then the adapters, A and
// B of each block's Proj and Out, A at rank r and B at 0. Its loss and every
// gradient of the other's parameters are the other's, at p = 0 and with
// dropout, whose masks' seed LoRA does not move; dA is 0 and dB is not.
// NumParams counts the adapters, 442,368 at GPT-2's shape and r = 8.
func TestLoRAStart(t *testing.T) {
	for _, c := range []Config{small(2), untied(small(2)), dropped(small(2)), rope(grouped(Config{V: 7, T: 5, D: 16, Heads: 4, L: 2}, 2))} {
		plain, with := New(c, tensor.NewRNG(1)), New(lora(c, 3), tensor.NewRNG(1))
		ps, ws := plain.Params(), with.Params()
		ad := with.Adapters()
		if len(ws) != len(ps)+len(ad) || len(ad) != 4*c.L || !slices.Equal(ws[len(ps):], ad) {
			t.Fatalf("%+v: %d parameters with LoRA, %d without and %d adapters, want them after the others", c, len(ws), len(ps), len(ad))
		}
		for i, p := range ps {
			if !slices.Equal(ws[i].W.Data, p.W.Data) {
				t.Errorf("%+v: parameter %d differs from the model without LoRA", c, i)
			}
		}
		_, kv := c.KV()
		for i, b := range with.Blocks {
			for j, l := range []*nn.Linear{b.Attn.Proj, b.Attn.Out} {
				in, out := c.D, []int{c.D + 2*kv, c.D}[j]
				if a := ad[4*i+2*j]; a != l.LoRA.A || !slices.Equal(a.W.Shape, []int{in, 3}) {
					t.Errorf("%+v: adapter %d is not block %d's A of %d×3", c, 4*i+2*j, i, in)
				}
				if bm := ad[4*i+2*j+1]; bm != l.LoRA.B || !slices.Equal(bm.W.Shape, []int{3, out}) || !testutil.IsZero(bm.W.Data) {
					t.Errorf("%+v: adapter %d is not block %d's B of 3×%d at 0", c, 4*i+2*j+1, i, out)
				}
				if l.LoRA.Scale != float32(LoRAAlpha)/3 {
					t.Errorf("%+v: s = %v, want α/r = %v", c, l.LoRA.Scale, float32(LoRAAlpha)/3)
				}
			}
		}
		size := 0
		for _, p := range ws {
			size += len(p.W.Data)
		}
		if got := with.NumParams(); got != size || got != plain.NumParams()+loraCount(with.Config) {
			t.Errorf("%+v: NumParams %d, the parameters hold %d", c, got, size)
		}

		ids, ends := batch(2, c, 3)
		if a, b := plain.LossGrad(ids, ends), with.LossGrad(ids, ends); a != b {
			t.Errorf("%+v: loss %v with LoRA, %v without", c, b, a)
		}
		for i, p := range ps {
			if !slices.Equal(ws[i].Grad.Data, p.Grad.Data) {
				t.Errorf("%+v: the gradient of parameter %d differs from the model without LoRA", c, i)
			}
		}
		for i, p := range ad {
			if testutil.IsZero(p.Grad.Data) != (i%2 == 0) {
				t.Errorf("%+v: adapter %d has the gradient 0: %v, want dA = 0 and dB ≠ 0", c, i, testutil.IsZero(p.Grad.Data))
			}
		}
	}

	gpt2 := Config{V: 50257 + 3, T: 1024, D: 768, Heads: 12, L: 12, LoRA: 8}
	if got := loraCount(gpt2); got != 442368 {
		t.Errorf("GPT-2's adapters at r = 8: %d numbers, want 442,368", got)
	}
	if plain := New(small(1), tensor.NewRNG(1)); plain.Adapters() != nil {
		t.Error("a model without LoRA has adapters")
	}
}

// TestGradCheckLoRA: a model with LoRA whose B are not 0 passes derivation
// 11's check of tasks/07-gpt.md as any model does, every parameter, the
// adapters' A and B among them, tied and untied, with dropout, RoPE, fewer
// heads of keys and values, and at the scales 8/3 and 8 (r = 3 and 1).
func TestGradCheckLoRA(t *testing.T) {
	for _, tt := range []struct {
		c    Config
		long bool
	}{
		{lora(small(1), 3), false},
		{lora(small(2), 3), false},
		{lora(small(2), 1), false},
		{lora(untied(small(2)), 3), false},
		{lora(dropped(small(2)), 3), false},
		{lora(rope(Config{V: 7, T: 5, D: 16, Heads: 4, L: 2, KVHeads: 2}), 3), false},
		{lora(small(3), 3), true},
	} {
		if tt.long && testing.Short() {
			continue
		}
		m := New(tt.c, tensor.NewRNG(1))
		trained(m, 2, 0.3)
		checkGrads(t, m)
	}
}

// TestMerge (derivation 7 of tasks/12-finetune.md): Merge folds each LoRA
// into its matrix and leaves a model without LoRA, whose Config and Params
// are those of the model without it; its logits lie within the noise floor
// of the unmerged model's (FloorFactor·Δ, derivation 6 of tasks/10b-gpu.md),
// and New's model of the merged Config, given its weights, gives its logits
// to the bit. Merge ends the pass, and leaves a model without LoRA as it was.
func TestMerge(t *testing.T) {
	for _, c := range []Config{small(2), untied(small(2)), rope(grouped(Config{V: 7, T: 5, D: 16, Heads: 4, L: 2}, 2))} {
		m := New(lora(c, 3), tensor.NewRNG(1))
		trained(m, 2, 0.3)
		x := testutil.RandomText(tensor.NewRNG(3), 3*c.T, c.V)
		var ws []*[]float32
		for _, p := range m.Params() {
			ws = append(ws, &p.W.Data)
		}
		before, delta := testutil.Floor(ws, testutil.Nudged(ws, 4), func() []float32 { return m.Forward(x, c.T).Data })
		ids, ends := batch(5, c, 2)
		m.LossGrad(ids, ends)
		base := m.Params()[:len(m.Params())-len(m.Adapters())]

		m.Merge()
		if m.Config != c || m.Adapters() != nil || !slices.Equal(m.Params(), base) {
			t.Fatalf("%+v: after Merge, Config %+v and %d parameters, want the model without LoRA", c, m.Config, len(m.Params()))
		}
		testutil.MustPanicWith(t, "Backward after Merge", "gpt: Backward: no Forward", func() { m.Backward(tensor.New(2*c.T, c.V)) })
		after := slices.Clone(m.Forward(x, c.T).Data)
		d := testutil.MaxDiff(after, before)
		t.Logf("%+v: the merged logits lie %.1e from the unmerged, Δ = %.1e", c, d, delta)
		if !(d <= testutil.FloorFactor*delta) {
			t.Errorf("%+v: the merged logits lie %v from the unmerged, want ≤ %d·Δ = %v", c, d, testutil.FloorFactor, testutil.FloorFactor*delta)
		}

		fresh := New(c, tensor.NewRNG(9))
		for i, p := range m.Params() {
			copy(fresh.Params()[i].W.Data, p.W.Data)
		}
		if !slices.Equal(fresh.Forward(x, c.T).Data, after) {
			t.Errorf("%+v: New's model of the merged weights gives other logits", c)
		}
		w := slices.Clone(m.Blocks[0].Attn.Proj.W.W.Data)
		m.Merge()
		if !slices.Equal(m.Blocks[0].Attn.Proj.W.W.Data, w) {
			t.Errorf("%+v: a second Merge changed the weights", c)
		}
	}
}

// TestGenerateLoRA: a model with LoRA, its B not 0, draws through its cache
// from the last row of Forward over each window, to the bit, as
// TestGenerateIsForward has it of every model: Extend runs each Linear's
// Forward, and with it the LoRA's, on the new rows alone. Tied and untied,
// with RoPE and fewer heads of keys and values, at prompts of 1, T − 1 and
// more than T ids, both shifts.
func TestGenerateLoRA(t *testing.T) {
	base := Config{V: 7, T: 8, D: 16, Heads: 4, L: 2, Std: 1, LoRA: 3}
	for _, c := range []Config{base, untied(base), rope(grouped(base, 2))} {
		m, ref := New(c, tensor.NewRNG(1)), New(c, tensor.NewRNG(1))
		trained(m, 2, 0.3)
		trained(ref, 2, 0.3)
		text := testutil.RandomText(tensor.NewRNG(2), 2*c.T, c.V)
		for _, p := range []int{1, c.T - 1, c.T + 3} {
			for _, shift := range []int{c.T / 2, 1} {
				want, logits := byHand(ref, tensor.NewRNG(3), text[:p], 3*c.T, nil, shift)
				drawsAsByHand(t, fmt.Sprintf("%+v, a prompt of %d, shift %d", c, p, shift),
					m, m.generate(tensor.NewRNG(3), text[:p], nil, shift), want, logits)
			}
		}
	}
}
