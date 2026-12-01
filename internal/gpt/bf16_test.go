package gpt

import (
	"slices"
	"testing"

	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// bf is x rounded to bf16 to nearest, a new contiguous tensor: the operand
// that a product of D12 of tasks/11-modern.md reads.
func bf(x *tensor.Tensor) *tensor.Tensor { return tensor.RoundBF16Into(nil, x) }

// TestBF16 is Config.BF16 (D12 of tasks/11-modern.md). A model's gradient
// check does not apply to a pass that rounds, whose loss is a step function
// of its weights, so the test checks each product instead: nn's tests check
// those of Linear and of attention's heads, and this one the head's, and that
// the option reaches every layer.
//   - Every block's Proj, Out, Fc₁, Fc₂ and attention's heads have BF16 as
//     the Config has it, in GPT-2's layout and with the three options.
//   - A seed gives the same weights with BF16 and without: it draws nothing.
//   - After LossGrad of an untied model, the logits are bf(Y)·bf(H)ᵀ, H's
//     gradient from 0 is bf(dZ)ᵀ·bf(Y), and dY is bf(dZ)·bf(H), to the bit,
//     and Y, dZ and H are left unrounded: each holds numbers that are not
//     bf16 numbers, so no product rounded them in place.
//   - The logits differ from those of the model without BF16, and LogitsAt
//     gives Forward's rows, to the bit, as without it (D9 of tasks/10-gpt2.md).
func TestBF16(t *testing.T) {
	for _, c := range []Config{untied(small(2)), untied(rms(swiglu(rope(small(2)))))} {
		plain := New(c, tensor.NewRNG(1))
		m := New(bf16(c), tensor.NewRNG(1))
		for _, x := range []*Model{plain, m} {
			for l, b := range x.Blocks {
				for _, on := range []bool{b.Attn.BF16, b.Attn.Proj.BF16, b.Attn.Out.BF16, b.Fc1.BF16, b.Fc2.BF16} {
					if on != x.Config.BF16 {
						t.Errorf("%s: block %d has a layer with BF16 %t", options(x.Config), l, on)
					}
				}
			}
		}
		for i, p := range m.Params() {
			if !testutil.SameBits(p.W.Data, plain.Params()[i].W.Data) {
				t.Errorf("%s: parameter %d differs from the model's without BF16", options(m.Config), i)
			}
		}

		ids, ends := batch(3, c, 2)
		m.ZeroGrad()
		m.LossGrad(ids, ends)
		y, dz := tensor.CopyInto(nil, m.y), tensor.CopyInto(nil, m.dz)
		z := tensor.MatMul(bf(y), bf(tensor.TransposeInto(nil, m.Head.W)))
		dh := tensor.MatMul(bf(tensor.TransposeInto(nil, dz)), bf(y))
		for i := range dh.Data {
			dh.Data[i] += 0 // as Backward adds into a Grad of 0
		}
		dy := tensor.MatMul(bf(dz), bf(m.Head.W))
		for _, k := range []struct {
			name      string
			got, want *tensor.Tensor
		}{{"Z", m.z, z}, {"H's gradient", m.Head.Grad, dh}, {"dY", m.dy, dy}} {
			if !slices.Equal(k.got.Shape, k.want.Shape) || !testutil.SameBits(k.got.Data, k.want.Data) {
				t.Errorf("%s: %s is not the product of the rounded operands", options(m.Config), k.name)
			}
		}
		for i, x := range []*tensor.Tensor{m.y, m.dz, m.Head.W} {
			if slices.Equal(x.Data, bf(x).Data) {
				t.Errorf("%s: %s holds bf16 numbers alone: rounded in place", options(m.Config), []string{"Y", "dZ", "H"}[i])
			}
		}

		window := ids[:2*c.T] // two windows
		logits := tensor.CopyInto(nil, m.Forward(window, c.T))
		if testutil.SameBits(logits.Data, plain.Forward(window, c.T).Data) {
			t.Errorf("%s: the logits are the model's without BF16", options(m.Config))
		}
		rows := []int{2*c.T - 1, 0, c.T}
		got := m.LogitsAt(window, c.T, rows)
		for k, r := range rows {
			if !testutil.SameBits(got.Data[k*c.V:(k+1)*c.V], logits.Data[r*c.V:(r+1)*c.V]) {
				t.Errorf("%s: LogitsAt's row %d is not Forward's row %d", options(m.Config), k, r)
			}
		}
	}
}
