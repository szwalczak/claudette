package optim

import (
	"slices"
	"testing"

	"tolk/internal/nn"
	"tolk/internal/tensor"
)

// param returns a Param of the shape with W and Grad drawn N(0, 1) from rng.
func param(rng *tensor.RNG, shape ...int) *nn.Param {
	p := nn.NewParam(tensor.Randn(rng, shape...))
	copy(p.Grad.Data, tensor.Randn(rng, shape...).Data)
	return p
}

// redraw draws every Grad of params again, N(0, 1) from rng: the gradients of
// the next step.
func redraw(rng *tensor.RNG, params []*nn.Param) {
	for _, p := range params {
		copy(p.Grad.Data, tensor.Randn(rng, p.Grad.Shape...).Data)
	}
}

// copies returns copies of the weights and of the gradients of params.
func copies(params []*nn.Param) (ws, gs [][]float32) {
	for _, p := range params {
		ws, gs = append(ws, slices.Clone(p.W.Data)), append(gs, slices.Clone(p.Grad.Data))
	}
	return ws, gs
}

// clones returns new Params with copies of the weights of params, and zero
// gradients.
func clones(params []*nn.Param) []*nn.Param {
	c := make([]*nn.Param, len(params))
	for i, p := range params {
		c[i] = nn.NewParam(tensor.FromSlice(slices.Clone(p.W.Data), p.W.Shape...))
	}
	return c
}

// TestDecayed (derivation 10): a parameter of rank ≥ 2 is decayed, a vector
// is not; so of phase 4's layers an embedding table and a weight matrix are,
// and a bias is not.
func TestDecayed(t *testing.T) {
	rng := tensor.NewRNG(1)
	linear := nn.NewLinear(3, 2, 1, rng)
	tests := []struct {
		name string
		p    *nn.Param
		want bool
	}{
		{"a vector of 3", param(rng, 3), false},
		{"a vector of 1", param(rng, 1), false},
		{"a 2×3 matrix", param(rng, 2, 3), true},
		{"a 1×1 matrix", param(rng, 1, 1), true},
		{"a tensor of rank 3", param(rng, 2, 1, 3), true},
		{"an embedding table", nn.NewEmbedding(5, 2, rng).Table, true},
		{"a linear layer's W", linear.W, true},
		{"a linear layer's bias", linear.B, false},
	}
	for _, tt := range tests {
		if got := Decayed(tt.p); got != tt.want {
			t.Errorf("Decayed(%s, shape %v) = %v, want %v", tt.name, tt.p.W.Shape, got, tt.want)
		}
	}
}

// deepParams returns parameters of the shapes of the main deep network of
// tasks/05-deep.md (D13: V = 65, n = 8, d = 16, H = 128, L = 8, LayerNorm),
// 143,569 numbers: C, W₁ and b₁, then γ, β of every layer and W_l, b_l of the
// layers above, then W_out and b_out; their weights and gradients drawn
// N(0, 1) from the seed 1.
func deepParams() []*nn.Param {
	const v, nd, h, layers = 65, 128, 128, 8
	shapes := [][]int{{v, 16}, {nd, h}, {h}}
	for l := range layers {
		shapes = append(shapes, []int{h}, []int{h})
		if l > 0 {
			shapes = append(shapes, []int{h, h}, []int{h})
		}
	}
	shapes = append(shapes, []int{h, v}, []int{v})
	rng := tensor.NewRNG(1)
	var params []*nn.Param
	for _, s := range shapes {
		params = append(params, param(rng, s...))
	}
	return params
}

// BenchmarkStep: one step of each optimizer over the parameters of the main
// deep network (deepParams).
func BenchmarkStep(b *testing.B) {
	params := deepParams()
	for _, bb := range []struct {
		name string
		opt  Optimizer
	}{
		{"SGD", NewSGD(params, 0, 0)},
		{"momentum", NewSGD(params, 0.9, 0)},
		{"Adam", NewAdam(params, AdamBeta1, AdamBeta2, 0)},
		{"AdamW", NewAdamW(params, AdamBeta1, AdamBeta2, 0.01)},
	} {
		b.Run(bb.name, func(b *testing.B) {
			for b.Loop() {
				bb.opt.Step(1e-9)
			}
		})
	}
}
