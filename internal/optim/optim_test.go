package optim

import (
	"testing"

	"llm/internal/nn"
	"llm/internal/tensor"
)

// param returns a Param of the shape with W and Grad drawn N(0, 1) from rng.
func param(rng *tensor.RNG, shape ...int) *nn.Param {
	p := nn.NewParam(tensor.Randn(rng, shape...))
	copy(p.Grad.Data, tensor.Randn(rng, shape...).Data)
	return p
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
