package tensor

import (
	"math"
	"slices"
	"testing"
)

// normals returns the first n samples of NewRNG(seed).Normal().
func normals(seed uint64, n int) []float64 {
	r := NewRNG(seed)
	zs := make([]float64, n)
	for i := range zs {
		zs[i] = r.Normal()
	}
	return zs
}

// TestRNGSeed checks that a seed fixes the sequence, and that different seeds
// give different ones (an RNG that ignored its seed would pass the first check).
func TestRNGSeed(t *testing.T) {
	const n = 100
	seeds := []uint64{0, 1, 2, 1 << 63}
	seqs := make([][]float64, len(seeds))
	for i, s := range seeds {
		seqs[i] = normals(s, n)
		if !slices.Equal(seqs[i], normals(s, n)) {
			t.Errorf("seed %d: two runs differ", s)
		}
		for j := range i {
			if slices.Equal(seqs[i], seqs[j]) {
				t.Errorf("seeds %d and %d give the same sequence", s, seeds[j])
			}
		}
	}
}

// TestNormalMoments compares the moments of 10⁶ samples with those of N(0, 1).
// Each estimate is an average of N terms f(Z) and must lie within 5 standard
// errors √(Var f(Z) / N) of E[f(Z)] (derivation 3). The seed is fixed, so the
// test is deterministic.
//
// The pair moment E[Z₀Z₁] = 0 is taken within Box–Muller pairs. It catches a
// broken cached sample: if Z₁ repeated Z₀, every other moment would still pass.
func TestNormalMoments(t *testing.T) {
	const n = 1_000_000
	r := NewRNG(1)
	var sum1, sum2, sum4, sumPair float64
	for range n / 2 {
		z0, z1 := r.Normal(), r.Normal() // one Box–Muller pair
		sumPair += z0 * z1
		for _, z := range [...]float64{z0, z1} {
			sum1 += z
			sum2 += z * z
			sum4 += z * z * z * z
		}
	}

	tests := []struct {
		name  string
		sum   float64 // Σ f(Z) over N terms
		terms float64 // N
		want  float64 // E[f(Z)]
		varF  float64 // Var f(Z)
	}{
		{"mean E[z]", sum1, n, 0, 1},
		{"variance E[z²]", sum2, n, 1, 2},      // E[z⁴] − 1
		{"4th moment E[z⁴]", sum4, n, 3, 96},   // E[z⁸] − E[z⁴]² = 105 − 9
		{"pair E[z₀z₁]", sumPair, n / 2, 0, 1}, // E[z₀²]·E[z₁²]
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, se := tt.sum/tt.terms, math.Sqrt(tt.varF/tt.terms)
			if math.Abs(got-tt.want) > 5*se {
				t.Errorf("got %.5f, want %v ± %.5f (5 standard errors)", got, tt.want, 5*se)
			}
		})
	}
}

// TestRandn checks that Randn fills Data in row-major order with the next
// Size() samples of r, rounded to float32. The calls share one RNG, so they
// must read one continuous sequence, including the Box–Muller sample cached
// between the first and the second call.
func TestRandn(t *testing.T) {
	shapes := [][]int{{3}, nil, {2, 0}, {2, 2}}
	r, want := NewRNG(7), NewRNG(7)
	for _, shape := range shapes {
		x := Randn(r, shape...)
		if !slices.Equal(x.Shape, shape) {
			t.Errorf("Shape = %v, want %v", x.Shape, shape)
		}
		for i, v := range x.Data {
			if w := float32(want.Normal()); v != w {
				t.Errorf("shape %v: Data[%d] = %v, want %v", shape, i, v, w)
			}
		}
	}

	testPanics(t, []panicCase{
		{"negative dimension", func() { Randn(NewRNG(1), 2, -1) }},
	})
}
