package tensor

import (
	"fmt"
	"math"
	"math/rand/v2"
)

// RNG draws normal and uniform samples for weight initialization and data.
// Make one with NewRNG; the zero value is not usable. It is not safe for
// concurrent use.
type RNG struct {
	src      *rand.Rand // uniform samples from a PCG generator
	spare    float64    // Z₁ of the last Box–Muller pair, valid if hasSpare
	hasSpare bool
}

// NewRNG returns an RNG seeded with seed. Two RNGs with the same seed return
// the same sequence; different seeds give different sequences.
func NewRNG(seed uint64) *RNG {
	// PCG's 128-bit state is (hi, lo). The step state·mul + inc mod 2¹²⁸
	// carries only upward, so lo never depends on hi: a seed in hi would leave
	// the lo sequence the same for every seed. A seed in lo changes both.
	return &RNG{src: rand.New(rand.NewPCG(0, seed))}
}

// Normal returns a sample from N(0, 1) (derivation 3). Box–Muller turns two
// independent uniforms U₁ ∈ (0,1] and U₂ ∈ [0,1) into two independent normals:
//
//	R = √(−2 ln U₁), Θ = 2πU₂, Z₀ = R cos Θ, Z₁ = R sin Θ
//
// Normal returns Z₀ and caches Z₁ for the next call, so it draws two uniforms
// on every other call. |Z| ≤ √(2·53·ln 2) ≈ 8.6, because U₁ ≥ 2⁻⁵³.
func (r *RNG) Normal() float64 {
	if r.hasSpare {
		r.hasSpare = false
		return r.spare
	}
	u1 := 1 - r.src.Float64() // Float64 is in [0,1); ln 0 would be −∞
	u2 := r.src.Float64()
	radius := math.Sqrt(-2 * math.Log(u1))
	sin, cos := math.Sincos(2 * math.Pi * u2)
	r.spare, r.hasSpare = radius*sin, true
	return radius * cos
}

// Float64 returns a sample from U(0, 1), uniform on [0, 1) with 53 random
// bits, as math/rand/v2's Float64 gives it: mean 1/2, variance 1/12. It reads
// the same stream as Normal, so the samples depend on the seed and on the
// order of the calls to both.
func (r *RNG) Float64() float64 { return r.src.Float64() }

// IntN returns a sample from the integers 0, …, n−1, each with probability
// 1/n (up to the 53 bits of u): ⌊u·n⌋ for the next u = Float64(), so it reads
// one value of the same stream. u ≤ 1 − 2⁻⁵³ keeps the rounded u·n below n
// for every n up to 2⁵³. A shuffle, a draw of positions and a sample of a
// split all pick an index this way (phase 4).
//
// Panics unless n ≥ 1.
func (r *RNG) IntN(n int) int {
	if n < 1 {
		panic(fmt.Sprintf("tensor: IntN: n = %d, want n ≥ 1", n))
	}
	return int(r.Float64() * float64(n))
}

// Randn returns a new contiguous tensor of shape (d₀, …, dₙ₋₁) whose elements
// are the next d₀·…·dₙ₋₁ samples of r.Normal() in row-major order, rounded to
// float32.
//
// Panics if any dimension is negative.
func Randn(r *RNG, shape ...int) *Tensor {
	t := New(shape...)
	for i := range t.Data {
		t.Data[i] = float32(r.Normal())
	}
	return t
}
