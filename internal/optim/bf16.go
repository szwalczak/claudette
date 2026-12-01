package optim

import (
	"sync/atomic"

	"tolk/internal/tensor"
)

// BF16 stores the parameters of an Adam in bf16 (D12 and derivation 7 of
// tasks/11-modern.md): it rounds every number of every parameter to bf16, to
// nearest, when it is made, and after each step of the Adam it wraps, to
// nearest or stochastically. The passes then compute in float32 on numbers
// that bf16 holds, and the moments stay float32. It is "bf16-weights" and
// "bf16-weights-sr" of the recipe's Precision, which wraps an AdamW.
//
// A step takes a weight w₀, a bf16 number, to Adam's w₁ = w₀ − u in float32,
// and then to w₂, w₁ rounded:
//   - to nearest, w₂ is the bf16 neighbor of w₁ nearer to it, ties to even
//     (tensor.RoundBF16). The update is lost, w₂ = w₀, when w₁ lies within
//     half the gap from w₀ to its neighbor on w₁'s side: |u| < ulp(w₀)/2,
//     where at a power of two the gap below is half the gap above;
//   - stochastically, w₂ is the upper neighbor of |w₁| with probability f,
//     the fraction of the gap by which |w₁| lies past the lower one, and the
//     lower one otherwise (tensor.StochasticBF16), so E[w₂] = w₁: an update
//     below half an ulp survives in expectation. Its 16 random bits are a
//     hash of (seed, Adam's step count, the parameter's index, the number's
//     index), so a step rounds alike on any number of cores, and a checkpoint
//     needs no state of the rounding: Adam's count is in Adam's.
//
// It counts, from step to step, the numbers that Adam's step moved, w₁ ≠ w₀,
// and of those the ones that the rounding took back, w₂ = w₀: the updates
// lost (Lost). MarshalBinary and UnmarshalBinary are the Adam's: the weights
// are a checkpoint's own, and in bf16 already.
type BF16 struct {
	adam        *Adam
	stochastic  bool
	seed        uint64
	before      [][]float32 // the weights before a step, w₀, one slice per parameter
	lost, moved atomic.Int64
}

// NewBF16 returns o storing its parameters in bf16, rounded after each step
// to nearest, or with stochastic by bits drawn from seed, and rounds every
// parameter of o to bf16, to nearest, now: so the first pass reads bf16
// numbers. It keeps o, which the caller must not step itself, and allocates
// a copy of the parameters' size, for the count of the updates lost.
func NewBF16(o *Adam, stochastic bool, seed uint64) *BF16 {
	b := &BF16{adam: o, stochastic: stochastic, seed: seed, before: zeros(o.params)}
	for _, p := range o.params {
		tensor.RoundBF16Into(p.W, p.W)
	}
	return b
}

// Step takes a step of the wrapped Adam at the rate lr, rounds every weight
// to bf16 as b says, and counts the updates that the rounding took back. It
// leaves Grad as it is. The rounding of a number reads nothing of another, so
// each parameter runs in chunks, on every core for a large one, to the same
// bits.
func (b *BF16) Step(lr float32) {
	for k, p := range b.adam.params {
		copy(b.before[k], p.W.Data)
	}
	b.adam.Step(lr)
	t := uint64(b.adam.Steps()) // this step's, from 1
	for k, p := range b.adam.params {
		w0, w := b.before[k], p.W.Data
		base := stream(b.seed, t, k)
		tensor.ForChunks(len(w), func(lo, hi int) {
			var lost, moved int64
			for i := lo; i < hi; i++ {
				w1 := w[i]
				if b.stochastic {
					w[i] = tensor.StochasticBF16(w1, roundBits(base, i))
				} else {
					w[i] = tensor.RoundBF16(w1)
				}
				if w1 != w0[i] {
					moved++
					if w[i] == w0[i] {
						lost++
					}
				}
			}
			b.lost.Add(lost)
			b.moved.Add(moved)
		})
	}
}

// Lost returns the counts of the steps since the last call, or since b was
// made: moved, the numbers that Adam's steps changed, one count a number a
// step, and lost, those of them that the rounding put back where they were.
// lost/moved is the share of the updates lost of derivation 7. It sets both
// counts to 0.
func (b *BF16) Lost() (lost, moved int) {
	return int(b.lost.Swap(0)), int(b.moved.Swap(0))
}

// MarshalBinary returns the state of the wrapped Adam (Adam.MarshalBinary):
// the rounding keeps none of its own.
func (b *BF16) MarshalBinary() ([]byte, error) { return b.adam.MarshalBinary() }

// UnmarshalBinary sets the state of the wrapped Adam, as Adam.UnmarshalBinary
// does, with its errors. Its step count is then the stochastic bits' step, so
// a run resumed from a checkpoint rounds as the unbroken run did.
func (b *BF16) UnmarshalBinary(data []byte) error { return b.adam.UnmarshalBinary(data) }

// stream returns the start of the random bits of parameter k at step t of a
// BF16 of the given seed: SplitMix64's finalizer of each in turn.
func stream(seed, t uint64, k int) uint64 { return mix(mix(mix(seed)+t) + uint64(k)) }

// roundBits returns the 16 random bits of number i in the stream base: the
// high 16 bits of mix(base + (i + 1)·φ), SplitMix64's output at the counter
// i + 1, φ being its increment.
func roundBits(base uint64, i int) uint16 {
	return uint16(mix(base+uint64(i+1)*0x9E3779B97F4A7C15) >> 48)
}

// mix is SplitMix64's finalizer (Steele et al. 2014): a bijection of 64 bits
// whose every output bit depends on every input bit.
func mix(z uint64) uint64 {
	z = (z ^ z>>30) * 0xBF58476D1CE4E5B9
	z = (z ^ z>>27) * 0x94D049BB133111EB
	return z ^ z>>31
}
