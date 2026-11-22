package tensor

import "math"

// bf16, a format to store numbers in (D11 and derivation 7 of
// tasks/11-modern.md). Tensors stay float32 (D1 of tasks/01-tensors.md): a
// number in bf16 is read back as the float32 it stands for, and every
// operation on it is float32's. What the format changes is only which numbers
// there are: 8 bits of significand in place of 24, with float32's exponent and
// so its range.
//
//	        sign  exponent  fraction  unit roundoff u   largest finite
//	fp32     1       8         23      2⁻²⁴ ≈ 6.0·10⁻⁸   3.4·10³⁸
//	bf16     1       8          7      2⁻⁸  ≈ 3.9·10⁻³   3.4·10³⁸

// BF16 is a bfloat16 number: the high 16 bits of the float32 it stands for,
// whose low 16 bits are 0. Its bits are sign (1), exponent (8) and fraction
// (7), with float32's bias, subnormals, infinities and NaNs.
type BF16 uint16

// bf16Quiet is the bit of a bf16 NaN that makes it quiet, the fraction's
// highest, as float32's 0x00400000 is.
const bf16Quiet = 0x0040

// isNaNBits reports whether the float32 of bits b is a NaN: an exponent of all
// ones and a fraction that is not 0.
func isNaNBits(b uint32) bool { return b&0x7FFFFFFF > 0x7F800000 }

// ToBF16 returns the bf16 number nearest x, ties to the even one, whose last
// bit of fraction is 0 (derivation 7). For the bits b of a finite x it is
//
//	(b + 0x7FFF + bit 16 of b) >> 16
//
// Below the halfway point between two bf16 neighbors the add does not carry
// into the high half, above it it does, and at the halfway point bit 16, the
// high half's last bit, decides, so a tie goes to even. The carry reaches the
// exponent where it should: a subnormal rounds up into the smallest normal,
// and past the largest bf16, 0x1.FEp127, by half its ulp or more, x rounds to
// ±Inf with a fraction of 0, as IEEE 754 says. ±Inf and ±0 keep their bits.
//
// A NaN is caught first. The add would carry a NaN whose payload is all in
// its low half into the exponent's ones with a fraction of 0, an infinity. So
// a NaN keeps its sign and the high half of its payload, and is made quiet.
func ToBF16(x float32) BF16 {
	b := math.Float32bits(x)
	if isNaNBits(b) {
		return BF16(b>>16) | bf16Quiet
	}
	return BF16((b + 0x7FFF + (b>>16)&1) >> 16)
}

// Float32 returns the float32 that b stands for, exactly: its bits are b's,
// followed by 16 zeros. Every bf16 number is a float32, so nothing rounds.
func (b BF16) Float32() float32 { return math.Float32frombits(uint32(b) << 16) }

// RoundBF16 returns ToBF16(x).Float32(): x rounded to the nearest bf16,
// ties to even, as a float32 whose low 16 bits are 0. It is what a product of
// D12 reads in place of its operand. A float32 that is already a bf16 number
// is its own rounding, so RoundBF16 of RoundBF16(x) is RoundBF16(x).
func RoundBF16(x float32) float32 { return ToBF16(x).Float32() }

// StochasticBF16 returns x rounded to one of its two bf16 neighbors at
// random, by the 16 random bits r (derivation 7): it adds r to the low half of
// x's bits and drops the low half,
//
//	(b + r) with its low 16 bits cleared
//
// The add carries into the high half, which rounds |x| up by one ulp, for
// exactly low of the 2¹⁶ values of r, where low is x's low half. So a uniform
// r rounds |x| up with probability low/2¹⁶ = f, the fraction of an ulp by
// which |x| lies past its lower neighbor lo, and down otherwise, and
//
//	E[round(x)] = lo + f·ulp = x
//
// for either sign: the rounding is unbiased. A bf16 number (low = 0) never
// moves. Past the largest bf16, rounding up gives ±Inf, as it does in ToBF16.
// A NaN is caught first and rounds as in ToBF16, since the add would carry its
// low payload into an infinity too.
func StochasticBF16(x float32, r uint16) float32 {
	b := math.Float32bits(x)
	if isNaNBits(b) {
		return RoundBF16(x)
	}
	return math.Float32frombits((b + uint32(r)) &^ 0xFFFF)
}

// RoundBF16Into returns Reuse(dst, src.Shape...) holding RoundBF16 of each of
// src's elements, in row-major order: src in bf16's numbers, read as float32,
// such as the rounded copy of an operand that a layer keeps for its product
// (D12). src may be a view. Every entry is written. dst must not share memory
// with src, unless dst is src itself and src is contiguous: then src is
// rounded in place, as a weight stored in bf16 is, and returned. The rounding
// of one element reads nothing of another, so the result is the same on any
// number of cores; above ParallelWork entries it runs on all of them, in
// chunks of Chunk.
//
// Panics if dst is src and src is not contiguous, or as Reuse does.
func RoundBF16Into(dst, src *Tensor) *Tensor {
	var c *Tensor
	switch {
	case dst == src:
		if !src.IsContiguous() {
			panic("tensor: RoundBF16Into in place of a view that is not contiguous, whose elements are not Data[:Size()]")
		}
		c = src
	case src.IsContiguous():
		c = Reuse(dst, src.Shape...)
	default:
		c = CopyInto(dst, src) // a view, made contiguous, then rounded in place
		src = c
	}
	out, in := c.Data[:c.Size()], src.Data[:c.Size()]
	ForChunks(len(out), func(lo, hi int) {
		for i := lo; i < hi; i++ {
			out[i] = RoundBF16(in[i])
		}
	})
	return c
}
