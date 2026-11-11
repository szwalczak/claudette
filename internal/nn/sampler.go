package nn

import (
	"fmt"
	"math"
	"slices"
)

// Sampler draws one id from a row of logits at a temperature, with top-k and
// top-p (D2 and derivations 1–3 of tasks/09-inference.md). Both models, the
// programs and the studio sample through it.
//
// The settings:
//   - Temp is τ ≥ 0, which divides the logits: pⱼ ∝ e^(zⱼ/τ). τ = 1 is the
//     model's distribution, a lower τ sharpens it, and τ = 0 is its limit, the
//     most probable id (greedy).
//   - TopK keeps the k most probable ids; 0 keeps them all.
//   - TopP keeps, of those, the fewest most probable ids whose mass reaches p
//     times theirs, for p in (0, 1]; 1 keeps them all.
//
// The zero Sampler is not a setting: its TopP is 0, which Check refuses. A
// nil *Sampler is plain sampling, the same as Plain(), {Temp: 1, TopP: 1}.
//
// A Sampler keeps its scratch from call to call, so it is not safe for
// concurrent use.
type Sampler struct {
	Temp float64
	TopK int
	TopP float64

	e         []float64 // e^((zⱼ−m)/τ) of the last row
	p         []float32 // its probabilities; on the truncated path, 0 outside the kept set
	idx       []int     // its ids in order of probability, when a filter is on
	keys, tmp []uint64  // the two buffers of the radix sort that orders them
}

// Plain returns a new Sampler of plain sampling, {Temp: 1, TopP: 1}: the
// setting that a nil *Sampler stands for, defined here alone. A generator that
// is given nil draws through one Plain for its whole sample, so that its
// scratch serves every id.
func Plain() *Sampler { return &Sampler{Temp: 1, TopP: 1} }

// Check returns an error unless s is a setting that Draw takes: Temp finite
// and ≥ 0, TopK ≥ 0, and TopP in (0, 1]. NaN fails each. A nil s is plain
// sampling and passes. The message names the field by the flag of cmd/sample
// (D13), as gpt.Config.Check names a recipe's, so that a program can pass it
// on.
func (s *Sampler) Check() error {
	switch {
	case s == nil:
		return nil
	case !(s.Temp >= 0 && s.Temp <= math.MaxFloat64): // NaN is neither
		return fmt.Errorf("temp = %v, want a finite τ ≥ 0 (0 draws the most probable id)", s.Temp)
	case s.TopK < 0:
		return fmt.Errorf("topk = %d, want ≥ 0 (0 keeps every id)", s.TopK)
	case !(s.TopP > 0 && s.TopP <= 1): // NaN is neither
		return fmt.Errorf("topp = %v, want 0 < p ≤ 1 (1 keeps every id)", s.TopP)
	}
	return nil
}

// String returns the setting as the flags of cmd/sample name it (D13 of
// tasks/09-inference.md), "temp 0.7 topk 40 topp 0.95", and "plain" for a nil
// s, so that a log or a test's message reads a setting and not its scratch.
func (s *Sampler) String() string {
	if s == nil {
		return "plain"
	}
	return fmt.Sprintf("temp %v topk %d topp %v", s.Temp, s.TopK, s.TopP)
}

// Draw returns one id of the row of logits z (len V) for one uniform
// u ∈ [0, 1), in derivation 3's order of work (D2):
//
//  1. Greedy: at τ = 0 the result is the first index of the largest logit,
//     whatever TopK and TopP, since every kept set holds the most probable id.
//  2. Temperature: otherwise pⱼ = e^((zⱼ−m)/τ) / Σᵢ e^((zᵢ−m)/τ), m = maxᵢ zᵢ,
//     summed in float64 and rounded once to float32, as Softmax computes it.
//  3. Nothing cut: with TopK = 0 or TopK ≥ V, and TopP = 1, the result is
//     Draw(p, u).
//  4. Truncation: otherwise the ids are ordered by p, descending, ties going
//     to the smaller id. The first k are kept, and of those the shortest
//     prefix, of at least one id, whose sum in this order reaches TopP times
//     the k's sum.
//  5. The draw: Draw(p′, u·M), where p′ is p with every other id set to 0 and
//     M is the kept mass, summed in id order. Each kept id j then has
//     probability pⱼ/M, and nothing is divided again.
//
// Contract:
//   - at τ = 1 the probabilities are Softmax's bits, since (zⱼ−m)/1 is exact;
//     so a nil s, and τ = 1 with nothing cut, draw Draw(Softmax(z), u)'s id
//   - u is read only at τ > 0, but it is one argument of every call, so a
//     caller that draws one u per id gives every setting the same stream of
//     uniforms (derivation 1): two settings agree until their first
//     differing id
//   - an id of probability 0, such as a logit of −Inf, is never drawn
//   - the kept set depends on p and the ids alone, not on how the ids are
//     sorted: the order is total
//   - greedy reads the logits, and the filters the rounded p: two logits whose
//     probabilities round to one float32, such as 0 and 10⁻⁹, tie for
//     TopK = 1, which keeps the smaller id, and not for greedy, which takes
//     the larger logit
//   - z is not modified; the result is in [0, V)
//   - once its scratch has grown to a V, by a call on the same path, a non-nil
//     s allocates nothing at that V or below; a nil s allocates its scratch at
//     every call
//
// Panics if s fails Check, if z is empty, or if the largest logit is NaN or
// ±Inf: a NaN or +Inf logit, or a row of −Inf, has no distribution, as Draw
// panics on Softmax's row of NaN.
func (s *Sampler) Draw(z []float32, u float64) int {
	if s == nil {
		s = Plain()
	}
	if err := s.Check(); err != nil {
		panic("nn: Sampler.Draw: " + err.Error())
	}
	if len(z) == 0 {
		panic("nn: Sampler.Draw: an empty row of logits, want V ≥ 1")
	}
	m := slices.Max(z) // NaN if any logit is NaN
	if math.IsNaN(float64(m)) || math.IsInf(float64(m), 0) {
		panic(fmt.Sprintf("nn: Sampler.Draw: the largest logit is %v, want a finite one", m))
	}
	if s.Temp == 0 {
		return slices.Index(z, m)
	}
	p := s.probs(z, float64(m))
	if (s.TopK == 0 || s.TopK >= len(z)) && s.TopP == 1 {
		return Draw(p, u)
	}
	s.truncate(p)
	var mass float64 // M: the zeros outside the kept set add nothing
	for _, x := range p {
		mass += float64(x)
	}
	return Draw(p, u*mass)
}

// probs returns the probabilities of z at s.Temp (step 2 of Draw), in s.p.
// m is the largest logit, so every exponent is ≤ 0 and the largest term is 1:
// nothing overflows at any τ > 0, and the sum is ≥ 1. This is expShifted
// with the shift divided by τ; expShifted itself does not divide, since the
// loss of every training step runs through it.
func (s *Sampler) probs(z []float32, m float64) []float32 {
	s.e, s.p = reuse(s.e, len(z)), reuse(s.p, len(z))
	var sum float64
	for j, x := range z {
		t := math.Exp((float64(x) - m) / s.Temp)
		s.e[j] = t
		sum += t
	}
	for j, t := range s.e {
		s.p[j] = float32(t / sum)
	}
	return s.p
}

// truncate sets to 0 every entry of p outside the kept set of TopK and TopP
// (step 4 of Draw, derivation 3). It walks the ids in the order that s.order
// writes into s.idx.
func (s *Sampler) truncate(p []float32) {
	s.order(p)
	k := len(p)
	if s.TopK > 0 {
		k = min(s.TopK, k)
	}
	var top float64 // the k's mass
	for _, j := range s.idx[:k] {
		top += float64(p[j])
	}
	// The shortest prefix of at least one id whose sum reaches TopP·top. It
	// ends at the k-th id at the latest, where the sum is top itself, summed in
	// the same order, and TopP ≤ 1. The first id is kept even when TopP·top
	// rounds to 0.
	n, sum := 1, float64(p[s.idx[0]])
	for sum < s.TopP*top {
		sum += float64(p[s.idx[n]])
		n++
	}
	for _, j := range s.idx[n:] {
		p[j] = 0
	}
}

// The digits of order's radix sort: radixBits bits each, so that radixPasses
// passes cover the 32 bits of a probability (11, 11 and 10).
const (
	radixBits   = 11
	radixPasses = (32 + radixBits - 1) / radixBits
)

// order writes into s.idx the ids of p in derivation 3's order: by p,
// descending, ties going to the smaller id (step 4 of Draw; step 7b of
// tasks/09-inference.md).
//
// Each id j becomes one key, ^bits(pⱼ)<<32 | j. For p ≥ +0 a float32's bits
// grow with its value, so their complement shrinks: ascending keys put the
// larger p first, and of two equal p the smaller id. The keys are written in
// id order and sorted by their upper 32 bits alone, by a radix sort that takes
// the lowest digit first. Each pass is a counting sort by one digit: a
// digit's count gives its first place in the other buffer, and the keys go
// there in the order they come. So a pass keeps the order of equal digits,
// the keys end ordered by all three digits, and keys of equal p keep their ids
// ascending without a pass over the low 32 bits.
//
// Contract:
//   - every pⱼ is +0 or positive, and not NaN, as probs makes them: the bits
//     of −0, or of a NaN, would put it before every probability
//   - len(p) ≤ 2³², so that an id fits a key's low 32 bits
//   - s.idx is a permutation of [0, len(p)), the order of slices.SortFunc
//     with that comparison to the id (the tests keep it as the reference);
//     p is not modified
//   - allocates nothing once s's scratch holds len(p); the counts, 48 KB,
//     are on the stack
func (s *Sampler) order(p []float32) {
	s.keys, s.tmp, s.idx = reuse(s.keys, len(p)), reuse(s.tmp, len(p)), reuse(s.idx, len(p))
	for j, x := range p {
		s.keys[j] = uint64(^math.Float32bits(x))<<32 | uint64(j)
	}
	var count [radixPasses][1 << radixBits]int
	for _, key := range s.keys { // every pass's counts in one read
		for d := range radixPasses {
			count[d][digit(key, d)]++
		}
	}
	src, dst := s.keys, s.tmp
	for d := range radixPasses {
		c := &count[d]
		at := 0
		for b, n := range c { // each digit's first place in dst
			c[b], at = at, at+n
		}
		for _, key := range src {
			b := digit(key, d)
			dst[c[b]] = key
			c[b]++
		}
		src, dst = dst, src
	}
	for i, key := range src {
		s.idx[i] = int(uint32(key))
	}
}

// digit returns digit d of key's upper 32 bits, from the lowest: bits
// 32 + d·radixBits and up.
func digit(key uint64, d int) int {
	return int(key >> (32 + d*radixBits) & (1<<radixBits - 1))
}
