package dataset

import (
	"fmt"
	"slices"

	"llm/internal/tensor"
)

// Positions is a split of a text into the positions of its targets (D1 of
// tasks/04-mlp.md): Train, Val and Test hold, in ascending order, the positions
// t of the characters ids[t] that a model is trained, validated and tested on,
// and no position is in two parts. A model that predicts ids[t] from the
// characters before t may read characters of another part: what the parts
// never share is a target.
type Positions struct{ Train, Val, Test []int }

// ChunkSplit splits the positions [0, total) of a text by chunks (D1 of
// tasks/04-mlp.md). The text is cut into K = ⌈total/chunk⌉ consecutive chunks,
// chunk c being the positions [c·chunk, (c+1)·chunk) (the last one shorter if
// chunk does not divide total); a shuffle (shuffle, with tensor.NewRNG(seed))
// orders the chunks, and the first ⌊K·valFrac⌋ of that order go to Val, the
// next ⌊K·testFrac⌋ to Test and the rest to Train.
//
// Contract:
//   - every position of [0, total) is in exactly one part, every chunk lies
//     whole in one part, and each part is ascending
//   - the floors are exact for decimal fractions (floorFrac)
//   - the same arguments give the same split
//   - total = 0 gives three empty parts
//
// Panics unless total ≥ 0, chunk > 0, valFrac ≥ 0, testFrac ≥ 0 and
// valFrac + testFrac ≤ 1 (NaN included).
func ChunkSplit(total, chunk int, valFrac, testFrac float64, seed uint64) Positions {
	if total < 0 || chunk <= 0 {
		panic(fmt.Sprintf("dataset: ChunkSplit: total = %d, chunk = %d, want total ≥ 0 and chunk > 0", total, chunk))
	}
	if !(valFrac >= 0 && testFrac >= 0 && valFrac+testFrac <= 1) {
		panic(fmt.Sprintf("dataset: ChunkSplit: valFrac = %v, testFrac = %v, want both ≥ 0 with a sum ≤ 1", valFrac, testFrac))
	}
	k := total / chunk // ⌈total/chunk⌉ without the overflow of (total+chunk−1)/chunk
	if total%chunk != 0 {
		k++
	}
	order := make([]int, k)
	for c := range order {
		order[c] = c
	}
	shuffle(order, tensor.NewRNG(seed))

	var s Positions
	nVal, nTest := floorFrac(k, valFrac), floorFrac(k, testFrac)
	part := make([]*[]int, k) // the part that chunk c goes to
	for r, c := range order {
		switch {
		case r < nVal:
			part[c] = &s.Val
		case r < nVal+nTest:
			part[c] = &s.Test
		default:
			part[c] = &s.Train
		}
	}
	for c, p := range part {
		for t := c * chunk; t < min((c+1)*chunk, total); t++ {
			*p = append(*p, t)
		}
	}
	return s
}

// From returns s without the positions below t0, in all three parts: the
// targets with at least t0 characters before them. With t0 the longest context
// of the phase, every model is scored on the same characters (D1 of
// tasks/04-mlp.md). The parts share memory with those of s.
func (s Positions) From(t0 int) Positions {
	from := func(pos []int) []int {
		i, _ := slices.BinarySearch(pos, t0)
		return pos[i:]
	}
	return Positions{from(s.Train), from(s.Val), from(s.Test)}
}

// KeepChunks returns the positions of pos that lie in a random ⌊frac·K⌋ of
// the K chunks that pos touches: a smaller training part made of whole chunks
// (step 10 of tasks/04-mlp.md). Chunks are numbered as in ChunkSplit; the K
// chunks, in ascending order, are shuffled as there, with tensor.NewRNG(seed),
// and the first ⌊frac·K⌋ are kept.
//
// Contract:
//   - the result is ascending, and holds every position of pos in a kept chunk
//     and no other
//   - frac = 1 keeps every position, frac = 0 none
//   - the same arguments give the same result
//   - with one seed, a larger frac keeps every chunk that a smaller one keeps:
//     more data adds text and replaces none
//
// Panics unless pos is strictly ascending and non-negative (as every part of a
// Positions is), chunk > 0 and 0 ≤ frac ≤ 1 (NaN included).
func KeepChunks(pos []int, chunk int, frac float64, seed uint64) []int {
	if chunk <= 0 || !(0 <= frac && frac <= 1) {
		panic(fmt.Sprintf("dataset: KeepChunks: chunk = %d, frac = %v, want chunk > 0 and 0 ≤ frac ≤ 1", chunk, frac))
	}
	var chunks []int // the chunks of pos, ascending
	for i, t := range pos {
		if t < 0 || (i > 0 && t <= pos[i-1]) {
			panic(fmt.Sprintf("dataset: KeepChunks: position %d at index %d, want non-negative and strictly ascending positions", t, i))
		}
		if c := t / chunk; len(chunks) == 0 || chunks[len(chunks)-1] != c {
			chunks = append(chunks, c)
		}
	}
	shuffle(chunks, tensor.NewRNG(seed))
	keep := map[int]bool{}
	for _, c := range chunks[:floorFrac(len(chunks), frac)] {
		keep[c] = true
	}
	var kept []int
	for _, t := range pos {
		if keep[t/chunk] {
			kept = append(kept, t)
		}
	}
	return kept
}

// shuffle permutes xs in place by Fisher–Yates: for i = n−1 down to 1 it swaps
// xs[i] with xs[j], j = ⌊u·(i+1)⌋ for the next u = rng.Float64(), a uniform
// choice from [0, i]. Every one of the n! orders is equally likely (up to the 53
// bits of u), and the shuffle consumes n−1 values of rng.
func shuffle(xs []int, rng *tensor.RNG) {
	for i := len(xs) - 1; i > 0; i-- {
		j := int(rng.Float64() * float64(i+1))
		xs[i], xs[j] = xs[j], xs[i]
	}
}
