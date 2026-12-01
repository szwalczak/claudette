package dataset

import (
	"fmt"
	"math"
	"slices"

	"tolk/internal/tensor"
)

// Phase 4's split (D1 of tasks/04-mlp.md), on which every model is compared:
// a text is cut into chunks of Chunk characters, and Parts sends a tenth of
// them to val and a tenth to test, drawn with SplitSeed. They moved here from
// recipe in phase 6 (D12 of tasks/06-bpe.md), so that the tests of tokenizer
// and cmd/tokenize can split a corpus without importing recipe, which imports
// tokenizer.
const (
	Chunk             = 1000
	ValFrac, TestFrac = 0.1, 0.1
	SplitSeed         = 1
)

// Positions is a split of a text into the positions of its targets (D1 of
// tasks/04-mlp.md): Train, Val and Test hold the positions t of the ids[t]
// (characters, or from phase 6 tokens) that a model is trained, validated and
// tested on, and no position is in two parts. A model that predicts ids[t] from
// the ids before t may read ids of another part: what the parts never share is
// a target. Each part is Ranges, its runs, since phase 8 (D6 of
// tasks/08-tinystories.md).
type Positions struct{ Train, Val, Test Ranges }

// ChunkSplit splits the positions [0, total) of a text by chunks (D1 of
// tasks/04-mlp.md): it is SegmentSplit over K = ⌈total/chunk⌉ consecutive
// chunks, chunk c being the positions [c·chunk, (c+1)·chunk) (the last one
// shorter if chunk does not divide total).
//
// Contract:
//   - every position of [0, total) is in exactly one part, every chunk lies
//     whole in one part, and each part is ascending
//   - chunk c is in the part of Parts(K, valFrac, testFrac, seed) that holds c
//   - the same arguments give the same split
//   - total = 0 gives three empty parts
//
// Panics unless total ≥ 0 and chunk > 0, and as Parts does.
func ChunkSplit(total, chunk int, valFrac, testFrac float64, seed uint64) Positions {
	if total < 0 || chunk <= 0 {
		panic(fmt.Sprintf("dataset: ChunkSplit: total = %d, chunk = %d, want total ≥ 0 and chunk > 0", total, chunk))
	}
	return SegmentSplit(ChunkStarts(total, chunk), total, valFrac, testFrac, seed)
}

// ChunkStarts returns the starts of the K = ⌈total/chunk⌉ chunks of a text of
// total positions, c·chunk for chunk c: the segments of ChunkSplit, for what
// takes a text's segments by their starts (SampleSegments).
//
// Panics unless total ≥ 0 and chunk > 0.
func ChunkStarts(total, chunk int) []int {
	if total < 0 || chunk <= 0 {
		panic(fmt.Sprintf("dataset: ChunkStarts: total = %d, chunk = %d, want total ≥ 0 and chunk > 0", total, chunk))
	}
	k := total / chunk // ⌈total/chunk⌉ without the overflow of (total+chunk−1)/chunk
	if total%chunk != 0 {
		k++
	}
	starts := make([]int, k)
	for c := range starts {
		starts[c] = c * chunk
	}
	return starts
}

// SegmentSplit splits the positions [0, total) of a sequence cut into
// K = len(starts) consecutive segments (D12 of tasks/06-bpe.md): segment c
// holds the positions [starts[c], starts[c+1]), the last one
// [starts[K−1], total), and goes whole to the part of Parts(K, valFrac,
// testFrac, seed) that holds c. Over chunks of equal length it is ChunkSplit.
// Over the tokens of a text whose chunks were encoded one by one, segment c
// being the tokens of chunk c, it puts in each part the tokens of the chunks
// that ChunkSplit puts there.
//
// Contract:
//   - every position of [0, total) is in exactly one part, and every segment
//     lies whole in one part
//   - an empty segment (starts[c] = starts[c+1]) still counts among the K
//     segments that Parts deals
//   - the same arguments give the same split
//   - a part is built from its segments, never from a list of its positions
//
// Panics unless starts begins at 0, never decreases and ends at most at
// total, and is empty only if total = 0; and as Parts does.
func SegmentSplit(starts []int, total int, valFrac, testFrac float64, seed uint64) Positions {
	if err := checkStarts(starts, total); err != nil {
		panic("dataset: SegmentSplit: " + err.Error())
	}
	train, val, test := Parts(len(starts), valFrac, testFrac, seed)
	return Positions{
		Train: segmentRanges(starts, total, train),
		Val:   segmentRanges(starts, total, val),
		Test:  segmentRanges(starts, total, test),
	}
}

// segmentRanges returns the positions of the segments segs of starts, in a
// text of total positions, as SegmentSplit cuts them. segs is ascending, so
// the runs come in order.
func segmentRanges(starts []int, total int, segs []int) Ranges {
	var r Ranges
	for _, c := range segs {
		r.add(SegmentSpan(starts, total, c))
	}
	return r
}

// SegmentSpan returns the positions of segment c of starts in a text of total
// positions: [starts[c], starts[c+1]), the last one [starts[K−1], total). On a
// token file, segment c is IDs[SegmentSpan(Starts, len(IDs), c)], a story and
// its <|endoftext|> on a corpus of stories (D4 of tasks/08-tinystories.md). It
// does not check starts, and panics unless 0 ≤ c < K.
func SegmentSpan(starts []int, total, c int) Range {
	end := total
	if c+1 < len(starts) {
		end = starts[c+1]
	}
	return Range{starts[c], end}
}

// checkStarts returns an error unless starts cuts [0, total) into consecutive
// segments, some of them perhaps empty: it begins at 0, never decreases and
// ends at most at total, and it is empty only if total = 0.
func checkStarts(starts []int, total int) error {
	for c, s := range starts {
		if c == 0 && s != 0 || c > 0 && s < starts[c-1] || s > total {
			return fmt.Errorf("starts[%d] = %d of a total of %d, want starts from 0, never decreasing, at most the total", c, s, total)
		}
	}
	if len(starts) == 0 && total != 0 {
		return fmt.Errorf("no segments for a total of %d", total)
	}
	return nil
}

// Parts deals k chunks, numbered 0 … k−1, into a training, a validation and a
// test part (D1 of tasks/04-mlp.md): a shuffle (shuffle, with
// tensor.NewRNG(seed)) orders the chunks, and the first ⌊k·valFrac⌋ of that
// order go to val, the next ⌊k·testFrac⌋ to test and the rest to train. Each
// part is returned ascending.
//
// Contract:
//   - every chunk of [0, k) is in exactly one part
//   - the floors are exact for decimal fractions (floorFrac)
//   - the same arguments give the same parts
//   - the parts share one array, but appending to one cannot overwrite another
//   - k = 0 gives three empty parts
//
// Panics unless k ≥ 0, valFrac ≥ 0, testFrac ≥ 0 and valFrac + testFrac ≤ 1
// (NaN included).
func Parts(k int, valFrac, testFrac float64, seed uint64) (train, val, test []int) {
	if k < 0 {
		panic(fmt.Sprintf("dataset: Parts: k = %d, want k ≥ 0", k))
	}
	if !(valFrac >= 0 && testFrac >= 0 && valFrac+testFrac <= 1) {
		panic(fmt.Sprintf("dataset: Parts: valFrac = %v, testFrac = %v, want both ≥ 0 with a sum ≤ 1", valFrac, testFrac))
	}
	order := make([]int, k)
	for c := range order {
		order[c] = c
	}
	shuffle(order, tensor.NewRNG(seed))
	v := floorFrac(k, valFrac)
	vt := v + floorFrac(k, testFrac)
	val, test, train = order[:v:v], order[v:vt:vt], order[vt:]
	for _, part := range [][]int{train, val, test} {
		slices.Sort(part)
	}
	return train, val, test
}

// Segments cuts text into consecutive segments of chunk characters, the last
// one shorter if chunk does not divide the number of characters (D12 of
// tasks/06-bpe.md). A character is a rune as for range reads it, so an
// invalid byte is one. Segment c holds the characters of chunk c of
// ChunkSplit over the text's characters, so a tokenizer that encodes each
// segment on its own keeps every token inside one chunk.
//
// Contract:
//   - the segments are slices of text, and they concatenate to text
//   - every segment has chunk characters but the last, which has 1 to chunk:
//     no character is cut, so the segments of valid UTF-8 are valid UTF-8
//   - the empty text has no segments
//
// Panics unless chunk > 0.
func Segments(text string, chunk int) []string {
	if chunk <= 0 {
		panic(fmt.Sprintf("dataset: Segments: chunk = %d, want chunk > 0", chunk))
	}
	var segs []string
	start, n := 0, 0 // the current segment begins at byte start and has n characters
	for i := range text {
		if n == chunk {
			segs = append(segs, text[start:i])
			start, n = i, 0
		}
		n++
	}
	if start < len(text) {
		segs = append(segs, text[start:])
	}
	return segs
}

// From returns s without the positions below t0, in all three parts: the
// targets with at least t0 ids before them. With t0 the longest context of the
// phase, every model is scored on the same targets (D1 of tasks/04-mlp.md).
func (s Positions) From(t0 int) Positions {
	return Positions{s.Train.From(t0), s.Val.From(t0), s.Test.From(t0)}
}

// KeepChunks returns the positions of pos that lie in a random ⌊frac·K⌋ of
// the K chunks that pos touches: a smaller training part made of whole chunks
// (step 10 of tasks/04-mlp.md). Chunks are numbered as in ChunkSplit; the K
// chunks, in ascending order, are shuffled as in Parts, with
// tensor.NewRNG(seed), and the first ⌊frac·K⌋ are kept.
//
// Contract:
//   - the result holds every position of pos in a kept chunk and no other
//   - frac = 1 keeps every position, frac = 0 none
//   - the same arguments give the same result
//   - with one seed, a larger frac keeps every chunk that a smaller one keeps:
//     more data adds text and replaces none
//   - it walks the runs of pos and their chunks, never a list of positions
//     (D6 of tasks/08-tinystories.md), and keeps what the list's walk kept
//
// Panics unless chunk > 0 and 0 ≤ frac ≤ 1 (NaN included).
func KeepChunks(pos Ranges, chunk int, frac float64, seed uint64) Ranges {
	if chunk <= 0 {
		panic(fmt.Sprintf("dataset: KeepChunks: chunk = %d, want chunk > 0", chunk))
	}
	return keep(pos, seed,
		func(t int) int { return t / chunk },
		func(c int) Range { return Range{c * chunk, (c + 1) * chunk} },
		share("KeepChunks", frac))
}

// KeepSegments is KeepChunks over the segments of starts, as SegmentSplit cuts
// them (D10 of tasks/07-gpt.md): the positions of pos that lie in a random
// ⌊frac·K⌋ of the K segments that pos touches, drawn as KeepChunks draws. Over
// the tokens of a text whose chunks were encoded one by one, it keeps the tokens
// of the chunks that KeepChunks keeps of the characters, since a chunk's tokens
// are one segment and no chunk has none. An empty segment holds no position, so
// it is not among the K.
//
// Its contract is KeepChunks's, with a segment for a chunk, and no positions
// keep none, whatever starts holds. Panics unless 0 ≤ frac ≤ 1 (NaN included),
// and if pos holds a position, unless starts begins at 0, never decreases and is
// not empty.
func KeepSegments(pos Ranges, starts []int, frac float64, seed uint64) Ranges {
	segment, span := segmentsOf("KeepSegments", pos, starts)
	return keep(pos, seed, segment, span, share("KeepSegments", frac))
}

// SampleSegments returns the positions of pos in whole segments of starts,
// drawn at random until they hold at least n positions: the columns of a log
// on a corpus whose val is too long to score at every point and whose train is
// too long to list (D13 of tasks/08-tinystories.md). The segments that pos
// touches, in ascending order, are shuffled as KeepSegments shuffles them, with
// tensor.NewRNG(seed), and taken in that order for as long as the positions of
// pos in those taken are fewer than n.
//
// Contract:
//   - the result holds every position of pos in a taken segment and no other:
//     a segment's positions in pos are in it all or not at all
//   - it holds at least n positions, and fewer without the last segment taken;
//     all of pos if pos holds fewer than n, and none for n ≤ 0
//   - the same arguments give the same result, and with one seed a larger n
//     takes every segment that a smaller one takes
//   - it walks the runs of pos and their segments, never a list of positions,
//     so its cost is that of the K segments that pos touches
//
// Panics as KeepSegments does for starts.
func SampleSegments(pos Ranges, starts []int, n int, seed uint64) Ranges {
	segment, span := segmentsOf("SampleSegments", pos, starts)
	return keep(pos, seed, segment, span, func(order []touchedSegment) int {
		held := 0
		for i, s := range order {
			if held >= n {
				return i
			}
			held += s.size
		}
		return len(order)
	})
}

// segmentsOf returns the segment and the span of keep over the segments of
// starts, as SegmentSplit cuts them, for the function called name. It panics
// under that name if pos holds a position and starts does not begin at 0,
// decreases or is empty.
func segmentsOf(name string, pos Ranges, starts []int) (segment func(t int) int, span func(c int) Range) {
	if pos.Len() > 0 {
		if err := checkStarts(starts, math.MaxInt); err != nil {
			panic("dataset: " + name + ": " + err.Error())
		}
	}
	return func(t int) int {
			c, _ := slices.BinarySearch(starts, t+1) // the first start past t, so empty segments are skipped
			return c - 1
		},
		func(c int) Range { return SegmentSpan(starts, math.MaxInt, c) }
}

// share returns the take of keep that keeps the first ⌊frac·K⌋ of K segments,
// and panics under the name of the caller unless 0 ≤ frac ≤ 1 (NaN included).
func share(name string, frac float64) func([]touchedSegment) int {
	if !(0 <= frac && frac <= 1) {
		panic(fmt.Sprintf("dataset: %s: frac = %v, want 0 ≤ frac ≤ 1", name, frac))
	}
	return func(order []touchedSegment) int { return floorFrac(len(order), frac) }
}

// touchedSegment is a segment c that the positions of a draw touch, and size,
// how many of them it holds.
type touchedSegment struct{ c, size int }

// ShuffledSegments returns the numbers of the segments of starts that pos
// touches, in the order in which KeepSegments and SampleSegments draw them with
// this seed: ascending, then shuffled with tensor.NewRNG(seed). So
// SampleSegments(pos, starts, n, seed) holds the positions of pos in a prefix
// of it, and so does KeepSegments(pos, starts, frac, seed), in the first
// ⌊frac·K⌋ of its K. A draw of whole segments by a rule of their own takes
// them in this order: the openings of the val stories that the Polish models
// continue (D15 of tasks/08-tinystories.md).
//
// An empty segment is never among them, and no positions touch none. The same
// arguments give the same order. Panics as KeepSegments does for starts.
func ShuffledSegments(pos Ranges, starts []int, seed uint64) []int {
	segment, span := segmentsOf("ShuffledSegments", pos, starts)
	order := shuffled(pos, seed, segment, span)
	cs := make([]int, len(order))
	for i, s := range order {
		cs[i] = s.c
	}
	return cs
}

// touched calls f with each segment c that a run of pos touches, in order, and
// the positions of the run inside it: segment gives the number of the segment
// of a position, and span the positions of a segment, empty for a segment that
// holds none. Segments are consecutive, so a run of pos touches every segment
// from that of its first position to that of its last, but those that are
// empty. A run may end in the segment where the next one starts, so c can come
// twice in a row, and never goes down.
func touched(pos Ranges, segment func(t int) int, span func(c int) Range, f func(c int, part Range)) {
	for _, run := range pos.runs {
		for c, last := segment(run.Lo), segment(run.Hi-1); c <= last; c++ {
			if s := span(c); s.Lo < s.Hi {
				f(c, Range{max(run.Lo, s.Lo), min(run.Hi, s.Hi)})
			}
		}
	}
}

// shuffled returns the K segments that pos touches (touched), each with the
// positions of pos that it holds, in ascending order shuffled with
// tensor.NewRNG(seed) (shuffle).
func shuffled(pos Ranges, seed uint64, segment func(t int) int, span func(c int) Range) []touchedSegment {
	var order []touchedSegment // the segments of pos, ascending until shuffled
	touched(pos, segment, span, func(c int, part Range) {
		if len(order) == 0 || order[len(order)-1].c != c {
			order = append(order, touchedSegment{c: c})
		}
		order[len(order)-1].size += part.Hi - part.Lo
	})
	shuffle(order, tensor.NewRNG(seed))
	return order
}

// keep is the draw of KeepChunks, KeepSegments and SampleSegments, with segment
// and span as touched takes them: the positions of pos in the first take(order)
// segments of order, the segments that pos touches as shuffled returns them.
func keep(pos Ranges, seed uint64, segment func(t int) int, span func(c int) Range, take func(order []touchedSegment) int) Ranges {
	order := shuffled(pos, seed, segment, span)
	kept := make([]int, take(order))
	for i := range kept {
		kept[i] = order[i].c
	}
	slices.Sort(kept)
	var out Ranges
	k := 0 // the first kept segment not below the current one
	touched(pos, segment, span, func(c int, part Range) {
		for k < len(kept) && kept[k] < c {
			k++
		}
		if k < len(kept) && kept[k] == c {
			out.add(part)
		}
	})
	return out
}

// shuffle permutes xs in place by Fisher–Yates: for i = n−1 down to 1 it swaps
// xs[i] with xs[j], j = rng.IntN(i+1) = ⌊u·(i+1)⌋, a uniform choice from
// [0, i]. Every one of the n! orders is equally likely (up to the 53 bits of
// u), and the shuffle consumes n−1 values of rng. The swaps depend on n and rng
// alone, so slices of any type and the same length are permuted alike.
func shuffle[T any](xs []T, rng *tensor.RNG) {
	for i := len(xs) - 1; i > 0; i-- {
		j := rng.IntN(i + 1)
		xs[i], xs[j] = xs[j], xs[i]
	}
}
