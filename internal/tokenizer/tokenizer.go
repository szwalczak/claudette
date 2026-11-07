// Package tokenizer turns text into integer ids and back. Char, the
// character-level tokenizer of phase 3 (tasks/03-bigram.md), is the first one;
// BPE, the byte-level Byte Pair Encoding of GPT-2 (tasks/06-bpe.md), is the
// second. Both are a Tokenizer.
//
// Conventions:
//   - Ids are dense: a tokenizer with Size() = V decodes exactly the ids
//     0 … V−1. (A BPE token may still never come out of Encode: a merge can
//     use up every occurrence of an earlier token, and a special token never
//     does.)
//   - Text that cannot be encoded and ids that cannot be decoded are errors,
//     never panics: they come from data, not from a bug in the caller. BPE
//     encodes every text, since its first 256 ids are the byte values.
package tokenizer

import (
	"fmt"
	"math"
)

// Tokenizer is what code that takes either tokenizer uses (D10 of
// tasks/06-bpe.md).
//
// Contract, for every implementation:
//   - Decode accepts exactly the ids 0 … Size()−1
//   - Decode(Encode(s)) == s for every s that Encode accepts
//   - Encode(Decode(ids)) need not be ids. It is for Char, a bijection between
//     the texts of its alphabet and id sequences, but BPE decodes many id
//     sequences to one string and encodes the string back to one of them
//     (derivation 3 of tasks/06-bpe.md).
type Tokenizer interface {
	Size() int
	Encode(s string) ([]int, error)
	Decode(ids []int) (string, error)
}

// EncodeSegments encodes each of segs on its own and returns all their ids in a
// row, with starts[k] the index of the first token of segment k (D12 of
// tasks/06-bpe.md). So every token lies inside one segment: over phase 4's
// chunks, dataset.SegmentSplit of starts puts in train, val and test the tokens
// of the chunks that dataset.ChunkSplit puts there, and a loss on tokens is
// scored on exactly the bytes of phase 4's val chunks. The price is that a word
// cut by a boundary is encoded in two parts.
//
// It lives here and not in dataset because the tests of this package import
// testutil, which imports dataset.
//
// Contract:
//   - len(starts) = len(segs), starts[0] = 0, and starts never decreases
//   - segment k's ids, from starts[k] up to starts[k+1] or to the end, are
//     tok.Encode(segs[k])
//   - no segments give no ids and no starts
//
// Errors, with nil ids and starts: the first segment tok cannot encode, by its
// index.
func EncodeSegments(tok Tokenizer, segs []string) (ids, starts []int, err error) {
	starts = make([]int, len(segs))
	for k, s := range segs {
		seg, err := tok.Encode(s)
		if err != nil {
			return nil, nil, fmt.Errorf("tokenizer: EncodeSegments: segment %d: %w", k, err)
		}
		starts[k] = len(ids)
		ids = append(ids, seg...)
	}
	return ids, starts, nil
}

// BitsPerByte returns a mean loss per token in bits per byte of text
// (derivation 6 of tasks/06-bpe.md): nats is the mean loss of the tokens at the
// positions pos of ids, and B the bytes that those tokens decode to, so that
//
//	bpb = Σ_t ℓ_t / (ln 2 · B) = nats · len(pos) / (ln 2 · B)
//
// It is the one loss that compares models over different tokenizers, since
// every tokenizer spells the same bytes.
//
// Contract:
//   - characters of one byte each give nats / ln 2, bits per character
//   - a position listed twice counts its token's bytes twice, as the mean
//     counted its loss twice
//   - a special token counts the bytes of its name, which is what it decodes to
//   - NaN and ±Inf in nats stay there; NaN if pos is empty (a mean of nothing)
//
// ids is a text as a model reads it, uint16 (D5 of tasks/08-tinystories.md).
//
// Errors, with a NaN: an id at pos that tok cannot decode. Panics if a position
// is outside ids.
func BitsPerByte(tok Tokenizer, ids []uint16, pos []int, nats float64) (float64, error) {
	at := make([]int, len(pos))
	for i, t := range pos {
		at[i] = int(ids[t])
	}
	text, err := tok.Decode(at)
	if err != nil {
		return math.NaN(), fmt.Errorf("tokenizer: BitsPerByte: %w", err)
	}
	return nats * float64(len(pos)) / (math.Ln2 * float64(len(text))), nil
}
