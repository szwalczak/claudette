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
