// Package tokenizer turns text into integer ids and back. Char, the
// character-level tokenizer of phase 3, is the first one; byte-level BPE joins
// it in phase 6. The plan is in tasks/03-bigram.md.
//
// Conventions:
//   - Ids are dense: a tokenizer with Size() = V uses exactly the ids 0 … V−1.
//   - Text that cannot be encoded and ids that cannot be decoded are errors,
//     never panics: they come from data, not from a bug in the caller.
package tokenizer
