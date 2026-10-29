package tokenizer

import (
	"fmt"
	"strings"
	"unicode"
	"unicode/utf8"
)

// The splits: the ways this package cuts a text into pieces before BPE
// merges anything (D3 of tasks/06-bpe.md). Training counts no pair across two
// pieces, so no token crosses two pieces. A tokenizer records the split it
// was trained with and cuts the texts it encodes by it.
const (
	SplitGPT2 = "gpt2" // GPT-2's pattern (derivation 5): merges stay inside words
	SplitNone = "none" // each text is one piece, so merges may cross spaces
)

// knownSplit reports whether split names a way of this package to cut a text
// into pieces: SplitGPT2 or SplitNone.
func knownSplit(split string) bool { return split == SplitGPT2 || split == SplitNone }

// pieces cuts s into the pieces that training counts and encoding encodes one
// by one (D3 of tasks/06-bpe.md). Under SplitNone, s is one piece. Under
// SplitGPT2, the pieces are the matches of GPT-2's pattern, one after another
// (gpt2Piece).
//
// Contract:
//   - the pieces are slices of s, none is empty, and they concatenate to s,
//     whatever bytes s holds (D5)
//   - the empty string has no pieces
//   - it takes time linear in len(s)
//
// Panics for a split that knownSplit does not know.
func pieces(split, s string) []string {
	switch split {
	case SplitGPT2:
		var ps []string
		for s != "" {
			n := gpt2Piece(s)
			ps, s = append(ps, s[:n]), s[n:]
		}
		return ps
	case SplitNone:
		if s == "" {
			return nil
		}
		return []string{s}
	}
	panic(fmt.Sprintf("tokenizer: pieces: unknown split %q", split))
}

// contractions are the endings of the first alternative of GPT-2's pattern,
// each after an ASCII apostrophe. They are lowercase only (D3).
var contractions = []string{"s", "t", "re", "ve", "m", "ll", "d"}

// gpt2Piece returns the length in bytes of the first piece of s, which must
// not be empty, by GPT-2's pattern
//
//	's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
//
// as Python's regex matches it: the first alternative that matches wins, not
// the longest, and a quantifier takes as much as it can while the rest of its
// alternative still matches (D3 of tasks/06-bpe.md). \p{L} is
// unicode.IsLetter, \p{N} unicode.IsNumber and \s unicode.IsSpace, and the
// optional space is U+0020 only. An invalid byte reads as U+FFFD of width 1,
// which is none of the three (D5). The alternatives, by derivation 5:
//
//   - 1: an apostrophe followed by the ending of a contraction.
//   - 2–4: an optional space, then a run of letters, of numbers, or of runes
//     that are neither and not whitespace (isOther). With the space they fail
//     where whitespace or the end follows it, and without it too, since a
//     space is in none of the three classes.
//   - 5: otherwise s starts with whitespace, and the greedy \s+ takes its run.
//     At the end of s, (?!\S) holds: the piece is the whole run. Before a
//     non-space, \s+ gives back one rune, which is whitespace, so (?!\S)
//     holds: the piece is the run but its last rune, which opens the next
//     piece (" world").
//   - 6: a run of one rune before a non-space cannot give one back, so 5 fails
//     and \s+ takes that rune: "\n" before a letter.
//
// It reads each rune of s a bounded number of times, so pieces takes time
// linear in len(s).
func gpt2Piece(s string) int {
	if s[0] == '\'' {
		for _, c := range contractions {
			if strings.HasPrefix(s[1:], c) {
				return 1 + len(c)
			}
		}
	}
	j := 0
	if s[0] == ' ' {
		j = 1
	}
	if j < len(s) {
		r, _ := utf8.DecodeRuneInString(s[j:])
		for _, in := range [...]func(rune) bool{unicode.IsLetter, unicode.IsNumber, isOther} {
			if in(r) {
				return j + run(s[j:], in)
			}
		}
	}
	n := run(s, unicode.IsSpace)
	if n < len(s) {
		if _, w := utf8.DecodeLastRuneInString(s[:n]); w < n {
			return n - w // 5, before a non-space: the run but its last rune
		}
	}
	return n // 5 at the end of s, or 6
}

// isOther reports whether r is in the class [^\s\p{L}\p{N}] of GPT-2's
// pattern: punctuation, symbols, emoji, marks such as U+0301, controls that
// are not whitespace, and U+FFFD, as which an invalid byte reads.
func isOther(r rune) bool { return !unicode.IsLetter(r) && !unicode.IsNumber(r) && !unicode.IsSpace(r) }

// run returns the length in bytes of the longest prefix of s whose runes are
// all in, an invalid byte read as U+FFFD of width 1.
func run(s string, in func(rune) bool) int {
	for i, r := range s {
		if !in(r) {
			return i
		}
	}
	return len(s)
}
