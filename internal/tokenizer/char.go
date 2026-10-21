package tokenizer

import (
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"
	"unicode/utf8"
)

// Char is a character-level tokenizer: a token is a Unicode code point (a Go
// rune), and the id of a rune is its rank among the distinct runes of the text
// the tokenizer was built from, in ascending code point order (D2).
//
// Sorting by code point makes the ids a function of the set of characters, not
// of the order of the text, and it is a plain rank, so Encode needs no table
// besides the sorted runes. Note that it is the code point order, not the
// alphabet: in Polish 'ą' (U+0105) comes after 'z' (U+007A).
//
// A Char never changes after NewChar, so it is safe for concurrent use.
type Char struct {
	runes []rune // runes[id] is the character with that id; strictly ascending
}

// NewChar returns the tokenizer whose vocabulary is the set of distinct runes of
// text, sorted: Size() is their number, and the id of a rune is its rank.
// NewChar("") has an empty vocabulary.
//
// text should be valid UTF-8 (dataset.Load guarantees it): as in a range loop,
// every invalid byte counts as one U+FFFD.
func NewChar(text string) *Char {
	seen := map[rune]struct{}{}
	for _, r := range text {
		seen[r] = struct{}{}
	}
	return &Char{runes: slices.Sorted(maps.Keys(seen))}
}

// Size returns the vocabulary size V; the ids are 0 … V−1.
func (c *Char) Size() int { return len(c.runes) }

// Encode returns the id of every rune of s, in order: len(ids) is the number
// of runes of s, not of its bytes. It is the inverse of Decode, so
// Decode(Encode(s)) == s for every s it accepts, and Encode("") is empty.
//
// Errors, with a nil result and no panic: s is not valid UTF-8 (a U+FFFD read
// from a bad byte would otherwise encode as the real U+FFFD, and the round trip
// would change the text), or a rune of s is not in the vocabulary.
func (c *Char) Encode(s string) ([]int, error) {
	if !utf8.ValidString(s) {
		return nil, errors.New("tokenizer: Encode: text is not valid UTF-8")
	}
	ids := make([]int, 0, utf8.RuneCountInString(s))
	for i, r := range s {
		id, ok := slices.BinarySearch(c.runes, r)
		if !ok {
			return nil, fmt.Errorf("tokenizer: Encode: character %q (U+%04X) at byte %d is not in the vocabulary", r, r, i)
		}
		ids = append(ids, id)
	}
	return ids, nil
}

// Decode returns the text whose runes have the given ids, in order. It is the
// inverse of Encode, so Encode(Decode(ids)) equals ids for every ids it
// accepts, and Decode(nil) is "".
//
// Errors, with an empty result and no panic: an id outside [0, Size()).
func (c *Char) Decode(ids []int) (string, error) {
	var b strings.Builder
	for i, id := range ids {
		if id < 0 || id >= len(c.runes) {
			return "", fmt.Errorf("tokenizer: Decode: id %d at index %d is outside [0, %d)", id, i, len(c.runes))
		}
		b.WriteRune(c.runes[id])
	}
	return b.String(), nil
}
