package main

import (
	"unicode/utf8"

	"tolk/internal/cli"
)

// stream writes a text that arrives in pieces, the bytes of one token each, a
// character as soon as its bytes are complete (D13 of tasks/09-inference.md).
// A token can end inside a character, whose first bytes then wait for the next
// piece. A byte that cannot start or continue a character is written as
// U+FFFD, and a run of them as one.
//
// Contract:
//   - what it writes of the pieces, once end is called, is
//     strings.ToValidUTF8 of their concatenation with "�": the text that
//     recipe's PrintSample and PrintContinuations show
//   - what it has written after each piece is a prefix of that, and holds
//     every character whose bytes have all arrived: what waits is at most the
//     first bytes of one character
//   - the zero stream with out set is ready to write
type stream struct {
	out     *cli.Printer
	pending []byte // the bytes that arrived and are not yet written: the start of a character
	invalid bool   // whether the last byte decided was invalid, so that a run of them is one U+FFFD
}

// write adds the bytes of piece to the text, and writes every character that
// they complete.
func (s *stream) write(piece string) {
	s.pending = append(s.pending, piece...)
	s.flush(false)
}

// end writes what is left once the text has ended: the first bytes of a
// character that never completed, as U+FFFD.
func (s *stream) end() { s.flush(true) }

// flush writes the characters at the start of s.pending whose bytes decide
// them (utf8.FullRune), or with last all of it, and keeps the rest. A prefix
// that FullRune accepts decodes as it would with any bytes after it, so each
// decision is the one that strings.ToValidUTF8 makes on the whole text, which
// takes a width-1 utf8.RuneError for an invalid byte.
func (s *stream) flush(last bool) {
	b := s.pending
	var text []byte
	for len(b) > 0 && (last || utf8.FullRune(b)) {
		r, size := utf8.DecodeRune(b)
		switch {
		case r != utf8.RuneError || size > 1: // a character, U+FFFD's own bytes included
			text = append(text, b[:size]...)
			s.invalid = false
		case !s.invalid:
			text = append(text, "�"...)
			s.invalid = true
		}
		b = b[size:]
	}
	if len(text) > 0 {
		s.out.Printf("%s", text)
	}
	s.pending = append(s.pending[:0], b...)
}
