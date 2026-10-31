package dataset

import (
	"encoding/binary"
	"fmt"
	"io"
)

const (
	tokenMagic      = "LLMTOK1\n"
	tokenHeaderSize = len(tokenMagic) + 4 + 4 + 8 + 32 // the bytes of a token file before its starts
	maxVocab        = 1 << 16                          // a uint16 holds the ids 0 … 65,535
)

// Tokens is a corpus encoded into tokens, as a token file holds it (D13 of
// tasks/06-bpe.md). Segment c is IDs[Starts[c]:Starts[c+1]], the last one
// IDs[Starts[len(Starts)−1]:], so SegmentSplit over Starts assigns the
// segments to train, val and test. Tokenizer names what made the ids: the
// SHA-256 of the tokenizer's file, tokenizer.Hash. This package does not
// import tokenizer, so whoever has both compares them.
type Tokens struct {
	V         int // the tokenizer's Size()
	Tokenizer [32]byte
	Starts    []int // the first token of each segment
	IDs       []int
}

// check returns an error unless t can be a token file: V from 1 to 65,536,
// starts that SegmentSplit accepts, and every id in [0, V).
func (t Tokens) check() error {
	if t.V < 1 || t.V > maxVocab {
		return fmt.Errorf("V = %d, want 1 to %d", t.V, maxVocab)
	}
	if err := checkStarts(t.Starts, len(t.IDs)); err != nil {
		return err
	}
	for i, id := range t.IDs {
		if id < 0 || id >= t.V {
			return fmt.Errorf("id %d at index %d is outside [0, %d)", id, i, t.V)
		}
	}
	return nil
}

// WriteTokens writes t to w as a token file (D13 of tasks/06-bpe.md),
// little-endian, so that phase 8 can map a file and read it in place on arm64
// and amd64:
//
//	magic      "LLMTOK1\n"   8 bytes
//	V          uint32
//	S          uint32        the number of segments
//	N          uint64        the number of tokens
//	tokenizer  [32]byte
//	starts     S × uint64
//	ids        N × uint16
//
// Contract:
//   - the bytes depend on t alone, and are 56 + 8·S + 2·N of them
//   - ReadTokens gives back what was written
//   - S is not checked against uint32's limit: 4·10⁹ segments would take 32 GB
//     of starts, and ReadTokens refuses the file of a count that wrapped
//
// Errors, with nothing written: what check refuses, V > 65,536 first of all,
// since a uint16 cannot hold those ids. The writer's error is returned as it is.
func WriteTokens(w io.Writer, t Tokens) error {
	if err := t.check(); err != nil {
		return fmt.Errorf("dataset: WriteTokens: %w", err)
	}
	le := binary.LittleEndian
	b := make([]byte, 0, tokenHeaderSize+8*len(t.Starts)+2*len(t.IDs))
	b = append(b, tokenMagic...)
	b = le.AppendUint32(b, uint32(t.V))
	b = le.AppendUint32(b, uint32(len(t.Starts)))
	b = le.AppendUint64(b, uint64(len(t.IDs)))
	b = append(b, t.Tokenizer[:]...)
	for _, s := range t.Starts {
		b = le.AppendUint64(b, uint64(s))
	}
	for _, id := range t.IDs {
		b = le.AppendUint16(b, uint16(id))
	}
	_, err := w.Write(b)
	return err
}

// ReadTokens reads a token file. It accepts exactly what WriteTokens writes.
//
// Contract:
//   - a file that reads writes back as itself, byte for byte
//   - SegmentSplit accepts the Starts of a file that reads
//   - the counts of the header are compared with the file's size before
//     anything is allocated from them, so memory follows the file, however
//     large they say they are
//   - the hash is not checked, since there is no tokenizer here (D13)
//
// Errors, with an empty Tokens: a file shorter than its header, a bad magic, a
// size other than the header's counts say, and what check refuses. An error of
// the reader is wrapped.
func ReadTokens(r io.Reader) (Tokens, error) {
	data, err := io.ReadAll(r)
	if err != nil {
		return Tokens{}, fmt.Errorf("dataset: ReadTokens: %w", err)
	}
	t, err := parseTokens(data)
	if err != nil {
		return Tokens{}, fmt.Errorf("dataset: ReadTokens: %w", err)
	}
	return t, nil
}

// parseTokens is ReadTokens on the bytes of a whole file.
func parseTokens(data []byte) (Tokens, error) {
	if len(data) < tokenHeaderSize {
		return Tokens{}, fmt.Errorf("%d bytes, too short for a header of %d", len(data), tokenHeaderSize)
	}
	if magic := string(data[:len(tokenMagic)]); magic != tokenMagic {
		return Tokens{}, fmt.Errorf("magic %q, want %q", magic, tokenMagic)
	}
	le := binary.LittleEndian
	header := data[len(tokenMagic):]
	s, n := le.Uint32(header[4:]), le.Uint64(header[8:])
	t := Tokens{V: int(le.Uint32(header))}
	copy(t.Tokenizer[:], header[16:])

	body := data[tokenHeaderSize:]
	size := uint64(len(body))
	// The first comparison keeps 2·n from overflowing: the file of n = 2⁶³
	// tokens has to fail too.
	if n > size/2 || 8*uint64(s)+2*n != size {
		return Tokens{}, fmt.Errorf("%d bytes after the header, want 8 for each of %d segments and 2 for each of %d tokens", size, s, n)
	}
	t.Starts, t.IDs = make([]int, s), make([]int, n)
	for c := range t.Starts {
		t.Starts[c] = int(le.Uint64(body[8*c:])) // from 2⁶³ on it turns negative, and check refuses it
	}
	ids := body[8*uint64(s):]
	for i := range t.IDs {
		t.IDs[i] = int(le.Uint16(ids[2*i:]))
	}
	return t, t.check()
}
