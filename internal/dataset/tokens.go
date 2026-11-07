package dataset

import (
	"bufio"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"os"
	"sync/atomic"
	"unsafe"
)

const (
	tokenMagic      = "LLMTOK1\n"
	tokenHeaderSize = len(tokenMagic) + 4 + 4 + 8 + 32 // the bytes of a token file before its starts
)

// Tokens is a corpus encoded into tokens, as a token file holds it (D13 of
// tasks/06-bpe.md). Segment c is IDs[Starts[c]:Starts[c+1]], the last one
// IDs[Starts[len(Starts)−1]:], so SegmentSplit over Starts assigns the
// segments to train, val and test. The ids are the uint16 that a model reads
// (D5 of tasks/08-tinystories.md). A segment may end in a special token, as
// each story ends in <|endoftext|> (D4 there): this package knows no special
// token, only that every id is below V. Tokenizer names what made the ids: the
// SHA-256 of the tokenizer's file, tokenizer.Hash. This package does not
// import tokenizer, so whoever has both compares them.
type Tokens struct {
	V         int // the tokenizer's Size()
	Tokenizer [32]byte
	Starts    []int // the first token of each segment
	IDs       []uint16
}

// check returns an error unless t can be a token file: V from 1 to 65,536,
// starts that SegmentSplit accepts, and every id below V. It reads each id
// once, about 0.3 s for TinyStories' 550 million (derivation 8 of
// tasks/08-tinystories.md).
func (t Tokens) check() error {
	if t.V < 1 || t.V > MaxVocab {
		return fmt.Errorf("V = %d, want 1 to %d", t.V, MaxVocab)
	}
	if err := checkStarts(t.Starts, len(t.IDs)); err != nil {
		return err
	}
	for i, id := range t.IDs {
		if int(id) >= t.V {
			return fmt.Errorf("id %d at index %d is outside [0, %d)", id, i, t.V)
		}
	}
	return nil
}

// WriteTokens writes t to w as a token file (D13 of tasks/06-bpe.md),
// little-endian, so that MapTokens can map a file and read its ids in place on
// arm64 and amd64:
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
//   - ReadTokens and MapTokens give back what was written
//   - the bytes go through a bufio.Writer, so writing TinyStories' 1.1 GB
//     costs no copy of the file in memory (step 5 of tasks/08-tinystories.md)
//   - S is not checked against uint32's limit: 4·10⁹ segments would take 32 GB
//     of starts, and ReadTokens refuses the file of a count that wrapped
//
// Errors, with nothing written: what check refuses, V > 65,536 first of all,
// since a uint16 cannot hold those ids. The writer's error is returned as it
// is: w gets no write after the first that fails, and keeps what came before.
func WriteTokens(w io.Writer, t Tokens) error {
	if err := t.check(); err != nil {
		return fmt.Errorf("dataset: WriteTokens: %w", err)
	}
	le := binary.LittleEndian
	bw := bufio.NewWriterSize(w, 1<<16)
	// A bufio.Writer keeps its first error, writes nothing after it and returns
	// it from Flush, so the writes below need no check of their own.
	var b [8]byte
	bw.WriteString(tokenMagic)
	bw.Write(le.AppendUint32(b[:0], uint32(t.V)))
	bw.Write(le.AppendUint32(b[:0], uint32(len(t.Starts))))
	bw.Write(le.AppendUint64(b[:0], uint64(len(t.IDs))))
	bw.Write(t.Tokenizer[:])
	for _, s := range t.Starts {
		bw.Write(le.AppendUint64(b[:0], uint64(s)))
	}
	for _, id := range t.IDs {
		bw.Write(le.AppendUint16(b[:0], id))
	}
	return bw.Flush()
}

// ReadTokens reads a token file. It accepts exactly what WriteTokens writes.
//
// Contract:
//   - a file that reads writes back as itself, byte for byte
//   - SegmentSplit accepts the Starts of a file that reads
//   - the counts of the header are compared with the file's size before
//     anything is allocated from them, so memory follows the file, however
//     large they say they are
//   - the IDs are a view of the bytes read where idsOf can, not a copy of
//     them; io.ReadAll's buffer grows by doubling, so a file read costs about
//     twice its size, and a large one is for MapTokens (step 5 of
//     tasks/08-tinystories.md)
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

// parseTokens is ReadTokens on the bytes of a whole file. Its IDs are
// idsOf(data's ids), so they live as long as data does.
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
	t.Starts = make([]int, s)
	for c := range t.Starts {
		t.Starts[c] = int(le.Uint64(body[8*c:])) // from 2⁶³ on it turns negative, and check refuses it
	}
	t.IDs = idsOf(body[8*uint64(s):])
	if err := t.check(); err != nil {
		return Tokens{}, err
	}
	return t, nil
}

// littleEndian reports whether this machine stores a uint16 as a token file
// does, its low byte first, as arm64 and amd64 do.
var littleEndian = binary.NativeEndian.Uint16([]byte{1, 0}) == 1

// idsOf returns the len(b)/2 little-endian uint16 that b holds (len(b) is
// even), nil for none. They are b's own memory, read in place, where the
// machine is little-endian and b starts at an even address, as a mapped file
// and a buffer of the heap do: the header of 56 + 8·S bytes leaves the ids
// aligned (derivation 8 of tasks/08-tinystories.md). Anywhere else they are a
// copy. Either way they read the same values.
func idsOf(b []byte) []uint16 {
	n := len(b) / 2
	if n == 0 {
		return nil
	}
	if littleEndian && uintptr(unsafe.Pointer(&b[0]))%unsafe.Alignof(uint16(0)) == 0 {
		return unsafe.Slice((*uint16)(unsafe.Pointer(&b[0])), n)
	}
	ids := make([]uint16, n)
	for i := range ids {
		ids[i] = binary.LittleEndian.Uint16(b[2*i:])
	}
	return ids
}

// TokenFile is a token file opened by MapTokens: its Tokens, whose IDs are the
// file's own bytes (D5 of tasks/08-tinystories.md, derivation 8).
type TokenFile struct {
	Tokens
	data []byte // the file mapped, or read where nothing maps; nil once closed
}

// mappedFiles counts the files that mapFile has mapped, or read, and unmap has
// not unmapped, so that a test can see that an error leaves nothing mapped.
var mappedFiles atomic.Int64

// unmap unmaps data, which mapFile mapped, and counts it as unmapped.
func unmap(data []byte) error {
	mappedFiles.Add(-1)
	return unmapFile(data)
}

// MapTokens opens the token file at path, mapped where the system maps files.
//
// Contract:
//   - its Tokens are what ReadTokens gives of the same file
//   - on darwin and linux the file is mapped read-only (mapFile), and IDs is a
//     slice of the mapping: a page is read from disk when it is first touched,
//     and the system's page cache holds it, one copy for every process that
//     maps the file. Elsewhere the file is read whole, and IDs is a slice of
//     those bytes. So the ids cost the file's size, not the four times of an
//     []int (derivation 8)
//   - every id is checked against V once, here
//   - the ids are read only: a write to a mapping faults. They must not be
//     read after Close, which unmaps them, nor while the file is cut short: a
//     page that the file no longer holds faults whoever reads it. So a file
//     that is mapped is replaced by a rename, as cli.ReplaceFile does, never
//     rewritten in place
//   - a TokenFile that is never closed stays mapped for the life of the
//     process, as recipe keeps it (D5)
//
// Errors, with nothing left mapped: a file that cannot be opened or mapped,
// and what ReadTokens refuses, a file shorter than its header first of all.
// Each names MapTokens and the path.
func MapTokens(path string) (*TokenFile, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("dataset: MapTokens: %w", err)
	}
	defer f.Close() // a mapping outlives the descriptor it was made from
	info, err := f.Stat()
	if err != nil {
		return nil, fmt.Errorf("dataset: MapTokens: %w", err)
	}
	data, err := mapFile(f, int(info.Size()))
	if err != nil {
		return nil, fmt.Errorf("dataset: MapTokens: %s: %w", path, err)
	}
	mappedFiles.Add(1)
	t, err := parseTokens(data)
	if err != nil {
		return nil, errors.Join(fmt.Errorf("dataset: MapTokens: %s: %w", path, err), unmap(data))
	}
	return &TokenFile{Tokens: t, data: data}, nil
}

// Close unmaps the file and empties f's Tokens. Slices of them taken before
// must not be read afterwards (MapTokens). A second Close is an error, and so
// is an error of unmapping.
func (f *TokenFile) Close() error {
	if f.data == nil {
		return errors.New("dataset: Close: the token file is closed already")
	}
	err := unmap(f.data)
	f.Tokens, f.data = Tokens{}, nil
	if err != nil {
		return fmt.Errorf("dataset: Close: %w", err)
	}
	return nil
}
