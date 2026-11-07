package dataset_test

import (
	"bytes"
	"encoding/binary"
	"errors"
	"io"
	"reflect"
	"slices"
	"strings"
	"testing"
	"testing/iotest"

	"llm/internal/dataset"
	"llm/internal/testutil"
)

// The offsets in smallFile, from the sizes of the fields of D13 of
// tasks/06-bpe.md.
const (
	offV, offS, offN = 8, 12, 16
	offStarts        = 56
	offIDs           = offStarts + 3*8
)

// smallTokens is the content of smallFile.
var smallTokens = dataset.Tokens{V: 300, Tokenizer: smallHash(), Starts: []int{0, 2, 2}, IDs: []int{5, 299, 256}}

// smallHash is a hash whose every byte differs, so that a field read from the
// wrong place shows.
func smallHash() (h [32]byte) {
	for i := range h {
		h[i] = byte(0xa0 + i)
	}
	return h
}

// smallFile returns a token file of three tokens in three segments, the last
// one empty, written by hand from D13 of tasks/06-bpe.md, a field on a line.
func smallFile() []byte {
	hash := smallHash()
	return slices.Concat(
		[]byte("LLMTOK1\n"),
		[]byte{0x2c, 0x01, 0, 0},          // V = 300
		[]byte{3, 0, 0, 0},                // S
		[]byte{3, 0, 0, 0, 0, 0, 0, 0},    // N
		hash[:],                           // tokenizer
		[]byte{0, 0, 0, 0, 0, 0, 0, 0},    // starts[0]
		[]byte{2, 0, 0, 0, 0, 0, 0, 0},    // starts[1]
		[]byte{2, 0, 0, 0, 0, 0, 0, 0},    // starts[2]
		[]byte{5, 0, 0x2b, 0x01, 0, 0x01}, // ids: 5, 299, 256
	)
}

// write returns the token file of tok.
func write(t *testing.T, tok dataset.Tokens) []byte {
	t.Helper()
	var b bytes.Buffer
	if err := dataset.WriteTokens(&b, tok); err != nil {
		t.Fatal(err)
	}
	return b.Bytes()
}

// same reports whether a and b hold the same tokens: an empty slice and a nil
// one are the same.
func same(a, b dataset.Tokens) bool {
	return a.V == b.V && a.Tokenizer == b.Tokenizer && slices.Equal(a.Starts, b.Starts) && slices.Equal(a.IDs, b.IDs)
}

// TestWriteTokens compares the bytes with the file written by hand.
func TestWriteTokens(t *testing.T) {
	if got := write(t, smallTokens); !bytes.Equal(got, smallFile()) {
		t.Errorf("wrote\n%x\nwant\n%x", got, smallFile())
	}
}

// TestReadTokensFile reads the file written by hand.
func TestReadTokensFile(t *testing.T) {
	got, err := dataset.ReadTokens(bytes.NewReader(smallFile()))
	if err != nil {
		t.Fatal(err)
	}
	if !same(got, smallTokens) {
		t.Errorf("read %+v, want %+v", got, smallTokens)
	}
}

// TestTokensRoundTrip: a token file read back is what was written, and it has
// the size of D13.
func TestTokensRoundTrip(t *testing.T) {
	tests := []struct {
		name string
		tok  dataset.Tokens
	}{
		{"small", smallTokens},
		{"no segments", dataset.Tokens{V: 1}},
		{"one segment", dataset.Tokens{V: 3, Starts: []int{0}, IDs: []int{2, 1, 0}}},
		{"empty segments first, in the middle and last", dataset.Tokens{V: 2, Starts: []int{0, 0, 1, 1, 3, 3}, IDs: []int{1, 0, 1}}},
		{"only empty segments", dataset.Tokens{V: 2, Starts: []int{0, 0}}},
		{"the largest V and the largest id", dataset.Tokens{V: 65536, Starts: []int{0}, IDs: []int{65535, 0, 32768}}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			file := write(t, tt.tok)
			if want := 56 + 8*len(tt.tok.Starts) + 2*len(tt.tok.IDs); len(file) != want {
				t.Errorf("%d bytes, want %d", len(file), want)
			}
			got, err := dataset.ReadTokens(bytes.NewReader(file))
			if err != nil {
				t.Fatal(err)
			}
			if !same(got, tt.tok) {
				t.Errorf("read %+v, want %+v", got, tt.tok)
			}
			if again := write(t, got); !bytes.Equal(again, file) {
				t.Errorf("written again:\n%x\nwant\n%x", again, file)
			}
		})
	}
}

// TestWriteTokensErrors: what no token file can hold is an error, with nothing
// written.
func TestWriteTokensErrors(t *testing.T) {
	tests := []struct {
		name    string
		tok     dataset.Tokens
		wantErr string
	}{
		{"V above what a uint16 holds", dataset.Tokens{V: 65537}, "V = 65537, want 1 to 65536"},
		{"V = 0", dataset.Tokens{}, "V = 0"},
		{"negative V", dataset.Tokens{V: -1}, "V = -1"},
		{"an id equal to V", dataset.Tokens{V: 3, Starts: []int{0}, IDs: []int{2, 3}}, "id 3 at index 1 is outside [0, 3)"},
		{"a negative id", dataset.Tokens{V: 3, Starts: []int{0}, IDs: []int{-1}}, "id -1 at index 0"},
		{"starts from 1", dataset.Tokens{V: 3, Starts: []int{1}, IDs: []int{0, 0}}, "starts[0] = 1"},
		{"starts that decrease", dataset.Tokens{V: 3, Starts: []int{0, 2, 1}, IDs: []int{0, 0, 0}}, "starts[2] = 1"},
		{"a start beyond the tokens", dataset.Tokens{V: 3, Starts: []int{0, 3}, IDs: []int{0, 0}}, "starts[1] = 3"},
		{"tokens in no segment", dataset.Tokens{V: 3, IDs: []int{0}}, "no segments for a total of 1"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var b bytes.Buffer
			err := dataset.WriteTokens(&b, tt.tok)
			if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
				t.Fatalf("error = %v, want one containing %q", err, tt.wantErr)
			}
			if b.Len() != 0 {
				t.Errorf("%d bytes written together with an error", b.Len())
			}
		})
	}
}

// TestWriteTokensWriterError: the writer's error comes back.
func TestWriteTokensWriterError(t *testing.T) {
	if err := dataset.WriteTokens(&testutil.FailAfter{}, smallTokens); !errors.Is(err, testutil.ErrWrite) {
		t.Errorf("error = %v, want %v", err, testutil.ErrWrite)
	}
}

// set returns a change of a file that writes b at off.
func set(off int, b []byte) func([]byte) []byte {
	return func(file []byte) []byte {
		copy(file[off:], b)
		return file
	}
}

func le16(x uint16) []byte { return binary.LittleEndian.AppendUint16(nil, x) }
func le32(x uint32) []byte { return binary.LittleEndian.AppendUint32(nil, x) }
func le64(x uint64) []byte { return binary.LittleEndian.AppendUint64(nil, x) }

// badTokenFiles changes smallFile into what ReadTokens must refuse. Its 30
// bytes after the header are 3 starts and 3 ids.
var badTokenFiles = []struct {
	name    string
	change  func([]byte) []byte
	wantErr string
}{
	{"a bad magic", set(0, []byte("X")), `magic "XLMTOK1\n"`},
	{"another version", set(6, []byte("2")), `magic "LLMTOK2\n"`},
	{"V = 0", set(offV, le32(0)), "V = 0"},
	{"V above the limit", set(offV, le32(65537)), "V = 65537"},
	{"one segment more than the bytes", set(offS, le32(4)), "want 8 for each of 4 segments"},
	{"one segment fewer", set(offS, le32(2)), "want 8 for each of 2 segments"},
	{"one token more than the bytes", set(offN, le64(4)), "and 2 for each of 4 tokens"},
	{"one token fewer", set(offN, le64(2)), "and 2 for each of 2 tokens"},
	{"an N whose double overflows to the size", set(offN, le64(1<<63+3)), "and 2 for each of 9223372036854775811 tokens"},
	{"the largest N", set(offN, le64(1<<64-1)), "and 2 for each of 18446744073709551615 tokens"},
	{"the largest S", set(offS, le32(1<<32-1)), "want 8 for each of 4294967295 segments"},
	{"an S whose 8·S would overflow a uint32 to the size", set(offS, le32(1<<29+3)), "want 8 for each of 536870915 segments"},
	{"a byte too many", func(file []byte) []byte { return append(file, 0) }, "31 bytes after the header"},
	{"two bytes too many", func(file []byte) []byte { return append(file, 0, 0) }, "32 bytes after the header"},
	{"starts from 1", set(offStarts, le64(1)), "starts[0] = 1"},
	{"starts that decrease", set(offStarts+16, le64(1)), "starts[2] = 1"},
	{"a start beyond the tokens", set(offStarts+16, le64(4)), "starts[2] = 4"},
	{"a start that turns negative", set(offStarts+8, le64(1<<63)), "starts[1] = -9223372036854775808"},
	{"tokens in no segment", func(file []byte) []byte {
		return slices.Delete(set(offS, le32(0))(file), offStarts, offIDs)
	}, "no segments for a total of 3"},
	{"an id equal to V", set(offIDs, le16(300)), "id 300 at index 0 is outside [0, 300)"},
	{"the last id above V", set(offIDs+4, le16(65535)), "id 65535 at index 2"},
}

// TestReadTokensErrors: every change of badTokenFiles is an error, with an
// empty Tokens.
func TestReadTokensErrors(t *testing.T) {
	for _, tt := range badTokenFiles {
		t.Run(tt.name, func(t *testing.T) {
			got, err := dataset.ReadTokens(bytes.NewReader(tt.change(smallFile())))
			if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
				t.Fatalf("error = %v, want one containing %q", err, tt.wantErr)
			}
			if !strings.HasPrefix(err.Error(), "dataset: ReadTokens: ") {
				t.Errorf("error %q does not name ReadTokens", err)
			}
			if !reflect.DeepEqual(got, dataset.Tokens{}) {
				t.Errorf("Tokens %+v together with an error", got)
			}
		})
	}
}

// TestReadTokensOtherCounts: counts that add up to the size in another way are
// another valid file, as an edit that keeps a tokenizer's lines consistent is:
// S = 2 and N = 7 cover the same 30 bytes as S = 3 and N = 3 do, and only the
// hash of a tokenizer could tell. (The 3 ids of smallFile and the 2 of its third
// start, read as ids, are below V.)
func TestReadTokensOtherCounts(t *testing.T) {
	file := set(offN, le64(7))(set(offS, le32(2))(smallFile()))
	got, err := dataset.ReadTokens(bytes.NewReader(file))
	if err != nil {
		t.Fatal(err)
	}
	want := dataset.Tokens{V: 300, Tokenizer: smallHash(), Starts: []int{0, 2}, IDs: []int{2, 0, 0, 0, 5, 299, 256}}
	if !same(got, want) {
		t.Errorf("read %+v, want %+v", got, want)
	}
}

// TestReadTokensCutShort: a file cut after any of its bytes is an error.
func TestReadTokensCutShort(t *testing.T) {
	file := smallFile()
	for n := range len(file) {
		if _, err := dataset.ReadTokens(bytes.NewReader(file[:n])); err == nil {
			t.Errorf("the first %d of %d bytes read without an error", n, len(file))
		}
	}
}

// TestReadTokensReaderError: an error of the reader comes back, at the start of
// a file and in the middle of one.
func TestReadTokensReaderError(t *testing.T) {
	boom := errors.New("read failed")
	for _, r := range []io.Reader{
		iotest.ErrReader(boom),
		io.MultiReader(bytes.NewReader(smallFile()[:20]), iotest.ErrReader(boom)),
	} {
		got, err := dataset.ReadTokens(r)
		if !errors.Is(err, boom) {
			t.Errorf("error = %v, want %v", err, boom)
		}
		if !reflect.DeepEqual(got, dataset.Tokens{}) {
			t.Errorf("Tokens %+v together with an error", got)
		}
	}
}

// FuzzReadTokens: any bytes, no panic, and no allocation that the file does not
// pay for (the fuzzer finds one as an out-of-memory crash). A file that reads
// writes back as itself, and its Starts are what SegmentSplit accepts.
func FuzzReadTokens(f *testing.F) {
	f.Add(smallFile())
	for _, tt := range badTokenFiles {
		f.Add(tt.change(smallFile()))
	}
	f.Fuzz(func(t *testing.T, file []byte) {
		tok, err := dataset.ReadTokens(bytes.NewReader(file))
		if err != nil {
			return
		}
		if got := write(t, tok); !bytes.Equal(got, file) {
			t.Errorf("%x reads, and writes back as %x", file, got)
		}
		s := dataset.SegmentSplit(tok.Starts, len(tok.IDs), dataset.ValFrac, dataset.TestFrac, dataset.SplitSeed)
		if n := s.Train.Len() + s.Val.Len() + s.Test.Len(); n != len(tok.IDs) {
			t.Errorf("the split holds %d of %d tokens", n, len(tok.IDs))
		}
	})
}
