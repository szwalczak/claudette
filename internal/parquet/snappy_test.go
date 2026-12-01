package parquet

import (
	"bytes"
	"encoding/binary"
	"runtime"
	"strings"
	"testing"

	"tolk/internal/tensor"
)

// TestSnappyTable decodes blocks written by hand from the format's
// description: a literal of each length form, a copy of each kind, copies
// that overlap what they write, and blocks whose lengths or offsets lie.
func TestSnappyTable(t *testing.T) {
	long := strings.Repeat("abcdefghij", 7) // 70 bytes: a literal with one byte of length
	blk := func(n int, elems ...[]byte) []byte {
		return append(binary.AppendUvarint(nil, uint64(n)), bytes.Join(elems, nil)...)
	}
	tests := []struct {
		name  string
		block []byte
		want  string // "" with err: an error with err in its message
		err   string
	}{
		{name: "empty", block: blk(0), want: ""},
		{name: "literal", block: blk(3, []byte{2 << 2}, []byte("abc")), want: "abc"},
		{name: "literal, 60 bytes in the tag", block: blk(60, []byte{59 << 2}, []byte(long[:60])), want: long[:60]},
		{name: "literal, length in 1 byte", block: blk(70, []byte{60 << 2, 69}, []byte(long)), want: long},
		{name: "literal, length in 2 bytes", block: blk(70, []byte{61 << 2, 69, 0}, []byte(long)), want: long},
		{name: "literal, length in 3 bytes", block: blk(70, []byte{62 << 2, 69, 0, 0}, []byte(long)), want: long},
		{name: "literal, length in 4 bytes", block: blk(70, []byte{63 << 2, 69, 0, 0, 0}, []byte(long)), want: long},
		{name: "copy, 1-byte offset", block: blk(9, []byte{3 << 2, 'w', 'x', 'y', 'z'}, []byte{1<<2 | 1, 4}), want: "wxyzwxyzw"},
		{name: "copy, 11-bit offset", block: blk(70+4, []byte{60 << 2, 69}, []byte(long), []byte{0<<2 | 0<<5 | 1, 70}), want: long + "abcd"},
		{name: "copy, 2-byte offset", block: blk(73, []byte{60 << 2, 69}, []byte(long), []byte{2<<2 | 2, 70, 0}), want: long + "abc"},
		{name: "copy, 4-byte offset", block: blk(71, []byte{60 << 2, 69}, []byte(long), []byte{0<<2 | 3, 10, 0, 0, 0}), want: long + "a"},
		{name: "copy, 64 bytes", block: blk(66, []byte{1 << 2, 'a', 'b'}, []byte{63<<2 | 2, 2, 0}), want: strings.Repeat("ab", 33)},
		{name: "overlap, offset 1", block: blk(10, []byte{0, 'q'}, []byte{5<<2 | 1, 1}), want: strings.Repeat("q", 10)},
		{name: "overlap, offset 2", block: blk(9, []byte{1 << 2, 'a', 'b'}, []byte{3<<2 | 1, 2}), want: "ababababa"},
		{name: "no length", block: nil, err: "a bad length"},
		{name: "length longer than the data", block: blk(10, []byte{2 << 2}, []byte("abc")), err: "3 bytes, want 10"},
		{name: "length above 64/3 of the data", block: blk(65, []byte{1<<2 | 2, 1, 0}), err: "65 bytes from 3"},
		{name: "literal past the declared length", block: blk(2, []byte{2 << 2}, []byte("abc")), err: "a literal of 3"},
		{name: "literal past the data", block: blk(5, []byte{4 << 2}, []byte("abc")), err: "a literal of 5"},
		{name: "literal length cut short", block: blk(5, []byte{62 << 2, 4}), err: "unexpected end"},
		{name: "copy past the declared length", block: blk(4, []byte{1 << 2, 'a', 'b'}, []byte{0<<2 | 1, 2}), err: "a copy of 4 bytes with 2 left"},
		{name: "copy before the start", block: blk(7, []byte{2 << 2, 'a', 'b', 'c'}, []byte{0<<2 | 1, 4}), err: "offset 4 after 3"},
		{name: "copy from offset 0", block: blk(7, []byte{2 << 2, 'a', 'b', 'c'}, []byte{0<<2 | 1, 0}), err: "offset 0"},
		{name: "copy cut short", block: blk(7, []byte{2 << 2, 'a', 'b', 'c'}, []byte{0<<2 | 3, 1, 0}), err: "unexpected end"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := snappy(tt.block)
			switch {
			case tt.err != "" && (err == nil || !strings.Contains(err.Error(), tt.err)):
				t.Errorf("err %v, want one with %q", err, tt.err)
			case tt.err == "" && err != nil:
				t.Errorf("err %v", err)
			case tt.err == "" && string(got) != tt.want:
				t.Errorf("%q, want %q", got, tt.want)
			}
		})
	}
}

// TestSnappyRoundTrip decodes what compress, the test's own compressor,
// encodes: text, runs, random bytes, and a repeat 70,000 bytes back, which
// needs an offset of 4 bytes. Every kind of element comes up.
func TestSnappyRoundTrip(t *testing.T) {
	rng := tensor.NewRNG(1)
	random := func(n int, alphabet int) []byte {
		b := make([]byte, n)
		for i := range b {
			b[i] = byte(rng.IntN(alphabet))
		}
		return b
	}
	far := random(70_000, 256)
	inputs := map[string][]byte{
		"empty":       nil,
		"one byte":    {7},
		"text":        []byte(strings.Repeat("Dawno, dawno temu w magicznym ogrodzie 🌸🦋🌈\n", 50)),
		"run":         bytes.Repeat([]byte{'x'}, 1000),
		"random":      random(5000, 256),
		"few symbols": random(5000, 3),
		"far repeat":  append(far, far[:100]...),
	}
	var used [4]int
	for name, src := range inputs {
		block, u := compress(src)
		for k := range used {
			used[k] += u[k]
		}
		got, err := snappy(block)
		if err != nil || !bytes.Equal(got, src) {
			t.Errorf("%s: %d bytes and err %v, want the %d bytes back", name, len(got), err, len(src))
		}
	}
	for k, n := range used {
		if n == 0 {
			t.Errorf("no element of kind %d among %v", k, used)
		}
	}
	t.Logf("elements: %d literals, %d copies of 1-byte offset, %d of 2, %d of 4", used[0], used[1], used[2], used[3])
}

// FuzzSnappy: any bytes decode to the length they declare, or to an error,
// never a panic, and allocate no more than 64/3 times their length allows,
// beside an error's message.
func FuzzSnappy(f *testing.F) {
	for _, s := range []string{"", "a", "abcabcabcabc", strings.Repeat("Litwo! Ojczyzno moja! ", 20)} {
		block, _ := compress([]byte(s))
		f.Add(block)
	}
	f.Fuzz(func(t *testing.T, block []byte) {
		got, err := snappy(block)
		if err == nil {
			n, _ := binary.Uvarint(block)
			if uint64(len(got)) != n {
				t.Errorf("%d bytes, but the block declares %d", len(got), n)
			}
		}
		if _, b := allocated(func() { snappy(block) }); b > float64(64*len(block)+1024) {
			t.Errorf("%.0f bytes allocated for a block of %d", b, len(block))
		}
	})
}

// allocated returns the bytes that f allocates on the heap, after a first call
// that is not counted: testutil.Allocated with one run, which the tests of this
// package cannot import, since testutil imports dataset, which imports parquet.
func allocated(f func()) (allocs, bytes float64) {
	f()
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	f()
	runtime.ReadMemStats(&after)
	return float64(after.Mallocs - before.Mallocs), float64(after.TotalAlloc - before.TotalAlloc)
}
