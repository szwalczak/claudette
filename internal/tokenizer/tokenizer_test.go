package tokenizer

import (
	"bytes"
	"errors"
	"fmt"
	"math"
	"reflect"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"llm/internal/dataset"
	"llm/internal/testutil"
)

// TestTokenizers checks the contract of Tokenizer (D10 of tasks/06-bpe.md) on
// Char and BPE, used through the interface: Decode(Encode(s)) == s; Decode
// accepts every id of [0, Size()); an id outside it, negative ones too, is an
// error that names the id and its index, with an empty result.
func TestTokenizers(t *testing.T) {
	const s = "zażółć gęślą jaźń"
	b, _ := trainOn(t, 10, s)
	for _, tok := range []Tokenizer{NewChar(s), b} {
		t.Run(fmt.Sprintf("%T", tok), func(t *testing.T) {
			ids, err := tok.Encode(s)
			if err != nil {
				t.Fatal(err)
			}
			if back, err := tok.Decode(ids); err != nil || back != s {
				t.Errorf("Decode(Encode(%q)) = %q, %v", s, back, err)
			}
			v := tok.Size()
			all := make([]int, v)
			for id := range all {
				all[id] = id
			}
			if _, err := tok.Decode(all); err != nil {
				t.Errorf("Decode of every id: %v", err)
			}

			tests := []struct {
				name    string
				ids     []int
				wantErr string // a substring of the error message
			}{
				{"id equal to Size", []int{0, v}, fmt.Sprintf("id %d at index 1 is outside [0, %d)", v, v)},
				{"far outside", []int{99999}, "id 99999 at index 0"},
				{"negative", []int{v - 1, 0, -1}, "id -1 at index 2"},
			}
			for _, tt := range tests {
				t.Run(tt.name, func(t *testing.T) {
					back, err := tok.Decode(tt.ids)
					if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
						t.Fatalf("Decode(%v) error = %v, want one containing %q", tt.ids, err, tt.wantErr)
					}
					if back != "" {
						t.Errorf("Decode returned %q together with an error", back)
					}
				})
			}
		})
	}
}

// TestConcurrentUse holds what the comments of Char and BPE promise, and phase
// 8's parallel encoding rests on: goroutines that share a tokenizer get what
// one goroutine gets. Under go test -race it also finds a write to shared state.
func TestConcurrentUse(t *testing.T) {
	const s = "zażółć gęślą jaźń, zażółć gęślą jaźń"
	b, _ := trainWith(t, SplitGPT2, 10, s)
	for _, tok := range []Tokenizer{NewChar(s), b} {
		t.Run(fmt.Sprintf("%T", tok), func(t *testing.T) {
			want, err := tok.Encode(s)
			if err != nil {
				t.Fatal(err)
			}
			var wg sync.WaitGroup
			for range 8 {
				wg.Go(func() {
					for range 200 {
						ids, err := tok.Encode(s)
						if err != nil || !slices.Equal(ids, want) {
							t.Errorf("Encode = %v, %v, want %v", ids, err, want)
							return
						}
						if back, err := tok.Decode(ids); err != nil || back != s {
							t.Errorf("Decode = %q, %v, want %q", back, err, s)
							return
						}
					}
				})
			}
			wg.Wait()
		})
	}
}

// TestBitsPerByte: derivation 6's formula by hand, at 2 bits per token. Under
// Char, a = 0, b = 1 and ą = 2, which takes two bytes; under BPE the token 256
// is "aa"; a special token counts its name's 13 bytes. Only the positions
// scored count, and each as often as it is listed.
func TestBitsPerByte(t *testing.T) {
	const nats = 2 * math.Ln2
	char := NewChar("abą")
	bpe, _ := trainOn(t, 1, "aa")
	special, _ := trainSpecial(t, SplitNone, 0, "a", EndOfText)
	tests := []struct {
		name string
		tok  Tokenizer
		ids  []uint16
		pos  []int
		nats float64
		want float64
	}{
		{"one byte each is bits per character", char, []uint16{0, 1, 0}, []int{0, 1, 2}, nats, 2},
		{"a letter of two bytes", char, []uint16{2}, []int{0}, nats, 1},
		{"a letter of two among the others", char, []uint16{2, 0, 1}, []int{0, 1, 2}, nats, 1.5},
		{"the other positions do not count", char, []uint16{0, 2, 1}, []int{0, 2}, nats, 2},
		{"listed twice, counted twice", char, []uint16{2, 0}, []int{0, 0, 1}, nats, 1.2},
		{"a token of two bytes", bpe, []uint16{256, 97}, []int{0}, nats, 1},
		{"a token of two and one of one", bpe, []uint16{256, 97}, []int{0, 1}, nats, 4.0 / 3},
		{"a special token", special, []uint16{97, 256}, []int{1}, nats, 2.0 / 13},
		{"a loss of 0", char, []uint16{0}, []int{0}, 0, 0},
		{"NaN stays", char, []uint16{0}, []int{0}, math.NaN(), math.NaN()},
		{"Inf stays", char, []uint16{0}, []int{0}, math.Inf(1), math.Inf(1)},
		{"no positions", char, []uint16{0}, nil, nats, math.NaN()},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := BitsPerByte(tt.tok, tt.ids, tt.pos, tt.nats)
			if err != nil {
				t.Fatal(err)
			}
			if !testutil.Same(got, tt.want) && !(math.Abs(got-tt.want) <= 1e-12) {
				t.Errorf("BitsPerByte = %v, want %v", got, tt.want)
			}
		})
	}
}

// TestBitsPerByteErrors: an id that the tokenizer cannot decode is an error that
// wraps Decode's, with a NaN; one outside the positions scored is not read; and
// a position outside ids is a panic.
func TestBitsPerByteErrors(t *testing.T) {
	char := NewChar("ab")
	got, err := BitsPerByte(char, []uint16{0, 9}, []int{0, 1}, 1)
	if err == nil || !strings.Contains(err.Error(), "id 9 at index 1") || errors.Unwrap(err) == nil {
		t.Errorf("error = %v, want one that wraps Decode's about id 9", err)
	}
	if !math.IsNaN(got) {
		t.Errorf("BitsPerByte = %v together with an error, want NaN", got)
	}
	if _, err := BitsPerByte(char, []uint16{0, 9}, []int{0}, 1); err != nil {
		t.Errorf("an id outside the positions: %v", err)
	}
	testutil.MustPanic(t, "a position outside ids", func() { BitsPerByte(char, []uint16{0}, []int{1}, 1) })
}

// TestEncodeSegments: each segment is encoded on its own, under both
// tokenizers: its ids are those of Encode, so a word cut by a boundary is two
// pieces, and starts says where it begins. An empty segment takes no ids and
// keeps its start.
func TestEncodeSegments(t *testing.T) {
	segs := []string{"the ca", "", "t sat", "\n"}
	text := strings.Join(segs, "")
	b, _ := trainOn(t, 8, text)
	for _, tok := range []Tokenizer{NewChar(text), b} {
		t.Run(fmt.Sprintf("%T", tok), func(t *testing.T) {
			ids, starts, err := EncodeSegments(tok, segs)
			if err != nil {
				t.Fatal(err)
			}
			if len(starts) != len(segs) {
				t.Fatalf("%d starts for %d segments", len(starts), len(segs))
			}
			pos := 0
			for k, seg := range segs {
				want, err := tok.Encode(seg)
				if err != nil {
					t.Fatal(err)
				}
				if starts[k] != pos {
					t.Errorf("starts[%d] = %d, want %d", k, starts[k], pos)
				}
				if got := ids[pos : pos+len(want)]; !slices.Equal(got, want) {
					t.Errorf("segment %d: ids %v, want %v", k, got, want)
				}
				pos += len(want)
			}
			if pos != len(ids) {
				t.Errorf("%d ids, want %d", len(ids), pos)
			}
		})
	}
}

// TestEncodeSegmentsNone: no segments give no ids and no starts.
func TestEncodeSegmentsNone(t *testing.T) {
	ids, starts, err := EncodeSegments(NewChar("a"), nil)
	if err != nil || len(ids) != 0 || len(starts) != 0 {
		t.Errorf("EncodeSegments of nothing = %v, %v, %v", ids, starts, err)
	}
}

// TestEncodeSegmentsError: a segment that cannot be encoded is an error that
// names it, with no ids.
func TestEncodeSegmentsError(t *testing.T) {
	ids, starts, err := EncodeSegments(NewChar("ab"), []string{"ab", "b", "z"})
	if err == nil || !strings.Contains(err.Error(), "segment 2") || errors.Unwrap(err) == nil {
		t.Fatalf("error = %v, want one that names segment 2 and wraps Encode's", err)
	}
	if ids != nil || starts != nil {
		t.Errorf("ids %v, starts %v together with an error", ids, starts)
	}
}

// checkSegmentSplit checks D12 of tasks/06-bpe.md and done-when item 4 on a
// text encoded by chunks: the ids of chunk k decode to chunk k, and SegmentSplit
// over the starts puts in train, val and test the text that ChunkSplit puts
// there, character for character. It returns the ids and the starts.
func checkSegmentSplit(t *testing.T, tok Tokenizer, text string) (ids, starts []int) {
	t.Helper()
	segs := dataset.Segments(text, dataset.Chunk)
	ids, starts, err := EncodeSegments(tok, segs)
	if err != nil {
		t.Fatal(err)
	}
	for k, seg := range segs {
		end := len(ids)
		if k+1 < len(starts) {
			end = starts[k+1]
		}
		if got, err := tok.Decode(ids[starts[k]:end]); err != nil || got != seg {
			t.Fatalf("chunk %d decodes to %q, %v, want %q", k, got, err, seg)
		}
	}
	chars := []rune(text)
	byChars := dataset.ChunkSplit(len(chars), dataset.Chunk, dataset.ValFrac, dataset.TestFrac, dataset.SplitSeed)
	byTokens := dataset.SegmentSplit(starts, len(ids), dataset.ValFrac, dataset.TestFrac, dataset.SplitSeed)
	for _, part := range []struct {
		name          string
		chars, tokens dataset.Ranges
	}{{"train", byChars.Train, byTokens.Train}, {"val", byChars.Val, byTokens.Val}, {"test", byChars.Test, byTokens.Test}} {
		want := make([]rune, 0, part.chars.Len())
		for _, p := range part.chars.List() {
			want = append(want, chars[p])
		}
		got := make([]int, 0, part.tokens.Len())
		for _, p := range part.tokens.List() {
			got = append(got, ids[p])
		}
		if back, err := tok.Decode(got); err != nil || back != string(want) {
			t.Errorf("%s: the tokens of SegmentSplit are not the text of ChunkSplit (%d and %d bytes, %v)", part.name, len(back), len(string(want)), err)
		}
	}
	return ids, starts
}

// TestSegmentSplitOfTokens: phase 4's split carries over to tokens, on a text
// with Polish letters, under both tokenizers. Under Char a token is a
// character, so the token positions are ChunkSplit's own.
func TestSegmentSplitOfTokens(t *testing.T) {
	text := strings.Repeat("zażółć gęślą jaźń, the cat sat\n", 500)
	b, _ := trainOn(t, 40, text)
	checkSegmentSplit(t, b, text)

	c := NewChar(text)
	ids, starts := checkSegmentSplit(t, c, text)
	got := dataset.SegmentSplit(starts, len(ids), dataset.ValFrac, dataset.TestFrac, dataset.SplitSeed)
	want := dataset.ChunkSplit(len(ids), dataset.Chunk, dataset.ValFrac, dataset.TestFrac, dataset.SplitSeed)
	if !reflect.DeepEqual(got, want) {
		t.Error("over the characters of Char, SegmentSplit is not ChunkSplit")
	}
}

// TestSegmentSplitOfCorpora is done-when item 4 on both whole corpora, at
// V = 1024, under each corpus's own tokenizer.
func TestSegmentSplitOfCorpora(t *testing.T) {
	for _, name := range []string{"shakespeare", "pan-tadeusz"} {
		t.Run(name, func(t *testing.T) {
			text := testutil.Corpus(t, name)
			b, _ := trainV(t, chunkWords(t, name, SplitGPT2), 1024)
			checkSegmentSplit(t, b, text)
		})
	}
}

// TestTokenFileCosts is step 6's experiment: what encoding by segments adds to
// the tokens (D12), and what a token file costs against encoding afresh
// (D13). The token counts are deterministic, and are those of the plan's
// simulation. A file read back holds the ids and names its tokenizer.
func TestTokenFileCosts(t *testing.T) {
	testutil.Experiment(t)
	tests := []struct {
		name        string
		v           int
		whole, segs int // the tokens of the corpus as one text and in segments
	}{
		{"shakespeare", 1024, 459817, 460673},
		{"shakespeare", 4096, 344546, 345651},
		{"pan-tadeusz", 1024, 196592, 196887},
		{"pan-tadeusz", 4096, 145625, 146034},
	}
	for _, tt := range tests {
		t.Run(fmt.Sprintf("%s/V=%d", tt.name, tt.v), func(t *testing.T) {
			segs := dataset.Segments(testutil.Corpus(t, tt.name), dataset.Chunk)
			b, _ := trainV(t, chunkWords(t, tt.name, SplitGPT2), tt.v)
			start := time.Now()
			ids, starts, err := EncodeSegments(b, segs)
			if err != nil {
				t.Fatal(err)
			}
			encoding := time.Since(start)
			whole := len(encode(t, b, strings.Join(segs, "")))

			toks := dataset.Tokens{V: b.Size(), Tokenizer: Hash(b), Starts: starts, IDs: dataset.Uint16s(ids)}
			var file bytes.Buffer
			start = time.Now()
			if err := dataset.WriteTokens(&file, toks); err != nil {
				t.Fatal(err)
			}
			writing := time.Since(start)
			start = time.Now()
			back, err := dataset.ReadTokens(bytes.NewReader(file.Bytes()))
			if err != nil {
				t.Fatal(err)
			}
			reading := time.Since(start)

			if back.V != toks.V || back.Tokenizer != Hash(b) || !slices.Equal(back.Starts, starts) || !slices.Equal(back.IDs, toks.IDs) {
				t.Error("the file does not read back as written")
			}
			if want := 56 + 8*len(starts) + 2*len(ids); file.Len() != want {
				t.Errorf("the file has %d bytes, want %d", file.Len(), want)
			}
			if whole != tt.whole || len(ids) != tt.segs {
				t.Errorf("%d tokens as one text and %d in segments, want %d and %d", whole, len(ids), tt.whole, tt.segs)
			}
			added := len(ids) - whole
			t.Logf("%d tokens in %d segments, %d as one text: +%d, +%.2f%%", len(ids), len(starts), whole, added, 100*float64(added)/float64(whole))
			t.Logf("file %d bytes, %d of them ids; encoding %v, writing %v, reading %v", file.Len(), 2*len(ids), encoding, writing, reading)
		})
	}
}
