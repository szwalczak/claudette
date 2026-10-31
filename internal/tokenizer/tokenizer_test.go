package tokenizer

import (
	"bytes"
	"errors"
	"fmt"
	"slices"
	"strings"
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
		chars, tokens []int
	}{{"train", byChars.Train, byTokens.Train}, {"val", byChars.Val, byTokens.Val}, {"test", byChars.Test, byTokens.Test}} {
		want := make([]rune, len(part.chars))
		for i, p := range part.chars {
			want[i] = chars[p]
		}
		got := make([]int, len(part.tokens))
		for i, p := range part.tokens {
			got[i] = ids[p]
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
	if !slices.Equal(got.Train, want.Train) || !slices.Equal(got.Val, want.Val) || !slices.Equal(got.Test, want.Test) {
		t.Error("over the characters of Char, SegmentSplit is not ChunkSplit")
	}
}

// TestSegmentSplitOfCorpora is done-when item 4 on both whole corpora, at
// V = 1024, under each corpus's own tokenizer.
func TestSegmentSplitOfCorpora(t *testing.T) {
	for _, name := range []string{"shakespeare", "pan-tadeusz"} {
		t.Run(name, func(t *testing.T) {
			text := testutil.Corpus(t, name)
			b, _, err := TrainBPE(chunkWords(t, name, SplitGPT2), 768)
			if err != nil {
				t.Fatal(err)
			}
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
			b, _, err := TrainBPE(chunkWords(t, tt.name, SplitGPT2), tt.v-256)
			if err != nil {
				t.Fatal(err)
			}
			start := time.Now()
			ids, starts, err := EncodeSegments(b, segs)
			if err != nil {
				t.Fatal(err)
			}
			encoding := time.Since(start)
			whole := len(encode(t, b, strings.Join(segs, "")))

			toks := dataset.Tokens{V: b.Size(), Tokenizer: Hash(b), Starts: starts, IDs: ids}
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

			if back.V != toks.V || back.Tokenizer != Hash(b) || !slices.Equal(back.Starts, starts) || !slices.Equal(back.IDs, ids) {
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
