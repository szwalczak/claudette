package tokenizer

import (
	"fmt"
	"maps"
	"slices"
	"strings"
	"testing"
	"time"
	"unicode/utf8"

	"llm/internal/tensor"
	"llm/internal/testutil"
)

// trainOn trains a tokenizer of the given number of merges on the texts, each
// one piece (SplitNone) added with weight 1, and fails t if training fails.
func trainOn(t *testing.T, merges int, texts ...string) (*BPE, []int64) {
	t.Helper()
	return trainWith(t, SplitNone, merges, texts...)
}

// trainWith is trainOn with the texts cut by split.
func trainWith(t *testing.T, split string, merges int, texts ...string) (*BPE, []int64) {
	t.Helper()
	w := NewWords(split)
	for _, s := range texts {
		w.Add(s, 1)
	}
	b, counts, err := TrainBPE(w, merges)
	if err != nil {
		t.Fatal(err)
	}
	return b, counts
}

// encode returns b.Encode(s), failing t on the error that Encode never returns.
func encode(t *testing.T, b *BPE, s string) []int {
	t.Helper()
	ids, err := b.Encode(s)
	if err != nil {
		t.Fatalf("Encode(%q): %v", s, err)
	}
	return ids
}

// merged returns the bytes of the merged tokens of b, in rank order.
func merged(b *BPE) []string { return b.tokens[256:] }

// prefix returns the tokenizer of the first k merges of b.
func prefix(b *BPE, k int) *BPE {
	return &BPE{split: b.split, merges: b.merges[:k], tokens: b.tokens[:256+k]}
}

// checkMerges checks what every trained tokenizer satisfies (D1 of
// tasks/06-bpe.md, and TrainBPE's contract): 256 + K tokens, one count per
// merge; merge k joins two tokens below 256 + k into one that holds their
// bytes; no pair is merged twice; the counts are positive and never increase.
func checkMerges(t *testing.T, b *BPE, counts []int64) {
	t.Helper()
	if b.Size() != 256+len(b.merges) || len(counts) != len(b.merges) {
		t.Fatalf("Size %d, %d merges, %d counts; want Size = 256 + merges and one count per merge", b.Size(), len(b.merges), len(counts))
	}
	seen := map[pair]bool{}
	for k, m := range b.merges {
		z := 256 + k
		if m.a < 0 || m.a >= z || m.b < 0 || m.b >= z {
			t.Fatalf("merge %d joins %v, want two tokens below %d", k, m, z)
		}
		if b.tokens[z] != b.tokens[m.a]+b.tokens[m.b] {
			t.Errorf("token %d is %q, want %q + %q", z, b.tokens[z], b.tokens[m.a], b.tokens[m.b])
		}
		if seen[m] {
			t.Errorf("merge %d joins %v a second time", k, m)
		}
		seen[m] = true
		if counts[k] <= 0 || k > 0 && counts[k] > counts[k-1] {
			t.Errorf("count %d of merge %d after %d, want positive counts that never increase", counts[k], k, counts[max(k-1, 0)])
		}
	}
}

func TestMerge(t *testing.T) {
	const z = 9
	tests := []struct {
		name string
		ids  []int
		p    pair
		want []int
	}{
		{"empty", nil, pair{1, 2}, nil},
		{"one token", []int{1}, pair{1, 2}, []int{1}},
		{"no occurrence", []int{1, 3, 2}, pair{1, 2}, []int{1, 3, 2}},
		{"the pair the other way round", []int{2, 1}, pair{1, 2}, []int{2, 1}},
		{"a at the end", []int{0, 1}, pair{1, 2}, []int{0, 1}},
		{"one occurrence", []int{0, 1, 2, 3}, pair{1, 2}, []int{0, z, 3}},
		{"at both ends", []int{1, 2, 0, 1, 2}, pair{1, 2}, []int{z, 0, z}},
		{"occurrences that touch", []int{1, 2, 1, 2}, pair{1, 2}, []int{z, z}},
		{"a run of two", []int{1, 1}, pair{1, 1}, []int{z}},
		{"a run of three, from the left", []int{1, 1, 1}, pair{1, 1}, []int{z, 1}},
		{"a run of four", []int{1, 1, 1, 1}, pair{1, 1}, []int{z, z}},
		{"a run of five", []int{0, 1, 1, 1, 1, 1}, pair{1, 1}, []int{0, z, z, 1}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ids := slices.Clone(tt.ids)
			got := merge(ids, tt.p, z)
			if !slices.Equal(got, tt.want) {
				t.Errorf("merge(%v, %v, %d) = %v, want %v", tt.ids, tt.p, z, got, tt.want)
			}
			if !slices.Equal(ids[:len(got)], got) {
				t.Errorf("merge did not write its result in place: ids is %v, the result %v", ids, got)
			}
		})
	}
}

func TestWords(t *testing.T) {
	w := NewWords(SplitNone)
	w.Add("hello world", 2)
	w.Add("", 5)
	w.Add("ab", 1)
	w.Add("hello world", 1)
	if want := map[string]int64{"hello world": 3, "ab": 1}; w.Split != SplitNone || !maps.Equal(w.Count, want) {
		t.Errorf("Words = %q %v, want %q %v", w.Split, w.Count, SplitNone, want)
	}

	// SplitGPT2 counts the words, each with the space before it.
	g := NewWords(SplitGPT2)
	g.Add("Hello world, hello world!", 2)
	g.Add("world", 1)
	if want := map[string]int64{"Hello": 2, " world": 4, ",": 2, " hello": 2, "!": 2, "world": 1}; g.Split != SplitGPT2 || !maps.Equal(g.Count, want) {
		t.Errorf("Words = %q %v, want %q %v", g.Split, g.Count, SplitGPT2, want)
	}
}

func TestBPEPanics(t *testing.T) {
	for _, split := range []string{"", "None", "GPT2", "words"} {
		testutil.MustPanic(t, fmt.Sprintf("NewWords(%q)", split), func() { NewWords(split) })
		testutil.MustPanic(t, fmt.Sprintf("pieces(%q)", split), func() { pieces(split, "a") })
		w := &Words{Split: split, Count: map[string]int64{"ab": 1}}
		testutil.MustPanic(t, fmt.Sprintf("TrainBPE of the split %q", split), func() { TrainBPE(w, 1) })
	}
	for _, weight := range []int64{0, -1} {
		testutil.MustPanic(t, fmt.Sprintf("Add with weight %d", weight), func() { NewWords(SplitNone).Add("ab", weight) })
		w := NewWords(SplitNone)
		w.Count["ab"] = weight
		testutil.MustPanic(t, fmt.Sprintf("TrainBPE of a count %d", weight), func() { TrainBPE(w, 1) })
	}
	testutil.MustPanic(t, "TrainBPE of −1 merges", func() { TrainBPE(NewWords(SplitNone), -1) })
}

// TestTrainWikipedia is derivation 2's table: Wikipedia's "aaabdaaabac",
// whose merges are aa (Z), ab (Y) and Z + Y (X), counted 4, 2 and 2. At step
// 1, Za and ab tie at 2, and ab = (97, 98) comes before Za = (256, 97).
func TestTrainWikipedia(t *testing.T) {
	const text = "aaabdaaabac"
	b, counts := trainOn(t, 3, text)
	checkMerges(t, b, counts)
	if want := []pair{{'a', 'a'}, {'a', 'b'}, {256, 257}}; !slices.Equal(b.merges, want) {
		t.Errorf("merges %v, want %v", b.merges, want)
	}
	if want := []string{"aa", "ab", "aaab"}; !slices.Equal(merged(b), want) {
		t.Errorf("tokens %q, want %q", merged(b), want)
	}
	if want := []int64{4, 2, 2}; !slices.Equal(counts, want) {
		t.Errorf("counts %v, want %v", counts, want)
	}

	// The text after each merge: Z a b d Z a b a c, Z Y d Z Y a c, X d X a c.
	after := [][]int{
		{'a', 'a', 'a', 'b', 'd', 'a', 'a', 'a', 'b', 'a', 'c'},
		{256, 'a', 'b', 'd', 256, 'a', 'b', 'a', 'c'},
		{256, 257, 'd', 256, 257, 'a', 'c'},
		{258, 'd', 258, 'a', 'c'},
	}
	for k, want := range after {
		if got := encode(t, prefix(b, k), text); !slices.Equal(got, want) {
			t.Errorf("after %d merges: %v, want %v", k, got, want)
		}
		// Training k merges gives the first k of three: training is greedy.
		bk, ck := trainOn(t, k, text)
		if !slices.Equal(bk.merges, b.merges[:k]) || !slices.Equal(ck, counts[:k]) {
			t.Errorf("%d merges: %v counted %v, want the first %d of %v counted %v", k, bk.merges, ck, k, b.merges, counts)
		}
	}
}

// TestTrainRuns is the run "aaaa" (D2): (a, a) is counted 3 times, though
// merging it from the left makes [aa, aa] and saves 2 tokens; then (aa, aa)
// is counted once.
func TestTrainRuns(t *testing.T) {
	b, counts := trainOn(t, 2, "aaaa")
	checkMerges(t, b, counts)
	if want := []pair{{'a', 'a'}, {256, 256}}; !slices.Equal(b.merges, want) || !slices.Equal(counts, []int64{3, 1}) {
		t.Errorf("merges %v counted %v, want %v counted [3 1]", b.merges, counts, want)
	}
	if got := encode(t, prefix(b, 1), "aaaa"); !slices.Equal(got, []int{256, 256}) {
		t.Errorf(`after one merge "aaaa" is %v, want [aa aa] = [256 256]`, got)
	}
	tests := []struct {
		s    string
		want []int
	}{
		{"a", []int{'a'}},
		{"aa", []int{256}},
		{"aaa", []int{256, 'a'}},
		{"aaaa", []int{257}},
		{"aaaaa", []int{257, 'a'}},
		{"aaaaaa", []int{257, 256}},
		{"aaaaaaa", []int{257, 256, 'a'}},
	}
	for _, tt := range tests {
		if got := encode(t, b, tt.s); !slices.Equal(got, tt.want) {
			t.Errorf("Encode(%q) = %v, want %v", tt.s, got, tt.want)
		}
	}
}

// TestTrainTies checks D2's tie rule: of the pairs with the largest count,
// the one with the smallest a, then the smallest b, whichever comes first in
// the text.
func TestTrainTies(t *testing.T) {
	tests := []struct {
		name  string
		texts []string
		want  pair
		count int64
	}{
		{"ab before cd, first in the text", []string{"abxcd"}, pair{'a', 'b'}, 1},
		{"ab before cd, last in the text", []string{"cdxab"}, pair{'a', 'b'}, 1},
		{"the same a, b decides: first in the text", []string{"abac"}, pair{'a', 'b'}, 1},
		{"the same a, b decides: last in the text", []string{"acab"}, pair{'a', 'b'}, 1},
		{"a decides before b", []string{"ba", "az"}, pair{'a', 'z'}, 1},
		{"a decides before b, pieces the other way round", []string{"az", "ba"}, pair{'a', 'z'}, 1},
		{"a larger count beats an earlier pair", []string{"ab", "zzz"}, pair{'z', 'z'}, 2},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			b, counts := trainOn(t, 1, tt.texts...)
			if b.merges[0] != tt.want || counts[0] != tt.count {
				t.Errorf("first merge %v counted %d, want %v counted %d", b.merges[0], counts[0], tt.want, tt.count)
			}
		})
	}
}

// TestTrainRandom trains on random texts over a small alphabet, where ties
// and runs are common, under each split. Go reads a map in a random order, so
// training each one five times checks that the result depends on the counts
// alone. Under SplitGPT2 the map holds dozens of pieces, not four texts.
func TestTrainRandom(t *testing.T) {
	for _, split := range []string{SplitNone, SplitGPT2} {
		for seed := range uint64(20) {
			rng := tensor.NewRNG(seed)
			texts := make([]string, 4)
			for i := range texts {
				buf := make([]byte, 50)
				for j := range buf {
					buf[j] = "ab c"[rng.IntN(4)]
				}
				texts[i] = string(buf)
			}
			b, counts := trainWith(t, split, 20, texts...)
			checkMerges(t, b, counts)
			for range 5 {
				again, againCounts := trainWith(t, split, 20, texts...)
				if !slices.Equal(again.merges, b.merges) || !slices.Equal(againCounts, counts) {
					t.Fatalf("%s, seed %d: merges %v counted %v, then %v counted %v", split, seed, b.merges, counts, again.merges, againCounts)
				}
			}
			for _, s := range texts {
				if back, err := b.Decode(encode(t, b, s)); err != nil || back != s {
					t.Errorf("%s, seed %d: Decode(Encode(%q)) = %q, %v", split, seed, s, back, err)
				}
			}
		}
	}
}

// TestTrainWeights checks that a weight counts as repetition does: adding a
// text with weight m is adding it m times, and doubling every weight doubles
// every count and changes no merge.
func TestTrainWeights(t *testing.T) {
	texts := []string{"hello world", "low lower lowest", "aaaa"}
	weighted, repeated, doubled := NewWords(SplitNone), NewWords(SplitNone), NewWords(SplitNone)
	for i, s := range texts {
		m := int64(i + 1)
		weighted.Add(s, m)
		for range m {
			repeated.Add(s, 1)
		}
		doubled.Add(s, 2*m)
	}
	if !maps.Equal(weighted.Count, repeated.Count) {
		t.Errorf("with weights %v, repeated %v", weighted.Count, repeated.Count)
	}
	b, counts, err := TrainBPE(weighted, 12)
	if err != nil {
		t.Fatal(err)
	}
	b2, counts2, err := TrainBPE(doubled, 12)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(b2.merges, b.merges) {
		t.Errorf("doubled weights merge %v, want %v", b2.merges, b.merges)
	}
	for k := range counts {
		if counts2[k] != 2*counts[k] {
			t.Errorf("merge %d counted %d with doubled weights, want 2 · %d", k, counts2[k], counts[k])
		}
	}

	// A weight changes the order: "cd" added twice beats "ab", which comes first in a tie.
	w := NewWords(SplitNone)
	w.Add("ab", 1)
	w.Add("cd", 2)
	if b, counts, _ := TrainBPE(w, 1); b.merges[0] != (pair{'c', 'd'}) || counts[0] != 2 {
		t.Errorf("first merge %v counted %d, want (c, d) counted 2", b.merges[0], counts[0])
	}
}

// TestTrainOutOfPairs checks that a text with fewer pairs than merges asked
// for is an error: most merges succeed, one more does not.
func TestTrainOutOfPairs(t *testing.T) {
	tests := []struct {
		name  string
		texts []string
		most  int // the most merges the texts allow
	}{
		{"no text", nil, 0},
		{"one byte", []string{"a"}, 0},
		{"two bytes", []string{"ab"}, 1},
		{"two pieces", []string{"ab", "cd"}, 2},
		{"a run", []string{"aaaa"}, 2},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			w := NewWords(SplitNone)
			for _, s := range tt.texts {
				w.Add(s, 1)
			}
			if _, _, err := TrainBPE(w, tt.most); err != nil {
				t.Errorf("%d merges: %v", tt.most, err)
			}
			b, counts, err := TrainBPE(w, tt.most+1)
			want := fmt.Sprintf("after %d of %d merges", tt.most, tt.most+1)
			if err == nil || !strings.Contains(err.Error(), want) {
				t.Errorf("%d merges: error %v, want one containing %q", tt.most+1, err, want)
			}
			if b != nil || counts != nil {
				t.Errorf("a tokenizer and the counts %v together with an error", counts)
			}
		})
	}
}

// TestByteTokenizer checks the tokenizer of 0 merges: 256 tokens, each byte
// encodes as its value and decodes back, and a text encodes to its bytes.
func TestByteTokenizer(t *testing.T) {
	b, counts := trainOn(t, 0, "any text")
	if b.Size() != 256 || b.Split() != SplitNone || len(counts) != 0 {
		t.Errorf("Size %d, split %q, counts %v; want 256, %q, none", b.Size(), b.Split(), counts, SplitNone)
	}
	for i := range 256 {
		s := string([]byte{byte(i)})
		if ids := encode(t, b, s); !slices.Equal(ids, []int{i}) {
			t.Errorf("Encode(%q) = %v, want [%d]", s, ids, i)
		}
		if back, err := b.Decode([]int{i}); err != nil || back != s {
			t.Errorf("Decode([%d]) = %q, %v, want %q", i, back, err, s)
		}
	}
	tests := []struct {
		s    string
		want []int
	}{
		{"", nil},
		{"ab", []int{'a', 'b'}},
		{"ł", []int{0xC5, 0x82}},
		{"🙂", []int{0xF0, 0x9F, 0x99, 0x82}},
		{"\xffa", []int{0xFF, 'a'}},
	}
	for _, tt := range tests {
		if got := encode(t, b, tt.s); !slices.Equal(got, tt.want) {
			t.Errorf("Encode(%q) = %v, want %v", tt.s, got, tt.want)
		}
	}
}

// TestSavings checks derivation 2: merge k saves s_k tokens, the count of
// its pair if the pair is two different tokens, and at most the count if it
// is (a, a), whose runs of three or more save less than they count. So the
// text after K merges has T₀ − Σ s_k tokens, which is T₀ − Σ counts without
// such runs, and more with one.
func TestSavings(t *testing.T) {
	tests := []struct {
		name   string
		text   string
		merges int
		saved  []int64 // s_k, nil for the counts
	}{
		{"Wikipedia's example: aaa counts 2 and saves 1", "aaabdaaabac", 3, []int64{2, 2, 2}},
		{"a run of four counts 3 and saves 2", "aaaa", 2, []int64{2, 1}},
		{"no runs of three equal tokens", "the cat sat on the mat, the rat sat on the hat", 12, nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			b, counts := trainOn(t, tt.merges, tt.text)
			saved := make([]int64, tt.merges)
			for k, m := range b.merges {
				saved[k] = int64(len(encode(t, prefix(b, k), tt.text)) - len(encode(t, prefix(b, k+1), tt.text)))
				if m.a != m.b && saved[k] != counts[k] || saved[k] > counts[k] {
					t.Errorf("merge %d of %v saves %d tokens, counted %d", k, m, saved[k], counts[k])
				}
			}
			want := tt.saved
			if want == nil {
				want = counts
			}
			if !slices.Equal(saved, want) {
				t.Errorf("merges %q counted %v save %v, want %v", merged(b), counts, saved, want)
			}
			var total int64
			for _, s := range saved {
				total += s
			}
			if got := len(encode(t, b, tt.text)); int64(got) != int64(len(tt.text))-total {
				t.Errorf("%d tokens after %d merges, want %d bytes − %d saved", got, tt.merges, len(tt.text), total)
			}
		})
	}
}

// TestRoundTrip checks that Decode(Encode(s)) == s, byte for byte (derivation
// 3 and D5), for hard strings under four tokenizers: the bytes; one whose
// first token is half a character, (0x82, 'a') of "ła", which ties with ł =
// (0xC5, 0x82) and comes first; and one of 40 merges of a text that mixes
// Polish, English, typography, emoji and whitespace, under each split.
func TestRoundTrip(t *testing.T) {
	bytesOnly, _ := trainOn(t, 0)
	half, _ := trainOn(t, 3, "ła ła ła ła")
	if merged(half)[0] != "\x82a" {
		t.Fatalf("the first token is %q, want the second byte of ł followed by a", merged(half)[0])
	}
	const text = "Zażółć gęślą jaźń — ła, ła… the cat sat on the mat 🙂🙂🙂\r\n\t2024  1812"
	mixed, counts := trainOn(t, 40, text)
	checkMerges(t, mixed, counts)
	mixedGPT2, counts := trainWith(t, SplitGPT2, 40, text)
	checkMerges(t, mixedGPT2, counts)

	var all strings.Builder // every byte, so invalid UTF-8 too
	for i := range 256 {
		all.WriteByte(byte(i))
	}
	hard := []string{
		"",
		"a",
		"zażółć gęślą jaźń",
		"Litwo! Ojczyzno moja!",
		"🙂",
		"\U0001F469\u200D\U0001F4BB", // 👩‍💻: woman, zero-width joiner, laptop
		"e\u0301te",                  // é decomposed (NFD): e and a combining acute accent
		"a\r\nb",
		"\tif x",
		"a\u00A0b", // a no-break space
		"a   b    ",
		"x 2024 3.14",
		"<|endoftext|>",
		"\xff\xfe",
		"\xc5",     // the first byte of ł alone
		"\x82a",    // the second byte of ł, then a
		"ła\xc5ła", // ł cut short between two whole ones
		all.String(),
	}
	for _, b := range []*BPE{bytesOnly, half, mixed, mixedGPT2} {
		t.Run(fmt.Sprintf("%s, %d merges", b.Split(), len(b.merges)), func(t *testing.T) {
			for _, s := range hard {
				ids := encode(t, b, s)
				if back, err := b.Decode(ids); err != nil || back != s {
					t.Errorf("Decode(Encode(%q)) = %q, %v", s, back, err)
				}
				for _, id := range ids {
					if id < 0 || id >= b.Size() {
						t.Errorf("Encode(%q) gives the id %d of %d", s, id, b.Size())
					}
				}
			}
		})
	}
}

// TestRoundTripCorpora encodes each whole corpus with 64 merges trained on its
// first 100,000 bytes, under each split, and decodes it back.
func TestRoundTripCorpora(t *testing.T) {
	for _, name := range []string{"shakespeare", "pan-tadeusz"} {
		for _, split := range []string{SplitNone, SplitGPT2} {
			t.Run(name+"/"+split, func(t *testing.T) {
				text := testutil.Corpus(t, name)
				b, counts := trainWith(t, split, 64, text[:100000])
				checkMerges(t, b, counts)
				ids := encode(t, b, text)
				if back, err := b.Decode(ids); err != nil || back != text {
					t.Errorf("the round trip changes the text (err = %v)", err)
				}
				if len(ids) >= len(text) {
					t.Errorf("%d tokens for %d bytes", len(ids), len(text))
				}
			})
		}
	}
}

// TestEncodeDecodedIDs checks that BPE is not a bijection (D10): [104, 101]
// decodes to "he", which encodes as the one token "he" once it is one, so
// Encode(Decode(ids)) is not ids.
func TestEncodeDecodedIDs(t *testing.T) {
	b, _ := trainOn(t, 1, "he he he")
	if merged(b)[0] != "he" {
		t.Fatalf("the first merge is %q, want \"he\"", merged(b)[0])
	}
	for _, ids := range [][]int{{'h', 'e'}, {256}} {
		s, err := b.Decode(ids)
		if err != nil || s != "he" {
			t.Errorf("Decode(%v) = %q, %v, want \"he\"", ids, s, err)
		}
		if got := encode(t, b, s); !slices.Equal(got, []int{256}) {
			t.Errorf("Encode(Decode(%v)) = %v, want [256]", ids, got)
		}
	}
}

// TestFirstMergesWithoutSplit trains 24 merges, the naive way, on the train
// chunks of each corpus, each chunk one piece (SplitNone), and logs them with
// their counts and the time of one merge (simulation: 4.9 ms for Shakespeare's
// 893,394 bytes, 2.2 ms for the poem's). Without pre-tokenization merges cross
// spaces: Shakespeare's first ones include "e ", "t " and ", ", which end one
// word and lead into the next. A pair inside a word is counted as with
// pre-tokenization, unless an earlier merge took one of its tokens, so some
// counts are the simulation's with GPT-2's split.
func TestFirstMergesWithoutSplit(t *testing.T) {
	testutil.Experiment(t)
	const merges = 24
	tests := []struct {
		name   string
		among  []string         // tokens among the first 24
		counts map[string]int64 // and their counts, the simulation's with pre-tokenization
	}{
		{"shakespeare", []string{"e ", "t ", ", "}, map[string]int64{"ou": 10255, "in": 8524}},
		{"pan-tadeusz", nil, map[string]int64{"ie": 8199, "ł": 8052, "ę": 4470, "ą": 3849, "rz": 3505, "cz": 2985, "ch": 2812}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			segs, train, _ := testutil.Chunks(t, tt.name)
			w := NewWords(SplitNone)
			n := 0
			for _, c := range train {
				w.Add(segs[c], 1)
				n += len(segs[c])
			}
			start := time.Now()
			b, counts, err := TrainBPE(w, merges)
			elapsed := time.Since(start)
			if err != nil {
				t.Fatal(err)
			}
			checkMerges(t, b, counts)
			tokens := 0
			for _, c := range train {
				tokens += len(encode(t, b, segs[c]))
			}
			var counted int64
			for _, c := range counts {
				counted += c
			}
			t.Logf("%d train chunks, %d bytes: %d merges in %v, %v per merge", len(train), n, merges,
				elapsed.Round(time.Millisecond), (elapsed / merges).Round(10*time.Microsecond))
			t.Logf("%d tokens after them (%.3f bytes per token): %d saved, %d counted", tokens, float64(n)/float64(tokens), n-tokens, counted)
			for k, tok := range merged(b) {
				valid := ""
				if !utf8.ValidString(tok) {
					valid = "  (not valid UTF-8)"
				}
				t.Logf("  %d  %-8q %6d%s", 256+k, tok, counts[k], valid)
			}
			for _, s := range tt.among {
				if !slices.Contains(merged(b), s) {
					t.Errorf("%q is not among the first %d merges", s, merges)
				}
			}
			for s, want := range tt.counts {
				if k := slices.Index(merged(b), s); k < 0 || counts[k] != want {
					t.Errorf("%q is merge %d of the first %d, want it among them counted %d", s, k, merges, want)
				}
			}
		})
	}
}
