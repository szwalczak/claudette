package tokenizer

import (
	"errors"
	"io/fs"
	"maps"
	"slices"
	"strings"
	"testing"
	"unicode/utf8"

	"llm/internal/dataset"
)

// realData is the data directory, seen from this package. It is not in git, so
// tests that need it skip when it is missing.
const realData = "../../data"

// experiment skips t under go test -short. Experiments log the numbers for the
// Results of tasks/03-bigram.md.
func experiment(t *testing.T) {
	t.Helper()
	if testing.Short() {
		t.Skip("experiment; run without -short")
	}
}

// loadReal loads and cleans a real corpus, or skips t if it was not fetched.
func loadReal(t *testing.T, name string) string {
	t.Helper()
	text, err := dataset.Load(realData, name)
	if errors.Is(err, fs.ErrNotExist) {
		t.Skipf("%v; run go run ./cmd/fetch", err)
	}
	if err != nil {
		t.Fatal(err)
	}
	return text
}

// vocabulary returns the characters of c in id order.
func vocabulary(t *testing.T, c *Char) string {
	t.Helper()
	ids := make([]int, c.Size())
	for i := range ids {
		ids[i] = i
	}
	s, err := c.Decode(ids)
	if err != nil {
		t.Fatal(err)
	}
	return s
}

func TestCharVocabulary(t *testing.T) {
	tests := []struct {
		name string
		text string
		want string // the characters in id order
	}{
		{"empty text", "", ""},
		{"one character, repeated", "aaa", "a"},
		{"sorted, space first", "hello world", " dehlorw"},
		{"the order of the text does not matter", "dlrow olleh", " dehlorw"},
		{"code point order, not the alphabet", "zaąb", "abzą"},
		{"Polish letters by code point", "żółć", "óćłż"},
		{"a 4-byte character", "🙂a", "a🙂"},
		{"newline sorts before the space", " \n", "\n "},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c := NewChar(tt.text)
			if got := vocabulary(t, c); got != tt.want {
				t.Errorf("vocabulary = %q, want %q", got, tt.want)
			}
			if want := utf8.RuneCountInString(tt.want); c.Size() != want {
				t.Errorf("Size = %d, want %d", c.Size(), want)
			}
		})
	}
}

func TestCharEncode(t *testing.T) {
	c := NewChar("hello world") // " dehlorw": space 0, d 1, e 2, h 3, l 4, o 5, r 6, w 7
	tests := []struct {
		name string
		s    string
		want []int
	}{
		{"hello", "hello", []int{3, 2, 4, 4, 5}},
		{"world", "world", []int{7, 5, 6, 4, 1}},
		{"empty", "", []int{}},
		{"every character", " dehlorw", []int{0, 1, 2, 3, 4, 5, 6, 7}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := c.Encode(tt.s)
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(got, tt.want) {
				t.Errorf("Encode(%q) = %v, want %v", tt.s, got, tt.want)
			}
		})
	}

	// One id per character, not per byte.
	pl := NewChar("łąka")
	ids, err := pl.Encode("łąka")
	if err != nil {
		t.Fatal(err)
	}
	if len(ids) != 4 || len("łąka") != 6 {
		t.Errorf("łąka: %d ids for %d bytes, want 4 ids for 6 bytes", len(ids), len("łąka"))
	}
}

func TestCharRoundTrip(t *testing.T) {
	tests := []struct{ name, vocab, s string }{
		{"empty", "abc", ""},
		{"ASCII", "hello world", "world hello"},
		{"newlines", "a\nb\n", "ab\n\nba"},
		{"Polish", "zażółć gęślą jaźń", "żółć gęślą"},
		{"typographic characters", "«a» — b…", "a… —«b»"},
		{"a 4-byte character", "a🙂b", "🙂🙂ab🙂"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c := NewChar(tt.vocab)
			ids, err := c.Encode(tt.s)
			if err != nil {
				t.Fatal(err)
			}
			if back, err := c.Decode(ids); err != nil || back != tt.s {
				t.Errorf("Decode(Encode(%q)) = %q, %v", tt.s, back, err)
			}

			// And the other way round: every id, up and down, comes back as itself.
			all := make([]int, 0, 2*c.Size())
			for id := range c.Size() {
				all = append(all, id)
			}
			for id := c.Size() - 1; id >= 0; id-- {
				all = append(all, id)
			}
			s, err := c.Decode(all)
			if err != nil {
				t.Fatal(err)
			}
			if back, err := c.Encode(s); err != nil || !slices.Equal(back, all) {
				t.Errorf("Encode(Decode(ids)) = %v, %v, want %v", back, err, all)
			}
		})
	}
}

func TestCharEncodeErrors(t *testing.T) {
	tests := []struct {
		name    string
		vocab   string
		s       string
		wantErr string // a substring of the error message
	}{
		{"unknown character", "ab", "abc", `'c' (U+0063) at byte 2`},
		{"unknown multi-byte character, byte offset", "ab", "aż", `'ż' (U+017C) at byte 1`},
		{"empty vocabulary", "", "a", `'a' (U+0061) at byte 0`},
		{"invalid UTF-8", "ab", "a\xffb", "not valid UTF-8"},
		{"invalid UTF-8 is no U+FFFD even if U+FFFD is in the vocabulary", "ab\uFFFD", "a\xffb", "not valid UTF-8"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ids, err := NewChar(tt.vocab).Encode(tt.s)
			if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
				t.Fatalf("Encode(%q) error = %v, want one containing %q", tt.s, err, tt.wantErr)
			}
			if ids != nil {
				t.Errorf("Encode returned %v together with an error", ids)
			}
		})
	}
}

func TestCharDecodeErrors(t *testing.T) {
	c := NewChar("abc") // ids 0, 1, 2
	tests := []struct {
		name    string
		ids     []int
		wantErr string
	}{
		{"id equal to Size", []int{0, 3}, "id 3 at index 1 is outside [0, 3)"},
		{"far outside", []int{99}, "id 99 at index 0"},
		{"negative", []int{1, 2, -1}, "id -1 at index 2"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s, err := c.Decode(tt.ids)
			if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
				t.Fatalf("Decode(%v) error = %v, want one containing %q", tt.ids, err, tt.wantErr)
			}
			if s != "" {
				t.Errorf("Decode returned %q together with an error", s)
			}
		})
	}
}

// TestCharEncodeAllocatesOnce pins the one allocation of Encode, the result.
// Counting the runes first costs a pass over the text, but without it appending
// grows the result 39 times and uses 6 times the memory on Tiny Shakespeare
// (8.5 MiB against 49.8 MiB, 14.3 ms against 14.8 ms). The result has exactly
// one id per character, not per byte.
func TestCharEncodeAllocatesOnce(t *testing.T) {
	s := strings.Repeat("zażółć gęślą jaźń\n", 1000)
	c := NewChar(s)
	if allocs := testing.AllocsPerRun(10, func() { c.Encode(s) }); allocs != 1 {
		t.Errorf("Encode makes %v allocations, want 1", allocs)
	}
	if ids, _ := c.Encode(s); cap(ids) != len(ids) {
		t.Errorf("the result has capacity %d for %d ids, want an exact fit", cap(ids), len(ids))
	}
}

func TestCharEmptyVocabulary(t *testing.T) {
	c := NewChar("")
	if c.Size() != 0 {
		t.Errorf("Size = %d, want 0", c.Size())
	}
	if ids, err := c.Encode(""); err != nil || len(ids) != 0 {
		t.Errorf("Encode(\"\") = %v, %v, want no ids and no error", ids, err)
	}
	if s, err := c.Decode(nil); err != nil || s != "" {
		t.Errorf("Decode(nil) = %q, %v, want \"\" and no error", s, err)
	}
	if _, err := c.Decode([]int{0}); err == nil {
		t.Error("Decode([0]) of an empty vocabulary did not fail")
	}
}

// TestRealCorpora checks the tokenizer on the whole cleaned corpora: the
// vocabulary sizes of the plan (65 and 87), "\n" as id 0 (the sampler starts
// there, D2), and a lossless round trip of every character.
func TestRealCorpora(t *testing.T) {
	tests := []struct {
		name string
		v    int
	}{
		{"shakespeare", 65},
		{"pan-tadeusz", 87},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			text := loadReal(t, tt.name)
			c := NewChar(text)
			if c.Size() != tt.v {
				t.Errorf("V = %d, want %d", c.Size(), tt.v)
			}
			if first, _ := c.Decode([]int{0}); first != "\n" {
				t.Errorf("id 0 is %q, want \"\\n\"", first)
			}

			ids, err := c.Encode(text)
			if err != nil {
				t.Fatal(err)
			}
			if len(ids) != utf8.RuneCountInString(text) {
				t.Errorf("%d ids for %d characters", len(ids), utf8.RuneCountInString(text))
			}
			if back, err := c.Decode(ids); err != nil || back != text {
				t.Errorf("the round trip changes the text (err = %v)", err)
			}
			used := make([]bool, c.Size())
			for _, id := range ids {
				used[id] = true
			}
			if slices.Contains(used, false) {
				t.Error("some id of the vocabulary never occurs in the text it was built from")
			}
		})
	}
}

func runeCounts(s string) map[rune]int {
	counts := map[rune]int{}
	for _, r := range s {
		counts[r]++
	}
	return counts
}

// TestBytesVersusCharacters compares the two ways to cut text into tokens that
// a Polish corpus makes different: by character (this package) and by byte
// (phase 6). It also shows what a vocabulary built from one language does to
// the other, the reason an "unknown character" is an error here and the reason
// BPE works on bytes: 256 byte values cover every text of every language.
func TestBytesVersusCharacters(t *testing.T) {
	experiment(t)
	names := []string{"shakespeare", "pan-tadeusz"}
	texts, counts := map[string]string{}, map[string]map[rune]int{}
	for _, name := range names {
		texts[name] = loadReal(t, name)
		counts[name] = runeCounts(texts[name])
	}

	for _, name := range names {
		text := texts[name]
		chars := utf8.RuneCountInString(text)
		bytesUsed := map[byte]bool{}
		for i := range len(text) {
			bytesUsed[text[i]] = true
		}
		var multi, multiOccurrences int
		for r, n := range counts[name] {
			if utf8.RuneLen(r) > 1 {
				multi++
				multiOccurrences += n
			}
		}
		t.Logf("%s: %d characters, %d bytes (%.4f bytes per character), %d distinct characters, %d distinct bytes",
			name, chars, len(text), float64(len(text))/float64(chars), len(counts[name]), len(bytesUsed))
		t.Logf("  multi-byte: %d distinct characters, %d occurrences (%.2f%% of the text)",
			multi, multiOccurrences, 100*float64(multiOccurrences)/float64(chars))
		byFrequency := slices.SortedFunc(maps.Keys(counts[name]), func(a, b rune) int {
			return counts[name][b] - counts[name][a]
		})
		for _, r := range byFrequency {
			if utf8.RuneLen(r) > 1 {
				t.Logf("    %q  %d bytes  %6d times", r, utf8.RuneLen(r), counts[name][r])
			}
		}
	}
	if got := len(texts["pan-tadeusz"]); got != 481182 { // step 8's bits per byte divides by this
		t.Errorf("cleaned Pan Tadeusz has %d bytes, the plan says 481,182", got)
	}
	if len(texts["shakespeare"]) != utf8.RuneCountInString(texts["shakespeare"]) {
		t.Error("Tiny Shakespeare is not pure ASCII")
	}

	// The vocabulary of one corpus against the text of the other.
	for _, pair := range [][2]string{{"shakespeare", "pan-tadeusz"}, {"pan-tadeusz", "shakespeare"}} {
		vocab, other := pair[0], pair[1]
		var unknown []rune
		occurrences := 0
		for r, n := range counts[other] {
			if _, ok := counts[vocab][r]; !ok {
				unknown = append(unknown, r)
				occurrences += n
			}
		}
		slices.Sort(unknown)
		_, err := NewChar(texts[vocab]).Encode(texts[other])
		t.Logf("%s vocabulary on %s: %d of its %d distinct characters are unknown, %q (%.2f%% of the text); Encode: %v",
			vocab, other, len(unknown), len(counts[other]), string(unknown), 100*float64(occurrences)/float64(utf8.RuneCountInString(texts[other])), err)
		if err == nil {
			t.Errorf("the %s vocabulary encoded the whole %s corpus", vocab, other)
		}
	}
}
