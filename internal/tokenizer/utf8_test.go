package tokenizer

import (
	"bytes"
	"fmt"
	"maps"
	"math"
	"math/bits"
	"slices"
	"strings"
	"testing"
	"unicode"
	"unicode/utf8"

	"tolk/internal/testutil"
)

// encodeRune returns the UTF-8 bytes of the code point r by the table of
// derivation 1 of tasks/06-bpe.md, one case per row: the bits of r fill the
// x's from the left, high bits first, after the leading byte's prefix (0, 110,
// 1110 or 11110) and each continuation byte's 10. A surrogate (U+D800 …
// U+DFFF) or a number outside [0, U+10FFFF] is not a scalar value and has no
// encoding: it is written as U+FFFD, as utf8.EncodeRune writes it.
func encodeRune(r rune) []byte {
	switch {
	case r < 0 || r > unicode.MaxRune || 0xD800 <= r && r <= 0xDFFF:
		return encodeRune(utf8.RuneError)
	case r <= 0x7F: // 7 bits: 0xxxxxxx
		return []byte{byte(r)}
	case r <= 0x7FF: // 11 bits: 110xxxxx 10xxxxxx
		return []byte{0xC0 | byte(r>>6), 0x80 | byte(r)&0x3F}
	case r <= 0xFFFF: // 16 bits: 1110xxxx 10xxxxxx 10xxxxxx
		return []byte{0xE0 | byte(r>>12), 0x80 | byte(r>>6)&0x3F, 0x80 | byte(r)&0x3F}
	default: // 21 bits: 11110xxx 10xxxxxx 10xxxxxx 10xxxxxx
		return []byte{0xF0 | byte(r>>18), 0x80 | byte(r>>12)&0x3F, 0x80 | byte(r>>6)&0x3F, 0x80 | byte(r)&0x3F}
	}
}

// TestEncodeRune checks encodeRune against unicode/utf8 for each of the
// 1,114,112 code points, and what derivation 1 reads from its table:
//   - a scalar value takes the bytes of the first row whose x's hold its bits,
//     the length utf8.RuneLen gives; a surrogate has none (RuneLen is −1);
//   - the leading byte carries the prefix of its length, and every
//     continuation byte has the form 10xxxxxx;
//   - the rows hold 128, 1,920, 61,440 and 1,048,576 scalar values, 1,112,064
//     in all, besides the 2,048 surrogates;
//   - 13 byte values, C0, C1 and F5 … FF, occur in no encoding, so in no valid
//     string, which is a concatenation of encodings;
//   - after the leading bytes E0, ED, F0 and F4 the second byte has a narrower
//     range than 80 … BF: E0 80 … 9F and F0 80 … 8F would be overlong, ED A0 …
//     BF a surrogate, F4 90 … BF beyond U+10FFFF.
func TestEncodeRune(t *testing.T) {
	type prefix struct {
		shift uint // the bits after the prefix
		bits  byte
	}
	leading := [5]prefix{1: {7, 0}, 2: {5, 0b110}, 3: {4, 0b1110}, 4: {3, 0b11110}}
	xs := []int{7, 11, 16, 21} // the x's of each row

	var perRow [5]int // the scalar values written in n bytes
	surrogates := 0
	var seen [256]bool           // the bytes of some scalar value's encoding
	second := map[byte][2]byte{} // the smallest and the largest second byte after each leading byte
	for r := rune(0); r <= unicode.MaxRune; r++ {
		got := encodeRune(r)
		if want := utf8.AppendRune(nil, r); !bytes.Equal(got, want) {
			t.Fatalf("encodeRune(%U) = % X, utf8.AppendRune writes % X", r, got, want)
		}
		if 0xD800 <= r && r <= 0xDFFF {
			surrogates++
			if n := utf8.RuneLen(r); n != -1 || string(got) != "\uFFFD" {
				t.Fatalf("the surrogate %U: RuneLen %d, written % X; want −1 and U+FFFD's EF BF BD", r, n, got)
			}
			continue
		}
		n := len(got)
		row := 1 + slices.IndexFunc(xs, func(x int) bool { return bits.Len32(uint32(r)) <= x })
		if n != row || n != utf8.RuneLen(r) {
			t.Fatalf("%U is written in %d bytes; its row has %d, and RuneLen says %d", r, n, row, utf8.RuneLen(r))
		}
		if got[0]>>leading[n].shift != leading[n].bits {
			t.Fatalf("%U: the leading byte %08b lacks the prefix %b", r, got[0], leading[n].bits)
		}
		for _, b := range got[1:] {
			if b>>6 != 0b10 {
				t.Fatalf("%U: the continuation byte %08b is not 10xxxxxx", r, b)
			}
		}
		perRow[n]++
		for _, b := range got {
			seen[b] = true
		}
		if n > 1 {
			lo, hi := got[1], got[1]
			if s, ok := second[got[0]]; ok {
				lo, hi = min(lo, s[0]), max(hi, s[1])
			}
			second[got[0]] = [2]byte{lo, hi}
		}
	}

	if want := [5]int{0, 128, 1920, 61440, 1048576}; perRow != want || surrogates != 2048 {
		t.Errorf("scalar values per row %v and %d surrogates, want %v and 2048", perRow[1:], surrogates, want[1:])
	}
	t.Logf("scalar values in 1, 2, 3 and 4 bytes: %v, %d in all; %d surrogates",
		perRow[1:], perRow[1]+perRow[2]+perRow[3]+perRow[4], surrogates)

	var never []byte
	for b, ok := range seen {
		if !ok {
			never = append(never, byte(b))
		}
	}
	if got, want := fmt.Sprintf("% X", never), "C0 C1 F5 F6 F7 F8 F9 FA FB FC FD FE FF"; got != want {
		t.Errorf("the bytes of no encoding: %s, want %s", got, want)
	}

	narrow := map[byte][2]byte{0xE0: {0xA0, 0xBF}, 0xED: {0x80, 0x9F}, 0xF0: {0x90, 0xBF}, 0xF4: {0x80, 0x8F}}
	for _, lead := range slices.Sorted(maps.Keys(second)) {
		want, ok := narrow[lead]
		if !ok {
			want = [2]byte{0x80, 0xBF}
		}
		if got := second[lead]; got != want {
			t.Errorf("after %02X the second byte runs from %02X to %02X, want %02X to %02X", lead, got[0], got[1], want[0], want[1])
		}
	}

	for _, r := range []rune{-1, unicode.MaxRune + 1, math.MaxInt32} {
		if got := encodeRune(r); string(got) != "\uFFFD" {
			t.Errorf("encodeRune(%d) = % X, want U+FFFD's EF BF BD", r, got)
		}
	}
}

// TestInvalidUTF8: utf8.Valid rejects each kind of invalid sequence of
// derivation 1, and utf8.DecodeRune reads it as U+FFFD of width 1, which is
// how step 3's scanner moves past an invalid byte. Next to each is the nearest
// valid sequence, which shows what is wrong: both functions accept it, and
// encodeRune writes its code point as it begins.
func TestInvalidUTF8(t *testing.T) {
	tests := []struct {
		name    string
		invalid string
		valid   string
		r       rune // the first code point of valid
	}{
		{"an overlong / in 2 bytes", "\xc0\xaf", "/", '/'},
		{"an overlong / in 3 bytes", "\xe0\x80\xaf", "\xe0\xa0\x80", 0x800},
		{"a surrogate", "\xed\xa0\x80", "\xed\x9f\xbf", 0xD7FF},
		{"beyond U+10FFFF", "\xf4\x90\x80\x80", "\xf4\x8f\xbf\xbf", unicode.MaxRune},
		{"the leading byte F5", "\xf5\x80\x80\x80", "\xf0\x90\x80\x80", 0x10000},
		{"a lone continuation byte", "\x80", "\xc2\x80", 0x80},
		{"a C5 cut short by the end", "\xc5", "\xc5\x82", 'ł'},
		{"a C5 cut short by a letter", "\xc5a", "\xc5\x82a", 'ł'},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if utf8.ValidString(tt.invalid) {
				t.Errorf("% X is valid", tt.invalid)
			}
			if r, n := utf8.DecodeRuneInString(tt.invalid); r != utf8.RuneError || n != 1 {
				t.Errorf("% X decodes to %U of width %d, want U+FFFD of width 1", tt.invalid, r, n)
			}
			if !utf8.ValidString(tt.valid) {
				t.Errorf("% X is invalid", tt.valid)
			}
			if r, n := utf8.DecodeRuneInString(tt.valid); r != tt.r || tt.valid[:n] != string(encodeRune(tt.r)) {
				t.Errorf("% X decodes to %U of width %d, want %U written % X", tt.valid, r, n, tt.r, encodeRune(tt.r))
			}
		})
	}
}

// TestUTF8Examples is derivation 1's table of examples: each text's code
// points and bytes, which encodeRune writes code point by code point. A
// letter can be one code point or two (é), and a character as the reader
// sees it three (👩‍💻).
func TestUTF8Examples(t *testing.T) {
	tests := []struct {
		name  string
		text  string
		runes []rune
		bytes string // as "% X" prints them
	}{
		{"a", "a", []rune{0x61}, "61"},
		// U+0142 is 00101 000010: 110 00101 = C5, 10 000010 = 82.
		{"ł", "ł", []rune{0x142}, "C5 82"},
		{"an em dash", "—", []rune{0x2014}, "E2 80 94"},
		{"an ellipsis", "…", []rune{0x2026}, "E2 80 A6"},
		{"an emoji", "🙂", []rune{0x1F642}, "F0 9F 99 82"},
		{"é composed (NFC)", "\u00e9", []rune{0xE9}, "C3 A9"},
		{"é decomposed (NFD)", "e\u0301", []rune{0x65, 0x301}, "65 CC 81"},
		{"woman, zero-width joiner, laptop", "\U0001F469\u200D\U0001F4BB", []rune{0x1F469, 0x200D, 0x1F4BB},
			"F0 9F 91 A9 E2 80 8D F0 9F 92 BB"},
		{"the Polish letters: ł ń ś ź ż share C5, ą ć ę C4", "łńśźżąćęó",
			[]rune{0x142, 0x144, 0x15B, 0x17A, 0x17C, 0x105, 0x107, 0x119, 0xF3},
			"C5 82 C5 84 C5 9B C5 BA C5 BC C4 85 C4 87 C4 99 C3 B3"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := []rune(tt.text); !slices.Equal(got, tt.runes) {
				t.Errorf("code points %U, want %U", got, tt.runes)
			}
			if got := fmt.Sprintf("% X", tt.text); got != tt.bytes {
				t.Errorf("bytes %s, want %s", got, tt.bytes)
			}
			var b []byte
			for _, r := range tt.runes {
				b = append(b, encodeRune(r)...)
			}
			if string(b) != tt.text {
				t.Errorf("encodeRune writes % X, want % X", b, tt.text)
			}
		})
	}
}

// TestCorpusBytes is the experiment of step 1 of tasks/06-bpe.md: the two
// corpora as a byte-level tokenizer reads them.
//   - They are valid UTF-8 (dataset.Load refuses anything else) and hold no
//     combining mark (category Mn), so NFC and NFD would leave them as they
//     are (D5).
//   - The distinct byte values, of ASCII, continuation and leading bytes: of
//     the 256 base tokens, the rest never occur.
//   - The bytes of the train, val and test chunks of phase 4's split. Those of
//     test are the rest, so the test chunks are not read.
//   - The leading bytes of the characters of two bytes or more, with the
//     characters each begins. In the poem the Polish letters but ó and Ó
//     begin with C4 or C5, and nothing else does; « and » begin with C2.
//     Shakespeare is ASCII.
func TestCorpusBytes(t *testing.T) {
	testutil.Experiment(t)
	tests := []struct {
		name     string
		distinct [3]int // the distinct byte values: ASCII, continuation and leading bytes
		parts    [3]int // the bytes of the train, val and test chunks
		leading  string // the leading bytes of the characters of two bytes or more
	}{
		{"shakespeare", [3]int{65, 0, 0}, [3]int{893394, 111000, 111000}, ""},
		{"pan-tadeusz", [3]int{65, 21, 5}, [3]int{386294, 47427, 47461}, "C2 C3 C4 C5 E2"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			segs, train, val := testutil.Chunks(t, tt.name)
			text := strings.Join(segs, "")
			var seen [256]bool
			for i := range len(text) {
				seen[text[i]] = true
			}
			var distinct [3]int // ASCII, continuation and leading bytes
			for b, ok := range seen {
				if !ok {
					continue
				}
				switch {
				case b < 0x80:
					distinct[0]++
				case b < 0xC0:
					distinct[1]++
				default:
					distinct[2]++
				}
			}
			marks, chars := 0, 0
			leading := map[byte]map[rune]int{} // the characters of two bytes or more, by leading byte
			for _, r := range text {
				chars++
				if unicode.Is(unicode.Mn, r) {
					marks++
				}
				if r >= utf8.RuneSelf {
					b := encodeRune(r)[0]
					if leading[b] == nil {
						leading[b] = map[rune]int{}
					}
					leading[b][r]++
				}
			}
			bytesOf := func(chunks []int) int {
				n := 0
				for _, c := range chunks {
					n += len(segs[c])
				}
				return n
			}
			parts := [3]int{bytesOf(train), bytesOf(val)}
			parts[2] = len(text) - parts[0] - parts[1]

			t.Logf("%d bytes, %d characters (%.5f bytes per character), %d combining marks", len(text), chars, float64(len(text))/float64(chars), marks)
			t.Logf("%d distinct byte values: %d ASCII, %d continuation, %d leading",
				distinct[0]+distinct[1]+distinct[2], distinct[0], distinct[1], distinct[2])
			t.Logf("bytes of the %d chunks: train %d (%d chunks), val %d (%d), test %d (%d)",
				len(segs), parts[0], len(train), parts[1], len(val), parts[2], len(segs)-len(train)-len(val))
			leads := slices.Sorted(maps.Keys(leading))
			for _, b := range leads {
				rs := slices.SortedFunc(maps.Keys(leading[b]), func(x, y rune) int {
					return leading[b][y] - leading[b][x] // most frequent first
				})
				var line strings.Builder
				n := 0
				for _, r := range rs {
					fmt.Fprintf(&line, " %c %d", r, leading[b][r])
					n += leading[b][r]
				}
				t.Logf("leading byte %02X: %d characters:%s", b, n, line.String())
			}

			if !utf8.ValidString(text) || marks != 0 {
				t.Errorf("valid UTF-8: %v; %d combining marks; want valid and none", utf8.ValidString(text), marks)
			}
			if distinct != tt.distinct {
				t.Errorf("distinct byte values, ASCII, continuation and leading: %v, want %v", distinct, tt.distinct)
			}
			if parts != tt.parts {
				t.Errorf("bytes of the train, val and test chunks %v, want %v", parts, tt.parts)
			}
			if got := fmt.Sprintf("% X", leads); got != tt.leading {
				t.Errorf("leading bytes %s, want %s", got, tt.leading)
			}
			for _, b := range []byte{0xC4, 0xC5} {
				for r := range leading[b] {
					if !strings.ContainsRune("ąćęłńśźżĄĆĘŁŃŚŹŻ", r) {
						t.Errorf("%c begins with %02X and is not a Polish letter", r, b)
					}
				}
			}
		})
	}
}
