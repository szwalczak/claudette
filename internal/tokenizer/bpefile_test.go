package tokenizer

import (
	"bytes"
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"maps"
	"reflect"
	"regexp"
	"slices"
	"strings"
	"testing"
	"testing/iotest"
	"time"

	"llm/internal/testutil"
)

// smallFile is the file of smallBPE, written by hand from D11 of
// tasks/06-bpe.md: three merges and one special token.
const smallFile = `bpe 1
split gpt2
merges 3
specials 1
97 98 "ab"
256 99 "abc"
257 257 "abcabc"
special <|endoftext|>
`

// smallBPE returns the tokenizer of smallFile.
func smallBPE() *BPE {
	return newBPE(SplitGPT2, []pair{{'a', 'b'}, {256, 'c'}, {257, 257}}, EndOfText)
}

// fileOf returns the bytes that b writes.
func fileOf(t *testing.T, b *BPE) string {
	t.Helper()
	var buf bytes.Buffer
	n, err := b.WriteTo(&buf)
	if err != nil {
		t.Fatal(err)
	}
	if n != int64(buf.Len()) {
		t.Errorf("WriteTo returned %d, wrote %d bytes", n, buf.Len())
	}
	return buf.String()
}

// TestWriteBPE compares what WriteTo writes with files written by hand from
// D11: the header, the merges in rank order, each token quoted, a special token
// as its name. The quoting keeps a merge on one line whatever its bytes are,
// and shows the bytes that are not UTF-8.
func TestWriteBPE(t *testing.T) {
	tests := []struct {
		name string
		b    *BPE
		want string
	}{
		{"the bytes", newBPE(SplitNone, nil), "bpe 1\nsplit none\nmerges 0\nspecials 0\n"},
		{"special tokens only", newBPE(SplitGPT2, nil, EndOfText, "<|pad|>"),
			"bpe 1\nsplit gpt2\nmerges 0\nspecials 2\nspecial <|endoftext|>\nspecial <|pad|>\n"},
		{"merges and a special token", smallBPE(), smallFile},
		{"tokens that need quoting", newBPE(SplitNone, []pair{
			{' ', 't'},   // a space
			{0xC5, 0x82}, // ł, valid UTF-8, so written as it is
			{0x82, 'a'},  // half of ł, then a
			{'"', '\n'},  // a quote and a newline
			{'\\', '\t'}, // a backslash and a tab
			{0xC2, 0xA0}, // a no-break space
		}), `bpe 1
split none
merges 6
specials 0
32 116 " t"
197 130 "ł"
130 97 "\x82a"
34 10 "\"\n"
92 9 "\\\t"
194 160 "\u00a0"
`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := fileOf(t, tt.b); got != tt.want {
				t.Errorf("the file is\n%s\nwant\n%s", got, tt.want)
			}
		})
	}
}

// TestWriteBPEError checks that WriteTo returns the writer's error.
func TestWriteBPEError(t *testing.T) {
	if _, err := smallBPE().WriteTo(failWriter{}); !errors.Is(err, errWrite) {
		t.Errorf("WriteTo returned %v, want %v", err, errWrite)
	}
}

var errWrite = errors.New("write failed")

// failWriter is an io.Writer whose every write fails.
type failWriter struct{}

func (failWriter) Write([]byte) (int, error) { return 0, errWrite }

// checkFile writes b, reads it back and writes it again, and checks that the
// file reads back as the same tokenizer (done-when item 4 of tasks/06-bpe.md):
// the same fields, the same ids and special tokens, the same bytes written,
// and a Hash that is the SHA-256 of the file. It returns the file.
func checkFile(t *testing.T, b *BPE, texts ...string) string {
	t.Helper()
	file := fileOf(t, b)
	back, err := ReadBPE(strings.NewReader(file))
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(back, b) {
		t.Errorf("read back %d merges, split %q, %d tokens; wrote %d, %q, %d", len(back.merges), back.split, back.Size(), len(b.merges), b.split, b.Size())
	}
	if again := fileOf(t, back); again != file {
		t.Errorf("writing it again gives other bytes: %d of them, want %d", len(again), len(file))
	}
	if sum := sha256.Sum256([]byte(file)); Hash(back) != sum || Hash(b) != sum {
		t.Errorf("Hash = %x, read back %x, want the file's SHA-256 %x", Hash(b), Hash(back), sum)
	}
	for _, name := range b.specials() {
		id, _ := b.Special(name)
		if got, ok := back.Special(name); got != id || !ok {
			t.Errorf("read back, Special(%q) = %d, %v, want %d", name, got, ok, id)
		}
	}
	for _, s := range texts {
		if got, want := encode(t, back, s), encode(t, b, s); !slices.Equal(got, want) {
			t.Errorf("read back, Encode(%.40q) gives %d ids that differ from the original's %d", s, len(got), len(want))
		}
	}
	return file
}

// TestFile writes and reads back small tokenizers: the ones TestWriteBPE
// compares with hand-written files, and trained ones under each split whose
// tokens hold half characters, runs of spaces and newlines.
func TestFile(t *testing.T) {
	const text = "Zażółć gęślą jaźń — ła, ła… the cat sat on the mat 🙂🙂🙂\r\n\t2024  1812"
	bytesOnly, _ := trainOn(t, 0)
	half, _ := trainOn(t, 3, "ła ła ła ła")
	none, _ := trainWith(t, SplitNone, 40, text)
	withSpecial, _ := trainSpecial(t, SplitGPT2, 40, text, EndOfText, "<|pad|>")
	for _, b := range []*BPE{smallBPE(), bytesOnly, half, none, withSpecial} {
		t.Run(fmt.Sprintf("%s, %d merges, %d special", b.Split(), len(b.merges), len(b.specials())), func(t *testing.T) {
			checkFile(t, b, hardStrings...)
		})
	}
}

// TestFileCorpora is done-when item 4 of tasks/06-bpe.md on real tokenizers:
// each tokenizer of D15 at V = 1024, with GPT-2's special token as its last
// id, encodes both whole corpora to the same ids after a trip through its
// file, and writing it again gives the same bytes. Without a split, 64 merges
// and the first 100,000 bytes of each corpus, since that way is slow on long
// pieces (derivation 3).
func TestFileCorpora(t *testing.T) {
	texts := []string{testutil.Corpus(t, "shakespeare"), testutil.Corpus(t, "pan-tadeusz")}
	ws := wordsD15(t)
	for _, name := range slices.Sorted(maps.Keys(ws)) {
		t.Run(name, func(t *testing.T) {
			b, _, err := TrainBPE(ws[name], 767, EndOfText)
			if err != nil {
				t.Fatal(err)
			}
			file := checkFile(t, b, texts...)
			start := time.Now()
			if _, err := ReadBPE(strings.NewReader(file)); err != nil {
				t.Fatal(err)
			}
			t.Logf("V = %d: a file of %d bytes, read in %v", b.Size(), len(file), time.Since(start).Round(time.Microsecond))
		})
	}
	t.Run("no split", func(t *testing.T) {
		heads := []string{texts[0][:100000], texts[1][:100000]}
		b, _ := trainWith(t, SplitNone, 64, heads...)
		checkFile(t, b, heads...)
	})
}

// badFiles are the files ReadBPE refuses, each smallFile with one thing wrong:
// the line the error must name, and a substring of its message.
var badFiles = []struct {
	name    string
	file    string
	line    int
	wantErr string
}{
	{"an empty file", "", 1, "cut short"},
	{"another format", "merges 3\n", 1, `want a line "bpe"`},
	{"a version that is not a number", edit("bpe 1", "bpe x"), 1, "want a count"},
	{"a later version", edit("bpe 1", "bpe 2"), 1, "version 2, want 1"},
	{"an earlier version", edit("bpe 1", "bpe 0"), 1, "version 0, want 1"},
	{"a version with a leading zero", edit("bpe 1", "bpe 01"), 1, "want a count"},
	{"CRLF", strings.ReplaceAll(smallFile, "\n", "\r\n"), 1, "want a count"},
	{"no split", edit("split gpt2\n", ""), 2, `want a line "split"`},
	{"an unknown split", edit("split gpt2", "split words"), 2, `unknown split "words"`},
	{"a split in capitals", edit("split gpt2", "split GPT2"), 2, `unknown split "GPT2"`},
	{"no count of merges", edit("merges 3\n", ""), 3, `want a line "merges"`},
	{"a count of merges that is not a number", edit("merges 3", "merges three"), 3, "want a count"},
	{"a negative count of merges", edit("merges 3", "merges -3"), 3, "want a count"},
	{"a count with a plus", edit("merges 3", "merges +3"), 3, "want a count"},
	{"a count with a leading zero", edit("merges 3", "merges 03"), 3, "want a count"},
	{"a count beyond an int", edit("merges 3", "merges 99999999999999999999"), 3, "want a count"},
	{"no count of special tokens", edit("specials 1\n", ""), 4, `want a line "specials"`},
	{"a bad count of special tokens", edit("specials 1", "specials x"), 4, "want a count"},
	{"more merges counted than written", edit("merges 3", "merges 4"), 8, "want merge 3 of 4"},
	{"more merges counted than the file has lines", edit("merges 3", "merges 99999999999"), 8, "want merge 3 of"},
	{"fewer merges counted than written", edit("merges 3", "merges 2"), 7, `want a line "special"`},
	{"fewer merges counted, no special tokens", edit("merges 3\nspecials 1", "merges 2\nspecials 0"), 7, "the file goes on"},
	{"a merge that uses its own id", edit(`97 98 "ab"`, `256 98 "ab"`), 5, "merge 0 joins 256 and 98, want two tokens below 256"},
	{"a merge that uses its own id second", edit(`256 99 "abc"`, `99 257 "abc"`), 6, "merge 1 joins 99 and 257, want two tokens below 257"},
	{"a merge that uses a later id", edit(`256 99 "abc"`, `300 99 "abc"`), 6, "merge 1 joins 300 and 99"},
	{"a negative id", edit(`97 98 "ab"`, `-1 98 "ab"`), 5, "merge 0 joins -1 and 98"},
	{"a second negative id", edit(`97 98 "ab"`, `97 -1 "ab"`), 5, "merge 0 joins 97 and -1"},
	{"an id beyond an int", edit(`97 98 "ab"`, `99999999999999999999 98 "ab"`), 5, "two ids and a quoted token"},
	{"a merge of one id", edit(`97 98 "ab"`, `97`), 5, "two ids and a quoted token"},
	{"a blank line for a merge", edit(`97 98 "ab"`, ""), 5, "two ids and a quoted token"},
	{"a quoted token that disagrees with its pair", edit(`97 98 "ab"`, `97 98 "ax"`), 5, `want "97 98 \"ab\""`},
	{"a quoted token that disagrees later", edit(`257 257 "abcabc"`, `257 257 "abcab"`), 7, `want "257 257 \"abcabc\""`},
	{"no quoted token", edit(`97 98 "ab"`, `97 98`), 5, `want "97 98 \"ab\""`},
	{"a token without quotes", edit(`97 98 "ab"`, `97 98 ab`), 5, `want "97 98 \"ab\""`},
	{"another spelling of the token", edit(`97 98 "ab"`, `97 98 "\x61b"`), 5, `want "97 98 \"ab\""`},
	{"another spelling of an id", edit(`97 98 "ab"`, `097 98 "ab"`), 5, `want "97 98 \"ab\""`},
	{"two spaces", edit(`97 98 "ab"`, `97  98 "ab"`), 5, `want "97 98 \"ab\""`},
	{"something after the token", edit(`97 98 "ab"`, `97 98 "ab" x`), 5, `want "97 98 \"ab\""`},
	{"the same pair twice", edit(`256 99 "abc"`, `97 98 "ab"`), 6, "merge 1 joins 97 and 98, as merge 0 does"},
	{"a special token spelled wrong", edit("special <|endoftext|>", "spacial <|endoftext|>"), 8, `want a line "special"`},
	{"an empty special name", edit("special <|endoftext|>", "special "), 8, "empty name"},
	{"no name after special", edit("special <|endoftext|>", "special"), 8, `want a line "special"`},
	{"a special name twice", edit("specials 1", "specials 2") + "special <|endoftext|>\n", 9, "given twice"},
	{"more special tokens counted than written", edit("specials 1", "specials 2"), 9, "cut short"},
	{"fewer special tokens counted than written", edit("specials 1", "specials 0"), 8, "the file goes on"},
	{"a blank line at the end", smallFile + "\n", 9, "the file goes on"},
	{"more after the end, no newline", smallFile + "x", 9, "the file goes on"},
}

// edit returns smallFile with the first occurrence of old replaced by new.
func edit(old, new string) string {
	if !strings.Contains(smallFile, old) {
		panic("smallFile does not hold " + old)
	}
	return strings.Replace(smallFile, old, new, 1)
}

// TestReadBPEErrors checks that ReadBPE refuses each of badFiles, with no
// tokenizer and an error that names the line.
func TestReadBPEErrors(t *testing.T) {
	if b, err := ReadBPE(strings.NewReader(smallFile)); err != nil || !reflect.DeepEqual(b, smallBPE()) {
		t.Fatalf("smallFile reads as %+v, %v", b, err)
	}
	for _, tt := range badFiles {
		t.Run(tt.name, func(t *testing.T) {
			b, err := ReadBPE(strings.NewReader(tt.file))
			if err == nil {
				t.Fatalf("no error, read %d merges", len(b.merges))
			}
			if b != nil {
				t.Errorf("a tokenizer together with the error %v", err)
			}
			line := fmt.Sprintf("tokenizer: ReadBPE: line %d: ", tt.line)
			if !strings.HasPrefix(err.Error(), line) || !strings.Contains(err.Error(), tt.wantErr) {
				t.Errorf("error %q, want one that starts %q and contains %q", err, line, tt.wantErr)
			}
		})
	}
}

// TestReadBPECutShort cuts smallFile after each of its bytes. Every cut is an
// error that names the first line it left incomplete, a cut inside the last
// line and one right after the last merge included: neither can pass for a
// different tokenizer (D11 of tasks/06-bpe.md).
func TestReadBPECutShort(t *testing.T) {
	for n := range len(smallFile) {
		cut := smallFile[:n]
		line := strings.Count(cut, "\n") + 1
		want := fmt.Sprintf("line %d: the file is cut short", line)
		b, err := ReadBPE(strings.NewReader(cut))
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("the first %d bytes: error %v, want one containing %q", n, err, want)
		}
		if b != nil {
			t.Errorf("the first %d bytes: a tokenizer together with an error", n)
		}
	}
}

// TestReadBPEReaderError checks that an error of the reader is returned, at the
// start of a file and in the middle of one.
func TestReadBPEReaderError(t *testing.T) {
	boom := errors.New("read failed")
	readers := []io.Reader{
		iotest.ErrReader(boom),
		io.MultiReader(strings.NewReader(smallFile[:20]), iotest.ErrReader(boom)),
	}
	for _, r := range readers {
		if b, err := ReadBPE(r); !errors.Is(err, boom) || b != nil {
			t.Errorf("ReadBPE = %v, %v, want nil and %v", b, err, boom)
		}
	}
}

// TestHash checks that Hash is the SHA-256 of the file (D13 of
// tasks/06-bpe.md), that the same tokenizer has the same one, and that it
// changes with anything that changes the tokenizer: one merge, their order,
// the split, a special token's name or their order. A hand edit that keeps the
// file's lines consistent reads without an error, and only the hash tells.
func TestHash(t *testing.T) {
	merges := []pair{{'a', 'b'}, {'c', 'd'}, {256, 257}}
	b := newBPE(SplitGPT2, merges, EndOfText, "<|pad|>")
	if got, want := Hash(b), sha256.Sum256([]byte(fileOf(t, b))); got != want {
		t.Errorf("Hash = %x, want the file's SHA-256 %x", got, want)
	}
	if again := newBPE(SplitGPT2, slices.Clone(merges), EndOfText, "<|pad|>"); Hash(again) != Hash(b) {
		t.Errorf("two equal tokenizers hash to %x and %x", Hash(again), Hash(b))
	}
	others := []struct {
		name string
		b    *BPE
	}{
		{"one merge another", newBPE(SplitGPT2, []pair{{'a', 'b'}, {'c', 'e'}, {256, 257}}, EndOfText, "<|pad|>")},
		{"two merges swapped", newBPE(SplitGPT2, []pair{{'c', 'd'}, {'a', 'b'}, {256, 257}}, EndOfText, "<|pad|>")},
		{"a merge fewer", newBPE(SplitGPT2, merges[:2], EndOfText, "<|pad|>")},
		{"another split", newBPE(SplitNone, merges, EndOfText, "<|pad|>")},
		{"a special token fewer", newBPE(SplitGPT2, merges, EndOfText)},
		{"another special name", newBPE(SplitGPT2, merges, EndOfText, "<|mask|>")},
		{"special tokens swapped", newBPE(SplitGPT2, merges, "<|pad|>", EndOfText)},
	}
	for _, tt := range others {
		if Hash(tt.b) == Hash(b) {
			t.Errorf("%s: the same hash", tt.name)
		}
	}

	edited := strings.Replace(edit("merges 3", "merges 2"), "257 257 \"abcabc\"\n", "", 1)
	shorter, err := ReadBPE(strings.NewReader(edited))
	if err != nil {
		t.Fatal(err)
	}
	if Hash(shorter) == Hash(smallBPE()) {
		t.Errorf("a file with a merge taken out has the hash of the original")
	}
}

// FuzzReadBPE checks ReadBPE's contract on any bytes: it does not panic, an
// error names a line, and a file that reads is what its tokenizer writes, byte
// for byte. Its tokenizer works, and encodes as encodeNaive does: derivation 3
// holds for any merges that satisfy D1, also those no trainer chose. The seeds
// are smallFile and badFiles.
func FuzzReadBPE(f *testing.F) {
	f.Add(smallFile)
	for _, tt := range badFiles {
		f.Add(tt.file)
	}
	lineErr := regexp.MustCompile(`^tokenizer: ReadBPE: line [1-9][0-9]*: `)
	f.Fuzz(func(t *testing.T, file string) {
		b, err := ReadBPE(strings.NewReader(file))
		if err != nil {
			if !lineErr.MatchString(err.Error()) {
				t.Errorf("error %q names no line", err)
			}
			return
		}
		if got := fileOf(t, b); got != file {
			t.Errorf("%q reads, and writes back as %q", file, got)
		}
		const text = "abcabc ab the cat <|endoftext|> 2024\n"
		roundTrip(t, b, text)
		if got, want := encode(t, b, text), b.encodeNaive(text); !slices.Equal(got, want) {
			t.Errorf("%q: Encode gives %v, encodeNaive %v", file, got, want)
		}
	})
}
