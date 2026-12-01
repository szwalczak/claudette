package tokenizer

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"reflect"
	"slices"
	"strings"
	"testing"
	"testing/iotest"
	"time"
	"unicode"

	"tolk/internal/testutil"
)

// TestGPT2ByteIDs checks π and bytes_to_unicode against the values of D4 of
// tasks/10-gpt2.md, at both ends of each run of bytes, and the properties
// derivation 2 needs: π is a permutation, every byte is spelled by a visible
// character, and GPT-2's ids follow the characters' order.
func TestGPT2ByteIDs(t *testing.T) {
	pi := GPT2ByteIDs()
	var seen [256]bool
	for b, id := range pi {
		if id < 0 || id > 255 || seen[id] {
			t.Fatalf("π[%d] = %d: π is not a permutation of 0 … 255", b, id)
		}
		seen[id] = true
	}
	ids, runes := gpt2Bytes()
	if ids != pi {
		t.Errorf("gpt2Bytes' ids are not GPT2ByteIDs")
	}
	for _, tt := range []struct {
		b  byte
		id int
		r  rune
	}{
		{'!', 0, '!'}, {'"', 1, '"'}, {'A', 32, 'A'}, {'~', 93, '~'},
		{0xA1, 94, '¡'}, {0xAC, 105, '¬'}, {0xAE, 106, '®'}, {0xFF, 187, 'ÿ'},
		{0, 188, 'Ā'}, {'\n', 198, 'Ċ'}, {' ', 220, 'Ġ'},
		{0x7F, 221, 'ġ'}, {0xA0, 254, 'ł'}, {0xAD, 255, 'Ń'},
	} {
		if pi[tt.b] != tt.id || runes[tt.b] != tt.r {
			t.Errorf("byte %#x: id %d, spelled %q; want %d, %q", tt.b, pi[tt.b], runes[tt.b], tt.id, tt.r)
		}
	}
	for b, r := range runes {
		if !unicode.IsGraphic(r) || unicode.IsSpace(r) {
			t.Errorf("byte %#x is spelled %q, which is not a visible character", b, r)
		}
		for c := range 256 {
			if (r < runes[c]) != (pi[b] < pi[c]) {
				t.Errorf("bytes %#x and %#x: characters %q and %q, ids %d and %d", b, c, r, runes[c], pi[b], pi[c])
			}
		}
	}
}

// smallMerges are three merges as merges.txt spells them: " t", "he", " the".
var smallMerges = []string{"Ġ t", "h e", "Ġt he"}

// smallGPT2 is the tokenizer of smallMerges, written in our ids.
func smallGPT2() *BPE {
	return newBPE(SplitGPT2, []pair{{' ', 't'}, {'h', 'e'}, {256, 257}}, EndOfText)
}

// gpt2Vocab returns the ids that vocab.json gives the tokens of merges: each
// byte at π, merge k's token at 256 + k, and <|endoftext|> after them.
func gpt2Vocab(merges ...string) map[string]int {
	ids, runes := gpt2Bytes()
	vocab := map[string]int{}
	for b, r := range runes {
		vocab[string(r)] = ids[b]
	}
	for k, m := range merges {
		vocab[strings.Replace(m, " ", "", 1)] = 256 + k
	}
	vocab["<|endoftext|>"] = 256 + len(merges)
	return vocab
}

// vocabJSON returns vocab.json of vocab, after edit changes a copy of it
// unless edit is nil.
func vocabJSON(vocab map[string]int, edit func(map[string]int)) string {
	if edit != nil {
		vocab = maps.Clone(vocab)
		edit(vocab)
	}
	b, err := json.Marshal(vocab)
	if err != nil {
		panic(err)
	}
	return string(b)
}

// mergesTxt returns merges.txt of the merges, each line spelled as given.
func mergesTxt(merges ...string) string {
	var b strings.Builder
	b.WriteString("#version: 0.2\n")
	for _, m := range merges {
		b.WriteString(m + "\n")
	}
	return b.String()
}

var (
	smallVocab     = vocabJSON(gpt2Vocab(smallMerges...), nil)
	smallMergesTxt = mergesTxt(smallMerges...)
)

// smallVocabWith returns smallVocab after edit.
func smallVocabWith(edit func(map[string]int)) string {
	return vocabJSON(gpt2Vocab(smallMerges...), edit)
}

// endOfTextMerges are 12 merges whose last makes the token "<|endoftext|>".
func endOfTextMerges() []string {
	const name = "<|endoftext|>"
	var ms []string
	for i := 1; i < len(name); i++ {
		ms = append(ms, name[:i]+" "+name[i:i+1])
	}
	return ms
}

// TestReadGPT2 reads small files written by hand: three merges, none, and a
// vocab.json that gives a key twice, its last id right.
func TestReadGPT2(t *testing.T) {
	for _, tt := range []struct {
		name          string
		vocab, merges string
		want          *BPE
	}{
		{"three merges", smallVocab, smallMergesTxt, smallGPT2()},
		{"no merges", vocabJSON(gpt2Vocab(), nil), mergesTxt(), newBPE(SplitGPT2, nil, EndOfText)},
		{"a key given twice, the right id last", `{"!":5,` + smallVocab[1:], smallMergesTxt, smallGPT2()},
	} {
		t.Run(tt.name, func(t *testing.T) {
			b, err := ReadGPT2(strings.NewReader(tt.vocab), strings.NewReader(tt.merges))
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(b, tt.want) {
				t.Errorf("read %d merges %v and the tokens %q, want %v", len(b.merges), b.merges, b.tokens[256:], tt.want.merges)
			}
		})
	}

	b, err := ReadGPT2(strings.NewReader(smallVocab), strings.NewReader(smallMergesTxt))
	if err != nil {
		t.Fatal(err)
	}
	if b.Size() != 260 || b.Split() != SplitGPT2 {
		t.Errorf("Size() = %d, Split() = %q; want 260, %q", b.Size(), b.Split(), SplitGPT2)
	}
	if id, ok := b.Special("<|endoftext|>"); id != 259 || !ok {
		t.Errorf("Special(<|endoftext|>) = %d, %v; want 259, true", id, ok)
	}
	if ids, _ := b.Encode(" the then"); !slices.Equal(ids, []int{258, 258, 'n'}) {
		t.Errorf("Encode(%q) = %v, want [258 258 110]", " the then", ids)
	}
}

// badGPT2 are the files ReadGPT2 refuses, each smallVocab and smallMergesTxt
// with one thing wrong (D4 of tasks/10-gpt2.md): where the error must say it
// is, and a substring of its message.
var badGPT2 = []struct {
	name           string
	vocab, merges  string
	where, wantErr string
}{
	{"an empty merges.txt", smallVocab, "", "merges.txt: line 1", "the file is cut short"},
	{"another version", smallVocab, strings.Replace(smallMergesTxt, "0.2", "0.3", 1), "merges.txt: line 1", `"#version: 0.3", want "#version: 0.2"`},
	{"no version line", smallVocab, strings.TrimPrefix(smallMergesTxt, "#version: 0.2\n"), "merges.txt: line 1", `"Ġ t", want "#version: 0.2"`},
	{"CRLF", smallVocab, strings.ReplaceAll(smallMergesTxt, "\n", "\r\n"), "merges.txt: line 1", `"#version: 0.2\r", want`},
	{"a carriage return after a merge", smallVocab, mergesTxt("Ġ t\r", "h e", "Ġt he"), "merges.txt: line 2", `merge 0 joins "t\r", which is neither`},
	{"no newline after the last merge", smallVocab, strings.TrimSuffix(smallMergesTxt, "\n"), "merges.txt: line 4", "the file is cut short"},
	{"a blank line between merges", smallVocab, mergesTxt("Ġ t", "", "h e", "Ġt he"), "merges.txt: line 3", `"", want merge 1: two tokens with one space`},
	{"a blank line at the end", smallVocab, smallMergesTxt + "\n", "merges.txt: line 5", `"", want merge 3`},
	{"one token", smallVocab, mergesTxt("Ġt", "h e", "Ġt he"), "merges.txt: line 2", `"Ġt", want merge 0`},
	{"three tokens", smallVocab, mergesTxt("Ġ t", "h e x", "Ġt he"), "merges.txt: line 3", `"h e x", want merge 1`},
	{"two spaces", smallVocab, mergesTxt("Ġ  t", "h e", "Ġt he"), "merges.txt: line 2", `"Ġ  t", want merge 0`},
	{"a leading space", smallVocab, mergesTxt(" Ġ t", "h e", "Ġt he"), "merges.txt: line 2", `" Ġ t", want merge 0`},
	{"a trailing space", smallVocab, mergesTxt("Ġ t ", "h e", "Ġt he"), "merges.txt: line 2", `"Ġ t ", want merge 0`},
	{"a space, then one token", smallVocab, mergesTxt(" t", "h e", "Ġt he"), "merges.txt: line 2", `" t", want merge 0`},
	{"one token, then a space", smallVocab, mergesTxt("Ġ ", "h e", "Ġt he"), "merges.txt: line 2", `"Ġ ", want merge 0`},
	{"a tab", smallVocab, mergesTxt("Ġ\tt", "h e", "Ġt he"), "merges.txt: line 2", `"Ġ\tt", want merge 0`},
	{"a character outside the table", smallVocab, mergesTxt("Ġ ń", "h e", "Ġt he"), "merges.txt: line 2", `merge 0 joins "ń", which is neither`},
	{"a byte written as itself", smallVocab, mergesTxt("\x00 t", "h e", "Ġt he"), "merges.txt: line 2", `merge 0 joins "\x00", which is neither`},
	{"bytes that are not UTF-8", smallVocab, mergesTxt("Ġ \xff", "h e", "Ġt he"), "merges.txt: line 2", `merge 0 joins "\xff", which is neither`},
	{"a token not made yet", smallVocab, mergesTxt("Ġt he", "Ġ t", "h e"), "merges.txt: line 2", `merge 0 joins "Ġt", which is neither`},
	{"a second token not made yet", smallVocab, mergesTxt("Ġ t", "Ġt he", "h e"), "merges.txt: line 3", `merge 1 joins "he", which is neither`},
	{"a pair merged twice", smallVocab, mergesTxt("Ġ t", "Ġ t", "Ġt he"), "merges.txt: line 3", `merge 1 makes "Ġt", which is the token 256 already`},
	{"a token made by a second pair", smallVocab, mergesTxt("h e", "e n", "he n", "h en"), "merges.txt: line 5", `merge 3 makes "hen", which is the token 258 already`},

	{"an empty vocab.json", "", smallMergesTxt, "vocab.json", "unexpected end of JSON input"},
	{"a vocab.json cut short", smallVocab[:100], smallMergesTxt, "vocab.json", "unexpected end of JSON input"},
	{"an array", "[]", smallMergesTxt, "vocab.json", "cannot unmarshal"},
	{"an id as a string", `{"!":"0"}`, smallMergesTxt, "vocab.json", "cannot unmarshal"},
	{"a fractional id", `{"!":0.5}`, smallMergesTxt, "vocab.json", "cannot unmarshal"},
	{"something after the object", smallVocab + "x", smallMergesTxt, "vocab.json", "invalid character 'x' after top-level value"},
	{"null", "null", smallMergesTxt, "vocab.json", `no token "Ā", want one at the id 188`},
	{"a byte missing", smallVocabWith(func(v map[string]int) { delete(v, "Ġ") }), smallMergesTxt, "vocab.json", `no token "Ġ", want one at the id 220`},
	{"a byte at its value", smallVocabWith(func(v map[string]int) { v["A"] = 65 }), smallMergesTxt, "vocab.json", `the token "A" at the id 65, want 32`},
	{"two bytes swapped", smallVocabWith(func(v map[string]int) { v["!"], v[`"`] = 1, 0 }), smallMergesTxt, "vocab.json", `the token "!" at the id 1, want 0`},
	{"a merge's token missing", smallVocabWith(func(v map[string]int) { delete(v, "he") }), smallMergesTxt, "vocab.json", `no token "he", want one at the id 257`},
	{"a merge's token at another id", smallVocabWith(func(v map[string]int) { v["he"] = 300 }), smallMergesTxt, "vocab.json", `the token "he" at the id 300, want 257`},
	{"two merges' tokens swapped", smallVocabWith(func(v map[string]int) { v["Ġt"], v["he"] = 257, 256 }), smallMergesTxt, "vocab.json", `the token "Ġt" at the id 257, want 256`},
	{"no <|endoftext|>", smallVocabWith(func(v map[string]int) { delete(v, "<|endoftext|>") }), smallMergesTxt, "vocab.json", `no token "<|endoftext|>", want one at the id 259`},
	{"<|endoftext|> at GPT-2's id", smallVocabWith(func(v map[string]int) { v["<|endoftext|>"] = 50256 }), smallMergesTxt, "vocab.json", `the token "<|endoftext|>" at the id 50256, want 259`},
	{"a token beyond the merges'", smallVocabWith(func(v map[string]int) { v["the"] = 260 }), smallMergesTxt, "vocab.json", "261 tokens, want 260: 256 bytes, 3 merges and <|endoftext|>"},
	{"a key given twice, the wrong id last", smallVocab[:len(smallVocab)-1] + `,"!":5}`, smallMergesTxt, "vocab.json", `the token "!" at the id 5, want 0`},
	{"a merge that makes <|endoftext|>", vocabJSON(gpt2Vocab(endOfTextMerges()...), nil), mergesTxt(endOfTextMerges()...), "vocab.json", `the token "<|endoftext|>" at the id 268, want 267`},
}

// TestReadGPT2Errors checks that ReadGPT2 refuses each of badGPT2, with no
// tokenizer and an error that says where it is.
func TestReadGPT2Errors(t *testing.T) {
	for _, tt := range badGPT2 {
		t.Run(tt.name, func(t *testing.T) {
			b, err := ReadGPT2(strings.NewReader(tt.vocab), strings.NewReader(tt.merges))
			if err == nil {
				t.Fatalf("no error, read %d merges", len(b.merges))
			}
			if b != nil {
				t.Errorf("a tokenizer together with the error %v", err)
			}
			where := "tokenizer: ReadGPT2: " + tt.where + ": "
			if !strings.HasPrefix(err.Error(), where) || !strings.Contains(err.Error(), tt.wantErr) {
				t.Errorf("error %q, want one that starts %q and contains %q", err, where, tt.wantErr)
			}
		})
	}
}

// TestReadGPT2CutShort cuts each file after each of its bytes. Every cut is
// an error: a cut inside a line of merges.txt leaves that line without its
// newline, one between two lines leaves merges that vocab.json does not count,
// and every cut of a JSON object is not JSON.
func TestReadGPT2CutShort(t *testing.T) {
	for n := range len(smallMergesTxt) {
		if b, err := ReadGPT2(strings.NewReader(smallVocab), strings.NewReader(smallMergesTxt[:n])); err == nil || b != nil {
			t.Errorf("the first %d bytes of merges.txt: %v, %v; want only an error", n, b, err)
		}
	}
	for n := range len(smallVocab) {
		if b, err := ReadGPT2(strings.NewReader(smallVocab[:n]), strings.NewReader(smallMergesTxt)); err == nil || b != nil {
			t.Errorf("the first %d bytes of vocab.json: %v, %v; want only an error", n, b, err)
		}
	}
}

// TestReadGPT2ReaderError checks that an error of either reader is returned,
// with the name of its file.
func TestReadGPT2ReaderError(t *testing.T) {
	boom := errors.New("read failed")
	for _, tt := range []struct {
		vocab, merges io.Reader
		where         string
	}{
		{iotest.ErrReader(boom), strings.NewReader(smallMergesTxt), "vocab.json"},
		{strings.NewReader(smallVocab), iotest.ErrReader(boom), "merges.txt"},
		{strings.NewReader(smallVocab), io.MultiReader(strings.NewReader(smallMergesTxt[:20]), iotest.ErrReader(boom)), "merges.txt"},
	} {
		b, err := ReadGPT2(tt.vocab, tt.merges)
		if !errors.Is(err, boom) || b != nil || !strings.Contains(err.Error(), tt.where) {
			t.Errorf("ReadGPT2 = %v, %v; want nil and %v from %s", b, err, boom, tt.where)
		}
	}
}

// realGPT2 returns GPT-2's tokenizer read from its files in DataDir, and
// vocab.json's bytes, or skips t without them.
func realGPT2(t *testing.T) (*BPE, []byte) {
	t.Helper()
	read := func(name string) []byte {
		b, err := io.ReadAll(testutil.Fetched(t, name))
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	vocab, merges := read("gpt2-vocab"), read("gpt2-merges")
	start := time.Now()
	b, err := ReadGPT2(bytes.NewReader(vocab), bytes.NewReader(merges))
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("ReadGPT2 read %d merges in %v", len(b.merges), time.Since(start).Round(time.Millisecond))
	return b, vocab
}

// gpt2IDs returns GPT-2's ids of our ids (derivation 2 of tasks/10-gpt2.md).
func gpt2IDs(ids []int) []int {
	pi := GPT2ByteIDs()
	out := make([]int, len(ids))
	for i, id := range ids {
		out[i] = id
		if id < 256 {
			out[i] = pi[id]
		}
	}
	return out
}

// TestGPT2Files reads GPT-2's files (skips without them): V = 50,257 with
// <|endoftext|> at 50,256; every entry of vocab.json spells the bytes of our
// token at our id of its id; and the tokenizer written by WriteTo reads back
// by ReadBPE the same, with the same Hash.
func TestGPT2Files(t *testing.T) {
	b, vocabFile := realGPT2(t)
	if b.Size() != 50_257 || len(b.merges) != 50_000 || b.Split() != SplitGPT2 {
		t.Errorf("Size() = %d, %d merges, split %q; want 50,257, 50,000, %q", b.Size(), len(b.merges), b.Split(), SplitGPT2)
	}
	if id, ok := b.Special("<|endoftext|>"); id != 50_256 || !ok {
		t.Errorf("Special(<|endoftext|>) = %d, %v; want 50,256, true", id, ok)
	}

	var vocab map[string]int
	if err := json.Unmarshal(vocabFile, &vocab); err != nil {
		t.Fatal(err)
	}
	if len(vocab) != b.Size() {
		t.Errorf("vocab.json holds %d tokens, want %d", len(vocab), b.Size())
	}
	pi, runes := gpt2Bytes()
	var ours [256]int // ours[π[b]] = b
	for b, id := range pi {
		ours[id] = b
	}
	bad := 0
	for s, gptID := range vocab {
		id := gptID
		if gptID >= 0 && gptID < 256 {
			id = ours[gptID]
		}
		tok, err := b.Decode([]int{id})
		var spelled strings.Builder
		for _, c := range []byte(tok) {
			spelled.WriteRune(runes[c])
		}
		if err != nil || spelled.String() != s {
			if bad++; bad <= 5 {
				t.Errorf("vocab.json gives %q the id %d; our id %d spells %q, %v", s, gptID, id, spelled.String(), err)
			}
		}
	}

	var file bytes.Buffer
	if _, err := b.WriteTo(&file); err != nil {
		t.Fatal(err)
	}
	size := file.Len()
	back, err := ReadBPE(&file)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(back, b) || Hash(back) != Hash(b) {
		t.Errorf("WriteTo, then ReadBPE, gives another tokenizer")
	}
	t.Logf("our file of GPT-2's tokenizer: %d bytes, Hash %x", size, Hash(b))
}

// tiktokenGPT2 are tiktoken's tests of its encoding gpt2 (D1 of
// tasks/10-gpt2.md), in GPT-2's ids: test_simple, then test_simple_repeated,
// "0" to "0"×17. tiktoken encodes "hello <|endoftext|>" with the special token
// allowed; our Encode reads the name as text (D9 of tasks/06-bpe.md), so the
// test encodes "hello " and appends the special id, as a caller does.
var tiktokenGPT2 = []struct {
	text string
	ids  []int
}{
	{"hello world", []int{31373, 995}},
	{"hello <|endoftext|>", []int{31373, 220, 50256}},
	{"0", []int{15}},
	{"00", []int{405}},
	{"000", []int{830}},
	{"0000", []int{2388}},
	{"00000", []int{20483}},
	{"000000", []int{10535}},
	{"0000000", []int{24598}},
	{"00000000", []int{8269}},
	{strings.Repeat("0", 9), []int{10535, 830}},
	{strings.Repeat("0", 10), []int{8269, 405}},
	{strings.Repeat("0", 11), []int{8269, 830}},
	{strings.Repeat("0", 12), []int{8269, 2388}},
	{strings.Repeat("0", 13), []int{8269, 20483}},
	{strings.Repeat("0", 14), []int{8269, 10535}},
	{strings.Repeat("0", 15), []int{8269, 24598}},
	{strings.Repeat("0", 16), []int{25645}},
	{strings.Repeat("0", 17), []int{8269, 10535, 830}},
}

// TestGPT2Tiktoken encodes tiktoken's 19 strings with GPT-2's tokenizer (skips
// without its files) and maps our ids through π: they must be tiktoken's.
func TestGPT2Tiktoken(t *testing.T) {
	b, _ := realGPT2(t)
	end, _ := b.Special("<|endoftext|>")
	for _, tt := range tiktokenGPT2 {
		text, special := strings.CutSuffix(tt.text, "<|endoftext|>")
		ids, _ := b.Encode(text)
		if special {
			ids = append(ids, end)
		}
		if got := gpt2IDs(ids); !slices.Equal(got, tt.ids) {
			t.Errorf("%q: GPT-2's ids %v, want %v", tt.text, got, tt.ids)
		}
	}
}

// corpusHead returns the first n bytes of the real corpus name, or skips t
// without it. TinyStories' train file is 2.2 GB, so its head is read from the
// file itself, with the separators between its stories. PolishStories' stories
// are joined by blank lines.
func corpusHead(t *testing.T, name string, n int) string {
	t.Helper()
	switch name {
	case "tinystories":
		head := make([]byte, n)
		if _, err := io.ReadFull(testutil.Fetched(t, name), head); err != nil {
			t.Fatal(err)
		}
		return string(head)
	case "polishstories":
		var b strings.Builder
		for _, s := range testutil.Stories(t, name) {
			if b.Len() >= n {
				break
			}
			b.WriteString(s + "\n\n")
		}
		return b.String()[:n]
	}
	return testutil.Corpus(t, name)[:n]
}

// TestGPT2RoundTrip checks Decode(Encode(s)) = s with GPT-2's tokenizer on
// the first 100,000 bytes of each of the four corpora (skips without them),
// and logs the bytes a token.
func TestGPT2RoundTrip(t *testing.T) {
	b, _ := realGPT2(t)
	for _, name := range []string{"shakespeare", "pan-tadeusz", "tinystories", "polishstories"} {
		t.Run(name, func(t *testing.T) {
			text := corpusHead(t, name, 100_000)
			start := time.Now()
			ids, _ := b.Encode(text)
			elapsed := time.Since(start)
			if back, err := b.Decode(ids); err != nil || back != text {
				t.Fatalf("Decode(Encode(s)) differs from s: %v", err)
			}
			t.Logf("%s: %d bytes, %d tokens, %.2f bytes a token, encoded in %v",
				name, len(text), len(ids), float64(len(text))/float64(len(ids)), elapsed.Round(time.Millisecond))
		})
	}
}

// chatNames are the names of the chat tokenizer's special tokens, in the order
// of their ids (D4 of tasks/12-finetune.md).
var chatNames = []string{EndOfText, User, Assistant, End}

// chatTexts are texts that spell the special tokens' names, whole, run
// together, cut short and inside words: none may encode to a special id.
var chatTexts = append([]string{
	strings.Join(chatNames, ""),
	strings.Join(chatNames, " "),
	"the <|user|>the<|assistant|> the <|end|>",
	"<|end|", "|end|>", "<|<|end|>|>", "<|END|>", "< |end| >",
}, hardStrings...)

// checkChat checks GPT2Chat of gpt2 (D4 of tasks/12-finetune.md): the same
// split and merges, the four special tokens after them in chatNames' order,
// and every one of texts encoded as under gpt2, so to no special id.
func checkChat(t *testing.T, gpt2 *BPE, texts []string) *BPE {
	t.Helper()
	c := GPT2Chat(gpt2)
	if c.Size() != gpt2.Size()+3 || c.Split() != gpt2.Split() || !slices.Equal(c.merges, gpt2.merges) {
		t.Errorf("GPT2Chat: Size() %d, split %q, %d merges; want %d, %q, %d",
			c.Size(), c.Split(), len(c.merges), gpt2.Size()+3, gpt2.Split(), len(gpt2.merges))
	}
	first := 256 + len(gpt2.merges)
	for i, name := range chatNames {
		if id, ok := c.Special(name); id != first+i || !ok {
			t.Errorf("Special(%s) = %d, %v; want %d, true", name, id, ok, first+i)
		}
	}
	for _, s := range texts {
		ids := encode(t, c, s)
		if want := encode(t, gpt2, s); !slices.Equal(ids, want) {
			t.Errorf("%q encodes to %v, and under GPT-2 to %v", s, ids, want)
		}
		roundTrip(t, c, s)
	}
	return c
}

// TestGPT2Chat checks GPT2Chat on the small GPT-2 of three merges, and on its
// merges under another split, which the chat tokenizer keeps (checkChat); that
// its file reads back, under another Hash than GPT-2's; and that it panics on a
// tokenizer whose special tokens are not EndOfText alone.
func TestGPT2Chat(t *testing.T) {
	gpt2 := smallGPT2()
	checkChat(t, newBPE(SplitNone, gpt2.merges, EndOfText), chatTexts)
	c := checkChat(t, gpt2, chatTexts)
	var file bytes.Buffer
	if _, err := c.WriteTo(&file); err != nil {
		t.Fatal(err)
	}
	back, err := ReadBPE(&file)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(back, c) || Hash(back) != Hash(c) || Hash(c) == Hash(gpt2) {
		t.Errorf("the chat tokenizer's file reads back as another, or has GPT-2's Hash")
	}
	for _, b := range []*BPE{
		c,                                      // the chat tokens twice
		newBPE(SplitGPT2, nil),                 // no special token
		newBPE(SplitGPT2, nil, User),           // another one
		newBPE(SplitGPT2, nil, EndOfText, End), // one more
	} {
		testutil.MustPanicWith(t, fmt.Sprintf("GPT2Chat of the specials %q", b.specials()), "tokenizer: GPT2Chat:", func() { GPT2Chat(b) })
	}
}

// TestGPT2ChatFiles checks GPT2Chat on GPT-2's tokenizer read from its files
// (skips without them): <|user|>, <|assistant|> and <|end|> at 50,257 to
// 50,259 and V = 50,260 (done-when item 1), and the texts of chatTexts, the
// four names among them, encoded as GPT-2 encodes them. It logs GPT-2's ids of
// each name as text.
func TestGPT2ChatFiles(t *testing.T) {
	gpt2, _ := realGPT2(t)
	c := checkChat(t, gpt2, chatTexts)
	if c.Size() != 50_260 {
		t.Errorf("Size() = %d, want 50,260", c.Size())
	}
	for _, name := range chatNames {
		ids := encode(t, c, name)
		pieces := make([]string, len(ids))
		for i, id := range ids {
			pieces[i], _ = c.Decode([]int{id})
		}
		t.Logf("%-13s as text: GPT-2's ids %v, %q", name, gpt2IDs(ids), pieces)
	}
}
