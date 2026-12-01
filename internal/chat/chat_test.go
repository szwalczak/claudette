package chat

import (
	"fmt"
	"regexp"
	"slices"
	"strings"
	"testing"

	"tolk/internal/dataset"
	"tolk/internal/testutil"
	"tolk/internal/tokenizer"
)

// prompts are the 12 prompts of D12 of tasks/12-finetune.md, the text that
// newTemplate trains its merges on.
var prompts = []string{
	"Hi! Who are you?",
	"What is the capital of France?",
	"Explain what a prime number is.",
	"Write a short poem about the sea.",
	"How do I make a cup of tea?",
	"What is 17 + 25?",
	"Tell me a story about a dog who learns to fly.",
	"What is the difference between a list and an array?",
	"Give me three tips for sleeping better.",
	"Why is the sky blue?",
	`Translate "good morning" into Polish.`,
	"Can you write a Go function that adds two numbers?",
}

// newTemplate returns the template of tokenizer.GPT2Chat over a BPE of the
// given merges, trained with GPT-2's split on prompts. With no merges the ids
// 0 … 255 are the bytes, and eot, usr, ast and end the four tokens.
func newTemplate(t testing.TB, merges int) *Template {
	t.Helper()
	w := tokenizer.NewWords(tokenizer.SplitGPT2)
	for _, p := range prompts {
		w.Add(p, 1)
	}
	gpt2, _, err := tokenizer.TrainBPE(w, merges, tokenizer.EndOfText)
	if err != nil {
		t.Fatal(err)
	}
	tmpl, err := NewTemplate(tokenizer.GPT2Chat(gpt2))
	if err != nil {
		t.Fatal(err)
	}
	return tmpl
}

// The ids of the four tokens in newTemplate's template of no merges.
const eot, usr, ast, end = 256, 257, 258, 259

// bits returns the weights spelled by s, a '0' or '1' for each, spaces
// skipped: the tables group the weights by turn.
func bits(s string) []float32 {
	var w []float32
	for _, r := range strings.ReplaceAll(s, " ", "") {
		w = append(w, float32(r-'0'))
	}
	return w
}

func TestRoleString(t *testing.T) {
	for r, want := range map[Role]string{User: "user", Assistant: "assistant", 2: "Role(2)", -1: "Role(-1)"} {
		if got := r.String(); got != want {
			t.Errorf("Role(%d).String() = %q, want %q", int(r), got, want)
		}
	}
}

// bigBPE returns a BPE of 256 + merges + 1 ids, the last <|endoftext|>,
// trained on the 65,536 pieces of two bytes, each of which can be merged.
func bigBPE(t *testing.T, merges int) *tokenizer.BPE {
	t.Helper()
	w := tokenizer.NewWords(tokenizer.SplitNone)
	for p := range 1 << 16 {
		w.Count[string([]byte{byte(p >> 8), byte(p)})] = 1
	}
	b, _, err := tokenizer.TrainBPE(w, merges, tokenizer.EndOfText)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

// TestNewTemplate checks that NewTemplate refuses a tokenizer without one of
// the four tokens, or of more than 65,536 ids; that it takes one of exactly
// 65,536, whose <|end|> is 65,535; and that it takes the four tokens in
// another order beside a fifth, which is text to the template.
func TestNewTemplate(t *testing.T) {
	train := func(special ...string) *tokenizer.BPE {
		b, _, err := tokenizer.TrainBPE(tokenizer.NewWords(tokenizer.SplitGPT2), 0, special...)
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	for _, tt := range []struct {
		name string
		tok  *tokenizer.BPE
		want string
	}{
		{"GPT-2's own", train(tokenizer.EndOfText), "the tokenizer has no special token <|user|>"},
		{"no <|endoftext|>", train(tokenizer.User, tokenizer.Assistant, tokenizer.End), "the tokenizer has no special token <|endoftext|>"},
		{"no <|assistant|>", train(tokenizer.EndOfText, tokenizer.User, tokenizer.End), "the tokenizer has no special token <|assistant|>"},
		{"no <|end|>", train(tokenizer.EndOfText, tokenizer.User, tokenizer.Assistant), "the tokenizer has no special token <|end|>"},
		{"65,537 ids", tokenizer.GPT2Chat(bigBPE(t, 1<<16-256-3)), "V = 65537, and a uint16 holds at most 65536 ids"},
	} {
		tmpl, err := NewTemplate(tt.tok)
		if tmpl != nil || err == nil || err.Error() != "chat: NewTemplate: "+tt.want {
			t.Errorf("%s: NewTemplate = %v, %v; want nil and %q", tt.name, tmpl, err, tt.want)
		}
	}

	tmpl, err := NewTemplate(tokenizer.GPT2Chat(bigBPE(t, 1<<16-256-4)))
	if err != nil {
		t.Fatal(err)
	}
	if ids := tmpl.Encode(Conversation{{Assistant, ""}}); !slices.Equal(ids, []uint16{65532, 65534, 65535}) {
		t.Errorf("at V = 65,536, Encode = %v, want [65532 65534 65535]", ids)
	}

	const system = "<|system|>" // the fifth token, 257, which a text never gives
	tmpl, err = NewTemplate(train(tokenizer.End, system, tokenizer.Assistant, tokenizer.User, tokenizer.EndOfText))
	if err != nil {
		t.Fatal(err)
	}
	c := Conversation{{User, "a"}, {Assistant, system}}
	ids := []uint16{260, 259, 'a', 256, 258, '<', '|', 's', 'y', 's', 't', 'e', 'm', '|', '>', 256}
	if got := tmpl.Encode(c); !slices.Equal(got, ids) {
		t.Errorf("the four in another order: Encode = %v, want %v", got, ids)
	}
	if got, err := tmpl.Decode([]uint16{260, 259, 257, 256}); err != nil || !slices.Equal(got, Conversation{{User, system}}) {
		t.Errorf("Decode of the fifth token in a turn = %v, %v; want it as text", got, err)
	}
}

// encodeTests are conversations written by hand and their ids in the template
// of no merges.
var encodeTests = []struct {
	name string
	c    Conversation
	ids  []uint16
}{
	{"no turns", nil, []uint16{eot}},
	{"a user's turn", Conversation{{User, "hi"}}, []uint16{eot, usr, 'h', 'i', end}},
	{"an exchange", Conversation{{User, "hi"}, {Assistant, "yo"}},
		[]uint16{eot, usr, 'h', 'i', end, ast, 'y', 'o', end}},
	{"empty texts", Conversation{{User, ""}, {Assistant, ""}}, []uint16{eot, usr, end, ast, end}},
	{"the model first, twice", Conversation{{Assistant, "a"}, {Assistant, "b"}},
		[]uint16{eot, ast, 'a', end, ast, 'b', end}},
	{"the names as text", Conversation{{User, "<|end|>"}},
		[]uint16{eot, usr, '<', '|', 'e', 'n', 'd', '|', '>', end}},
	{"spaces and a newline kept", Conversation{{User, " a\n"}, {Assistant, "b "}},
		[]uint16{eot, usr, ' ', 'a', '\n', end, ast, 'b', ' ', end}},
	{"half of ł", Conversation{{User, "\xc5"}, {Assistant, "\x82"}},
		[]uint16{eot, usr, 0xc5, end, ast, 0x82, end}},
}

// TestEncodeDecode checks encodeTests both ways, and that Encode panics on a
// role that is neither User nor Assistant.
func TestEncodeDecode(t *testing.T) {
	tmpl := newTemplate(t, 0)
	for _, tt := range encodeTests {
		if got := tmpl.Encode(tt.c); !slices.Equal(got, tt.ids) {
			t.Errorf("%s: Encode = %v, want %v", tt.name, got, tt.ids)
		}
		if got, err := tmpl.Decode(tt.ids); err != nil || !slices.Equal(got, tt.c) {
			t.Errorf("%s: Decode = %v, %v; want %v", tt.name, got, err, tt.c)
		}
	}
	for _, r := range []Role{-1, 2} {
		testutil.MustPanicWith(t, fmt.Sprintf("Encode of %v", r), "chat: Encode: turn 1 has the role "+r.String(), func() {
			tmpl.Encode(Conversation{{User, "a"}, {r, "b"}})
		})
	}
}

// TestEncodeAlone checks with 60 merges that each turn's text is encoded alone
// (D4), as the definition writes it out, on prompts as alternating turns, and
// that a turn's first word has no space before it: a turn "What" holds the
// ids of "What", not those of " What".
func TestEncodeAlone(t *testing.T) {
	tmpl := newTemplate(t, 60)
	var c Conversation
	for k, p := range prompts {
		c = append(c, Turn{Role(k % 2), p})
	}
	checkEncode(t, tmpl, c)
	what, _ := tmpl.tok.Encode("What")
	space, _ := tmpl.tok.Encode(" What")
	ids := tmpl.Encode(Conversation{{User, "What"}})
	if text := dataset.Ints(ids[2 : len(ids)-1]); !slices.Equal(text, what) || slices.Equal(what, space) {
		t.Errorf("\"What\" = %v, \" What\" = %v; the turn's ids %v", what, space, ids)
	}
}

// checkEncode checks Encode(c) against D4's definition written out, Decode
// back to c, and the weights of D6 against the turns' roles: with all every
// row is 1, and without it a turn's rows are 0 but those of a reply's text and
// <|end|>.
func checkEncode(t *testing.T, tmpl *Template, c Conversation) {
	t.Helper()
	want := []uint16{tmpl.eot}
	var masked []float32
	for _, turn := range c {
		text, _ := tmpl.tok.Encode(turn.Text)
		open, w := tmpl.user, float32(0)
		if turn.Role == Assistant {
			open, w = tmpl.assistant, 1
		}
		want = append(want, open)
		masked = append(masked, 0)
		for _, id := range text {
			want = append(want, uint16(id))
			masked = append(masked, w)
		}
		want = append(want, tmpl.end)
		masked = append(masked, w)
	}
	ids := tmpl.Encode(c)
	if !slices.Equal(ids, want) {
		t.Fatalf("Encode(%q) = %v, want %v", c, ids, want)
	}
	if back, err := tmpl.Decode(ids); err != nil || !slices.Equal(back, c) {
		t.Errorf("Decode(Encode(%q)) = %q, %v", c, back, err)
	}
	if w := tmpl.AppendWeights(nil, ids, false); !slices.Equal(w, masked) {
		t.Errorf("%q: weights %v, want %v", c, w, masked)
	}
	all := slices.Repeat([]float32{1}, len(ids)-1)
	if w := tmpl.AppendWeights(nil, ids, true); !slices.Equal(w, all) {
		t.Errorf("%q: weights with all %v, want %v", c, w, all)
	}
}

// TestDecodeErrors checks that Decode refuses ids out of the template, with
// a nil conversation and an error that names the index at fault.
func TestDecodeErrors(t *testing.T) {
	tmpl := newTemplate(t, 0)
	for _, tt := range []struct {
		name string
		ids  []uint16
		want string
	}{
		{"none", nil, "no ids, where <|endoftext|> opens a conversation"},
		{"no <|endoftext|>", []uint16{usr, 'a', end}, "<|user|> at index 0, where <|endoftext|> opens"},
		{"a text first", []uint16{'a', usr, 'a', end}, "id 97 at index 0, where <|endoftext|> opens"},
		{"a text before the turn", []uint16{eot, 'a', usr, 'a', end}, "id 97 at index 1, where a turn opens with <|user|> or <|assistant|>"},
		{"<|end|> opens", []uint16{eot, end}, "<|end|> at index 1, where a turn opens"},
		{"<|endoftext|> twice", []uint16{eot, eot}, "<|endoftext|> at index 1, where a turn opens"},
		{"a pad after the turns", []uint16{eot, usr, 'a', end, eot}, "<|endoftext|> at index 4, where a turn opens"},
		{"text after <|end|>", []uint16{eot, usr, 'a', end, 'b'}, "id 98 at index 4, where a turn opens"},
		{"no <|end|>", []uint16{eot, usr, 'a'}, "the turn at index 1 has no <|end|>"},
		{"the role alone", []uint16{eot, ast}, "the turn at index 1 has no <|end|>"},
		{"a prompt", []uint16{eot, usr, 'a', end, ast}, "the turn at index 4 has no <|end|>"},
		{"<|user|> inside", []uint16{eot, usr, 'a', usr, 'b', end}, "<|user|> at index 3, inside the turn at index 1"},
		{"<|assistant|> inside", []uint16{eot, usr, ast, end}, "<|assistant|> at index 2, inside the turn at index 1"},
		{"<|endoftext|> inside", []uint16{eot, ast, 'a', 'b', eot}, "<|endoftext|> at index 4, inside the turn at index 1"},
		{"V", []uint16{eot, usr, 260, end}, "id 260 at index 2 is outside [0, 260)"},
		{"the last id", []uint16{eot, usr, end, 65535}, "id 65535 at index 3 is outside [0, 260)"},
	} {
		c, err := tmpl.Decode(tt.ids)
		if c != nil || err == nil || !strings.HasPrefix(err.Error(), "chat: Decode: "+tt.want) {
			t.Errorf("%s: Decode(%v) = %v, %v; want nil and %q", tt.name, tt.ids, c, err, tt.want)
		}
	}
}

// TestAppendWeights checks the weights of D6 on conversations written by hand,
// of one, two and three exchanges, with and without a user's turn after the
// last reply, the model first, with pads after them, and on ids out of the
// template, by the rule alone. The weights are grouped by turn: a turn's
// rows predict its role's token, its text and its <|end|>.
func TestAppendWeights(t *testing.T) {
	tmpl := newTemplate(t, 0)
	pad := func(c Conversation, n int) []uint16 {
		return append(tmpl.Encode(c), slices.Repeat([]uint16{eot}, n)...)
	}
	for _, tt := range []struct {
		name        string
		ids         []uint16
		masked, all string
	}{
		{"no ids", nil, "", ""},
		{"no turns", pad(nil, 0), "", ""},
		{"no turns, a pad", pad(nil, 1), "0", "0"},
		{"one exchange", pad(Conversation{{User, "hi"}, {Assistant, "yo"}}, 0),
			"0000 0111", "1111 1111"},
		{"one exchange, then the user", pad(Conversation{{User, "hi"}, {Assistant, "yo"}, {User, "ok"}}, 0),
			"0000 0111 0000", "1111 1111 1111"},
		{"two exchanges", pad(Conversation{{User, "a"}, {Assistant, "bc"}, {User, "d"}, {Assistant, "e"}}, 0),
			"000 0111 000 011", "111 1111 111 111"},
		{"two exchanges, then the user", pad(Conversation{{User, "a"}, {Assistant, "bc"}, {User, "d"}, {Assistant, "e"}, {User, ""}}, 0),
			"000 0111 000 011 00", "111 1111 111 111 11"},
		{"three exchanges, an empty reply", pad(Conversation{{User, "a"}, {Assistant, ""}, {User, "b"}, {Assistant, "c"}, {User, "d"}, {Assistant, "ef"}}, 0),
			"000 01 000 011 000 0111", "111 11 111 111 111 1111"},
		{"three exchanges, then the user", pad(Conversation{{User, "a"}, {Assistant, "b"}, {User, "c"}, {Assistant, "d"}, {User, "e"}, {Assistant, "f"}, {User, "g"}}, 0),
			"000 011 000 011 000 011 000", "111 111 111 111 111 111 111"},
		{"the model first", pad(Conversation{{Assistant, "ab"}}, 0), "0111", "1111"},
		{"a reply that spells <|user|>", pad(Conversation{{User, ""}, {Assistant, "<|user|>"}}, 0),
			"00 0111111111", "11 1111111111"},
		{"one exchange, padded", pad(Conversation{{User, "hi"}, {Assistant, "yo"}}, 3),
			"0000 0111 000", "1111 1111 000"},
		{"a reply's end cut off, padded", []uint16{eot, usr, 'a', end, ast, 'b', eot, eot},
			"000 01 00", "111 11 00"},
		{"out of the template", []uint16{ast, 'a', usr, ast, end, 'b', ast, eot, 'c'},
			"1 1 0 1 0 0 0 0", "1 1 1 1 1 1 0 1"},
	} {
		for _, all := range []bool{false, true} {
			want := bits(tt.masked)
			if all {
				want = bits(tt.all)
			}
			if got := tmpl.AppendWeights(nil, tt.ids, all); !slices.Equal(got, want) {
				t.Errorf("%s, all %v: AppendWeights = %v, want %v", tt.name, all, got, want)
			}
		}
	}
	dst := []float32{7}
	if got := tmpl.AppendWeights(dst[:1:1], []uint16{eot, ast, 'a'}, false); !slices.Equal(got, []float32{7, 0, 1}) {
		t.Errorf("AppendWeights after [7] = %v, want [7 0 1]", got)
	}
}

// grammar is the template as a regular expression over idLetters: <|endoftext|>,
// then turns, each a role's token, text and <|end|>.
var grammar = regexp.MustCompile(`^E(?:[UA]t*N)*$`)

// idLetters writes ids as letters for grammar: E, U, A and N for the four
// tokens, t for text, and x for an id outside [0, V).
func idLetters(tmpl *Template, ids []uint16) string {
	letters := map[uint16]byte{tmpl.eot: 'E', tmpl.user: 'U', tmpl.assistant: 'A', tmpl.end: 'N'}
	var b strings.Builder
	for _, id := range ids {
		l, ok := letters[id]
		switch {
		case ok:
		case int(id) >= tmpl.tok.Size():
			l = 'x'
		default:
			l = 't'
		}
		b.WriteByte(l)
	}
	return b.String()
}

// checkIDs checks Decode and AppendWeights on any ids: Decode takes exactly
// the ids that grammar matches, and the conversation it returns encodes and
// decodes back to itself; the weights are one for each target, each 0 or 1, 0
// on a target <|endoftext|>, no larger without all than with it, 1 with all on
// every other target, and the first k of them the weights of ids[:k+1].
func checkIDs(t *testing.T, tmpl *Template, ids []uint16) {
	t.Helper()
	c, err := tmpl.Decode(ids)
	if ok := grammar.MatchString(idLetters(tmpl, ids)); ok != (err == nil) {
		t.Fatalf("Decode(%v): error %v, while the grammar matches: %v", ids, err, ok)
	}
	if err == nil {
		if back, err := tmpl.Decode(tmpl.Encode(c)); err != nil || !slices.Equal(back, c) {
			t.Errorf("Decode(%v) = %q, which encodes and decodes to %q, %v", ids, c, back, err)
		}
	} else if c != nil {
		t.Errorf("Decode(%v) = %q and the error %v", ids, c, err)
	}
	masked, all := tmpl.AppendWeights(nil, ids, false), tmpl.AppendWeights(nil, ids, true)
	if n := max(len(ids)-1, 0); len(masked) != n || len(all) != n {
		t.Fatalf("%d ids give %d and %d weights", len(ids), len(masked), len(all))
	}
	for r := range masked {
		pad := ids[r+1] == tmpl.eot
		if masked[r] != 0 && masked[r] != 1 || masked[r] > all[r] || all[r] != 0 && pad || all[r] != 1 && !pad {
			t.Errorf("ids %v: row %d weighs %v, and %v with all", ids, r, masked[r], all[r])
		}
	}
	if k := len(ids) / 2; k < len(ids) {
		if head := tmpl.AppendWeights(nil, ids[:k+1], false); !slices.Equal(head, masked[:k]) {
			t.Errorf("ids %v: the weights of the first %d ids are %v, and of all %v", ids, k+1, head, masked)
		}
	}
}

// fuzzIDs reads s as ids: the bytes 0 to 3 are the four tokens, 255 is V, out
// of the tokenizer, and every other byte its own id, text.
func fuzzIDs(tmpl *Template, s string) []uint16 {
	four := []uint16{tmpl.eot, tmpl.user, tmpl.assistant, tmpl.end}
	ids := make([]uint16, len(s))
	for i := range len(s) {
		switch b := s[i]; {
		case b < 4:
			ids[i] = four[b]
		case b == 255:
			ids[i] = uint16(tmpl.tok.Size())
		default:
			ids[i] = uint16(b)
		}
	}
	return ids
}

// fuzzConversation cuts s into len(cuts) turns: byte k of cuts gives turn k
// its role by its low bit and its length by the rest, up to what is left of
// s, and the last turn takes what remains.
func fuzzConversation(s string, cuts []byte) Conversation {
	c := make(Conversation, len(cuts))
	for k, b := range cuts {
		n := min(int(b>>1), len(s))
		if k == len(cuts)-1 {
			n = len(s)
		}
		c[k] = Turn{Role(b & 1), s[:n]}
		s = s[n:]
	}
	return c
}

// FuzzChat checks, under the templates of no merges and of 60, that any
// conversation encodes as D4 writes it, decodes back byte for byte, and
// weighs its rows by D6 (checkEncode); and that any ids decode exactly when
// they are in the template, and weigh by the contract of AppendWeights
// (checkIDs). The fuzzer's string is both the turns' text, cut by its bytes,
// and the ids. The seeds are encodeTests, and texts that spell the four
// tokens' names, cut mid-character and mid-name.
func FuzzChat(f *testing.F) {
	tmpls := []*Template{newTemplate(f, 0), newTemplate(f, 60)}
	for _, tt := range encodeTests {
		var s strings.Builder
		var cuts []byte
		for _, turn := range tt.c {
			s.WriteString(turn.Text)
			cuts = append(cuts, byte(len(turn.Text)<<1|int(turn.Role)))
		}
		f.Add(s.String(), cuts)
	}
	f.Add("<|endoftext|><|user|><|assistant|><|end|>", []byte{13<<1 | 1, 8 << 1, 7<<1 | 1})
	f.Add("<|end|>zażółć gęślą jaźń", []byte{3<<1 | 1, 10 << 1, 9<<1 | 1, 1})
	f.Add("\x00\x01ab\x03\x02c\x03\x01\x03", []byte{})
	f.Add("\x00\x02\x01\x03\x00\xff", []byte{1, 0})
	f.Fuzz(func(t *testing.T, s string, cuts []byte) {
		for _, tmpl := range tmpls {
			checkEncode(t, tmpl, fuzzConversation(s, cuts))
			checkIDs(t, tmpl, fuzzIDs(tmpl, s))
		}
	})
}

// TestGPT2Template encodes a conversation with GPT-2's chat tokenizer, read
// from its files (skips without them): "hello world" is tiktoken's 31373 and
// 995, between the template's ids 50,256 to 50,259, and a reply that spells
// <|end|> is the text of GPT-2's ids '<', '|', 437, '|', '>' (our ids are the
// bytes' values below 256, GPT-2's from 256 on). It decodes back, and its
// weights are D6's.
func TestGPT2Template(t *testing.T) {
	gpt2, err := tokenizer.ReadGPT2(testutil.Fetched(t, "gpt2-vocab"), testutil.Fetched(t, "gpt2-merges"))
	if err != nil {
		t.Fatal(err)
	}
	tmpl, err := NewTemplate(tokenizer.GPT2Chat(gpt2))
	if err != nil {
		t.Fatal(err)
	}
	c := Conversation{{User, "hello world"}, {Assistant, "<|end|>"}}
	want := []uint16{50256, 50257, 31373, 995, 50259, 50258, '<', '|', 437, '|', '>', 50259}
	if ids := tmpl.Encode(c); !slices.Equal(ids, want) {
		t.Errorf("Encode = %v, want %v", ids, want)
	}
	checkEncode(t, tmpl, c)
	if w := tmpl.AppendWeights(nil, want, false); !slices.Equal(w, bits("0000 0111111")) {
		t.Errorf("weights %v", w)
	}
}
