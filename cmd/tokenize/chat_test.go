package main

import (
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"tolk/internal/chat"
	"tolk/internal/dataset"
	"tolk/internal/gpt2"
	"tolk/internal/testutil"
	"tolk/internal/tokenizer"
)

// The tests of -corpus oasst (D3, D4 and D10 of tasks/12-finetune.md).

// chatV is the V of the tests' GPT-2 tokenizer with the chat tokens: gpt2V,
// then <|user|>, <|assistant|> and <|end|>.
const chatV = gpt2V + 3

// oasstTree writes a line of OASST1's ready trees: the tree id, whose best
// path is n exchanges of the user's "aaab" and the reply "aaaaab", in lang.
// Under GPT-2's split and gpt2V's merges an exchange is the tokens aaa, b,
// aa, aaa and b, for 10 bytes: 2 bytes a token. (The merges join the pairs
// a a first, so five a's are aa, aa and a, then aa and aaa.)
func oasstTree(id string, n int, lang string) string {
	inner := ""
	for range n {
		inner = fmt.Sprintf(`{"role": "prompter", "text": "aaab", "lang": %q, "replies": [{"role": "assistant", "text": "aaaaab", "lang": %q, "replies": [%s]}]}`,
			lang, lang, inner)
	}
	return fmt.Sprintf(`{"message_tree_id": %q, "prompt": %s}`+"\n", id, inner)
}

// oasstFile returns a file of n English trees, tree k of 1 + k%2 exchanges,
// with a German tree after the second, which gives no conversation; and the
// conversations of the English ones, in order.
func oasstFile(n int) (string, []chat.Conversation) {
	var file strings.Builder
	var convs []chat.Conversation
	for k := range n {
		file.WriteString(oasstTree(fmt.Sprint("t", k), 1+k%2, "en"))
		if k == 1 {
			file.WriteString(oasstTree("de", 1, "de"))
		}
		var c chat.Conversation
		for range 1 + k%2 {
			c = append(c, chat.Turn{Role: chat.User, Text: "aaab"}, chat.Turn{Role: chat.Assistant, Text: "aaaaab"})
		}
		convs = append(convs, c)
	}
	return file.String(), convs
}

// chatDir returns a directory with GPT-2's tokenizer of gpt2V ids and
// oasstFile(n), and the file's conversations.
func chatDir(t *testing.T, n int) (string, []chat.Conversation) {
	t.Helper()
	file, convs := oasstFile(n)
	return withGPT2(t, testutil.OASSTDir(t, file), gpt2V), convs
}

// TestRunChat: on oasst the report counts the conversations and their texts'
// bytes in the split by tree, names the chat tokens after <|endoftext|>, and
// measures the bytes per token without the template's tokens. A name of a
// chat token typed as text is its bytes.
func TestRunChat(t *testing.T) {
	dir, convs := chatDir(t, 20)
	cfg := gpt2Config(dir, "oasst")
	cfg.show, cfg.text = 1, "a<|end|>"
	train, val, _ := chat.Parts(len(convs))
	if len(train) != 18 || len(val) != 1 {
		t.Fatalf("Parts(20) has %d train and %d val trees, want 18 and 1", len(train), len(val))
	}
	bytesOf := func(part []int) int {
		n := 0
		for _, k := range part {
			n += 10 * len(convs[k]) / 2
		}
		return n
	}
	want := fmt.Sprintf(`oasst: 300 bytes in 20 conversations: train %d bytes in 18 conversations, val %d bytes in 1 conversations
tokenizer: GPT-2's, V = %d, 4 merges and <|endoftext|>, <|user|>, <|assistant|>, <|end|>, split gpt2
oasst: 2.000 bytes per token on train, 2.000 on val

the first 1 merges: id, token
   256 "aa"

"a<|end|>": 8 bytes in 8 tokens: id, token
    97 "a"
    60 "<"
   124 "|"
   101 "e"
   110 "n"
   100 "d"
   124 "|"
    62 ">"
`, bytesOf(train), bytesOf(val), chatV)
	if got := output(t, cfg); got != want {
		t.Errorf("the report:\n%s\nwant:\n%s", got, want)
	}
}

// TestChatEndToEnd: -out writes oasst-gpt2-chat.bpe, GPT-2's tokenizer with
// the chat tokens, and oasst-gpt2-chat.oasst.tok, which names it and holds one
// segment a conversation, in the file's order: Encode's ids, which Decode
// reads back to the conversation.
func TestChatEndToEnd(t *testing.T) {
	dir, convs := chatDir(t, 20)
	cfg := gpt2Config(dir, "oasst")
	cfg.out = filepath.Join(dir, "tokens")
	got := output(t, cfg)

	gpt2Tok, err := gpt2.LoadTokenizer(dir)
	if err != nil {
		t.Fatal(err)
	}
	tok := tokenizer.GPT2Chat(gpt2Tok)
	path := filepath.Join(cfg.out, "oasst-gpt2-chat.bpe")
	if b := readBPE(t, path); tokenizer.Hash(b) != tokenizer.Hash(tok) {
		t.Errorf("%s holds another tokenizer than GPT-2's with the chat tokens", path)
	}
	tokPath := filepath.Join(cfg.out, "oasst-gpt2-chat.oasst.tok")
	for _, line := range []string{
		fmt.Sprintf("%s: sha256 %x\n", path, tokenizer.Hash(tok)),
		fmt.Sprintf("%s: 290 tokens in 20 segments\n", tokPath), // 20 + 30 exchanges of 5 text and 4 template tokens
	} {
		if !strings.Contains(got, line) {
			t.Errorf("output lacks %q:\n%s", line, got)
		}
	}

	f, err := os.Open(tokPath)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	toks, err := dataset.ReadTokens(f)
	if err != nil {
		t.Fatal(err)
	}
	if toks.V != chatV || toks.Tokenizer != tokenizer.Hash(tok) || len(toks.Starts) != len(convs) {
		t.Fatalf("%s: V = %d, %d segments, its tokenizer named: %v; want %d, %d, true",
			tokPath, toks.V, len(toks.Starts), toks.Tokenizer == tokenizer.Hash(tok), chatV, len(convs))
	}
	tmpl, err := chat.NewTemplate(tok)
	if err != nil {
		t.Fatal(err)
	}
	for k, c := range convs {
		r := dataset.SegmentSpan(toks.Starts, len(toks.IDs), k)
		ids := toks.IDs[r.Lo:r.Hi]
		if !slices.Equal(ids, tmpl.Encode(c)) {
			t.Errorf("segment %d is %v, want Encode's %v", k, ids, tmpl.Encode(c))
		}
		if back, err := tmpl.Decode(ids); err != nil || !slices.Equal(back, c) {
			t.Errorf("segment %d decodes to %q, %v; want %q", k, back, err, c)
		}
	}
}

// TestRunChatErrors: oasst takes -gpt2 and no other corpus; a file that is
// missing or malformed is chat.LoadOASST's error; and a file of too few trees
// for a val conversation is refused, as too few stories are.
func TestRunChatErrors(t *testing.T) {
	dir, _ := chatDir(t, 20)
	malformed := withGPT2(t, testutil.OASSTDir(t, "null\n"), gpt2V)
	few, _ := chatDir(t, 19)
	for _, tt := range []struct {
		name    string
		cfg     config
		wantErr string
		missing bool // errors.Is(err, fs.ErrNotExist)
	}{
		{"without -gpt2", config{data: dir, corpus: "oasst", vocab: 1024, split: tokenizer.SplitGPT2},
			"corpus oasst without -gpt2: its conversations are encoded by GPT-2's tokenizer with the chat tokens", false},
		{"with a text", gpt2Config(dir, "oasst,shakespeare"), `corpus "oasst,shakespeare" mixes conversations and other corpora`, false},
		{"after stories", gpt2Config(dir, "tinystories,oasst"), `corpus "tinystories,oasst" mixes conversations and other corpora`, false},
		{"twice", gpt2Config(dir, "oasst,oasst"), `corpus "oasst,oasst" names a corpus twice`, false},
		{"not fetched", gpt2Config(withGPT2(t, t.TempDir(), gpt2V), "oasst"), "(run go run ./cmd/fetch oasst1)", true},
		{"malformed", gpt2Config(malformed, "oasst"), "chat: ReadOASST: line 1: a tree without message_tree_id", false},
		{"too few", gpt2Config(few, "oasst"), "oasst has 19 conversations, too few for a train and a val split", false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			err := run(io.Discard, tt.cfg)
			if err == nil || !strings.Contains(err.Error(), tt.wantErr) || errors.Is(err, fs.ErrNotExist) != tt.missing {
				t.Errorf("run = %v, want an error containing %q", err, tt.wantErr)
			}
		})
	}
}

// TestEncodeChat: conversations take a tokenizer with the chat tokens, and
// GPT-2's alone is refused, as chat.NewTemplate refuses it: readGPT2 adds
// them on oasst, so run never meets this error.
func TestEncodeChat(t *testing.T) {
	dir, convs := chatDir(t, 20)
	gpt2Tok, err := gpt2.LoadTokenizer(dir)
	if err != nil {
		t.Fatal(err)
	}
	c := &corpus{name: "oasst", convs: convs}
	if err := c.encode(gpt2Tok); err == nil || !strings.Contains(err.Error(), "chat: NewTemplate: the tokenizer has no special token <|user|>") {
		t.Errorf("encode with GPT-2's tokenizer = %v, want NewTemplate's error", err)
	}
}
