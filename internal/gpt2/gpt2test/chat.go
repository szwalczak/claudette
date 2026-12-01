package gpt2test

import (
	"bytes"
	"fmt"
	"strings"
	"testing"

	"tolk/internal/chat"
	"tolk/internal/gpt"
	"tolk/internal/tensor"
	"tolk/internal/tokenizer"
	"tolk/internal/tokenizer/tokentest"
)

// ChatFiles writes into a new directory of t GPT-2's files of m (Of), and
// beside them a chat corpus of convs as cmd/tokenize -corpus corpus -gpt2
// writes one (step 3 of tasks/12-finetune.md): the tokenizer of those files
// with the chat template's tokens (tokenizer.GPT2Chat), named label, and each
// conversation in the template (chat.Template.Encode), a segment of its own
// (tokentest.Segments). It returns the directory and the template. It is the
// start of the tests of a fine-tune of m, which load GPT-2 and the corpus from
// the one directory, as a fine-tune of GPT-2 reads both from data/.
func ChatFiles(t testing.TB, m *gpt.Model, corpus, label string, convs []chat.Conversation) (string, *chat.Template) {
	t.Helper()
	f := Of(m)
	dir := f.Write(t)
	base, err := tokenizer.ReadGPT2(bytes.NewReader(f.Vocab), bytes.NewReader(f.Merges))
	if err != nil {
		t.Fatal(err)
	}
	tok := tokenizer.GPT2Chat(base)
	tmpl, err := chat.NewTemplate(tok)
	if err != nil {
		t.Fatal(err)
	}
	segs := make([][]uint16, len(convs))
	for k, c := range convs {
		segs[k] = tmpl.Encode(c)
	}
	tokentest.Segments(t, dir, corpus, label, tok, segs)
	return dir, tmpl
}

// Conversations returns n conversations for the tests of a fine-tune, of words
// that the tokenizer of TokenizerFiles cuts into a few ids each: conversation k
// has 1 + k%most exchanges, a user's turn and a reply, each turn one to three
// of the words "aa", "ab", "aaab", "b", "ba", "aaaa", "bab" and "c", drawn by a
// generator of the seed 5.
//
// Panics unless most ≥ 1.
func Conversations(n, most int) []chat.Conversation {
	if most < 1 {
		panic(fmt.Sprintf("gpt2test: Conversations: at most %d exchanges, want 1 or more", most))
	}
	words := []string{"aa", "ab", "aaab", "b", "ba", "aaaa", "bab", "c"}
	rng := tensor.NewRNG(5)
	text := func() string {
		var ws []string
		for range 1 + rng.IntN(3) {
			ws = append(ws, words[rng.IntN(len(words))])
		}
		return strings.Join(ws, " ")
	}
	convs := make([]chat.Conversation, n)
	for k := range convs {
		for range 1 + k%most {
			convs[k] = append(convs[k], chat.Turn{Role: chat.User, Text: text()}, chat.Turn{Role: chat.Assistant, Text: text()})
		}
	}
	return convs
}
