// Package tokentest writes the files of cmd/tokenize for the tests of the packages
// that read them (phase 7, tasks/07-gpt.md), as net/http/httptest serves net/http's.
// It is not part of testutil because the tests of tokenizer import testutil, so
// testutil cannot import tokenizer.
package tokentest

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"llm/internal/dataset"
	"llm/internal/tokenizer"
)

// Files writes what cmd/tokenize -vocab v -out dir/tokens writes of text, a corpus
// "shakespeare": a tokenizer trained on the whole text and the tokens of its
// chunks, each encoded on its own. It returns the tokens as they were written.
func Files(t testing.TB, dir, text string, v int) dataset.Tokens {
	t.Helper()
	segs := dataset.Segments(text, dataset.Chunk)
	words := tokenizer.NewWords(tokenizer.SplitGPT2)
	for _, seg := range segs {
		words.Add(seg, 1)
	}
	tok, _, err := tokenizer.TrainBPE(words, v-256)
	if err != nil {
		t.Fatal(err)
	}
	ids, starts, err := tokenizer.EncodeSegments(tok, segs)
	if err != nil {
		t.Fatal(err)
	}
	toks := dataset.Tokens{V: v, Tokenizer: tokenizer.Hash(tok), Starts: starts, IDs: ids}
	WriteTokens(t, dir, fmt.Sprintf("shakespeare-%d", v), toks)
	var bpe strings.Builder
	if _, err := tok.WriteTo(&bpe); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "tokens", fmt.Sprintf("shakespeare-%d.bpe", v)), []byte(bpe.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	return toks
}

// WriteTokens writes toks as the token file of the tokenizer base in dir/tokens.
func WriteTokens(t testing.TB, dir, base string, toks dataset.Tokens) {
	t.Helper()
	if err := os.MkdirAll(filepath.Join(dir, "tokens"), 0o755); err != nil {
		t.Fatal(err)
	}
	var b strings.Builder
	if err := dataset.WriteTokens(&b, toks); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "tokens", base+".shakespeare.tok"), []byte(b.String()), 0o644); err != nil {
		t.Fatal(err)
	}
}
