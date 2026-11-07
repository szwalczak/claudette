// Package tokentest writes the files of cmd/tokenize for the tests of the packages
// that read them (phase 7, tasks/07-gpt.md), as net/http/httptest serves net/http's:
// those of a text, and those of a corpus of stories (step 7 of
// tasks/08-tinystories.md).
// It is not part of testutil because the tests of tokenizer import testutil, so
// testutil cannot import tokenizer.
package tokentest

import (
	"fmt"
	"io"
	"os"
	"path/filepath"
	"testing"

	"llm/internal/cli"
	"llm/internal/dataset"
	"llm/internal/tokenizer"
)

// Files writes what cmd/tokenize -vocab v -out dir/tokens writes of text, a corpus
// "shakespeare": a tokenizer trained on the whole text and the tokens of its
// chunks, each encoded on its own. It returns the tokens as they were written.
// Each file replaces the old one by a rename, as cmd/tokenize's do, so a corpus
// loaded before reads on from its mapping (D5 of tasks/08-tinystories.md).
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
	toks := dataset.Tokens{V: v, Tokenizer: tokenizer.Hash(tok), Starts: starts, IDs: dataset.Uint16s(ids)}
	writeFiles(t, dir, "shakespeare", tok, toks)
	return toks
}

// Stories writes what cmd/tokenize -corpus name -vocab v -out dir/tokens writes
// of stories, as the corpus of stories name (D4 of tasks/08-tinystories.md): a
// tokenizer of v − 257 merges and <|endoftext|>, trained on all the stories
// where cmd/tokenize takes the train ones, and the tokens of each story with
// <|endoftext|> after it (tokenizer.EncodeStories). It returns the tokens as they
// were written. Each file replaces the old one by a rename.
func Stories(t testing.TB, dir, name string, stories []string, v int) dataset.Tokens {
	t.Helper()
	words := tokenizer.NewWords(tokenizer.SplitGPT2)
	for _, s := range stories {
		words.Add(s, 1)
	}
	tok, _, err := tokenizer.TrainBPE(words, v-257, tokenizer.EndOfText)
	if err != nil {
		t.Fatal(err)
	}
	ids, starts, err := tokenizer.EncodeStories(tok, stories)
	if err != nil {
		t.Fatal(err)
	}
	toks := dataset.Tokens{V: v, Tokenizer: tokenizer.Hash(tok), Starts: starts, IDs: ids}
	writeFiles(t, dir, name, tok, toks)
	return toks
}

// writeFiles writes tok and toks as cmd/tokenize writes the files of the corpus
// name alone into dir/tokens.
func writeFiles(t testing.TB, dir, name string, tok *tokenizer.BPE, toks dataset.Tokens) {
	t.Helper()
	base := fmt.Sprintf("%s-%d", name, toks.V)
	writeTokens(t, dir, base, name, toks)
	err := cli.ReplaceFile(filepath.Join(dir, "tokens", base+".bpe"), func(w io.Writer) error {
		_, err := tok.WriteTo(w)
		return err
	})
	if err != nil {
		t.Fatal(err)
	}
}

// WriteTokens writes toks as the token file of the tokenizer base in dir/tokens,
// of the corpus shakespeare, replacing the old one by a rename.
func WriteTokens(t testing.TB, dir, base string, toks dataset.Tokens) {
	t.Helper()
	writeTokens(t, dir, base, "shakespeare", toks)
}

// writeTokens writes toks as the token file of the tokenizer base and the
// corpus name in dir/tokens, replacing the old one by a rename.
func writeTokens(t testing.TB, dir, base, name string, toks dataset.Tokens) {
	t.Helper()
	if err := os.MkdirAll(filepath.Join(dir, "tokens"), 0o755); err != nil {
		t.Fatal(err)
	}
	err := cli.ReplaceFile(filepath.Join(dir, "tokens", base+"."+name+".tok"), func(w io.Writer) error {
		return dataset.WriteTokens(w, toks)
	})
	if err != nil {
		t.Fatal(err)
	}
}
