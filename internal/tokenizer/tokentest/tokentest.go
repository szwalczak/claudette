// Package tokentest writes the files of cmd/tokenize for the tests of the packages
// that read them (phase 7, tasks/07-gpt.md), as net/http/httptest serves net/http's:
// those of a text, and those of a corpus of stories (step 7 of
// tasks/08-tinystories.md). Since step 9 of tasks/10-gpt2.md they may be in
// the tokens of a tokenizer that the test gives, as cmd/tokenize -gpt2 writes
// GPT-2's (Encoded); since step 7 of tasks/12-finetune.md, in segments that
// the test has encoded, as cmd/tokenize -corpus oasst -gpt2 writes
// conversations in the chat template (Segments).
// It is not part of testutil because the tests of tokenizer import testutil, so
// testutil cannot import tokenizer.
package tokentest

import (
	"io"
	"os"
	"path/filepath"
	"strconv"
	"testing"

	"tolk/internal/cli"
	"tolk/internal/dataset"
	"tolk/internal/tokenizer"
)

// Files writes what cmd/tokenize -vocab v -out dir/tokens writes of text, a corpus
// "shakespeare": a tokenizer trained on the whole text and the tokens of its
// chunks, each encoded on its own (Encoded). It returns the tokens as they were
// written. Each file replaces the old one by a rename, as cmd/tokenize's do, so
// a corpus loaded before reads on from its mapping (D5 of
// tasks/08-tinystories.md).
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
	return Encoded(t, dir, "shakespeare", strconv.Itoa(v), tok, segs)
}

// Stories writes what cmd/tokenize -corpus name -vocab v -out dir/tokens writes
// of stories, as the corpus of stories name (D4 of tasks/08-tinystories.md): a
// tokenizer of v − 257 merges and <|endoftext|>, trained on all the stories
// where cmd/tokenize takes the train ones, and the tokens of each story with
// <|endoftext|> after it (Encoded). It returns the tokens as they were written.
// Each file replaces the old one by a rename.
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
	return Encoded(t, dir, name, strconv.Itoa(v), tok, stories)
}

// Encoded writes what cmd/tokenize -corpus corpus -out dir/tokens writes with
// the tokenizer tok, named label: the tokenizer as <corpus>-<label>.bpe, and the
// tokens of segs, each encoded on its own, as <corpus>-<label>.<corpus>.tok.
// That is what cmd/tokenize -gpt2 writes with GPT-2's tokenizer, which it reads
// rather than trains, under the label "gpt2" (D11 of tasks/10-gpt2.md). On a
// corpus of stories each segment is a story, which <|endoftext|> follows
// (tokenizer.EncodeStories); on a text each is a chunk (dataset.Segments). It
// returns the tokens as they were written, of V = tok.Size(). Each file replaces
// the old one by a rename.
func Encoded(t testing.TB, dir, corpus, label string, tok *tokenizer.BPE, segs []string) dataset.Tokens {
	t.Helper()
	var ids []uint16
	var starts []int
	if dataset.IsStoryCorpus(corpus) {
		var err error
		if ids, starts, err = tokenizer.EncodeStories(tok, segs); err != nil {
			t.Fatal(err)
		}
	} else {
		all, at, err := tokenizer.EncodeSegments(tok, segs)
		if err != nil {
			t.Fatal(err)
		}
		ids, starts = dataset.Uint16s(all), at
	}
	return write(t, dir, corpus, label, tok, ids, starts)
}

// Segments writes what cmd/tokenize -corpus corpus -out dir/tokens writes with
// the tokenizer tok, named label, of segments that the test has encoded: the
// tokenizer as <corpus>-<label>.bpe, and the segments' ids in a row, each
// segment starting a new one, as <corpus>-<label>.<corpus>.tok. That is what
// cmd/tokenize -corpus oasst -gpt2 writes of conversations, each in the chat
// template, under the label "gpt2-chat" (step 3 of tasks/12-finetune.md);
// tokentest cannot encode them itself, since the template's package imports
// what imports tokentest in tests. It returns the tokens as they were
// written, of V = tok.Size(). Each file replaces the old one by a rename.
func Segments(t testing.TB, dir, corpus, label string, tok *tokenizer.BPE, segs [][]uint16) dataset.Tokens {
	t.Helper()
	var ids []uint16
	var starts []int
	for _, seg := range segs {
		starts = append(starts, len(ids))
		ids = append(ids, seg...)
	}
	return write(t, dir, corpus, label, tok, ids, starts)
}

// write writes tok as <corpus>-<label>.bpe in dir/tokens, and ids, cut into
// segments at starts, as its token file <corpus>-<label>.<corpus>.tok, each
// replacing the old one by a rename; it returns the tokens written.
func write(t testing.TB, dir, corpus, label string, tok *tokenizer.BPE, ids []uint16, starts []int) dataset.Tokens {
	t.Helper()
	toks := dataset.Tokens{V: tok.Size(), Tokenizer: tokenizer.Hash(tok), Starts: starts, IDs: ids}
	base := corpus + "-" + label
	writeTokens(t, dir, base, corpus, toks)
	err := cli.ReplaceFile(filepath.Join(dir, "tokens", base+".bpe"), func(w io.Writer) error {
		_, err := tok.WriteTo(w)
		return err
	})
	if err != nil {
		t.Fatal(err)
	}
	return toks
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
