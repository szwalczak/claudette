package tokentest_test

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"llm/internal/dataset"
	"llm/internal/tokenizer"
	"llm/internal/tokenizer/tokentest"
)

// TestFiles: what Files writes reads back, as recipe.Load reads it: the tokenizer of
// its name, whose hash and V the token file holds, and tokens that are the text's,
// by segments of dataset.Chunk bytes or fewer.
func TestFiles(t *testing.T) {
	const v = 258
	text := strings.Repeat("ąb\n", 800)
	dir := t.TempDir()
	want := tokentest.Files(t, dir, text, v)

	f, err := os.Open(filepath.Join(dir, "tokens", "shakespeare-258.bpe"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	tok, err := tokenizer.ReadBPE(f)
	if err != nil {
		t.Fatal(err)
	}
	g, err := os.Open(filepath.Join(dir, "tokens", "shakespeare-258.shakespeare.tok"))
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	got, err := dataset.ReadTokens(g)
	if err != nil {
		t.Fatal(err)
	}
	if got.V != v || tok.Size() != v || got.Tokenizer != tokenizer.Hash(tok) ||
		!slices.Equal(got.IDs, want.IDs) || !slices.Equal(got.Starts, want.Starts) {
		t.Errorf("read back V = %d, tokenizer of %d, tokens %d in %d segments; want the %d of %d written",
			got.V, tok.Size(), len(got.IDs), len(got.Starts), len(want.IDs), len(want.Starts))
	}
	if decoded, err := tok.Decode(dataset.Ints(got.IDs)); err != nil || decoded != text {
		t.Errorf("the tokens decode to %d bytes (%v), want the text's %d", len(decoded), err, len(text))
	}
	if n := len(dataset.Segments(text, dataset.Chunk)); len(got.Starts) != n {
		t.Errorf("%d segments, want the text's %d chunks", len(got.Starts), n)
	}
}
