package tokentest_test

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"tolk/internal/dataset"
	"tolk/internal/tokenizer"
	"tolk/internal/tokenizer/tokentest"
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

// TestStories: what Stories writes reads back as the files of the corpus of
// stories name: a tokenizer of V ids whose last is <|endoftext|>, and one segment
// per story that decodes to the story followed by that token.
func TestStories(t *testing.T) {
	const v = 270
	stories := []string{"Ala ma kota.", "Kot ma Alę. 🌸", "Ala ma kota i psa."}
	dir := t.TempDir()
	want := tokentest.Stories(t, dir, "polishstories", stories, v)

	f, err := os.Open(filepath.Join(dir, "tokens", "polishstories-270.bpe"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	tok, err := tokenizer.ReadBPE(f)
	if err != nil {
		t.Fatal(err)
	}
	g, err := os.Open(filepath.Join(dir, "tokens", "polishstories-270.polishstories.tok"))
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	got, err := dataset.ReadTokens(g)
	if err != nil {
		t.Fatal(err)
	}
	if end, ok := tok.Special(tokenizer.EndOfText); !ok || end != v-1 || tok.Size() != v || got.V != v || got.Tokenizer != tokenizer.Hash(tok) ||
		!slices.Equal(got.IDs, want.IDs) || !slices.Equal(got.Starts, want.Starts) || len(got.Starts) != len(stories) {
		t.Fatalf("read back V = %d, a tokenizer of %d with %s at %d, %d tokens in %d segments; want the %d of %d written",
			got.V, tok.Size(), tokenizer.EndOfText, end, len(got.IDs), len(got.Starts), len(want.IDs), len(want.Starts))
	}
	for k, s := range stories {
		r := dataset.SegmentSpan(got.Starts, len(got.IDs), k)
		if text, err := tok.Decode(dataset.Ints(got.IDs[r.Lo:r.Hi])); err != nil || text != s+tokenizer.EndOfText {
			t.Errorf("segment %d decodes to %q (%v), want %q and %s", k, text, err, s, tokenizer.EndOfText)
		}
	}
}

// TestSegments: what Segments writes reads back as the files of the corpus and
// label given: the test's tokenizer, and one segment for each of the test's,
// with its ids, an empty one among them.
func TestSegments(t *testing.T) {
	words := tokenizer.NewWords(tokenizer.SplitGPT2)
	words.Add("ab ab ab", 1)
	tok, _, err := tokenizer.TrainBPE(words, 2, tokenizer.EndOfText)
	if err != nil {
		t.Fatal(err)
	}
	segs := [][]uint16{{258, 97, 256}, {}, {258, 257, 98}}
	dir := t.TempDir()
	want := tokentest.Segments(t, dir, "oasst", "gpt2-chat", tok, segs)
	f, err := os.Open(filepath.Join(dir, "tokens", "oasst-gpt2-chat.bpe"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	read, err := tokenizer.ReadBPE(f)
	if err != nil {
		t.Fatal(err)
	}
	g, err := os.Open(filepath.Join(dir, "tokens", "oasst-gpt2-chat.oasst.tok"))
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	got, err := dataset.ReadTokens(g)
	if err != nil {
		t.Fatal(err)
	}
	if got.V != tok.Size() || got.Tokenizer != tokenizer.Hash(tok) || tokenizer.Hash(read) != got.Tokenizer ||
		!slices.Equal(got.IDs, slices.Concat(segs...)) || !slices.Equal(got.Starts, []int{0, 3, 3}) || !slices.Equal(want.IDs, got.IDs) {
		t.Errorf("read back V = %d, ids %v at %v; want V = %d, %v at [0 3 3], and the tokenizer written", got.V, got.IDs, got.Starts, tok.Size(), slices.Concat(segs...))
	}
}
