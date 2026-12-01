package main

import (
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"tolk/internal/cli"
	"tolk/internal/dataset"
	"tolk/internal/fetch"
	"tolk/internal/recipe"
	"tolk/internal/tokenizer"
)

// The tests of the corpora of stories (step 7 of tasks/08-tinystories.md).

// storiesV is the V of the tests on stories: the 256 bytes, 13 merges and
// <|endoftext|>.
const storiesV = 270

// writeTinyStories returns a data directory whose TinyStories holds the
// stories train in its train file and valid in its valid file. Each file is
// written as the real ones are, the stories on lines of their own between lines
// of <|endoftext|>, with white space that the cleaning trims.
func writeTinyStories(t *testing.T, train, valid []string) string {
	t.Helper()
	dir := t.TempDir()
	for name, part := range map[string][]string{"tinystories": train, "tinystories-valid": valid} {
		src, _ := fetch.Lookup(name)
		text := "\n" + strings.Join(part, "\n<|endoftext|>\n") + " \n"
		if err := os.WriteFile(filepath.Join(dir, src.File), []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return dir
}

// tinyStoriesDir returns a data directory of writeTinyStories whose train file
// holds the stories train, and whose valid file holds dataset.TinyStoriesValid
// stories, the number of the pinned file. It returns the stories as
// dataset.Stories reads them, the train file's and then the valid file's.
func tinyStoriesDir(t *testing.T, train []string) (dir string, stories []string) {
	t.Helper()
	valid := make([]string, dataset.TinyStoriesValid)
	for k := range valid {
		valid[k] = fmt.Sprintf("Lily saw %d dogs.\nThe end.", k)
	}
	return writeTinyStories(t, train, valid), append(slices.Clone(train), valid...)
}

// trainStories returns n stories for the train file of tinyStoriesDir.
func trainStories(n int) []string {
	stories := make([]string, n)
	for k := range stories {
		stories[k] = fmt.Sprintf("Once upon a time, Tom had %d cats. He loved them, and they loved him.", k)
	}
	return stories
}

// storiesConfig is the run of the tests on stories over the data in dir.
func storiesConfig(dir string) config {
	return config{data: dir, corpus: "tinystories", vocab: storiesV, split: tokenizer.SplitGPT2}
}

// TestRunStories: on TinyStories, the tokenizer is trained on the stories of
// the train file alone, with <|endoftext|> as its last token. The report says so,
// and its bytes per token count each story's own tokens, not the separator.
func TestRunStories(t *testing.T) {
	train := trainStories(30)
	dir, stories := tinyStoriesDir(t, train)
	got := output(t, storiesConfig(dir))

	w := tokenizer.NewWords(tokenizer.SplitGPT2)
	for _, s := range train {
		w.Add(s, 1)
	}
	b, counts, err := tokenizer.TrainBPE(w, storiesV-257, tokenizer.EndOfText)
	if err != nil {
		t.Fatal(err)
	}
	_, val, _, _ := dataset.StoryParts("tinystories", len(stories))
	bytesOf := func(part []string) int { return len(strings.Join(part, "")) }
	tokensOf := func(part []string) int {
		n := 0
		for _, s := range part {
			ids, _ := b.Encode(s)
			n += len(ids)
		}
		return n
	}
	valStories := make([]string, len(val))
	for i, k := range val {
		valStories[i] = stories[k]
	}
	want := fmt.Sprintf(`tinystories: %d bytes in %d stories: train %d bytes in 30 stories, val %d bytes in 13815 stories
tokenizer: V = 270, 13 merges and <|endoftext|>, split gpt2, %d distinct pieces
count of the last merge: %d
tinystories: %.3f bytes per token on train, %.3f on val
`, bytesOf(stories), len(stories), bytesOf(train), bytesOf(valStories), len(w.Count), counts[len(counts)-1],
		float64(bytesOf(train))/float64(tokensOf(train)), float64(bytesOf(valStories))/float64(tokensOf(valStories)))
	if got != want {
		t.Errorf("the report:\n%s\nwant:\n%s", got, want)
	}
}

// TestStoriesEndToEnd: a tiny corpus of stories through cmd/tokenize -out and
// recipe.Load. The token file holds each story and its <|endoftext|>, the corpus
// is that file split by its stories, val decodes to the val stories, and a GPT
// trains on it.
func TestStoriesEndToEnd(t *testing.T) {
	train := trainStories(40)
	dir, stories := tinyStoriesDir(t, train)
	cfg := storiesConfig(dir)
	cfg.out = filepath.Join(dir, "tokens")
	got := output(t, cfg)

	b := readBPE(t, filepath.Join(cfg.out, "tinystories-270.bpe"))
	ids, starts, err := tokenizer.EncodeStories(b, stories)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(cfg.out, "tinystories-270.tinystories.tok")
	if line := fmt.Sprintf("%s: %d tokens in %d segments\n", path, len(ids), len(stories)); !strings.Contains(got, line) {
		t.Errorf("output lacks %q:\n%s", line, got)
	}

	r := recipe.Phase7()
	r.Corpus, r.Vocab, r.Dropout, r.Context, r.Emb, r.Heads, r.Layers = "tinystories", storiesV, 0, 16, 8, 2, 1
	r.Batch, r.Steps, r.Warmup, r.Every, r.Eval = 4, 4, 1, 2, 2000
	c, err := recipe.Load(dir, r)
	if err != nil {
		t.Fatal(err)
	}
	bytes := len(tokenizer.EndOfText) * len(stories)
	for _, s := range stories {
		bytes += len(s)
	}
	trainEnd := starts[len(train)] // the first token of the valid file
	if !slices.Equal(c.IDs, ids) || c.Bytes != bytes || c.Tok.Size() != storiesV ||
		!slices.Equal(c.Split.Train.Runs(), []dataset.Range{{Lo: recipe.FirstTarget, Hi: trainEnd}}) ||
		c.Split.Val.Len()+c.Split.Test.Len() != len(ids)-trainEnd {
		t.Errorf("Load: %d ids, %d bytes, V = %d, train %v; want the %d ids of EncodeStories, %d bytes, train [%d, %d)",
			len(c.IDs), c.Bytes, c.Tok.Size(), c.Split.Train.Runs(), len(ids), bytes, recipe.FirstTarget, trainEnd)
	}
	_, val, _, _ := dataset.StoryParts("tinystories", len(stories))
	var want strings.Builder
	for _, k := range val {
		want.WriteString(stories[k] + tokenizer.EndOfText)
	}
	if text, err := c.Tok.Decode(dataset.Ints(idsAt(c.IDs, c.Split.Val))); err != nil || text != want.String() {
		t.Errorf("val decodes to %d bytes (%v), want the %d of its stories, each with %s", len(text), err, want.Len(), tokenizer.EndOfText)
	}

	x := recipe.New(r, c)
	log := x.TrainAndReport(cli.NewPrinter(io.Discard), c)
	if len(log) != 3 || !(log[2].Val < log[0].Val) || math.IsNaN(log[2].Train) {
		t.Errorf("a GPT on the stories logs %+v, want 3 points with val falling", log)
	}
}

// idsAt returns the ids at the positions pos.
func idsAt(ids []uint16, pos dataset.Ranges) []uint16 {
	var out []uint16
	for _, p := range pos.List() {
		out = append(out, ids[p])
	}
	return out
}

// TestRunStoriesErrors: flags that do not suit stories, and corpora of stories
// that are missing or too small, are errors.
func TestRunStoriesErrors(t *testing.T) {
	dir, _ := tinyStoriesDir(t, trainStories(30))
	story := func(n int) []string { return slices.Repeat([]string{"Story"}, n) } // n stories of one word
	tests := []struct {
		name    string
		dir     string
		change  func(*config)
		wantErr string
	}{
		{"texts and stories", dir, func(c *config) { c.corpus = "shakespeare,tinystories" }, `corpus "shakespeare,tinystories" mixes texts and stories`},
		{"stories and texts", dir, func(c *config) { c.corpus = "tinystories,shakespeare" }, `corpus "tinystories,shakespeare" mixes texts and stories`},
		{"no room for <|endoftext|>", dir, func(c *config) { c.vocab = 256 }, "vocab = 256, want at least the 256 bytes and <|endoftext|>"},
		{"<|endoftext|> and no merge", dir, func(c *config) { c.vocab = 257 }, ""},
		{"more ids than a uint16 holds", dir, func(c *config) { c.vocab = 65537 }, "vocab = 65537, but an id is a uint16, which holds at most 65536"},
		{"a story as one piece", dir, func(c *config) { c.split = tokenizer.SplitNone }, "split none on stories"},
		{"a corpus twice", dir, func(c *config) { c.corpus = "tinystories,tinystories" }, "names a corpus twice"},
		{"not fetched", t.TempDir(), func(*config) {}, "run go run ./cmd/fetch tinystories"},
		{"Polish not fetched", dir, func(c *config) { c.corpus = "tinystories,polishstories" }, "run go run ./cmd/fetch polishstories"},
		{"a valid file of another size", "", func(c *config) { c.data = writeTinyStories(t, story(2), story(dataset.TinyStoriesValid-1)) }, "the valid file holds 27629 stories"},
		{"no train story", "", func(c *config) { c.data = writeTinyStories(t, nil, story(dataset.TinyStoriesValid)) }, "tinystories has 27630 stories, too few for a train and a val split"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg := storiesConfig(tt.dir)
			tt.change(&cfg)
			err := run(io.Discard, cfg)
			if tt.wantErr == "" {
				if err != nil {
					t.Errorf("run = %v, want no error", err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
				t.Errorf("run = %v, want an error containing %q", err, tt.wantErr)
			}
		})
	}
}

// TestWeights: the weight of each corpus, and the error where the weighted
// train bytes would pass int64, at its edge: two corpora of 2³¹ − 1 bytes
// balance, two of 2³¹ do not, as 2·2³¹·2³¹ = 2⁶³. Two corpora of 2³² overflow
// the product itself, and without balance it is the plain sum that must fit,
// over all the corpora.
func TestWeights(t *testing.T) {
	const edge = 1<<31 - 1
	for _, tt := range []struct {
		name    string
		train   []int
		balance bool
		want    []int64
	}{
		{"one corpus", []int{5}, false, []int64{1}},
		{"two, plain", []int{2, 3}, false, []int64{1, 1}},
		{"two, balanced", []int{2, 3}, true, []int64{3, 2}},
		{"TinyStories and PolishStories, balanced", []int{2_185_895_233, 52_000_000}, true, []int64{52_000_000, 2_185_895_233}},
		{"the largest that balance", []int{edge, edge}, true, []int64{edge, edge}},
		{"the largest sum, plain", []int{math.MaxInt64 - 1, 1}, false, []int64{1, 1}},
		{"2³¹ each, balanced", []int{edge + 1, edge + 1}, true, nil},
		{"2³² each, balanced", []int{1 << 32, 1 << 32}, true, nil},
		{"past the largest sum, plain", []int{math.MaxInt64, 1}, false, nil},
		{"three, plain, past the sum only with the third", []int{math.MaxInt64 / 2, math.MaxInt64 / 2, 2}, false, nil},
	} {
		w, err := weights(tt.train, tt.balance)
		if tt.want == nil {
			if err == nil || !strings.Contains(err.Error(), "sum past int64's 9223372036854775807") || w != nil {
				t.Errorf("%s: weights = %v, err %v; want an error", tt.name, w, err)
			}
			continue
		}
		if err != nil || !slices.Equal(w, tt.want) {
			t.Errorf("%s: weights = %v, err %v; want %v", tt.name, w, err, tt.want)
		}
	}
}

// TestTokensOf: the tokens of each segment alone, the last one included, are
// Encode's, without the <|endoftext|> of a story, and those of a part are their
// sum, for chunks and for stories. The report prints bytes per token to three
// decimals, where a token more or less in a large part would not show.
func TestTokensOf(t *testing.T) {
	segs := []string{"Ala ma kota.", "Kot ma Alę.", "Pies."}
	w := tokenizer.NewWords(tokenizer.SplitGPT2)
	for _, s := range segs {
		w.Add(s, 1)
	}
	b, _, err := tokenizer.TrainBPE(w, 5, tokenizer.EndOfText)
	if err != nil {
		t.Fatal(err)
	}
	for _, stories := range []bool{false, true} {
		c := &corpus{stories: stories, segs: segs}
		if err := c.encode(b); err != nil {
			t.Fatal(err)
		}
		all := 0
		for k, s := range segs {
			ids, _ := b.Encode(s)
			if got := c.tokensOf([]int{k}); got != len(ids) {
				t.Errorf("stories %v: segment %d has %d tokens, want Encode's %d", stories, k, got, len(ids))
			}
			all += len(ids)
		}
		if got := c.tokensOf([]int{0, 1, 2}); got != all {
			t.Errorf("stories %v: all the segments have %d tokens, want %d", stories, got, all)
		}
	}
}
