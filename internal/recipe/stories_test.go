package recipe

import (
	"errors"
	"fmt"
	"io/fs"
	"math"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"

	"llm/internal/bigram"
	"llm/internal/dataset"
	"llm/internal/mlp"
	"llm/internal/testutil"
	"llm/internal/tokenizer"
	"llm/internal/tokenizer/tokentest"
)

// storiesV is the V of the tokenizer of the tests on stories: the 256 bytes,
// 43 merges and <|endoftext|>.
const storiesV = 300

// storyTexts returns n short stories, distinct and trimmed, as dataset.Stories
// returns them.
func storyTexts(n int) []string {
	stories := make([]string, n)
	for k := range stories {
		stories[k] = fmt.Sprintf("Story %d. Ala ma kota, a kot ma Alę. 🌸", k)
	}
	return stories
}

// smallStories is smallTokens on the corpus of stories name at V = storiesV.
func smallStories(name string) Recipe {
	r := smallTokens()
	r.Corpus, r.Vocab = name, storiesV
	return r
}

// TestLoadStories: a corpus of stories on tokens is its token file, split by
// dataset.StorySplit from FirstTarget, with the train stories that KeepSegments
// keeps. Its bytes are those of its stories and of one <|endoftext|> each, val
// decodes to its stories, each followed by <|endoftext|>, and the baseline is
// bigram.Baseline of the lists.
func TestLoadStories(t *testing.T) {
	for _, tt := range []struct {
		name string
		n    int
	}{{"polishstories", 400}, {"tinystories", dataset.TinyStoriesValid + 300}} {
		t.Run(tt.name, func(t *testing.T) {
			dir := t.TempDir()
			stories := storyTexts(tt.n)
			toks := tokentest.Stories(t, dir, tt.name, stories, storiesV)
			split, err := dataset.StorySplit(tt.name, toks.Starts, len(toks.IDs))
			if err != nil {
				t.Fatal(err)
			}
			split = split.From(mlp.MaxContext)
			bytes := len(tokenizer.EndOfText) * tt.n
			for _, s := range stories {
				bytes += len(s)
			}
			_, val, _, _ := dataset.StoryParts(tt.name, tt.n)
			var want strings.Builder
			for _, k := range val {
				want.WriteString(stories[k] + tokenizer.EndOfText)
			}
			for _, frac := range []float64{1, 0.5} {
				r := smallStories(tt.name)
				r.TrainFrac = frac
				c, err := Load(dir, r)
				if err != nil {
					t.Fatal(err)
				}
				train := dataset.KeepSegments(split.Train, toks.Starts, frac, dataset.SplitSeed)
				if c.Name != tt.name || c.Unit != "token" || c.Bytes != bytes || c.Tok.Size() != storiesV || !slices.Equal(c.IDs, toks.IDs) ||
					!reflect.DeepEqual(c.Split, split) || !reflect.DeepEqual(c.Train, train) {
					t.Errorf("train-frac %v: Load = %q, %q, %d bytes, V = %d, %d ids, %d train positions; want %d bytes, the file's ids and StorySplit",
						frac, c.Name, c.Unit, c.Bytes, c.Tok.Size(), len(c.IDs), c.Train.Len(), bytes)
				}
				if got := textAt(t, c, c.Split.Val); got != want.String() {
					t.Errorf("val decodes to %d bytes, want the %d of its %d stories, each with %s", len(got), want.Len(), len(val), tokenizer.EndOfText)
				}
				loss, alpha := c.Baseline()
				wantLoss, wantAlpha := bigram.Baseline(dataset.Ints(c.IDs), c.Train.List(), c.Split.Val.List(), storiesV)
				if math.Float64bits(loss) != math.Float64bits(wantLoss) || alpha != wantAlpha {
					t.Errorf("train-frac %v: Baseline = %v at α %v, want bigram.Baseline's %v at α %v", frac, loss, alpha, wantLoss, wantAlpha)
				}
			}
		})
	}
}

// TestLoadStoriesErrors: a corpus of stories on characters, a token file of
// tinystories with fewer stories than its valid file, PolishStories too short
// for a val story (19, where 5% is none), and missing files are errors, which name the command that
// writes the files where it would help.
func TestLoadStoriesErrors(t *testing.T) {
	const command = "(run go run ./cmd/tokenize -corpus %s -vocab 300 -out data/tokens)"
	for _, tt := range []struct {
		name    string
		corpus  string
		stories int // 0: no files
		vocab   int
		want    string
		missing bool // errors.Is(err, fs.ErrNotExist)
	}{
		{"characters", "tinystories", 0, 0, "tinystories is a corpus of stories, which a model reads as tokens: want vocab > 0", false},
		{"too few stories", "tinystories", 100, storiesV,
			"the tokens of tinystories-300: dataset: 100 stories of tinystories, want at least the 27630 of its valid file " + fmt.Sprintf(command, "tinystories"), false},
		{"no val story", "polishstories", 19, 270, "too few for a val split: D4 of tasks/08-tinystories.md puts 5% of its stories there", false},
		{"no files", "polishstories", 0, storiesV, fmt.Sprintf(command, "polishstories"), true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			dir := t.TempDir()
			if tt.stories > 0 {
				tokentest.Stories(t, dir, tt.corpus, storyTexts(tt.stories), tt.vocab)
			}
			r := smallStories(tt.corpus)
			r.Vocab = tt.vocab
			_, err := Load(dir, r)
			if err == nil || !strings.Contains(err.Error(), tt.want) || errors.Is(err, fs.ErrNotExist) != tt.missing {
				t.Errorf("Load = %v, want an error containing %q", err, tt.want)
			}
		})
	}
}

// TestStoryBaselines is the line that every model of the stories has to beat
// (step 7 of tasks/08-tinystories.md): the counted bigram on each corpus's
// tokens at V = 4096, from the files of cmd/tokenize, counted on all of train and
// scored on all of val at the α of the grid that suits val best, in nats per
// token and in bits per byte of val, an <|endoftext|> counted as its 13 bytes
// (D4). It also checks the corpus that Load makes of each file: its tokens, its
// stories and the parts of D4. Skipped if cmd/tokenize has not written the files.
func TestStoryBaselines(t *testing.T) {
	testutil.Experiment(t)
	for _, tt := range []struct {
		corpus           string
		ids, train, val  int
		nats, alpha, bpb float64
	}{
		{"tinystories", 558032351, 552454762, 2788984, 3.5151, 0.03, 1.2605},
		{"polishstories", 13974769, 12579466, 695677, 4.1900, 0.03, 1.4537},
	} {
		t.Run(tt.corpus, func(t *testing.T) {
			r := Phase7()
			r.Corpus, r.Vocab, r.Context, r.Dropout = tt.corpus, 4096, 256, 0
			start := time.Now()
			c, err := Load(testutil.DataDir, r)
			if errors.Is(err, fs.ErrNotExist) {
				t.Skip(err)
			}
			if err != nil {
				t.Fatal(err)
			}
			loaded := time.Since(start)
			start = time.Now()
			nats, alpha := c.Baseline()
			counted := time.Since(start)
			val := c.Split.Val.List()
			perNat := c.BitsPerNat(val)
			t.Logf("%s: %d tokens, %d bytes; train %d positions, val %d positions of %.0f bytes; loaded in %v, the bigram counted and scored in %v",
				tt.corpus, len(c.IDs), c.Bytes, c.Train.Len(), len(val), float64(len(val))/(math.Ln2*perNat), loaded.Round(time.Millisecond), counted.Round(time.Millisecond))
			t.Logf("%s: the counted bigram, α %v: %.4f nats per token = %.4f bits per byte on val, at %.4f bits per byte per nat",
				tt.corpus, alpha, nats, nats*perNat, perNat)
			if len(c.IDs) != tt.ids || c.Train.Len() != tt.train || len(val) != tt.val || c.Split.Train.Len() != tt.train {
				t.Errorf("%d tokens, train %d positions, val %d; want %d, %d and %d", len(c.IDs), c.Train.Len(), len(val), tt.ids, tt.train, tt.val)
			}
			if !(math.Abs(nats-tt.nats) <= 5e-5) || alpha != tt.alpha || !(math.Abs(nats*perNat-tt.bpb) <= 5e-5) {
				t.Errorf("the bigram: %.4f nats per token at α %v, %.4f bits per byte; want %.4f at %v, %.4f", nats, alpha, nats*perNat, tt.nats, tt.alpha, tt.bpb)
			}
		})
	}
}
