package recipe

import (
	"errors"
	"fmt"
	"io"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"

	"tolk/internal/bigram"
	"tolk/internal/cli"
	"tolk/internal/dataset"
	"tolk/internal/mlp"
	"tolk/internal/testutil"
	"tolk/internal/tokenizer"
	"tolk/internal/tokenizer/tokentest"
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
					!reflect.DeepEqual(c.Split, split) || !reflect.DeepEqual(c.Train, train) || !slices.Equal(c.Starts, toks.Starts) || !c.Stories {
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

// TestStoryPrompt: on a corpus of stories a prompt starts with <|endoftext|>,
// which every story of training follows (D15 of tasks/08-tinystories.md), and
// so needs no padding; the text's ids follow it.
func TestStoryPrompt(t *testing.T) {
	dir := t.TempDir()
	tokentest.Stories(t, dir, "polishstories", storyTexts(400), storiesV)
	c, err := Load(dir, smallStories("polishstories"))
	if err != nil {
		t.Fatal(err)
	}
	end, _ := c.Tok.(*tokenizer.BPE).Special(tokenizer.EndOfText)
	for _, text := range []string{"", "Ala ma kota"} {
		ids, err := c.Tok.Encode(text)
		if err != nil {
			t.Fatal(err)
		}
		want := dataset.Uint16s(append([]int{end}, ids...))
		if got, err := c.Prompt(text, 1); err != nil || !slices.Equal(got, want) {
			t.Errorf("Prompt(%q) = %v, %v; want %v", text, got, err, want)
		}
	}
}

// TestNewEval (D13 of tasks/08-tinystories.md): at Eval > 0 the val column is
// whole val stories and the train column whole stories of the train kept,
// dataset.SampleSegments's of Seed + 3 and Seed + 4, each of at least Eval
// positions, and the same for the same seed; another seed draws others. An Eval
// past a part's size takes all of it. On characters the samples are whole chunks,
// for an MLP as for a GPT. Each column is listed in ascending order, as Run and
// LossAt take it.
func TestNewEval(t *testing.T) {
	dir := t.TempDir()
	tokentest.Stories(t, dir, "polishstories", storyTexts(400), storiesV)
	stories := smallStories("polishstories")
	stories.TrainFrac = 0.5
	chars := testutil.CorpusDir(t, abText)
	for _, tt := range []struct {
		name string
		dir  string
		r    Recipe
		eval int
	}{
		{"stories", dir, stories, 100},
		{"stories, one position: one story", dir, stories, 1},
		{"stories, all of val", dir, stories, 1 << 20},
		{"chunks, a GPT", chars, smallGPT(), 1500},
		{"chunks, an MLP", chars, small(), 1500},
	} {
		t.Run(tt.name, func(t *testing.T) {
			r := tt.r
			r.Eval, r.Seed = tt.eval, 5
			c, err := Load(tt.dir, r)
			if err != nil {
				t.Fatal(err)
			}
			x := New(r, c)
			for _, col := range []struct {
				name string
				got  []int
				part dataset.Ranges
				seed uint64
			}{{"val", x.Val, c.Split.Val, 8}, {"train", x.TC.TrainSample, c.Train, 9}} {
				want := dataset.SampleSegments(col.part, c.Starts, tt.eval, col.seed).List()
				if !slices.Equal(col.got, want) || len(col.got) < min(tt.eval, col.part.Len()) {
					t.Errorf("the %s column holds %d positions, want SampleSegments's %d of seed %d", col.name, len(col.got), len(want), col.seed)
				}
				wholeSegments(t, col.name, col.got, col.part, c.Starts, len(c.IDs))
			}
			if tt.eval > c.Split.Val.Len() && !slices.Equal(x.Val, c.Split.Val.List()) {
				t.Errorf("eval %d of %d val positions: a val column of %d, want all of val", tt.eval, c.Split.Val.Len(), len(x.Val))
			}
			y := New(r, c)
			r.Seed = 6
			z := New(r, c)
			if !slices.Equal(x.Val, y.Val) || !slices.Equal(x.TC.TrainSample, y.TC.TrainSample) {
				t.Error("the same seed draws other columns")
			}
			if len(x.TC.TrainSample) < c.Train.Len() && slices.Equal(x.TC.TrainSample, z.TC.TrainSample) ||
				len(x.Val) < c.Split.Val.Len() && slices.Equal(x.Val, z.Val) {
				t.Error("another seed draws the same sample")
			}
		})
	}
}

// wholeSegments checks that pos, a column of the log, is ascending and holds
// positions of part only, and of each segment of starts, in a text of total ids,
// that it touches every position that part holds.
func wholeSegments(t *testing.T, name string, pos []int, part dataset.Ranges, starts []int, total int) {
	t.Helper()
	in := map[int]bool{}
	for _, p := range pos {
		in[p] = true
	}
	for k, p := range pos {
		if !part.Contains(p) || k > 0 && p <= pos[k-1] {
			t.Fatalf("the %s column: position %d at %d is not in its part, or out of order", name, p, k)
		}
		c, _ := slices.BinarySearch(starts, p+1)
		lo, hi := starts[c-1], total
		if c < len(starts) {
			hi = starts[c]
		}
		for q := lo; q < hi; q++ {
			if part.Contains(q) && !in[q] {
				t.Fatalf("the %s column holds position %d of segment %d, but not %d", name, p, c-1, q)
			}
		}
	}
}

// TestLoadStoriesErrors: a corpus of stories on characters, a token file of
// tinystories with fewer stories than its valid file, PolishStories too short
// for a val story (19, where 5% is none), a tokenizer without <|endoftext|>, and
// missing files are errors, which name the command that writes the files where
// it would help.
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
		{"no end of text", "polishstories", -400, storiesV,
			"polishstories-300.bpe has no <|endoftext|>, which ends every story " + fmt.Sprintf(command, "polishstories"), false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			dir := t.TempDir()
			if tt.stories > 0 {
				tokentest.Stories(t, dir, tt.corpus, storyTexts(tt.stories), tt.vocab)
			}
			if tt.stories < 0 { // the files of stories, with a tokenizer of V ids and no special token
				withoutEnd(t, dir, tt.corpus, storyTexts(-tt.stories), tt.vocab)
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

// withoutEnd writes the files of a corpus of stories as tokentest.Stories does,
// but with a tokenizer of v ids and no <|endoftext|>: its tokens are each story's,
// in a row, one segment a story.
func withoutEnd(t *testing.T, dir, name string, stories []string, v int) {
	t.Helper()
	words := tokenizer.NewWords(tokenizer.SplitGPT2)
	for _, s := range stories {
		words.Add(s, 1)
	}
	tok, _, err := tokenizer.TrainBPE(words, v-256)
	if err != nil {
		t.Fatal(err)
	}
	ids, starts, err := tokenizer.EncodeSegments(tok, stories)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(dir, "tokens"), 0o755); err != nil {
		t.Fatal(err)
	}
	base := filepath.Join(dir, "tokens", fmt.Sprintf("%s-%d", name, v))
	toks := dataset.Tokens{V: v, Tokenizer: tokenizer.Hash(tok), Starts: starts, IDs: dataset.Uint16s(ids)}
	if err := cli.WriteFile(base+".bpe", func(w io.Writer) error { _, err := tok.WriteTo(w); return err }); err != nil {
		t.Fatal(err)
	}
	if err := cli.WriteFile(base+"."+name+".tok", func(w io.Writer) error { return dataset.WriteTokens(w, toks) }); err != nil {
		t.Fatal(err)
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
