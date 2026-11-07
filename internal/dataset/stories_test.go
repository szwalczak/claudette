package dataset_test

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"
	"unicode"
	"unicode/utf8"

	"llm/internal/dataset"
	"llm/internal/fetch"
	"llm/internal/tensor"
	"llm/internal/testutil"
)

// storyDir returns a new data directory with the files of the fetch sources
// in files, by name.
func storyDir(t *testing.T, files map[string]string) string {
	t.Helper()
	dir := t.TempDir()
	for name, text := range files {
		src, _ := fetch.Lookup(name)
		if err := os.WriteFile(filepath.Join(dir, src.File), []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return dir
}

// TestStoriesTiny: the files of TinyStories are cut at their separators, the
// pieces trimmed and the empty ones dropped, the train file's stories before
// the valid file's.
func TestStoriesTiny(t *testing.T) {
	dir := storyDir(t, map[string]string{
		"tinystories":       "\nOnce upon a time.  \n<|endoftext|>\nBen ran.\n\nHe fell.\n<|endoftext|>\n\n<|endoftext|>\nShe said, \"Yo",
		"tinystories-valid": "u don't have to\n<|endoftext|>\n\u200bLily \u0093smiled\u0094.\u00a0",
	})
	got, err := dataset.Stories(dir, "tinystories")
	want := []string{"Once upon a time.", "Ben ran.\n\nHe fell.", "She said, \"Yo", "u don't have to", "\u200bLily \u0093smiled\u0094."}
	if err != nil || !slices.Equal(got, want) {
		t.Errorf("%q, err %v; want %q", got, err, want)
	}
}

// TestCleanPolishStories: every story trimmed of white space, a line separator
// at an end included, and the empty ones and every later copy dropped, in
// order; nothing inside a story changes.
func TestCleanPolishStories(t *testing.T) {
	raw := []string{"Ala ma kota. 🐱", " Kot ma Alę.\n", "", "\u2028Zażółć\u200b\u0083\u2028gęślą", "Ala ma kota. 🐱", " \n\u00a0", "Kot ma Alę.", "Koniec."}
	want := []string{"Ala ma kota. 🐱", "Kot ma Alę.", "Zażółć\u200b\u0083\u2028gęślą", "Koniec."}
	if got := dataset.CleanPolishStories(raw); !slices.Equal(got, want) {
		t.Errorf("%q, want %q", got, want)
	}
}

// TestStoriesErrors: an unknown corpus, a file that is missing, a story that
// is not valid UTF-8, a file that is not Parquet, and a data directory that is
// a file.
func TestStoriesErrors(t *testing.T) {
	tests := []struct {
		name, corpus string
		files        map[string]string
		want         string
		notExist     bool
	}{
		{name: "unknown corpus", corpus: "shakespeare", want: `dataset: "shakespeare" is not a corpus of stories: want one of [polishstories tinystories]`},
		{name: "no train file", corpus: "tinystories", want: "run go run ./cmd/fetch tinystories)", notExist: true},
		{name: "no valid file", corpus: "tinystories", files: map[string]string{"tinystories": "a"}, want: "run go run ./cmd/fetch tinystories-valid)", notExist: true},
		{name: "no Parquet file", corpus: "polishstories", want: "run go run ./cmd/fetch polishstories)", notExist: true},
		{name: "invalid UTF-8", corpus: "tinystories", files: map[string]string{"tinystories": "a<|endoftext|>b\xffc", "tinystories-valid": "d"}, want: `dataset: tinystories: story 1 is not valid UTF-8: "b\xffc"`},
		{name: "not Parquet", corpus: "polishstories", files: map[string]string{"polishstories": "Dawno, dawno temu…"}, want: "dataset: polishstories: parquet: not a Parquet file"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := dataset.Stories(storyDir(t, tt.files), tt.corpus)
			if err == nil || !strings.Contains(err.Error(), tt.want) || errors.Is(err, fs.ErrNotExist) != tt.notExist {
				t.Errorf("%q, err %v; want an error with %q, fs.ErrNotExist %v", got, err, tt.want, tt.notExist)
			}
		})
	}
	notDir := filepath.Join(t.TempDir(), "a file") // a data directory that is a file
	if err := os.WriteFile(notDir, nil, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := dataset.Stories(notDir, "polishstories"); err == nil || errors.Is(err, fs.ErrNotExist) || strings.Contains(err.Error(), "cmd/fetch") {
		t.Errorf("a data directory that is a file: err %v; want one that is not fs.ErrNotExist, with no command to fetch", err)
	}
	if got := dataset.StoryCorpora(); !slices.Equal(got, []string{"polishstories", "tinystories"}) {
		t.Errorf("StoryCorpora() = %q", got)
	}
}

// storyStarts returns the starts of k stories of 1 to 5 tokens, and their
// total.
func storyStarts(k int, seed uint64) (starts []int, total int) {
	rng := tensor.NewRNG(seed)
	starts = make([]int, k)
	for c := range starts {
		starts[c] = total
		total += 1 + rng.IntN(5)
	}
	return starts, total
}

// storyParts returns the part of each story of a split (0 train, 1 val, 2
// test), and fails t unless every position is in one part and every story
// lies whole in one.
func storyParts(t *testing.T, s dataset.Positions, starts []int, total int) []int {
	t.Helper()
	part := partOf(t, s, total)
	parts := make([]int, len(starts))
	for c, start := range starts {
		parts[c] = part[start]
		end := total
		if c+1 < len(starts) {
			end = starts[c+1]
		}
		for x := start; x < end; x++ {
			if part[x] != parts[c] {
				t.Fatalf("story %d is in parts %d and %d", c, parts[c], part[x])
			}
		}
	}
	return parts
}

// TestStorySplit: each corpus's split by stories (D4 of
// tasks/08-tinystories.md), with its counts, and the same split twice.
func TestStorySplit(t *testing.T) {
	t.Run("tinystories", func(t *testing.T) {
		const train = 1000
		starts, total := storyStarts(train+dataset.TinyStoriesValid, 1)
		s := dataset.StorySplit("tinystories", starts, total)
		parts := storyParts(t, s, starts, total)
		if slices.ContainsFunc(parts[:train], func(p int) bool { return p != 0 }) || slices.Contains(parts[train:], 0) {
			t.Errorf("train holds other stories than the first %d", train)
		}
		_, val, test := dataset.Parts(dataset.TinyStoriesValid, 0.5, 0.5, dataset.SplitSeed)
		if len(val) != 13_815 || len(test) != 13_815 {
			t.Errorf("%d stories in val and %d in test, want 13,815 each", len(val), len(test))
		}
		for p, segs := range [][]int{val, test} {
			for _, c := range segs {
				if parts[train+c] != p+1 {
					t.Fatalf("valid story %d is in part %d, and Parts deals it to %d", c, parts[train+c], p+1)
				}
			}
		}
		if again := dataset.StorySplit("tinystories", starts, total); !reflect.DeepEqual(again, s) {
			t.Errorf("a second split differs")
		}
		valid := slices.Clone(starts[train:]) // the valid file alone
		for c := range valid {
			valid[c] -= starts[train]
		}
		only := dataset.StorySplit("tinystories", valid, total-starts[train])
		if only.Train.Len() != 0 || only.Val.Len()+only.Test.Len() != total-starts[train] {
			t.Errorf("the valid stories alone: %d positions in train", only.Train.Len())
		}
	})
	t.Run("polishstories", func(t *testing.T) {
		const k = 38_713
		starts, total := storyStarts(k, 2)
		s := dataset.StorySplit("polishstories", starts, total)
		counts := make([]int, 3)
		for _, p := range storyParts(t, s, starts, total) {
			counts[p]++
		}
		if want := []int{34_843, 1_935, 1_935}; !slices.Equal(counts, want) {
			t.Errorf("stories in train, val and test: %v, want %v", counts, want)
		}
		if want := dataset.SegmentSplit(starts, total, 0.05, 0.05, 1); !reflect.DeepEqual(s, want) {
			t.Errorf("the split is not SegmentSplit at 5%% and 5%%, seed 1")
		}
		if again := dataset.StorySplit("polishstories", starts, total); !reflect.DeepEqual(again, s) {
			t.Errorf("a second split differs")
		}
	})
}

func TestStorySplitBadArgumentsPanic(t *testing.T) {
	starts, total := storyStarts(dataset.TinyStoriesValid, 3)
	tests := []struct {
		name, corpus string
		starts       []int
		total        int
		want         string
	}{
		{"unknown corpus", "shakespeare", starts, total, `"shakespeare" is not a corpus of stories`},
		{"fewer than the valid stories, from 0", "tinystories", starts[:len(starts)-1], total, "27629 stories of tinystories"},
		{"starts past the total", "polishstories", []int{0, 5}, 4, "starts[1] = 5"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			defer func() {
				if r, _ := recover().(string); !strings.HasPrefix(r, "dataset: StorySplit: ") || !strings.Contains(r, tt.want) {
					t.Errorf("panic %q, want one with %q", r, tt.want)
				}
			}()
			dataset.StorySplit(tt.corpus, tt.starts, tt.total)
		})
	}
}

// TestRealPolishStories reads the stories of PolishStories and logs the
// measurements of step 6 of tasks/08-tinystories.md: its stories, bytes,
// characters and lengths, after the cleaning that its duplicates ask for.
func TestRealPolishStories(t *testing.T) {
	stories := realStories(t, "polishstories")
	if len(stories) != 38_713 {
		t.Errorf("%d stories, want 38,713: 38,721 rows less 8 later copies", len(stories))
	}
	if sum := sha256.Sum256([]byte(stories[0])); hex.EncodeToString(sum[:]) != "b2d64025101c4bf030661923d9d63a3eb616b769f2c8d0fcabbb4b0f536ce923" {
		t.Errorf("the first story has SHA-256 %x", sum)
	}
	checkStories(t, stories)
	seen := map[string]bool{}
	for i, s := range stories {
		if seen[s] {
			t.Errorf("story %d is a copy of an earlier one", i)
		}
		seen[s] = true
	}
	logLengths(t, "polishstories", stories)
}

// TestRealTinyStories reads the stories of TinyStories V2 and checks them
// against the figures of D3 of tasks/08-tinystories.md. It reads 2.2 GB, so
// it is an experiment.
func TestRealTinyStories(t *testing.T) {
	testutil.Experiment(t)
	stories := realStories(t, "tinystories")
	if len(stories) != 2_745_125 {
		t.Fatalf("%d stories, want 2,745,125", len(stories))
	}
	n := len(stories) - dataset.TinyStoriesValid
	for _, part := range []struct {
		name           string
		stories        []string
		count, bytes   int
		first, lastEnd string
	}{
		{"train", stories[:n], 2_717_495, 2_185_895_233, "Once upon a time there was a little boy named Ben.", `She said, "Yo`},
		{"valid", stories[n:], 27_630, 22_077_118, "u don't have to be scared of the loud dog", "were very happy."},
	} {
		bytes := 0
		for _, s := range part.stories {
			bytes += len(s)
		}
		last := part.stories[len(part.stories)-1]
		if len(part.stories) != part.count || bytes != part.bytes || !strings.HasPrefix(part.stories[0], part.first) || !strings.HasSuffix(last, part.lastEnd) {
			t.Errorf("%s: %d stories of %d bytes, the first %.50q, the last ending %q; want %d of %d, %q, %q",
				part.name, len(part.stories), bytes, part.stories[0], last[max(0, len(last)-20):], part.count, part.bytes, part.first, part.lastEnd)
		}
	}
	checkStories(t, stories)
	logLengths(t, "tinystories train", stories[:n])
	logLengths(t, "tinystories valid", stories[n:])
}

// realStories returns dataset.Stories of the real corpus name, or skips t if
// it has not been fetched.
func realStories(t *testing.T, name string) []string {
	t.Helper()
	stories, err := dataset.Stories(testutil.DataDir, name)
	if errors.Is(err, fs.ErrNotExist) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatal(err)
	}
	return stories
}

// checkStories checks the contract of Stories on each story: valid UTF-8,
// non-empty, and no white space at either end.
func checkStories(t *testing.T, stories []string) {
	t.Helper()
	for i, s := range stories {
		first, _ := utf8.DecodeRuneInString(s)
		last, _ := utf8.DecodeLastRuneInString(s)
		if !utf8.ValidString(s) || s == "" || unicode.IsSpace(first) || unicode.IsSpace(last) {
			t.Fatalf("story %d: %.40q … is not valid, or empty, or not trimmed", i, s)
		}
	}
}

// logLengths logs the number of stories, their bytes and characters, and the
// percentiles of their lengths in bytes and characters.
func logLengths(t *testing.T, name string, stories []string) {
	var bytes, chars []int
	sumB, sumC := 0, 0
	for _, s := range stories {
		bytes, chars = append(bytes, len(s)), append(chars, utf8.RuneCountInString(s))
		sumB, sumC = sumB+len(s), sumC+chars[len(chars)-1]
	}
	slices.Sort(bytes)
	slices.Sort(chars)
	pct := func(xs []int, q float64) int { return xs[int(q*float64(len(xs)-1))] }
	for _, l := range []struct {
		unit string
		xs   []int
		sum  int
	}{{"bytes", bytes, sumB}, {"characters", chars, sumC}} {
		t.Logf("%s: %d stories, %d %s; min %d, p1 %d, p10 %d, median %d, mean %.0f, p90 %d, p99 %d, max %d",
			name, len(stories), l.sum, l.unit, l.xs[0], pct(l.xs, 0.01), pct(l.xs, 0.1), pct(l.xs, 0.5),
			float64(l.sum)/float64(len(l.xs)), pct(l.xs, 0.9), pct(l.xs, 0.99), l.xs[len(l.xs)-1])
	}
}
