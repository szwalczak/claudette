package tokenizer

import (
	"math"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"

	"llm/internal/dataset"
	"llm/internal/tensor"
	"llm/internal/testutil"
)

// randomStories returns n stories drawn with seed from words of both languages,
// emoji, the name of EndOfText as plain text, white space and lone bytes, the
// first of them empty, so that every kind of piece is in some story. They are
// not trimmed: EncodeStories encodes what it is given.
func randomStories(n int, seed uint64) []string {
	words := []string{"Once", " upon", " a", " time", ",", " Lily", " zażółć", " gęślą", " jaźń", " 🌸🦋", "\n\n",
		EndOfText, " 2024", "!", " ", "\xff", "\xc5", " the", " cat", " kot"}
	rng := tensor.NewRNG(seed)
	stories := make([]string, n)
	for k := 1; k < n; k++ {
		var b strings.Builder
		for range rng.IntN(40) {
			b.WriteString(words[rng.IntN(len(words))])
		}
		stories[k] = b.String()
	}
	return stories
}

// TestEncodeStories: each story is Encode of it followed by the id of
// EndOfText, at its start, at 1, 2, 3 and 8 workers, over more stories than a
// block holds; each segment without its last id decodes to its story, byte for
// byte. The name of EndOfText inside a story is text, never the special id.
func TestEncodeStories(t *testing.T) {
	stories := randomStories(3*storyBlock+17, 1)
	b, _ := trainSpecial(t, SplitGPT2, 200, strings.Join(stories, ""), "<|other|>", EndOfText)
	end, _ := b.Special(EndOfText)
	var want []uint16
	var wantStarts []int
	for _, s := range stories {
		wantStarts = append(wantStarts, len(want))
		want = append(want, dataset.Uint16s(encode(t, b, s))...)
		want = append(want, uint16(end))
	}
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(1))
	for _, w := range testutil.Workers {
		runtime.GOMAXPROCS(w)
		ids, starts, err := EncodeStories(b, stories)
		if err != nil || !slices.Equal(ids, want) || !slices.Equal(starts, wantStarts) {
			t.Fatalf("%d workers: %d ids from %d starts (%v), want the %d of Encode from %d", w, len(ids), len(starts), err, len(want), len(wantStarts))
		}
	}
	ids, starts, _ := EncodeStories(b, stories)
	for k, s := range stories {
		seg := ids[starts[k]:]
		if k+1 < len(starts) {
			seg = ids[starts[k]:starts[k+1]]
		}
		text, err := b.Decode(dataset.Ints(seg[:len(seg)-1]))
		if err != nil || text != s || seg[len(seg)-1] != uint16(end) || slices.Contains(seg[:len(seg)-1], uint16(end)) {
			t.Fatalf("story %d: %q decodes to %q (%v), or its segment does not end in the one id %d", k, s, text, err, end)
		}
	}
	if seg := ids[:starts[1]]; len(seg) != 1 {
		t.Errorf("the empty story is %d ids, want the id of %s alone", len(seg), EndOfText)
	}
	if ids, starts, err := EncodeStories(b, nil); len(ids) != 0 || len(starts) != 0 || err != nil {
		t.Errorf("no stories: %d ids, %d starts, err %v; want none", len(ids), len(starts), err)
	}
}

// TestEncodeStoriesErrors: a tokenizer without EndOfText, and one of more ids
// than a uint16 holds, are errors, with nothing encoded.
func TestEncodeStoriesErrors(t *testing.T) {
	merges := make([]pair, dataset.MaxVocab-256) // two bytes each, so that the tokens are small
	for k := range merges {
		merges[k] = pair{k / 256, k % 256}
	}
	for _, tt := range []struct {
		name string
		b    *BPE
		want string
	}{
		{"no special token", newBPE(SplitGPT2, nil), "tokenizer: EncodeStories: the tokenizer has no special token <|endoftext|>"},
		{"another special token", newBPE(SplitGPT2, nil, "<|other|>"), "tokenizer: EncodeStories: the tokenizer has no special token <|endoftext|>"},
		{"65,537 ids", newBPE(SplitGPT2, merges, EndOfText), "tokenizer: EncodeStories: V = 65537, and a uint16 holds at most 65536 ids"},
	} {
		ids, starts, err := EncodeStories(tt.b, []string{"ab", "c"})
		if err == nil || err.Error() != tt.want || ids != nil || starts != nil {
			t.Errorf("%s: %d ids, %d starts, err %v; want %q", tt.name, len(ids), len(starts), err, tt.want)
		}
	}
	fit := newBPE(SplitGPT2, merges[:len(merges)-1], EndOfText) // 65,536 ids, the most that fit
	if ids, _, err := EncodeStories(fit, []string{"ab"}); err != nil || len(ids) != 2 {
		t.Errorf("65,536 ids: %v, err %v; want ab as one token and the end", ids, err)
	}
}

// The experiments of step 7 of tasks/08-tinystories.md: tokenizers of the
// stories at four sizes, and a joint one for both languages (phase 6's open
// question 2). Each tokenizer ends in <|endoftext|>, as cmd/tokenize trains it,
// and bytes per token count each story's own tokens, not that one. The times are
// logged, never checked.

// storyVocabs are the sizes V of the table, <|endoftext|> the last token of each.
var storyVocabs = []int{1024, 2048, 4096, 8192}

// realStoryParts returns the train and val stories of the real corpus of
// stories name, or skips t if it has not been fetched.
func realStoryParts(t *testing.T, name string) (train, val []string) {
	t.Helper()
	stories := testutil.Stories(t, name)
	tr, va, _, err := dataset.StoryParts(name, len(stories))
	if err != nil {
		t.Fatal(err)
	}
	return chunksAt(stories, tr), chunksAt(stories, va)
}

// storyWords returns the pieces of stories under GPT-2's split, each counted
// with weight.
func storyWords(stories []string, weight int64) *Words {
	w := NewWords(SplitGPT2)
	for _, s := range stories {
		w.Add(s, weight)
	}
	return w
}

// trainStoryV trains a tokenizer of v ids on w, v − 257 merges and
// <|endoftext|>, and returns it with the time training took. It fails t if
// training fails.
func trainStoryV(t *testing.T, w *Words, v int) (*BPE, time.Duration) {
	t.Helper()
	start := time.Now()
	b, _, err := TrainBPE(w, v-257, EndOfText)
	if err != nil {
		t.Fatal(err)
	}
	return b, time.Since(start)
}

// storyTokens is what encoding a part of a corpus of stories gives.
type storyTokens struct {
	bpt     float64       // bytes per token, <|endoftext|> aside
	tokens  int           // the tokens, <|endoftext|> aside
	took    time.Duration // the time EncodeStories took, on every core
	lengths []int         // the ids of each story's segment, <|endoftext|> included
}

// encodeStories encodes stories under b by EncodeStories, and fails t on an
// error.
func encodeStories(t *testing.T, b *BPE, stories []string) storyTokens {
	t.Helper()
	start := time.Now()
	ids, starts, err := EncodeStories(b, stories)
	took := time.Since(start)
	if err != nil {
		t.Fatal(err)
	}
	lengths := make([]int, len(starts))
	for k, s := range starts {
		end := len(ids)
		if k+1 < len(starts) {
			end = starts[k+1]
		}
		lengths[k] = end - s
	}
	tokens := len(ids) - len(stories)
	return storyTokens{float64(bytesIn(stories)) / float64(tokens), tokens, took, lengths}
}

// storyTable trains a tokenizer of each size of storyVocabs on the pieces of
// train, encodes val by each, and logs a row for each: the time to train, bytes
// per token on val, val's tokens, and the speed of encoding on every core. It
// logs the lengths of the val stories in tokens at V = 4096, which decide how
// much of a story a window of T = 256 holds (D14). It returns the pieces of train
// and the bytes per token on val at each size.
func storyTable(t *testing.T, name string, train, val []string) (w *Words, bpt []float64) {
	t.Helper()
	start := time.Now()
	w = storyWords(train, 1)
	t.Logf("%s: %d train stories, %d bytes; %d distinct pieces, counted in %v on one core; val %d stories, %d bytes",
		name, len(train), bytesIn(train), len(w.Count), time.Since(start).Round(time.Millisecond), len(val), bytesIn(val))
	t.Logf("%6s %10s %13s %12s %14s", "V", "training", "bytes/token", "val tokens", "encoding")
	for _, v := range storyVocabs {
		b, took := trainStoryV(t, w, v)
		e := encodeStories(t, b, val)
		bpt = append(bpt, e.bpt)
		t.Logf("%6d %10v %13.3f %12d %9.1f MB/s", v, took.Round(time.Millisecond), e.bpt, e.tokens, float64(bytesIn(val))/1e6/e.took.Seconds())
		if v == 4096 {
			l := slices.Sorted(slices.Values(e.lengths))
			at := func(q float64) int { return l[int(q*float64(len(l)-1))] }
			fit := 0
			for _, n := range l {
				if n <= 256 {
					fit++
				}
			}
			t.Logf("       val stories at V = 4096, in tokens with <|endoftext|>: p10 %d, median %d, p90 %d, p99 %d, max %d; %.1f%% fit in 256",
				at(0.1), at(0.5), at(0.9), at(0.99), l[len(l)-1], 100*float64(fit)/float64(len(l)))
		}
	}
	for i := 1; i < len(bpt); i++ {
		if !(bpt[i] > bpt[i-1]) {
			t.Errorf("%s: %.3f bytes per token at V = %d, %.3f at %d: want more at the larger V", name, bpt[i], storyVocabs[i], bpt[i-1], storyVocabs[i-1])
		}
	}
	return w, bpt
}

// checkNear fails t unless each of got is want, to the three decimals that
// Results prints.
func checkNear(t *testing.T, what string, got, want []float64) {
	t.Helper()
	for i := range want {
		if !near(got[i], want[i]) {
			t.Errorf("%s: %.3f bytes per token at V = %d, want %.3f", what, got[i], storyVocabs[i], want[i])
		}
	}
}

// TestPolishStoryTokenizers is the table of PolishStories: bytes per token on
// val at each size, as Results has them.
func TestPolishStoryTokenizers(t *testing.T) {
	testutil.Experiment(t)
	train, val := realStoryParts(t, "polishstories")
	_, bpt := storyTable(t, "polishstories", train, val)
	checkNear(t, "polishstories", bpt, []float64{2.781, 3.441, 4.134, 4.774})
}

// TestTinyStoryTokenizers is the table of TinyStories, and phase 6's open
// question 2 on the stories: a joint tokenizer of both languages at V = 8192,
// balanced so that each weighs the same (derivation 7 of tasks/06-bpe.md),
// against each language's own at 4096, in bytes per token on each val. Beside
// them, the joint one at 4096 and a joint one at 8192 that is not balanced, where
// TinyStories' train is 42 times PolishStories'. Counting the pieces of
// TinyStories takes about 20 s, the whole test about 25 s.
func TestTinyStoryTokenizers(t *testing.T) {
	testutil.Experiment(t)
	enTrain, enVal := realStoryParts(t, "tinystories")
	plTrain, plVal := realStoryParts(t, "polishstories")
	en, enBPT := storyTable(t, "tinystories", enTrain, enVal)
	checkNear(t, "tinystories", enBPT, []float64{3.175, 3.681, 3.979, 4.100})
	pl := storyWords(plTrain, 1)

	bEN, bPL := int64(bytesIn(enTrain)), int64(bytesIn(plTrain))
	if bEN > math.MaxInt64/2/bPL {
		t.Fatalf("2·%d·%d is past int64", bEN, bPL)
	}
	t.Logf("balanced: each language weighs %d·%d; the weighted bytes are 2·B_EN·B_PL = %.3g, against int64's %.3g",
		bEN, bPL, 2*float64(bEN)*float64(bPL), float64(math.MaxInt64))
	joint := func(wEN, wPL int64) *Words {
		w := NewWords(SplitGPT2)
		for p, n := range en.Count {
			w.Count[p] += n * wEN
		}
		for p, n := range pl.Count {
			w.Count[p] += n * wPL
		}
		return w
	}
	own := func(w *Words, v int) *BPE { b, _ := trainStoryV(t, w, v); return b }
	rows := []struct {
		name   string
		en, pl *BPE // nil pl: en serves both
		want   [2]float64
	}{
		{"each its own, V = 4096", own(en, 4096), own(pl, 4096), [2]float64{3.979, 4.134}},
		{"each its own, V = 8192", own(en, 8192), own(pl, 8192), [2]float64{4.100, 4.774}},
		{"joint, balanced, V = 4096", own(joint(bPL, bEN), 4096), nil, [2]float64{3.627, 3.733}},
		{"joint, balanced, V = 8192", own(joint(bPL, bEN), 8192), nil, [2]float64{3.889, 4.437}},
		{"joint, plain, V = 8192", own(joint(1, 1), 8192), nil, [2]float64{4.084, 3.519}},
	}
	t.Logf("%-28s %12s %14s %10s %10s", "tokenizer", "tinystories", "polishstories", "EN vs own", "PL vs own")
	var base [2]float64 // the first row's: each its own at 4096
	for i, r := range rows {
		if r.pl == nil {
			r.pl = r.en
		}
		got := [2]float64{encodeStories(t, r.en, enVal).bpt, encodeStories(t, r.pl, plVal).bpt}
		if i == 0 {
			base = got
		}
		t.Logf("%-28s %12.3f %14.3f %+9.1f%% %+9.1f%%", r.name, got[0], got[1], 100*(got[0]/base[0]-1), 100*(got[1]/base[1]-1))
		if !near(got[0], r.want[0]) || !near(got[1], r.want[1]) {
			t.Errorf("%s: %.3f and %.3f bytes per token, want %.3f and %.3f", r.name, got[0], got[1], r.want[0], r.want[1])
		}
	}
}
