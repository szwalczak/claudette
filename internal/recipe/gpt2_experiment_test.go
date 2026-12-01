package recipe

import (
	"cmp"
	"errors"
	"fmt"
	"io/fs"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"

	"tolk/internal/dataset"
	"tolk/internal/gpt2"
	"tolk/internal/nn"
	"tolk/internal/testutil"
)

// gpt2Workers is how many copies of GPT-2 draw TestGPT2Sweep's continuations at
// once, each of 1.4 GB, each of whose steps runs on every core. On 6 prompts of
// 120 ids, step 9 of tasks/10-gpt2.md measured 20.2, 15.1 and 13.1 ms an id at
// 1, 2 and 3.
const gpt2Workers = 3

// encodedIn returns samples, the continuations of starts in another
// vocabulary at k seeds each, as sweep returns them, in the ids of c's: each
// with the start of its prompt in c's ids, starts[r/k], and the ids of its
// text as c's tokenizer encodes it. Its text and whether it ended are its own.
// So score finds its names in c's vocabulary, and counts its length in c's ids,
// as it does for c's own samples (step 9 of tasks/10-gpt2.md).
func encodedIn(c *Corpus, samples []sample, starts [][]uint16, k int) []sample {
	out := make([]sample, len(samples))
	for r, s := range samples {
		ids, _ := c.Tok.Encode(s.text) // a BPE encodes every string
		out[r] = sample{start: starts[r/k], ids: dataset.Uint16s(ids), ended: s.ended, text: s.text}
	}
	return out
}

// promptStarts returns the ids of each of prompts on c, as Prompt pads them to
// pad ids.
func promptStarts(t *testing.T, c *Corpus, prompts []string, pad int) [][]uint16 {
	t.Helper()
	starts := make([][]uint16, len(prompts))
	for i, p := range prompts {
		var err error
		if starts[i], err = c.Prompt(p, pad); err != nil {
			t.Fatal(err)
		}
	}
	return starts
}

// unseenCounts returns the words of samples that never holds, sorted from
// the most frequent, ties alphabetically, each as "word ×n", or "word" once.
func unseenCounts(never []string, samples []sample) []string {
	counts := map[string]int{}
	for _, s := range samples {
		for w := range Words(s.text) {
			if _, ok := slices.BinarySearch(never, w); ok {
				counts[w]++
			}
		}
	}
	list := make([]string, 0, len(counts))
	for w := range counts {
		list = append(list, w)
	}
	slices.SortFunc(list, func(a, b string) int { return cmp.Or(cmp.Compare(counts[b], counts[a]), strings.Compare(a, b)) })
	for i, w := range list {
		if counts[w] > 1 {
			list[i] = fmt.Sprintf("%s ×%d", w, counts[w])
		}
	}
	return list
}

// TestGPT2Sweep is the experiment of step 9 of tasks/10-gpt2.md (D12): GPT-2
// on the 44 prompts of TinyStories, each after <|endoftext|> in its tokens
// (LoadTokens of GPT2Tokens), at top-k 10, the setting that phase 9's rule
// chose for M, at the seeds 1 to 10, at most ContinueIDs of its ids each. Beside
// it, the wider M (mw85.ckpt) at the same setting and seeds, on as many workers
// as cores, and the real stories, as TestSamplingSweep draws them, so that M's
// row and the real stories' are phase 9's.
//
// All three are scored on M's corpus by phase 9's proxies. GPT-2's texts are
// encoded by M's tokenizer (encodedIn), so that names are found among one
// vocabulary's ids, and lengths counted in one kind of id; GPT-2's own ids are
// logged too. It logs the proxies, whether each model passes the first two
// conditions of phase 9's rule, the same at the seed 1 alone, the 44 that
// step 9 grades, and the words of GPT-2's texts that train never contains,
// by count. It skips without the checkpoint, either corpus or GPT-2's files.
// About 34 minutes and 6.9 GB, under LLM_LONG:
//
//	LLM_LONG=1 go test -v -timeout 0 -run 'TestGPT2Sweep$' ./internal/recipe
func TestGPT2Sweep(t *testing.T) {
	testutil.LongExperiment(t)
	x, c, ms := resumedCopies(t, "mw85.ckpt", runtime.GOMAXPROCS(0))
	gc, err := LoadTokens(testutil.DataDir, "tinystories", GPT2Tokens)
	if errors.Is(err, fs.ErrNotExist) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatal(err)
	}
	gs := make([]Model, gpt2Workers)
	for i := range gs {
		m, _, err := gpt2.Load(testutil.DataDir)
		if errors.Is(err, fs.ErrNotExist) {
			t.Skip(err)
		}
		if err != nil {
			t.Fatal(err)
		}
		gs[i] = m
	}
	prompts, err := Prompts(testutil.DataDir, c)
	if err != nil {
		t.Fatal(err)
	}
	starts := promptStarts(t, c, prompts, x.Recipe.Pad())
	topk := []nn.Sampler{{Temp: 1, TopK: 10, TopP: 1}}

	began := time.Now()
	mRow := sweep(c, ms, topk, starts, sweepSeeds, ContinueIDs)[0]
	t.Logf("M: %d continuations in %v on %d workers", len(mRow), time.Since(began).Round(time.Second), len(ms))
	began = time.Now()
	gRow := sweep(gc, gs, topk, promptStarts(t, gc, prompts, 1), sweepSeeds, ContinueIDs)[0]
	took, ids := time.Since(began), 0
	for _, s := range gRow {
		ids += len(s.ids)
	}
	t.Logf("GPT-2: %d continuations in %v on %d workers: %d of its ids, %.1f ms an id",
		len(gRow), took.Round(time.Second), len(gs), ids, took.Seconds()*1000/float64(ids))
	gRow = encodedIn(c, gRow, starts, sweepSeeds)

	stories := realStories(c, len(starts)*sweepSeeds, OpeningWords, ContinueIDs, OpeningSeed)
	never, nm := c.unseen(textsOf(mRow, gRow, stories)), newNamer(c)
	rows := [][]sample{mRow, gRow}
	ps, line := scoreRows(nm, never, rows, sweepSeeds), score(nm, never, stories)
	labels := []string{"M", "GPT-2"}
	t.Logf("top-k 10, %d continuations each, and %d real stories, scored on M's corpus; ids are M's:", len(mRow), len(stories))
	t.Logf("  %-12s%7s  %7s  %-18s%-17s%6s  %s", "", "ended", "unseen", "repeated 4-grams", "names/100 words", "ids", "distinct bigrams")
	for i, p := range ps {
		t.Logf("  %-12s%s  passes: %v", labels[i], proxyRow(p, &line), p.passes(line))
	}
	t.Logf("  %-12s%s", "real", proxyRow(line, nil))
	t.Logf("  GPT-2's continuations: %.1f of its own ids on average, %.1f of M's", share(ids, len(gRow)), share(ps[1].ids, ps[1].samples))
	for i, row := range rows {
		p := score(nm, never, firstSeed(row, sweepSeeds))
		t.Logf("  %s at the seed %d alone: %s", labels[i], ContinueSeed, proxyRow(p, &line))
	}
	list := unseenCounts(never, gRow)
	t.Logf("  GPT-2's %d words that train never contains, %d distinct: %s", ps[1].unseen, len(list), strings.Join(list, ", "))
}
