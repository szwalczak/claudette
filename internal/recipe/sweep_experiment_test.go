package recipe

import (
	"cmp"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"llm/internal/dataset"
	"llm/internal/nn"
	"llm/internal/plot"
	"llm/internal/tensor"
	"llm/internal/testutil"
)

// sweepSettings are the 13 settings of D12 of tasks/09-inference.md, in its
// order: τ from 1 down to 0.5 with nothing cut, top-p and top-k at τ = 1, and
// greedy. The first is plain sampling, phase 8's.
var sweepSettings = []nn.Sampler{
	{Temp: 1, TopP: 1}, {Temp: 0.9, TopP: 1}, {Temp: 0.8, TopP: 1}, {Temp: 0.7, TopP: 1}, {Temp: 0.6, TopP: 1}, {Temp: 0.5, TopP: 1},
	{Temp: 1, TopP: 0.95}, {Temp: 1, TopP: 0.9}, {Temp: 1, TopP: 0.8}, {Temp: 1, TopP: 0.5},
	{Temp: 1, TopK: 40, TopP: 1}, {Temp: 1, TopK: 10, TopP: 1},
	{Temp: 0, TopP: 1},
}

// sweepSeeds is how many seeds continue each prompt in the sweep, from
// ContinueSeed on (D12).
const sweepSeeds = 10

// settingLabel returns the name of a setting of sweepSettings: "greedy" at
// τ = 0, then "top-k 40" or "top-p 0.9" if it cuts, and else "τ = 0.8"; plain
// sampling is "τ = 1".
func settingLabel(s nn.Sampler) string {
	switch {
	case s.Temp == 0:
		return "greedy"
	case s.TopK > 0:
		return fmt.Sprintf("top-k %d", s.TopK)
	case s.TopP < 1:
		return fmt.Sprintf("top-p %g", s.TopP)
	}
	return fmt.Sprintf("τ = %g", s.Temp)
}

// closer compares a and b by how close each is to plain sampling, in D12's
// order of ties: the higher τ, then the larger p, then the larger k, where 0
// keeps all. It is negative if a is the closer, as cmp.Compare is.
func closer(a, b nn.Sampler) int {
	k := func(s nn.Sampler) int {
		if s.TopK == 0 {
			return math.MaxInt
		}
		return s.TopK
	}
	return cmp.Or(cmp.Compare(b.Temp, a.Temp), cmp.Compare(b.TopP, a.TopP), cmp.Compare(k(b), k(a)))
}

// sample is one text that D12 scores. start is the ids of an opening after
// <|endoftext|>, as Prompt pads it. ids are at most n ids that follow it, up to
// the end of their story and without it, and ended says whether the story
// ended within the n, as Continue returns them. text is the text of ids, with
// U+FFFD where it is not UTF-8 (textOf). A continuation is Continue's, and a
// real story's is its own rest (realStories).
type sample struct {
	start, ids []uint16
	ended      bool
	text       string
}

// textOf returns the text of ids of c's vocabulary, with U+FFFD where it is
// not UTF-8, as PrintContinuations prints a continuation.
func textOf(c *Corpus, ids []uint16) string {
	text, _ := c.Tok.Decode(dataset.Ints(ids)) // ids of the vocabulary decode
	return strings.ToValidUTF8(text, "�")
}

// sweep returns the continuations of starts by each of settings, k of each
// start, drawn by Continue with the seeds ContinueSeed … ContinueSeed + k − 1,
// at most n ids each: out[i][j·k + s] is setting i's of start j at seed
// ContinueSeed + s. They are drawn by as many workers at once as there are
// models, at least one, each with a model and samplers of its own, so the
// models must have the same weights. Since each continuation has a generator
// of its own, they do not depend on the number of workers (D12 of
// tasks/09-inference.md). Panics as Continue does.
func sweep(c *Corpus, models []Model, settings []nn.Sampler, starts [][]uint16, k, n int) [][]sample {
	out := make([][]sample, len(settings))
	for i := range out {
		out[i] = make([]sample, len(starts)*k)
	}
	jobs := make(chan [2]int) // a setting, and the index of a continuation in its row of out
	var wg sync.WaitGroup
	for _, m := range models {
		wg.Go(func() {
			for job := range jobs {
				i, r := job[0], job[1]
				s := nn.Sampler{Temp: settings[i].Temp, TopK: settings[i].TopK, TopP: settings[i].TopP} // its own scratch
				ids, ended := c.Continue(m, tensor.NewRNG(ContinueSeed+uint64(r%k)), starts[r/k], n, &s)
				out[i][r] = sample{start: starts[r/k], ids: ids, ended: ended, text: textOf(c, ids)}
			}
		})
	}
	for i := range out {
		for r := range out[i] {
			jobs <- [2]int{i, r}
		}
	}
	close(jobs)
	wg.Wait()
	return out
}

// realStories returns D12's line drawn from real stories: the first n of c's
// longStories of more than k words, in their order with seed, each as a
// sample. Its start is <|endoftext|> and then the story's ids up to the end of
// its kth word, as Prompt pads an opening. Its ids are the rest of the story,
// as Continue would cut a continuation of at most limit ids: all of the rest,
// ended, if it has fewer than limit ids, and else its first limit, not ended.
// If the kth word ends inside an id, the opening takes that id whole. It
// returns fewer than n if val holds fewer such stories.
func realStories(c *Corpus, n, k, limit int, seed uint64) []sample {
	var out []sample
	for s := range c.longStories(k, seed) {
		if len(out) == n {
			break
		}
		cut, size := 0, 0 // the ids of the opening, and their bytes
		for size < s.end {
			piece, _ := c.Tok.Decode([]int{int(s.ids[cut])}) // an id of the vocabulary decodes
			cut, size = cut+1, size+len(piece)
		}
		rest := s.ids[cut:]
		ended := len(rest) < limit
		rest = rest[:min(len(rest), limit)]
		out = append(out, sample{start: slices.Concat([]uint16{uint16(c.end)}, s.ids[:cut]), ids: rest, ended: ended, text: textOf(c, rest)})
	}
	return out
}

// proxies are D12's numbers of a set of samples, as counts, of which its
// shares are made (share, ratio).
type proxies struct {
	samples, ended  int // the samples, and those that ended within their n ids
	ids             int // their ids, the ends not counted
	words, unseen   int // their words (words), and those that train never contains
	grams, repeated int // their word 4-grams, and those that came before in the same sample
	names           int // their new names, newNames of each, summed
	pairs, distinct int // diversity's, of a sweep's continuations; 0 for the real stories, where it is not measured
}

// score returns the proxies of samples, but their diversity. A word is what
// words finds in a sample's text, and never is the words that train never
// contains, sorted, as unseen returns them. A 4-gram is four words in a row of
// one sample, and it is repeated if the same four came earlier in it. nm finds
// the new names (newNames).
func score(nm *namer, never []string, samples []sample) proxies {
	var p proxies
	for _, s := range samples {
		p.samples, p.ids = p.samples+1, p.ids+len(s.ids)
		if s.ended {
			p.ended++
		}
		ws := slices.Collect(words(s.text))
		p.words += len(ws)
		seen := map[[4]string]bool{} // the 4-grams of this sample so far
		for i, w := range ws {
			if _, ok := slices.BinarySearch(never, w); ok {
				p.unseen++
			}
			if i >= 3 {
				g := [4]string(ws[i-3 : i+1])
				if seen[g] {
					p.repeated++
				}
				seen[g], p.grams = true, p.grams+1
			}
		}
		p.names += newNames(nm, s.start, s.ids)
	}
	return p
}

// newNames returns how many distinct ids of ids nm finds as names, read after
// start so that each is read in its sentence, of which start holds none: the
// names that a continuation brings in (D12). start holds a name if a word of
// its text (wordSpans) begins with the name's piece without its space,
// wherever the word is. So a prompt that opens with "Kasia", an id other than
// " Kasia", holds the name, and so does one with "Lily" hold " Li", the piece
// that D11's heuristic takes for a name; a word that merely begins as the
// name does, "Tomek" for " Tom", holds it too.
func newNames(nm *namer, start, ids []uint16) int {
	var b strings.Builder
	for _, id := range start {
		b.WriteString(nm.pieces[id])
	}
	text := b.String()
	held := func(id uint16) bool {
		name := strings.TrimPrefix(nm.pieces[id], " ")
		for lo := range wordSpans(text) {
			if strings.HasPrefix(text[lo:], name) {
				return true
			}
		}
		return false
	}
	kinds := nm.mentions(slices.Concat(start, ids))
	names := map[uint16]bool{}
	for i, id := range ids {
		if kinds[len(start)+i] != noName && !held(id) {
			names[id] = true
		}
	}
	return len(names)
}

// diversity returns the word bigrams of samples, which hold k continuations of
// each start in turn, and how many of them are distinct among the k of their
// start, both summed over the starts. distinct/pairs is 1 if no two bigrams of
// a start are the same, and at most 1/k if its k continuations are the same
// text.
func diversity(samples []sample, k int) (pairs, distinct int) {
	for j := 0; j < len(samples); j += k {
		set := map[[2]string]bool{}
		for _, s := range samples[j : j+k] {
			ws := slices.Collect(words(s.text))
			for i := 1; i < len(ws); i++ {
				set[[2]string(ws[i-1:i+1])] = true
				pairs++
			}
		}
		distinct += len(set)
	}
	return pairs, distinct
}

// share returns k of n, and 0 for n = 0.
func share(k, n int) float64 {
	if n == 0 {
		return 0
	}
	return float64(k) / float64(n)
}

// ratio returns the share a/b over the share c/d, for 0 ≤ a ≤ b and
// 0 ≤ c ≤ d, as a·d/(b·c) so that it is rounded once: a ratio of exactly 1.5
// is 1.5. A share of 0 gives 0, and a share above 0 over one of 0 gives +Inf.
func ratio(a, b, c, d int) float64 {
	switch {
	case a == 0:
		return 0
	case c == 0:
		return math.Inf(1)
	}
	return float64(a*d) / float64(b*c)
}

// The bounds of D12's rule: a setting passes if it ends at least ruleEnded of
// its continuations, and its repetition and its new names per word are each
// at most ruleBound times the real stories'.
const ruleEnded, ruleBound = 0.9, 1.5

// against returns p's share of repeated 4-grams and its new names per word,
// each as a ratio to the line drawn from real stories, line.
func (p proxies) against(line proxies) (repeated, names float64) {
	return ratio(p.repeated, p.grams, line.repeated, line.grams), ratio(p.names, p.words, line.names, line.words)
}

// passes reports whether p meets the first two conditions of D12's rule
// against the line drawn from real stories, line: it ends at least ruleEnded
// of its samples, and repeats and brings in names each at most ruleBound times
// as often.
func (p proxies) passes(line proxies) bool {
	repeated, names := p.against(line)
	return share(p.ended, p.samples) >= ruleEnded && repeated <= ruleBound && names <= ruleBound
}

// ruleOrder returns the indices of settings in the order of D12's rule, which
// was written before the sweep ran: ps are their proxies, and line those of
// the real stories. The settings that pass come first, those with fewer
// words that train never contains first, then the closer to plain sampling
// (closer). Those that do not pass follow, by the larger of their two ratios to
// line (against), then the closer. The first is the setting chosen; if it is
// plain sampling, the second is graded beside it.
func ruleOrder(settings []nn.Sampler, ps []proxies, line proxies) []int {
	worst := func(p proxies) float64 {
		repeated, names := p.against(line)
		return max(repeated, names)
	}
	order := make([]int, len(settings))
	for i := range order {
		order[i] = i
	}
	slices.SortFunc(order, func(a, b int) int {
		pa, pb := ps[a], ps[b]
		var c int
		switch passA, passB := pa.passes(line), pb.passes(line); {
		case passA && !passB:
			c = -1
		case passB && !passA:
			c = 1
		case passA:
			c = cmp.Compare(pa.unseen*pb.words, pb.unseen*pa.words)
		default:
			c = cmp.Compare(worst(pa), worst(pb))
		}
		return cmp.Or(c, closer(settings[a], settings[b]))
	})
	return order
}

// sweepResult is what D12 finds of one model (scoreSweep).
type sweepResult struct {
	samples [][]sample // each setting's continuations, as sweep returns them
	real    []sample   // the real stories (realStories)
	ps      []proxies  // each setting's proxies, with its diversity
	line    proxies    // the real stories' proxies
	first   proxies    // plain sampling's at the seed ContinueSeed alone, phase 8's sample wherever it fits in T
	order   []int      // the settings in the order of the rule (ruleOrder)
}

// runSweep is D12 on c for the model of which models are copies: the
// continuations of starts by every setting of sweepSettings at k seeds, of at
// most n ids each (sweep), and as many real stories, cut after their first
// after words, drawn with OpeningSeed and cut at n ids too (realStories),
// scored by scoreSweep.
func runSweep(c *Corpus, models []Model, starts [][]uint16, k, n, after int) sweepResult {
	samples := sweep(c, models, sweepSettings, starts, k, n)
	return scoreSweep(c, samples, realStories(c, len(starts)*k, after, n, OpeningSeed), k)
}

// scoreSweep returns what D12 finds of samples, the continuations of each
// setting of sweepSettings at k seeds as sweep returns them, and of stories,
// the real stories: the proxies of each, the words that train never contains
// found among all their texts in one scan of train (unseen); the proxies of
// plain sampling at the seed ContinueSeed alone; and the order of the rule.
func scoreSweep(c *Corpus, samples [][]sample, stories []sample, k int) sweepResult {
	res := sweepResult{samples: samples, real: stories}
	never, nm := c.unseen(textsOf(slices.Concat(samples...), stories)), newNamer(c)
	res.ps = scoreRows(nm, never, samples, k)
	res.line = score(nm, never, stories)
	res.first = score(nm, never, firstSeed(samples[0], k))
	res.order = ruleOrder(sweepSettings, res.ps, res.line)
	return res
}

// textsOf returns the texts of the samples of every group, in order.
func textsOf(groups ...[]sample) []string {
	var texts []string
	for _, s := range slices.Concat(groups...) {
		texts = append(texts, s.text)
	}
	return texts
}

// firstSeed returns the continuations of row, k of each start in turn as sweep
// returns them, at the first of the k seeds, ContinueSeed: one a start.
func firstSeed(row []sample, k int) []sample {
	var first []sample
	for j := 0; j < len(row); j += k {
		first = append(first, row[j])
	}
	return first
}

// scoreRows returns the proxies of each row of rows, k continuations of each
// start in turn, as score finds them with nm and never, and with their
// diversity.
func scoreRows(nm *namer, never []string, rows [][]sample, k int) []proxies {
	ps := make([]proxies, len(rows))
	for i, ss := range rows {
		ps[i] = score(nm, never, ss)
		ps[i].pairs, ps[i].distinct = diversity(ss, k)
	}
	return ps
}

// proxyRow returns the cells of a row of logSweep's table for p: the share
// that ended, of words that train never contains and of repeated 4-grams, new
// names per 100 words, the mean length in ids and the share of distinct
// bigrams, each ratio that the rule bounds after its value, against line, if
// line is not nil.
func proxyRow(p proxies, line *proxies) string {
	rep, names := fmt.Sprintf("%.2f%%", 100*share(p.repeated, p.grams)), fmt.Sprintf("%.2f", 100*share(p.names, p.words))
	if line != nil {
		r, nr := p.against(*line)
		rep, names = fmt.Sprintf("%s (%.2f×)", rep, r), fmt.Sprintf("%s (%.2f×)", names, nr)
	}
	div := "–"
	if p.pairs > 0 {
		div = fmt.Sprintf("%.3f", share(p.distinct, p.pairs))
	}
	return fmt.Sprintf("%6.1f%%  %6.2f%%  %-18s%-17s%6.1f  %s",
		100*share(p.ended, p.samples), 100*share(p.unseen, p.words), rep, names, share(p.ids, p.samples), div)
}

// logSweep logs what runSweep found of the model label: a table of each
// setting's proxies and the real stories', which settings pass the rule, and
// its order. Then plain sampling at the seed ContinueSeed alone, phase 8's
// sample wherever it fits in T, to set beside phase 8's report.
func logSweep(t *testing.T, label string, res sweepResult) {
	t.Logf("%s: %d settings, %d continuations each, and %d real stories:", label, len(res.ps), len(res.samples[0]), len(res.real))
	t.Logf("  %-12s%7s  %7s  %-18s%-17s%6s  %s", "setting", "ended", "unseen", "repeated 4-grams", "names/100 words", "ids", "distinct bigrams")
	passed := 0
	for i, p := range res.ps {
		mark := ""
		if p.passes(res.line) {
			mark, passed = "  passes", passed+1
		}
		t.Logf("  %-12s%s%s", settingLabel(sweepSettings[i]), proxyRow(p, &res.line), mark)
	}
	t.Logf("  %-12s%s", "real", proxyRow(res.line, nil))
	var order []string
	for _, i := range res.order {
		order = append(order, settingLabel(sweepSettings[i]))
	}
	chosen := res.ps[res.order[0]]
	t.Logf("  %d of %d settings pass; the rule chooses %s, which passes: %v. Its order: %s",
		passed, len(res.ps), order[0], chosen.passes(res.line), strings.Join(order, ", "))
	t.Logf("  τ = 1 at the seed %d alone: %d of %d ended, %d of %d words never in train",
		ContinueSeed, res.first.ended, res.first.samples, res.first.unseen, res.first.words)
}

// sweepPoints returns the points of drawSweep's chart: the share of repeated
// 4-grams as X and of words that train never contains as Y, in percent, of
// the real stories first, labelled "real stories", and then of each setting of
// sweepSettings, labelled by settingLabel.
func sweepPoints(res sweepResult) []plot.Point {
	point := func(p proxies, label string) plot.Point {
		return plot.Point{X: 100 * share(p.repeated, p.grams), Y: 100 * share(p.unseen, p.words), Label: label}
	}
	points := []plot.Point{point(res.line, "real stories")}
	for i, p := range res.ps {
		points = append(points, point(p, settingLabel(sweepSettings[i])))
	}
	return points
}

// drawSweep draws sweepPoints of res, for the model of the checkpoint name,
// into sampling-<name>.svg (testutil.DrawChart).
func drawSweep(t *testing.T, name, title string, res sweepResult) {
	testutil.DrawChart(t, "sampling-"+name, func(w io.Writer) error {
		return plot.Points(w, title, "repeated word 4-grams (%)", "words that train never contains (%)", sweepPoints(res))
	})
}

// resumedCopies returns the run of the checkpoint file name and its corpus, as
// resumed does, and k models: the run's and k − 1 more, each built by New and
// restored from the same file, for workers that draw at once.
func resumedCopies(t *testing.T, name string, k int) (*Run, *Corpus, []Model) {
	t.Helper()
	x, c := resumed(t, name)
	b, err := os.ReadFile(filepath.Join(testutil.CheckpointDir, name))
	if err != nil {
		t.Fatal(err)
	}
	h, data, err := readHeader(b)
	if err != nil {
		t.Fatal(err)
	}
	models := []Model{x.Model}
	for len(models) < k {
		y := New(h.Recipe, c)
		if err := y.restore(h, data); err != nil {
			t.Fatal(err)
		}
		models = append(models, y.Model)
	}
	return x, c, models
}

// TestSamplingSweep is the experiment of step 10 of tasks/09-inference.md
// (D12): the wider M (mw85.ckpt) on the 44 prompts of TinyStories and the
// Polish M (plm.ckpt) on the 20 openings of PolishStories, each continued by
// the 13 settings of sweepSettings at the seeds 1 to 10, at most ContinueIDs
// ids each, on as many workers as cores; and as many val stories, the line
// drawn from real stories. It logs the proxies of each setting and of the real
// stories, and which setting the rule chooses, and draws the words that train
// never contains against repetition. Each checkpoint skips without its file
// or its corpus. About 9 minutes, under LLM_LONG:
//
//	LLM_LONG=1 LLM_CHARTS=tasks/09-inference go test -v -timeout 0 -run 'TestSamplingSweep$' ./internal/recipe
func TestSamplingSweep(t *testing.T) {
	testutil.LongExperiment(t)
	for _, ck := range []struct{ file, label string }{{"mw85.ckpt", "wider M"}, {"plm.ckpt", "Polish M"}} {
		t.Run(ck.file, func(t *testing.T) {
			x, c, models := resumedCopies(t, ck.file, runtime.GOMAXPROCS(0))
			prompts, err := Prompts(testutil.DataDir, c)
			if err != nil {
				t.Fatal(err)
			}
			starts := promptStarts(t, c, prompts, x.Recipe.Pad())
			began := time.Now()
			res := runSweep(c, models, starts, sweepSeeds, ContinueIDs, OpeningWords)
			t.Logf("%s: %v on %d workers", ck.file, time.Since(began).Round(time.Second), len(models))
			logSweep(t, ck.label, res)
			drawSweep(t, strings.TrimSuffix(ck.file, ".ckpt"), fmt.Sprintf("The %s's settings, and real stories", ck.label), res)
		})
	}
}
