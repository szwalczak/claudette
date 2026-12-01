package recipe

import (
	"cmp"
	"fmt"
	"io"
	"maps"
	"math"
	"slices"
	"sort"
	"strings"
	"sync"
	"testing"
	"unicode"
	"unicode/utf8"

	"tolk/internal/dataset"
	"tolk/internal/gpt"
	"tolk/internal/plot"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// distTaus are the temperatures at which item 1 of D11 of tasks/09-inference.md
// reads the val loss; 0.95, 1 and 1.05 place derivation 5's parabola.
var distTaus = [...]float64{0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1, 1.05, 1.1, 1.2}

// unitTau is the index of τ = 1 in distTaus: the model's own distribution.
var unitTau = slices.Index(distTaus[:], 1)

// distTops are the k of item 2's ranks: how often the true id is among the k
// most probable. The mass outside the last is the tail of derivation 4.
var distTops = [...]int{1, 5, 40}

// distNuclei are the p of item 2's nuclei, top-p's sets (derivation 3).
var distNuclei = [...]float64{0.5, 0.8, 0.9, 0.95}

// prediction is what one row of logits z says of the id y that came next
// (items 1 and 2 of D11). With x_j = z_j − max z, s = Σ_l e^(x_l) and
// p_j = e^(x_j)/s, all in float64:
type prediction struct {
	nll     [len(distTaus)]float64 // −ln p_y(τ) at each τ of distTaus (lossAt)
	p       float64                // p_y
	rank    int                    // y's place in the order of p, from 1, ties by the smaller id
	entropy float64                // −Σ_j p_j ln p_j = ln s − Σ_j p_j x_j
	outside float64                // the mass outside the top k of the last of distTops: 1 − Σ_{i≤k} p_(i)
	nucleus [len(distNuclei)]int   // the size of each nucleus: the first m with Σ_{i≤m} p_(i) ≥ p
}

// predict returns the prediction of the row of logits z for the true id y,
// with order, a scratch of len(z) ints, left holding the ids in the order of
// their logits, highest first, ties by the smaller id: the order of p of
// derivation 3. The mass of the top k and the nuclei are summed down that
// order, so y is inside a nucleus of size m exactly when its rank is at most
// m. At V < k nothing is outside the top k, and outside is 0; at V = k it is 0
// up to rounding. Panics unless y is in [0, len(z)) and len(order) = len(z).
func predict(z []float32, y int, order []int) prediction {
	if len(order) != len(z) {
		panic(fmt.Sprintf("recipe: predict: a scratch of %d ids for %d logits", len(order), len(z)))
	}
	zmax := float64(slices.Max(z))
	var s, sx float64 // Σ e^(x_j) and Σ e^(x_j)·x_j
	for _, v := range z {
		x := float64(v) - zmax
		e := math.Exp(x)
		s, sx = s+e, sx+e*x
	}
	q := prediction{p: math.Exp(float64(z[y])-zmax) / s, entropy: math.Log(s) - sx/s}
	for i, tau := range distTaus {
		q.nll[i] = lossAt(z, y, tau)
	}
	for i := range order {
		order[i] = i
	}
	slices.SortFunc(order, func(a, b int) int { return cmp.Or(cmp.Compare(z[b], z[a]), cmp.Compare(a, b)) })
	q.rank = slices.Index(order, y) + 1
	top := distTops[len(distTops)-1]
	var sum float64 // Σ_{i≤m} p_(i) over the first m ids of order
	next := 0       // the next nucleus to reach
	for i, j := range order {
		if i >= top && next == len(distNuclei) {
			break
		}
		sum += math.Exp(float64(z[j])-zmax) / s
		if i+1 == top {
			q.outside = 1 - sum
		}
		for next < len(distNuclei) && sum >= distNuclei[next] {
			q.nucleus[next] = i + 1
			next++
		}
	}
	return q
}

// lossAt returns the loss of the true id y under the softmax of z at the
// temperature τ > 0 (derivation 2): −ln p_y(τ) = ln Σ_j e^(x_j/τ) − x_y/τ, with
// x_j = z_j − max z, in float64, so that no exponent is above 0. At τ = 1 it is
// −ln p_y, nn.SoftmaxCrossEntropy's loss of the row up to rounding.
func lossAt(z []float32, y int, tau float64) float64 {
	m := float64(slices.Max(z))
	var s float64
	for _, v := range z {
		s += math.Exp((float64(v) - m) / tau)
	}
	return math.Log(s) - (float64(z[y])-m)/tau
}

// tally sums the predictions of a set of rows: a column of D11's table.
type tally struct {
	n                   int
	nll                 [len(distTaus)]float64
	p, entropy, outside float64
	top                 [len(distTops)]int   // the rows whose true id is among the top k
	in                  [len(distNuclei)]int // the rows whose true id is inside the nucleus
	size                [len(distNuclei)]int // the sizes of the nuclei
}

// add counts q in t.
func (t *tally) add(q prediction) {
	t.n++
	for i, l := range q.nll {
		t.nll[i] += l
	}
	t.p, t.entropy, t.outside = t.p+q.p, t.entropy+q.entropy, t.outside+q.outside
	for i, k := range distTops {
		if q.rank <= k {
			t.top[i]++
		}
	}
	for i, m := range q.nucleus {
		t.size[i] += m
		if q.rank <= m {
			t.in[i]++
		}
	}
}

// mean is the mean of n values, kept as their sum.
type mean struct {
	sum float64
	n   int
}

// add counts x in a.
func (a *mean) add(x float64) { a.sum, a.n = a.sum+x, a.n+1 }

// value returns the mean, NaN for no values.
func (a mean) value() float64 { return a.sum / float64(a.n) }

// contextLows are the first contexts of the buckets of items 4 and 5 of D11,
// as the planning measurement cut them: 1, 2, 3–4, 5–8, … doubling to 65–128,
// then by 64 to 256 and by 128 to 512. The last runs on to T.
var contextLows = []int{1, 2, 3, 5, 9, 17, 33, 65, 129, 193, 257, 385}

// bucket returns the bucket of a context of c ≥ 1 ids: the last i with
// contextLows[i] ≤ c.
func bucket(c int) int { return sort.SearchInts(contextLows, c+1) - 1 }

// bucketSpan returns the contexts of bucket i in a window of T: lo to hi.
func bucketSpan(i, T int) (lo, hi int) {
	lo, hi = contextLows[i], T
	if i+1 < len(contextLows) {
		hi = min(hi, contextLows[i+1]-1)
	}
	return lo, hi
}

// parabolaMin returns where the parabola through (x − h, y₀), (x, y₁) and
// (x + h, y₂) is least, as an offset δ from x, and how far below y₁ it goes
// (derivation 5). With b = (y₂ − y₀)/(2h) and a = (y₀ − 2y₁ + y₂)/(2h²) it is
// y₁ + bδ + aδ², least at δ* = −b/(2a), b²/(4a) below y₁. A parabola that does
// not open upward has no least point, and both are NaN.
func parabolaMin(h, y0, y1, y2 float64) (delta, depth float64) {
	a := (y0 - 2*y1 + y2) / (2 * h * h)
	b := (y2 - y0) / (2 * h)
	if !(a > 0) {
		return math.NaN(), math.NaN()
	}
	return -b / (2 * a), b * b / (4 * a)
}

// mention is what an id of a text is to the heuristic of names (item 3 of D11).
type mention int

const (
	noName          mention = iota
	firstMention            // a name whose id has not come before in the text
	repeatedMention         // a name whose id has, as a name or not
)

// sentenceEnds are the characters after which a capital starts a sentence: an
// end of one (., !, ?, …), a quote, which opens or closes what is said, a dash,
// which opens it in the Polish stories, and a line break.
const sentenceEnds = ".!?…\"“”„«»-–—\n"

// namer finds the names of item 3 of D11 in a text of ids. A name is an id
// whose piece is a space, a capital and at least one more letter, so that "I"
// is none, and which starts no sentence: the text before it is not empty, and
// its last character other than a space is none of sentenceEnds. The text is
// the pieces joined, so a character split across ids is whole there. The
// heuristic is crude: it takes "Mom" in mid-sentence for a name, misses a name
// whose first id is a space and a capital alone, and takes "Li" of "Lily" for
// one.
type namer struct {
	pieces []string // the bytes of each id
	name   []bool   // whether the piece of each id has the shape of a name
}

// namerOf returns the namer of a vocabulary whose ids have these pieces.
func namerOf(pieces []string) *namer {
	nm := &namer{pieces: pieces, name: make([]bool, len(pieces))}
	for id, piece := range pieces {
		rest, space := strings.CutPrefix(piece, " ")
		capital, n := utf8.DecodeRuneInString(rest)
		letter, _ := utf8.DecodeRuneInString(rest[n:])
		nm.name[id] = space && unicode.IsUpper(capital) && unicode.IsLetter(letter)
	}
	return nm
}

// newNamer returns the namer of c's vocabulary, its pieces those of
// c.Tok.Decode, but that <|endoftext|> reads as a line break on a corpus of
// stories, since the story after it starts with a sentence.
func newNamer(c *Corpus) *namer {
	pieces := make([]string, c.Tok.Size())
	for id := range pieces {
		pieces[id], _ = c.Tok.Decode([]int{id}) // an id below Size decodes
		if c.Ends(uint16(id)) {
			pieces[id] = "\n"
		}
	}
	return namerOf(pieces)
}

// mentions returns what each id of ids is, by position: noName, firstMention
// or repeatedMention.
func (nm *namer) mentions(ids []uint16) []mention {
	kinds := make([]mention, len(ids))
	seen := map[uint16]bool{}
	var text strings.Builder
	for i, id := range ids {
		if nm.name[id] {
			last, size := utf8.DecodeLastRuneInString(strings.TrimRight(text.String(), " "))
			if size > 0 && !strings.ContainsRune(sentenceEnds, last) {
				kinds[i] = firstMention
				if seen[id] {
					kinds[i] = repeatedMention
				}
			}
		}
		seen[id] = true
		text.WriteString(nm.pieces[id])
	}
	return kinds
}

// storyWindows returns the windows of items 1 to 3 and 5 of D11: those of the
// first k val stories of c in the order of dataset.ShuffledSegments with seed,
// or of all of them if val holds fewer. Window w is c.IDs[w.Lo:w.Hi]: the
// <|endoftext|> before its story, then the story and its own <|endoftext|>, cut
// to T ids after the first. Its first Hi − Lo − 1 ids are the inputs of a pass,
// and their targets are the story from its start, as a continuation reads it.
// The first story of the file has no <|endoftext|> before it, and is left out.
// c must be a corpus of stories.
func storyWindows(c *Corpus, T, k int, seed uint64) []dataset.Range {
	var ws []dataset.Range
	for _, s := range dataset.ShuffledSegments(c.Split.Val, c.Starts, seed) {
		if len(ws) == k {
			break
		}
		if span := dataset.SegmentSpan(c.Starts, len(c.IDs), s); span.Lo > 0 {
			ws = append(ws, dataset.Range{Lo: span.Lo - 1, Hi: min(span.Hi, span.Lo+T)})
		}
	}
	return ws
}

// randomWindows returns the starts of k windows of item 4 of D11, drawn with
// seed. The window at a is c.IDs[a : a+T+1], T inputs and their targets, and
// its first target a + 1 is drawn uniformly from the val positions p with
// p + T ≤ len(c.IDs), which are those whose window fits. Each has an id before
// it, since c.Split starts at FirstTarget, as Load cuts it. Its rows count where
// their target is in val, so the window may run on into other stories. Panics
// if k ≥ 1 and no val position fits.
func randomWindows(c *Corpus, T, k int, seed uint64) []int {
	val := c.Split.Val
	fit := sort.Search(val.Len(), func(i int) bool { return val.At(i)+T > len(c.IDs) })
	rng := tensor.NewRNG(seed)
	starts := make([]int, k)
	for i := range starts {
		starts[i] = val.At(rng.IntN(fit)) - 1
	}
	return starts
}

// distribution is what D11 measures of a model on val.
type distribution struct {
	all, first, repeated tally          // items 1 to 3: every row, and the names at their first and repeated mentions
	names                map[string]int // the mentions of each name, by its piece, to show what the heuristic counts
	start, random        []mean         // items 5 and 4: the loss at τ = 1 by bucket of context, from a story's start and at random places
	stories, T           int            // the stories read, and the model's window
}

// measure returns what D11 measures of m on c: items 1 to 3 and 5 on the
// windows of stories (storyWindows), and item 4 on the windows of T at the
// starts random (randomWindows), each row of which counts if its target is in
// val. A row's context is its index + 1. The rows of a story are predicted on
// every core, each into a slot of its own, and then counted in order, so the
// sums do not depend on the number of cores.
func measure(m *gpt.Model, c *Corpus, stories []dataset.Range, random []int) distribution {
	v, tt := m.Config.V, m.Config.T
	d := distribution{names: map[string]int{}, start: make([]mean, bucket(tt)+1), random: make([]mean, bucket(tt)+1),
		stories: len(stories), T: tt}
	nm := newNamer(c)
	scratch := sync.Pool{New: func() any { return make([]int, v) }}
	for _, w := range stories {
		ids := c.IDs[w.Lo:w.Hi]
		n := len(ids) - 1
		z := m.Forward(ids[:n], n).Data // MatMul's, contiguous
		preds := make([]prediction, n)
		tensor.ParallelFor(n, func(r int) {
			order := scratch.Get().([]int)
			preds[r] = predict(z[r*v:(r+1)*v], int(ids[r+1]), order)
			scratch.Put(order)
		})
		for r, kind := range nm.mentions(ids)[1:] {
			q := preds[r]
			d.all.add(q)
			d.start[bucket(r+1)].add(q.nll[unitTau])
			switch kind {
			case firstMention:
				d.first.add(q)
			case repeatedMention:
				d.repeated.add(q)
			}
			if kind != noName {
				d.names[nm.pieces[ids[r+1]]]++
			}
		}
	}
	for _, a := range random {
		z := m.Forward(c.IDs[a:a+tt], tt).Data
		for r := range tt {
			if p := a + 1 + r; c.Split.Val.Contains(p) {
				d.random[bucket(r+1)].add(lossAt(z[r*v:(r+1)*v], int(c.IDs[p]), 1))
			}
		}
	}
	return d
}

// curve returns the points of a line of the chart of loss against context: at
// x, log₂ of the geometric middle √(lo·hi) of each bucket that holds a row, the
// mean loss of its rows.
func curve(ms []mean, T int) (x, y []float64) {
	for i, a := range ms {
		if a.n > 0 {
			lo, hi := bucketSpan(i, T)
			x, y = append(x, math.Log2(math.Sqrt(float64(lo*hi)))), append(y, a.value())
		}
	}
	return x, y
}

// distSeries returns d's lines for the charts of TestDistribution, each
// named label: the loss against τ above its value at τ = 1, and the loss
// against the context at random places and from a story's start.
func distSeries(label string, d distribution) (temp, random, start plot.Series) {
	temp = plot.Series{Name: label, X: distTaus[:]}
	for _, l := range d.all.nll {
		temp.Y = append(temp.Y, (l-d.all.nll[unitTau])/float64(d.all.n))
	}
	line := func(ms []mean) plot.Series {
		x, y := curve(ms, d.T)
		return plot.Series{Name: label, X: x, Y: y}
	}
	return temp, line(d.random), line(d.start)
}

// drawDistribution draws the three charts of TestDistribution from the lines
// of distSeries, one a model, if any model was measured.
func drawDistribution(t *testing.T, temps, randoms, starts []plot.Series) {
	if len(temps) == 0 {
		return
	}
	for _, chart := range []struct {
		name, title, x string
		lines          []plot.Series
		draw           func(w io.Writer, title, xLabel, yLabel string, x []float64, series []plot.Series) error
	}{
		{"distribution-temperature", "Val loss against the temperature, above its value at τ = 1", "τ", temps, plot.Lines},
		{"distribution-context", "Val loss against the context, at random places", "log₂ of the context, ids", randoms, plot.Lines},
		{"distribution-position", "Val loss against the position in a story, read from its start", "log₂ of the context, ids", starts,
			plot.LinesRising}, // its lines rise after the opening
	} {
		testutil.DrawChart(t, chart.name, func(w io.Writer) error {
			return chart.draw(w, chart.title, chart.x, "nats", nil, chart.lines)
		})
	}
}

// logDistribution logs d, the measure of the model label, as Results gives it:
// the loss against τ and derivation 5's least τ, the columns of all ids and of
// names, what derivation 4 and the names predict, the names counted most, and
// the loss by context.
func logDistribution(t *testing.T, label string, d distribution) {
	t.Helper()
	all, n := d.all, float64(d.all.n)
	var rows int
	for _, a := range d.random {
		rows += a.n
	}
	t.Logf("%s: %d val stories, %d predictions, %.1f a story; %d rows of windows of %d at random places",
		label, d.stories, all.n, n/float64(d.stories), rows, d.T)
	var line strings.Builder
	for i, tau := range distTaus {
		fmt.Fprintf(&line, " %g %.4f", tau, all.nll[i]/n)
	}
	t.Logf("  loss against τ, nats:%s", line.String())
	at := func(tau float64) float64 { return all.nll[slices.Index(distTaus[:], tau)] / n }
	delta, depth := parabolaMin(0.05, at(0.95), at(1), at(1.05))
	t.Logf("  derivation 5: least at τ* = %.3f, %.4f nats below τ = 1; mean entropy %.3f nats against a loss of %.4f",
		1+delta, depth, all.entropy/n, at(1))

	cols := []tally{d.all, d.first, d.repeated}
	row := func(name string, f func(c tally, n float64) string) {
		t.Helper()
		line.Reset()
		for _, c := range cols {
			fmt.Fprintf(&line, "%-24s", f(c, float64(c.n)))
		}
		t.Logf("  %-40s%s", name, line.String())
	}
	t.Logf("  %-40s%-24s%-24s%s", "", "all ids", "names, first", "names, repeated")
	row("predictions", func(c tally, _ float64) string { return fmt.Sprint(c.n) })
	row("loss at τ = 1, nats", func(c tally, n float64) string { return fmt.Sprintf("%.4f", c.nll[unitTau]/n) })
	row("mean probability of the true id", func(c tally, n float64) string { return fmt.Sprintf("%.3f", c.p/n) })
	row("the true id is the top-1 / 5 / 40", func(c tally, n float64) string {
		return fmt.Sprintf("%.3f / %.3f / %.3f", float64(c.top[0])/n, float64(c.top[1])/n, float64(c.top[2])/n)
	})
	row("mass outside the top 40", func(c tally, n float64) string { return fmt.Sprintf("%.4f", c.outside/n) })
	row("entropy, nats", func(c tally, n float64) string { return fmt.Sprintf("%.3f", c.entropy/n) })
	for i, p := range distNuclei {
		row(fmt.Sprintf("nucleus %g: the true id inside, size", p), func(c tally, n float64) string {
			return fmt.Sprintf("%.3f, %.1f", float64(c.in[i])/n, float64(c.size[i])/n)
		})
	}

	story, eps := n/float64(d.stories), all.outside/n
	t.Logf("  derivation 4: a story of %.0f ids draws %.1f ids from outside the top 40, and none with probability %.2g",
		story, story*eps, math.Exp(-story*eps))
	keep, top1 := d.repeated.p/float64(d.repeated.n), float64(d.repeated.top[0])/float64(d.repeated.n)
	t.Logf("  names: five more mentions keep a name with probability %.3f⁵ = %.3f at τ = 1, and %.3f⁵ = %.3f if the most probable id were drawn",
		keep, math.Pow(keep, 5), top1, math.Pow(top1, 5))
	names := slices.SortedFunc(maps.Keys(d.names), func(a, b string) int { return cmp.Or(d.names[b]-d.names[a], strings.Compare(a, b)) })
	line.Reset()
	for _, name := range names[:min(len(names), 15)] {
		fmt.Fprintf(&line, " %q %d", name, d.names[name])
	}
	t.Logf("  the names counted most, of %d mentions of %d names:%s", d.first.n+d.repeated.n, len(names), line.String())

	line.Reset()
	for i := range d.start {
		lo, hi := bucketSpan(i, d.T)
		if lo == hi {
			fmt.Fprintf(&line, "%9d", lo)
		} else {
			fmt.Fprintf(&line, "%9s", fmt.Sprintf("%d–%d", lo, hi))
		}
	}
	t.Logf("  %-40s%s", "loss by context, nats", line.String())
	for _, by := range []struct {
		name string
		ms   []mean
	}{{"at random places", d.random}, {"from a story's start", d.start}} {
		line.Reset()
		for _, a := range by.ms {
			fmt.Fprintf(&line, "%9.4f", a.value())
		}
		t.Logf("  %-40s%s", by.name, line.String())
	}
}

// distStories and distWindows are how many val stories and windows at random
// places TestDistribution reads of each model.
const distStories, distWindows = 2000, 500

// TestDistribution is the experiment of step 9 of tasks/09-inference.md (D11,
// derivations 4 and 5): what the distributions of S (s27.ckpt), the wider M
// (mw85.ckpt) and the Polish M (plm.ckpt) say on val, which the planning
// measurement read on M alone (Reference values). Each reads distStories val
// stories, or all of its val if it holds fewer, from their start
// (storyWindows), and distWindows windows at random places (randomWindows),
// drawn with seed 1:
//
//  1. the loss against τ from 0.5 to 1.2, and the least τ of derivation 5;
//  2. the rank of the true id, the mass outside the top 40, the nuclei and the
//     entropy;
//  3. the same at names, at their first and their repeated mention;
//  4. the loss against the length of the context, on the random windows;
//  5. the loss against the position in the story, on the stories.
//
// It draws the loss against τ, against the context and against the position.
// Each checkpoint skips without its file or its corpus. About 5 minutes, under
// LLM_LONG:
//
//	LLM_LONG=1 LLM_CHARTS=tasks/09-inference go test -v -run 'TestDistribution$' ./internal/recipe
func TestDistribution(t *testing.T) {
	testutil.LongExperiment(t)
	var temps, randoms, starts []plot.Series
	for _, ck := range []struct{ file, label string }{{"s27.ckpt", "S"}, {"mw85.ckpt", "M wider"}, {"plm.ckpt", "Polish M"}} {
		t.Run(ck.file, func(t *testing.T) {
			x, c := resumed(t, ck.file)
			m := x.Model.(*gpt.Model)
			tt := m.Config.T
			d := measure(m, c, storyWindows(c, tt, distStories, 1), randomWindows(c, tt, distWindows, 1))
			logDistribution(t, ck.label, d)
			temp, random, start := distSeries(ck.label, d)
			temps, randoms, starts = append(temps, temp), append(randoms, random), append(starts, start)
		})
	}
	drawDistribution(t, temps, randoms, starts)
}
