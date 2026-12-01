package mlp

import (
	"cmp"
	"fmt"
	"io"
	"maps"
	"math"
	"slices"
	"strings"
	"sync"
	"testing"
	"unicode"

	"tolk/internal/bigram"
	"tolk/internal/dataset"
	"tolk/internal/optim"
	"tolk/internal/plot"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
	"tolk/internal/trainer"
)

// The experiments of step 9 of tasks/04-mlp.md: the MLP against the counting
// models of step 1, and what it learned. Every model trains as cmd/mlp trains
// by default (D7): 50,000 steps of B = 64 at η = 0.3, η/10 from step 40,000,
// seeds 1 (initialization) and 2 (batches). All are long (D11), and one go
// test trains each model once (trainedModel): the main model of each corpus
// serves four experiments.

// counting holds the val losses of the counting models of step 1 with a
// context of k = 1 … 6 characters, each at the best α of the grid, on the
// split of D1 from MaxContext. internal/bigram's TestBaselines computes them
// and checks them to the 4 decimals given here.
var counting = map[string][]float64{
	"shakespeare": {2.4604, 1.9415, 1.6249, 1.6004, 1.8297, 2.2001},
	"pan-tadeusz": {2.5531, 2.1625, 1.9921, 2.1936, 2.6908, 3.2053},
}

// trained holds the runs of trainedModel by corpus and shape.
var trained = struct {
	sync.Mutex
	runs map[runKey]*run
}{runs: map[runKey]*run{}}

type runKey struct {
	corpus string
	cfg    Config
}

// run is one training run: the model and the last point of its log.
type run struct {
	once sync.Once
	m    *Model
	end  trainer.Point
}

// trainedModel returns a model of the shape cfg trained on c as cmd/mlp
// trains by default, and the last point of its log. The log has points only
// at step 0 and at the end: the others cost an evaluation each and change
// nothing else, so the end is what cmd/mlp prints. A model trained before in
// this go test is returned as it is, and calls for one that is training wait
// for it. The model is shared: read it, or run it from one goroutine at a
// time (Forward keeps its input, D3).
func trainedModel(c *corpus, cfg Config) (*Model, trainer.Point) {
	trained.Lock()
	key := runKey{c.name, cfg}
	r := trained.runs[key]
	if r == nil {
		r = &run{}
		trained.runs[key] = r
	}
	trained.Unlock()
	r.once.Do(func() {
		const steps = 50000
		r.m = New(cfg, tensor.NewRNG(1))
		r.end = last(trainer.Run(r.m, c.ids, c.split.Train, c.split.Val.List(), optim.NewSGD(r.m.Params(), 0, 0),
			trainer.Config{Batch: 64, Steps: steps, Every: steps, LR: optim.Drop(0.3, steps*4/5), Seed: 2}))
	})
	return r.m, r.end
}

// bothCorpora returns Shakespeare and Pan Tadeusz, or skips t if either has
// not been fetched.
func bothCorpora(t *testing.T) []*corpus {
	t.Helper()
	return []*corpus{loadCorpus(t, "shakespeare", 0), loadCorpus(t, "pan-tadeusz", 0)}
}

// TestContextLength is experiment (a) of step 9: the MLP with a context of
// n = 1, 2, 3, 4, 6, 8, 12, 16 (d = 16, H = 256, tanh) on both corpora, next
// to the counting models of step 1 with k = n. Counting has its minimum at
// k = 4 (Shakespeare) and k = 3 (Pan Tadeusz) and then climbs, by 0.60 and
// 1.21 nats to k = 6, since most long contexts of val were never seen in
// train. The MLP's size grows linearly in n (derivation 1), and its
// embeddings let an unseen context borrow from similar ones: in the planning
// simulation its best n was 6 and 4, and n = 16 cost it only 0.08 and 0.15
// nats. Done-when item 2: the main model (n = 8) at least 0.5 nats below the
// bigram; at every n where counting is past its minimum (6 in Shakespeare, 4
// and 6 in Pan Tadeusz) the MLP below counting. And n = 1 is a bigram model
// (derivation 1): within about 0.01 of the counted bigram.
func TestContextLength(t *testing.T) {
	testutil.LongExperiment(t)
	contexts := []int{1, 2, 3, 4, 6, 8, 12, 16}
	corpora := bothCorpora(t)
	ends := make([][]trainer.Point, len(corpora)) // by corpus and context
	params := make([][]int, len(corpora))
	t.Run("runs", func(t *testing.T) {
		for i, c := range corpora {
			ends[i], params[i] = make([]trainer.Point, len(contexts)), make([]int, len(contexts))
			for j, n := range contexts {
				t.Run(fmt.Sprintf("%s/n=%d", c.name, n), func(t *testing.T) {
					t.Parallel()
					cfg := mainModel(c.tok.Size(), "tanh")
					cfg.Context = n
					var m *Model
					m, ends[i][j] = trainedModel(c, cfg)
					params[i][j] = m.NumParams()
				})
			}
		}
	})

	x := make([]float64, len(contexts))
	for j, n := range contexts {
		x[j] = float64(n)
	}
	var series []plot.Series
	for i, c := range corpora {
		count := counting[c.name]
		mlpVal, countVal := make([]float64, len(contexts)), make([]float64, len(contexts))
		for j, n := range contexts {
			e := ends[i][j]
			mlpVal[j], countVal[j] = e.Val, math.NaN()
			against := ""
			if n <= len(count) {
				countVal[j] = count[n-1]
				against = fmt.Sprintf("   counting, k = %d: %.4f (%+.4f)", n, count[n-1], e.Val-count[n-1])
			}
			t.Logf("%s, n = %2d: %5d parameters, train %.4f  val %.4f  gap %.4f%s",
				c.name, n, params[i][j], e.Train, e.Val, e.Val-e.Train, against)
		}
		series = append(series, plot.Series{Name: "MLP, " + c.name, Y: mlpVal}, plot.Series{Name: "counting, " + c.name, Y: countVal})

		bigramVal, best := count[0], slices.Index(count, slices.Min(count))+1
		for j, n := range contexts {
			val := ends[i][j].Val
			switch {
			case n == 1 && !(math.Abs(val-bigramVal) <= 0.02):
				t.Errorf("%s: n = 1 ends at %.4f, want within 0.02 of the bigram's %.4f", c.name, val, bigramVal)
			case n == 8 && !(val <= bigramVal-0.5):
				t.Errorf("%s: the main model ends at %.4f, want at least 0.5 below the bigram's %.4f", c.name, val, bigramVal)
			case n > best && n <= len(count) && !(val < count[n-1]):
				t.Errorf("%s: n = %d ends at %.4f, want below counting's %.4f past its minimum at k = %d", c.name, n, val, count[n-1], best)
			}
		}
	}
	chart(t, "context-length", "Val loss against the context: the MLP (d = 16, H = 256, tanh) and counting (k ≤ 6)",
		"characters of context", "val loss (nats)", x, series)
}

// TestActivationAndWidth is experiment (b) of step 9: the main model (n = 8,
// d = 16) with tanh and with GELU (D6), each with H = 256 and 512, on both
// corpora. The planning simulation: tanh 1.6409 and 1.9772, GELU 1.6018 and
// 1.9236, and GELU with H = 512 1.5496 (Shakespeare). Done-when item 2: the
// best MLP beats the best counting model of any context, 1.6004 (Shakespeare,
// k = 4) and 1.9921 (Pan Tadeusz, k = 3).
func TestActivationAndWidth(t *testing.T) {
	testutil.LongExperiment(t)
	variants := []struct {
		act    string
		hidden int
	}{{"tanh", 256}, {"gelu", 256}, {"tanh", 512}, {"gelu", 512}}
	corpora := bothCorpora(t)
	ends := make([][]trainer.Point, len(corpora))
	params := make([][]int, len(corpora))
	t.Run("runs", func(t *testing.T) {
		for i, c := range corpora {
			ends[i], params[i] = make([]trainer.Point, len(variants)), make([]int, len(variants))
			for j, vr := range variants {
				t.Run(fmt.Sprintf("%s/%s/H=%d", c.name, vr.act, vr.hidden), func(t *testing.T) {
					t.Parallel()
					cfg := mainModel(c.tok.Size(), vr.act)
					cfg.Hidden = vr.hidden
					var m *Model
					m, ends[i][j] = trainedModel(c, cfg)
					params[i][j] = m.NumParams()
				})
			}
		}
	})
	for i, c := range corpora {
		vals := make([]float64, len(variants))
		for j, vr := range variants {
			e := ends[i][j]
			vals[j] = e.Val
			t.Logf("%s, %s, H = %d: %6d parameters, train %.4f  val %.4f  gap %.4f",
				c.name, vr.act, vr.hidden, params[i][j], e.Train, e.Val, e.Val-e.Train)
		}
		best, bestCount := slices.Index(vals, slices.Min(vals)), slices.Min(counting[c.name])
		t.Logf("%s: the best, %s with H = %d, at %.4f, %+.4f against the best counting model's %.4f",
			c.name, variants[best].act, variants[best].hidden, vals[best], vals[best]-bestCount, bestCount)
		if !(vals[best] < bestCount) {
			t.Errorf("%s: the best MLP ends at %.4f, want below the best counting model's %.4f", c.name, vals[best], bestCount)
		}
	}
}

// TestLanguages is experiment (c) of step 9 (D12): the main model on
// Shakespeare, on Pan Tadeusz, and on Shakespeare cut to Pan Tadeusz's
// 445,642 characters, in nats, bits per character and bits per byte, with
// the gap between val and train. Phase 3 found that bits per byte measure the
// encoding (Polish letters take two bytes) and that which passage is scored
// mattered more than the language; the chunked split (D1) leaves the language
// and the amount of text. In the planning simulation (at a constant rate) the
// cut raised Shakespeare's gap from 0.08 to Pan Tadeusz's 0.17: the larger gap
// of the Polish model is the smaller corpus, not the language.
func TestLanguages(t *testing.T) {
	testutil.LongExperiment(t)
	corpora := bothCorpora(t)
	corpora = append(corpora, loadCorpus(t, "shakespeare", len(corpora[1].ids)))
	ends := make([]trainer.Point, len(corpora))
	t.Run("runs", func(t *testing.T) {
		for i, c := range corpora {
			t.Run(c.name, func(t *testing.T) {
				t.Parallel()
				_, ends[i] = trainedModel(c, mainModel(c.tok.Size(), "tanh"))
			})
		}
	})
	for i, c := range corpora {
		e, s := ends[i], c.split
		baseline, _ := baseline(c.ids, s.Train, s.Val, c.tok.Size())
		perByte := float64(len(c.ids)) / float64(c.bytes)
		t.Logf("%s: %d characters, %.4f per byte, V = %d; train %.4f  val %.4f nats (bigram %.4f), "+
			"val %.3f bits per character, %.3f per byte; gap %.4f",
			c.name, len(c.ids), perByte, c.tok.Size(), e.Train, e.Val, baseline,
			e.Val/math.Ln2, e.Val/math.Ln2*perByte, e.Val-e.Train)
	}
	if whole, cut := ends[0].Val-ends[0].Train, ends[2].Val-ends[2].Train; !(cut > whole) {
		t.Errorf("Shakespeare's gap is %.4f, cut %.4f: want a larger gap with less text", whole, cut)
	}
}

// TestEmbeddings is experiment (d) of step 9: what the embeddings learned.
// A model with d = 2 (n = 8, H = 256, tanh) draws its table C as a labelled
// scatter, a point per character, on each corpus; the prediction: vowels
// together, capitals apart from lower case, and space, newline and
// punctuation apart from letters. The spread of each group, the mean distance
// between two of its points over the mean distance between any two, puts a
// number on "together" (below 1). Then the nearest neighbours of a few
// characters among the rows of C in the main model (d = 16), by cosine
// similarity (neighbours), against the same at initialization; the
// prediction: ą's nearest is ę, not a.
func TestEmbeddings(t *testing.T) {
	testutil.LongExperiment(t)
	corpora := bothCorpora(t)
	vowels := map[string]string{"shakespeare": "aeiou", "pan-tadeusz": "aąeęioóuy"}
	probes := map[string]string{"shakespeare": "aeitAT.? \n", "pan-tadeusz": "aąeęoózżlł"}
	flat := make([]*Model, len(corpora))        // d = 2
	full := make([]*Model, len(corpora))        // the main model, d = 16
	ends := make([]trainer.Point, len(corpora)) // of flat
	t.Run("runs", func(t *testing.T) {
		for i, c := range corpora {
			t.Run(c.name+"/d=2", func(t *testing.T) {
				t.Parallel()
				cfg := mainModel(c.tok.Size(), "tanh")
				cfg.Emb = 2
				flat[i], ends[i] = trainedModel(c, cfg)
			})
			t.Run(c.name+"/main", func(t *testing.T) {
				t.Parallel()
				full[i], _ = trainedModel(c, mainModel(c.tok.Size(), "tanh"))
			})
		}
	})
	for i, c := range corpora {
		chars := make([]string, c.tok.Size())
		for id := range chars {
			s, err := c.tok.Decode([]int{id})
			if err != nil {
				t.Fatal(err)
			}
			chars[id] = s
		}
		table := flat[i].Emb.Table.W
		points := make([]plot.Point, len(chars))
		for id, ch := range chars {
			points[id] = plot.Point{X: float64(table.Data[2*id]), Y: float64(table.Data[2*id+1]), Label: label(ch)}
		}
		t.Logf("%s, d = 2: %d parameters, train %.4f  val %.4f", c.name, flat[i].NumParams(), ends[i].Train, ends[i].Val)
		all := spread(points)
		for _, g := range []struct {
			name string
			in   func(r rune) bool
		}{
			{"lower-case vowels", func(r rune) bool { return strings.ContainsRune(vowels[c.name], r) }},
			{"lower-case consonants", func(r rune) bool {
				return unicode.IsLower(r) && !strings.ContainsRune(vowels[c.name], r)
			}},
			{"capitals", unicode.IsUpper},
			{"the rest", func(r rune) bool { return !unicode.IsLetter(r) }},
		} {
			var group []plot.Point
			var labels strings.Builder
			for id, ch := range chars {
				if g.in([]rune(ch)[0]) {
					group = append(group, points[id])
					labels.WriteString(label(ch))
				}
			}
			t.Logf("  %-21s spread %.2f: %s", g.name, spread(group)/all, labels.String())
		}
		testutil.DrawChart(t, "embedding-2d-"+c.name, func(w io.Writer) error {
			return plot.Scatter(w, fmt.Sprintf("The embeddings of a d = 2 model on %s (val %.4f)", c.name, ends[i].Val), points)
		})

		// The neighbours are looked for among the characters that occur at
		// least 1,000 times. A rarer one gets few and small updates, so its row
		// stays near its random draw of D5, and random directions in 16
		// dimensions have cosines of about ±0.25 (1/√d), the largest of 60
		// about 0.6: rare characters crowded the first lists by chance. The
		// same lists in the main model's start measure that chance.
		counts := make([]int, len(chars))
		for _, id := range c.ids {
			counts[id]++
		}
		var frequent []int
		for id, n := range counts {
			if n >= 1000 {
				frequent = append(frequent, id)
			}
		}
		start := New(full[i].Config, tensor.NewRNG(1))
		var chance float64
		for _, ch := range probes[c.name] {
			id, err := c.tok.Encode(string(ch))
			if err != nil {
				t.Fatal(err)
			}
			near, cos := neighbours(full[i].Emb.Table.W, id[0], frequent, 3)
			var list []string
			for k, n := range near {
				list = append(list, fmt.Sprintf("%s %.2f", label(chars[n]), cos[k]))
			}
			_, first := neighbours(start.Emb.Table.W, id[0], frequent, 1)
			chance += first[0]
			t.Logf("%s, main model: nearest to %s: %s (at initialization %.2f)", c.name, label(string(ch)), strings.Join(list, ", "), first[0])
		}
		t.Logf("%s: %d characters occur 1,000 times or more; at initialization the nearest of them has a cosine of %.2f on average",
			c.name, len(frequent), chance/float64(len([]rune(probes[c.name]))))
	}
}

// label returns a character as a chart and a log write it: a space as ␣, a
// newline as ↵, and any other character as it is.
func label(ch string) string {
	switch ch {
	case " ":
		return "␣"
	case "\n":
		return "↵"
	}
	return ch
}

// spread returns the mean distance between two of the points, over every
// pair, or NaN for fewer than two.
func spread(points []plot.Point) float64 {
	var sum float64
	var pairs int
	for i, p := range points {
		for _, q := range points[:i] {
			sum += math.Hypot(p.X-q.X, p.Y-q.Y)
			pairs++
		}
	}
	return sum / float64(pairs)
}

// neighbours returns the k ids of among whose rows of table (V×d) are nearest
// to the row of id by cosine similarity, cos(u, w) = u·w/(‖u‖‖w‖), most
// similar first, and their similarities; id itself is left out. Cosine
// compares directions and ignores lengths: two characters that the next layer
// reads alike point the same way, whatever the length that training left them.
func neighbours(table *tensor.Tensor, id int, among []int, k int) (ids []int, cos []float64) {
	d := table.Shape[1]
	row := func(i int) []float32 { return table.Data[i*d : (i+1)*d] }
	dot := func(a, b []float32) float64 {
		var s float64
		for j := range a {
			s += float64(a[j]) * float64(b[j])
		}
		return s
	}
	sim := map[int]float64{}
	for _, i := range among {
		if i != id {
			sim[i] = dot(row(id), row(i)) / math.Sqrt(dot(row(id), row(id))*dot(row(i), row(i)))
			ids = append(ids, i)
		}
	}
	slices.SortStableFunc(ids, func(a, b int) int { return cmp.Compare(sim[b], sim[a]) })
	ids = ids[:min(k, len(ids))]
	for _, i := range ids {
		cos = append(cos, sim[i])
	}
	return ids, cos
}

// TestNeighbours: the most similar first, by direction alone (the lengths of
// both rows divide out, so no row has length 1), only among the ids given, the
// row itself left out, and at most as many as there are others.
func TestNeighbours(t *testing.T) {
	table := tensor.FromSlice([]float32{
		2, 0, // 0
		0, 3, // 1: orthogonal to 0
		4, 0.2, // 2: nearly 0's direction, twice as long
		-3, 0, // 3: opposite to 0
		0.5, 0, // 4: 0's direction exactly, a quarter as long
	}, 5, 2)
	ids, cos := neighbours(table, 0, []int{0, 1, 2, 3}, 3)
	if want := []int{2, 1, 3}; !slices.Equal(ids, want) {
		t.Errorf("neighbours of 0 = %v, want %v", ids, want)
	}
	want := []float64{2 / math.Hypot(2, 0.1), 0, -1}
	for k := range want {
		if !(math.Abs(cos[k]-want[k]) <= 1e-7) {
			t.Errorf("similarities %v, want %v", cos, want)
		}
	}
	if ids, _ := neighbours(table, 1, []int{0, 1, 2, 3, 4}, 10); len(ids) != 4 || slices.Contains(ids, 1) {
		t.Errorf("neighbours of 1 = %v, want the 4 others", ids)
	}
	if ids, _ := neighbours(table, 0, []int{1, 4}, 1); !slices.Equal(ids, []int{4}) {
		t.Errorf("the neighbour of 0 among 1 and 4 = %v, want 4", ids)
	}
}

// TestSpread: the mean over every pair, each pair once; a single point has no
// pair.
func TestSpread(t *testing.T) {
	tests := []struct {
		name   string
		points []plot.Point
		want   float64
	}{
		{"two points", []plot.Point{{X: 1, Y: 1}, {X: 4, Y: 5}}, 5},
		{"a right triangle with legs 1", []plot.Point{{X: 0, Y: 0}, {X: 1, Y: 0}, {X: 0, Y: 1}}, (2 + math.Sqrt2) / 3},
		{"a point twice", []plot.Point{{X: 0, Y: 0}, {X: 0, Y: 0}, {X: 0, Y: 3}}, 2},
	}
	for _, tt := range tests {
		if got := spread(tt.points); !(math.Abs(got-tt.want) <= 1e-15) {
			t.Errorf("%s: spread = %v, want %v", tt.name, got, tt.want)
		}
	}
	if got := spread([]plot.Point{{X: 1, Y: 2}}); !math.IsNaN(got) {
		t.Errorf("one point: spread = %v, want NaN", got)
	}
}

// TestSamples is experiment (e) of step 9: 300 characters of each main model
// after "\n" (padded to the context, D9) with the seed 3 that cmd/mlp uses by
// default, so that they begin `go run ./cmd/mlp`'s sample; next to the
// counted bigram's (the baseline: α best on val), from "\n" with the same
// seed. Both draw one u per character, so they read the same u's. Phase 3's
// bigram made syllable-sized pieces and real words only when they were
// short. A number for the difference: the share of the words of 20,000
// sampled characters (runs of letters, lower-cased) that are words of the
// corpus.
func TestSamples(t *testing.T) {
	testutil.LongExperiment(t)
	const shown, long = 300, 20000
	for _, c := range bothCorpora(t) {
		t.Run(c.name, func(t *testing.T) {
			m, _ := trainedModel(c, mainModel(c.tok.Size(), "tanh"))
			s, v := c.split, c.tok.Size()
			_, alpha := baseline(c.ids, s.Train, s.Val, v)
			p := bigram.CountAt(dataset.Ints(c.ids), s.Train.List(), v).Probs(alpha)
			newline, err := c.tok.Encode("\n")
			if err != nil {
				t.Fatal(err)
			}
			text, err := c.tok.Decode(dataset.Ints(c.ids))
			if err != nil {
				t.Fatal(err)
			}
			vocabulary := known(text)
			var shares []float64 // the bigram's, then the MLP's
			for _, model := range []struct {
				name   string
				sample func(n int) string
			}{
				{fmt.Sprintf("counted bigram, alpha %v", alpha), func(n int) string {
					sample, err := c.tok.Decode(bigram.Sample(p, tensor.NewRNG(3), newline[0], n))
					if err != nil {
						t.Fatal(err)
					}
					return sample
				}},
				{"MLP, the main model", func(n int) string { return sampleText(t, c, m, n) }},
			} {
				sample := model.sample(long)
				share, n := realShare(sample, vocabulary)
				shares = append(shares, share)
				t.Logf("%s, %s: %.1f%% of %d words of %d characters are words of the corpus; its first %d characters:\n%s",
					c.name, model.name, 100*share, n, long, shown, string([]rune(sample)[:shown]))
			}
			if bi, mlp := shares[0], shares[1]; !(mlp > bi) {
				t.Errorf("%.3f of the MLP's words are real, %.3f of the bigram's: want more", mlp, bi)
			}
		})
	}
}

// words returns the words of s: its runs of letters, lower-cased.
func words(s string) []string {
	return strings.FieldsFunc(strings.ToLower(s), func(r rune) bool { return !unicode.IsLetter(r) })
}

// TestWords: Polish letters are letters, capitals are lowered, and anything
// else (spaces, newlines, punctuation, an apostrophe, a dash) ends a word.
func TestWords(t *testing.T) {
	got := words("Żółw, O'er\nGĘŚ—ąb!  ")
	if want := []string{"żółw", "o", "er", "gęś", "ąb"}; !slices.Equal(got, want) {
		t.Errorf("words = %q, want %q", got, want)
	}
}

// known returns the set of the words of text (words).
func known(text string) map[string]bool {
	set := map[string]bool{}
	for _, w := range words(text) {
		set[w] = true
	}
	return set
}

// realShare returns the share of the words of s (words) that are in set, and
// their number: NaN of 0 if s has none.
func realShare(s string, set map[string]bool) (share float64, n int) {
	ws := words(s)
	var real int
	for _, w := range ws {
		if set[w] {
			real++
		}
	}
	return float64(real) / float64(len(ws)), len(ws)
}

// TestRealShare: the words of "Not to be, or to be" are not, to, be and or;
// of "to bee or not to", four of the five are among them; "?!" has no words.
func TestRealShare(t *testing.T) {
	set := known("Not to be, or to be")
	if want := map[string]bool{"not": true, "to": true, "be": true, "or": true}; !maps.Equal(set, want) {
		t.Errorf("known = %v, want %v", set, want)
	}
	if share, n := realShare("to bee or not to", set); share != 0.8 || n != 5 {
		t.Errorf("realShare = %v of %d words, want 0.8 of 5", share, n)
	}
	if share, n := realShare("?!", set); !math.IsNaN(share) || n != 0 {
		t.Errorf("realShare of no words = %v of %d, want NaN of 0", share, n)
	}
}

// sampleText returns n characters that m samples with the seed 3 after a
// prompt of newlines as long as its context, decoded by c's tokenizer: the
// start of cmd/mlp's default sample (phase 4's D9).
func sampleText(t *testing.T, c *corpus, m *Model, n int) string {
	t.Helper()
	newline, err := c.tok.Encode("\n")
	if err != nil {
		t.Fatal(err)
	}
	text, err := c.tok.Decode(dataset.Ints(m.Sample(tensor.NewRNG(3), dataset.Uint16s(slices.Repeat(newline, m.Config.Context)), n, nil)))
	if err != nil {
		t.Fatal(err)
	}
	return text
}
