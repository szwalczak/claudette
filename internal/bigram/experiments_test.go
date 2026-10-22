package bigram

import (
	"cmp"
	"math"
	"slices"
	"testing"

	"llm/internal/tensor"
	"llm/internal/testutil"
)

var corpora = []string{"shakespeare", "pan-tadeusz"}

// bits converts nats to bits.
func bits(nats float64) float64 { return nats / math.Ln2 }

// sweep returns the train and val loss of the model probs(α) for every α.
func sweep(probs func(alpha float64) *tensor.Tensor, text realText, alphas []float64) (train, val []float64) {
	for _, alpha := range alphas {
		p := probs(alpha)
		train = append(train, NLL(p, text.train))
		val = append(val, NLL(p, text.val))
	}
	return train, val
}

// argmin returns the index of the smallest x (the first one on a tie).
func argmin(xs []float64) int { return slices.Index(xs, slices.Min(xs)) }

// unigramProbs returns the V×V matrix whose rows are all the same smoothed
// unigram distribution of ids, P(j) = (nⱼ + α)/(n + αV), where nⱼ is the number
// of occurrences of j: a model that ignores the previous character.
func unigramProbs(ids []int, v int, alpha float64) *tensor.Tensor {
	n := make([]int, v)
	for _, id := range ids {
		n[id]++
	}
	p := tensor.New(v, v)
	for i := range v {
		for j := range v {
			p.Data[i*v+j] = float32((float64(n[j]) + alpha) / (float64(len(ids)) + alpha*float64(v)))
		}
	}
	return p
}

// TestSmoothing sweeps the additive constant α (derivation 3): the train loss
// rises with α, and the val loss is +Inf at α = 0 (a pair never seen in
// training), falls, and rises again.
func TestSmoothing(t *testing.T) {
	testutil.Experiment(t)
	alphas := []float64{0, 0.01, 0.1, 0.5, 1, 2}
	for _, name := range corpora {
		t.Run(name, func(t *testing.T) {
			text := loadText(t, name)
			c := Count(text.train, text.v)
			train, val := sweep(c.Probs, text, alphas)
			t.Logf("%s: V = %d, ln V = %.4f nats", name, text.v, math.Log(float64(text.v)))
			for k, alpha := range alphas {
				t.Logf("  alpha %-5v train %.4f  val %.4f", alpha, train[k], val[k])
			}

			for k := 1; k < len(train); k++ {
				if !(train[k] > train[k-1]) {
					t.Errorf("train loss does not rise with alpha: %v", train)
				}
			}
			if !math.IsInf(val[0], 1) {
				t.Errorf("val loss at alpha 0 = %v, want +Inf", val[0])
			}
			if best := argmin(val); best <= 1 || best == len(alphas)-1 {
				t.Errorf("val loss is smallest at alpha = %v, want an interior minimum: %v", alphas[best], val)
			} else {
				t.Logf("  best alpha on val: %v (%.4f nats, %.3f bits)", alphas[best], val[best], bits(val[best]))
			}
		})
	}
}

// TestLadder is the ladder of models with more and more context: uniform
// (nothing), unigram (the letter frequencies), bigram (the previous character).
// Each smoothed model uses the α that is best on val, from the same grid.
func TestLadder(t *testing.T) {
	testutil.Experiment(t)
	alphas := []float64{0.01, 0.1, 0.5, 1, 2}
	for _, name := range corpora {
		t.Run(name, func(t *testing.T) {
			text := loadText(t, name)
			lnV := math.Log(float64(text.v))
			c := Count(text.train, text.v)

			// Train loss at α = 0 (what training can reach); val loss at the best α.
			unigram := func(alpha float64) *tensor.Tensor { return unigramProbs(text.train, text.v, alpha) }
			uniTrain := NLL(unigram(0), text.train)
			_, uniVal := sweep(unigram, text, alphas)
			biTrain := NLL(c.Probs(0), text.train)
			_, biVal := sweep(c.Probs, text, alphas)
			uniBest, biBest := uniVal[argmin(uniVal)], biVal[argmin(biVal)]

			t.Logf("%s (nats, bits per character):", name)
			t.Logf("  uniform  train %.4f (%.3f)  val %.4f (%.3f)", lnV, bits(lnV), lnV, bits(lnV))
			t.Logf("  unigram  train %.4f (%.3f)  val %.4f (%.3f)  alpha %v", uniTrain, bits(uniTrain), uniBest, bits(uniBest), alphas[argmin(uniVal)])
			t.Logf("  bigram   train %.4f (%.3f)  val %.4f (%.3f)  alpha %v", biTrain, bits(biTrain), biBest, bits(biBest), alphas[argmin(biVal)])

			if !(biTrain < uniTrain && uniTrain < lnV) {
				t.Errorf("train losses do not fall down the ladder: %v, %v, %v", lnV, uniTrain, biTrain)
			}
			if !(biBest < uniBest && uniBest < lnV) {
				t.Errorf("val losses do not fall down the ladder: %v, %v, %v", lnV, uniBest, biBest)
			}
		})
	}
}

// ngram is the experiment-only counting model with a context of k characters:
// a map from the last k ids to a row of V counts. For k = 1 it is Counts.
type ngram struct {
	k, v   int
	rows   map[uint64]int // context → index of its row
	counts []int32        // the rows of V counts, in order of first appearance
	totals []int32        // Nᵢ of every row
}

// contextKey is the k ids before position t as one number in base v.
func contextKey(ids []int, t, k, v int) uint64 {
	var key uint64
	for _, id := range ids[t-k : t] {
		key = key*uint64(v) + uint64(id)
	}
	return key
}

func newNgram(ids []int, k, v int) *ngram {
	m := &ngram{k: k, v: v, rows: map[uint64]int{}}
	for t := k; t < len(ids); t++ {
		key := contextKey(ids, t, k, v)
		r, ok := m.rows[key]
		if !ok {
			r = len(m.totals)
			m.rows[key] = r
			m.counts = append(m.counts, make([]int32, v)...)
			m.totals = append(m.totals, 0)
		}
		m.counts[r*v+ids[t]]++
		m.totals[r]++
	}
	return m
}

// scored is a text prepared for scoring: for every position t ≥ k the row of
// its context (−1 if the model has never seen it) and the id that follows.
type scored struct{ row, next []int }

func (m *ngram) prepare(ids []int) scored {
	var s scored
	for t := m.k; t < len(ids); t++ {
		r, ok := m.rows[contextKey(ids, t, m.k, m.v)]
		if !ok {
			r = -1
		}
		s.row = append(s.row, r)
		s.next = append(s.next, ids[t])
	}
	return s
}

// nll is the mean negative log-likelihood with the smoothing of Probs; a context
// that was never seen has no data and gives the uniform row.
func (m *ngram) nll(s scored, alpha float64) float64 {
	var sum float64
	for n, r := range s.row {
		if r < 0 {
			sum += math.Log(float64(m.v))
			continue
		}
		p := (float64(m.counts[r*m.v+s.next[n]]) + alpha) / (float64(m.totals[r]) + alpha*float64(m.v))
		sum -= math.Log(p)
	}
	return sum / float64(len(s.row))
}

// unseen returns the share of positions whose context the model has never seen.
func (s scored) unseen() float64 {
	n := 0
	for _, r := range s.row {
		if r < 0 {
			n++
		}
	}
	return float64(n) / float64(len(s.row))
}

// TestContextLength is the stretch experiment: a counting model with a context
// of k = 1 … 6 characters, each smoothed with the α that is best on val. The
// number of possible contexts grows as V^k while the text stays the same
// length, so a growing share of the contexts is rare or never seen: the train
// loss keeps falling, but the gain on val shrinks and then turns negative. This
// is the problem that the learned representations of the next phases solve.
func TestContextLength(t *testing.T) {
	testutil.Experiment(t)
	const maxK = 6
	alphas := []float64{0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1}
	for _, name := range corpora {
		t.Run(name, func(t *testing.T) {
			text := loadText(t, name)
			t.Logf("%s: V = %d", name, text.v)
			var trainLoss, valLoss, unseen []float64
			for k := 1; k <= maxK; k++ {
				m := newNgram(text.train, k, text.v)
				train, val := m.prepare(text.train), m.prepare(text.val)
				var tr, va []float64
				for _, alpha := range alphas {
					tr = append(tr, m.nll(train, alpha))
					va = append(va, m.nll(val, alpha))
				}
				best := argmin(va)
				trainLoss, valLoss, unseen = append(trainLoss, tr[best]), append(valLoss, va[best]), append(unseen, val.unseen())
				t.Logf("  k = %d: %7d of %12.0f contexts seen, %5.2f%% of val positions unseen; alpha %-5v train %.4f  val %.4f",
					k, len(m.rows), math.Pow(float64(text.v), float64(k)), 100*val.unseen(), alphas[best], tr[best], va[best])

				if k == 1 { // the same model as Counts, scored by the other code
					c := Count(text.train, text.v)
					got, want := m.nll(val, 0.1), NLL(c.Probs(0.1), text.val)
					if !(math.Abs(got-want) <= 1e-5) {
						t.Errorf("k = 1 gives val loss %v, Counts gives %v", got, want)
					}
				}
			}
			bestK := argmin(valLoss) + 1
			t.Logf("  val loss is smallest at k = %d (%.4f), against %.4f at k = 1", bestK, valLoss[bestK-1], valLoss[0])

			descending := func(a, b float64) int { return cmp.Compare(b, a) }
			if !slices.IsSortedFunc(trainLoss, descending) {
				t.Errorf("train loss does not fall with k: %v", trainLoss)
			}
			if !slices.IsSorted(unseen) {
				t.Errorf("the share of unseen contexts does not grow with k: %v", unseen)
			}
			if bestK == maxK || bestK == 1 {
				t.Errorf("val loss does not turn up within k ≤ %d: %v", maxK, valLoss)
			}
		})
	}
}

// TestSampleSeeds repeats the check of TestSampleCorpus for 8 seeds and logs how
// far the sample's loss is from the train loss (the planning run:
// −0.0006 … +0.0017 for Shakespeare, −0.0001 … +0.0019 for Pan Tadeusz).
func TestSampleSeeds(t *testing.T) {
	testutil.Experiment(t)
	for _, name := range corpora {
		t.Run(name, func(t *testing.T) {
			text := loadText(t, name)
			var gaps []float64
			var condZ, letterZ float64
			for seed := uint64(1); seed <= 8; seed++ {
				s := sampleCorpus(t, text, seed)
				s.check(t)
				gaps = append(gaps, s.gap)
				condZ, letterZ = max(condZ, s.condZ), max(letterZ, s.letterZ)
			}
			t.Logf("%s: loss gap over 8 seeds %+.5f … %+.5f; largest z: transitions %.2f, letters %.2f",
				name, slices.Min(gaps), slices.Max(gaps), condZ, letterZ)
		})
	}
}

// TestSamples is for reading: 300 characters from each rung of the ladder of
// TestLadder, in both languages, from the same seed. The better the loss, the
// more the text looks like the language.
func TestSamples(t *testing.T) {
	testutil.Experiment(t)
	for _, name := range corpora {
		t.Run(name, func(t *testing.T) {
			text := loadText(t, name)
			c := Count(text.train, text.v)
			models := []struct {
				name string
				p    *tensor.Tensor
			}{
				{"uniform", Count(nil, text.v).Probs(0)},
				{"unigram", unigramProbs(text.train, text.v, 0)},
				{"bigram, alpha 0", c.Probs(0)},
				{"bigram, alpha 1", c.Probs(1)},
			}
			for _, m := range models {
				sample, err := text.tok.Decode(Sample(m.p, tensor.NewRNG(1), startID(t, text), 300))
				if err != nil {
					t.Fatal(err)
				}
				t.Logf("%s, %s, train loss %.3f nats:\n%s", name, m.name, NLL(m.p, text.train), sample)
			}
		})
	}
}
