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

// TestGradCheckStep measures the error of the gradient check (derivation 9)
// against the step h, on the weighted N(0, 3²) batch of TestSoftmaxCEGradCheck,
// dividing by the realized step and by the nominal 2h. The realized error is the
// truncation, h²/6·|f‴|, down to the rounding of g to float32, 2⁻²⁵·|g|. The
// nominal one also carries the rounding of xᵢ ± h to float32, up to ulp(xᵢ)/2h
// relative, which grows as h shrinks: at gradStep it would fail a correct
// gradient.
func TestGradCheckStep(t *testing.T) {
	testutil.Experiment(t)
	logits, y, w := gradBatch()
	_, dz := lossAndGrad(logits, y, w)
	f := func() float64 { return softmaxCE(logits, y, w, nil) }
	steps := []float64{1e-1, 1e-2, 1e-3, 1e-4, 1e-5}
	var realized, nominal []float64
	for _, h := range steps {
		var errR, errN float64
		for i := range logits.Data {
			r, n := centralDiff32(f, logits.Data, i, h)
			errR = max(errR, math.Abs(float64(dz.Data[i])-r))
			errN = max(errN, math.Abs(float64(dz.Data[i])-n))
		}
		realized, nominal = append(realized, errR), append(nominal, errN)
		t.Logf("h = %.0e: largest error %.2e (realized step), %.2e (nominal step)", h, errR, errN)
	}

	if ratio := realized[0] / realized[1]; !(ratio >= 50 && ratio <= 200) {
		t.Errorf("from h = 0.1 to 0.01 the error falls %.1f times, want about 100 (h²)", ratio)
	}
	if floor := realized[len(steps)-1]; !(floor <= 0x1p-25) {
		t.Errorf("error %v at h = %v, want the float32 rounding of g, ≤ 2⁻²⁵", floor, steps[len(steps)-1])
	}
	at := slices.Index(steps, gradStep)
	if !(realized[at] <= gradTol/100 && nominal[at] > gradTol) {
		t.Errorf("at h = %v: error %v (realized), %v (nominal); want the first far below %v and the second above it",
			gradStep, realized[at], nominal[at], gradTol)
	}
}

// naiveCE64 is −ln softmax(z)_y the textbook way, in float64: the exponentials
// of the raw logits, their sum, p, and then its log (derivation 5).
func naiveCE64(z []float32, y int) float64 {
	var s float64
	for _, x := range z {
		s += math.Exp(float64(x))
	}
	return -math.Log(math.Exp(float64(z[y])) / s)
}

// naiveCE32 is naiveCE64 in float32: every exponential, the sum, p and the log
// are rounded to float32. Go has no float32 exp; the float64 one rounded to
// float32 is what a correctly rounded float32 exp would return.
func naiveCE32(z []float32, y int) float32 {
	exp := func(x float32) float32 { return float32(math.Exp(float64(x))) }
	var s float32
	for _, x := range z {
		s += exp(x)
	}
	return -float32(math.Log(float64(exp(z[y]) / s)))
}

// naiveResult tallies the naive losses of one precision against softmaxCE.
type naiveResult struct {
	broken int     // rows with a loss of ±Inf or NaN
	maxErr float64 // the largest |naive − stable| over the other rows
}

func (r *naiveResult) add(naive, stable float64) {
	if math.IsNaN(naive) || math.IsInf(naive, 0) {
		r.broken++
		return
	}
	r.maxErr = max(r.maxErr, math.Abs(naive-stable))
}

// TestNaiveSoftmax (derivation 5): the loss of 1,000 rows of 65 logits from
// N(0, scale²), computed naively in float32 and float64 against softmaxCE. The
// naive form breaks when the exponentials overflow, above 88.7 in float32 and
// 709.8 in float64: the sum becomes +Inf, so p is 0 (loss +Inf) or Inf/Inf
// (NaN). It is also wrong when they underflow: p = 0 for a target whose logit
// is far below the others.
func TestNaiveSoftmax(t *testing.T) {
	testutil.Experiment(t)
	const b, v = 1000, 65
	var broken32, broken64 []int // per scale
	for _, scale := range []float32{1, 10, 100, 1000} {
		logits, y := randomBatch(8, b, v, scale)
		var r32, r64 naiveResult
		var mean float64
		for k := range b {
			row := logits.Data[k*v : (k+1)*v]
			stable := softmaxCE(tensor.FromSlice(row, 1, v), y[k:k+1], nil, nil)
			if math.IsNaN(stable) || math.IsInf(stable, 0) {
				t.Fatalf("scale %v, row %d: softmaxCE gives %v", scale, k, stable)
			}
			mean += stable / b
			r32.add(float64(naiveCE32(row, y[k])), stable)
			r64.add(naiveCE64(row, y[k]), stable)
		}
		t.Logf("scale %4v: mean loss %8.3f; float32 %4d rows broken, largest error of the rest %.1e; float64 %4d broken, %.1e",
			scale, mean, r32.broken, r32.maxErr, r64.broken, r64.maxErr)
		broken32, broken64 = append(broken32, r32.broken), append(broken64, r64.broken)
		if scale == 1 && !(r32.maxErr <= 1e-5 && r64.maxErr <= 1e-12) {
			t.Errorf("scale 1: the naive losses are off by %v (float32) and %v (float64)", r32.maxErr, r64.maxErr)
		}
	}
	// The scales 1, 10, 100, 1000: float32 breaks first at 100, float64 at 1000.
	if broken32[1] != 0 || broken32[2] == 0 {
		t.Errorf("float32 broken rows per scale %v, want none at 10 and some at 100", broken32)
	}
	if broken64[2] != 0 || broken64[3] == 0 {
		t.Errorf("float64 broken rows per scale %v, want none at 100 and some at 1000", broken64)
	}

	// The two failures on one row: overflow (NaN or +Inf) and underflow (+Inf).
	for _, c := range []struct {
		z []float32
		y int
	}{{[]float32{1000, 0}, 0}, {[]float32{1000, 0}, 1}, {[]float32{-1000, 0}, 0}} {
		t.Logf("logits %v, target %d: naive %v, softmaxCE %v",
			c.z, c.y, naiveCE64(c.z, c.y), softmaxCE(tensor.FromSlice(c.z, 1, 2), []int{c.y}, nil, nil))
	}
}

// BenchmarkOneHot times the two routes of derivation 7 for B = 4096 pairs over
// V = 65 (the Shakespeare vocabulary), each over its useful part: the model's
// gather and scatter-add (B·V copies and adds, on one core) against
// tensor.MatMul with the one-hot matrix X and with Xᵀ (B·V² multiply-adds; at
// this size MatMul runs on every core). X and Xᵀ are built once, outside the
// timing, so the matrix products are timed alone.
//
//	go test -run '^$' -bench OneHot ./internal/bigram
func BenchmarkOneHot(b *testing.B) {
	const batch, v = 4096, 65
	rng := tensor.NewRNG(1)
	m := randomModel(1, v)
	x := make([]int, batch)
	for k := range x {
		x[k] = int(rng.Float64() * v)
	}
	dz := tensor.Randn(rng, batch, v)
	onehot := oneHot(x, v)
	onehotT := onehot.Transpose(0, 1).Contiguous()
	b.Run("forward/gather", func(b *testing.B) {
		for b.Loop() {
			m.gather(x)
		}
	})
	b.Run("forward/matmul", func(b *testing.B) {
		for b.Loop() {
			tensor.MatMul(onehot, m.W)
		}
	})
	b.Run("backward/scatter-add", func(b *testing.B) {
		for b.Loop() {
			m.scatterAdd(x, dz)
		}
	})
	b.Run("backward/matmul", func(b *testing.B) {
		for b.Loop() {
			tensor.MatMul(onehotT, dz)
		}
	})
}
