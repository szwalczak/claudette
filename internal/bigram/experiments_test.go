package bigram

import (
	"cmp"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"

	"llm/internal/dataset"
	"llm/internal/tensor"
	"llm/internal/testutil"
)

var corpora = []string{"shakespeare", "pan-tadeusz"}

// bits converts nats to bits.
func bits(nats float64) float64 { return nats / math.Ln2 }

// sweep returns the loss of the model probs(α) on the train and the val ids,
// for every α.
func sweep(probs func(alpha float64) *tensor.Tensor, trainIDs, valIDs []int, alphas []float64) (train, val []float64) {
	for _, alpha := range alphas {
		p := probs(alpha)
		train = append(train, NLL(p, trainIDs))
		val = append(val, NLL(p, valIDs))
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
			train, val := sweep(c.Probs, text.train, text.val, alphas)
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
			_, uniVal := sweep(unigram, text.train, text.val, alphas)
			biTrain := NLL(c.Probs(0), text.train)
			_, biVal := sweep(c.Probs, text.train, text.val, alphas)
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
// a map from the last k ids to a row of V counts. For k = 1 it is Counts, for
// k = 0 the unigram (every context is the empty one).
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

// newNgram counts the targets ids[t] at the positions t ≥ k in pos (as CountAt
// does for k = 1), each in the row of its context ids[t−k : t].
func newNgram(ids, pos []int, k, v int) *ngram {
	m := &ngram{k: k, v: v, rows: map[uint64]int{}}
	for _, t := range pos {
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

// scored is a text prepared for scoring: for every position t ≥ k to score, the
// row of its context (−1 if the model has never seen it) and the target ids[t].
type scored struct{ row, next []int }

func (m *ngram) prepare(ids, pos []int) scored {
	s := scored{make([]int, len(pos)), make([]int, len(pos))}
	for n, t := range pos {
		r, ok := m.rows[contextKey(ids, t, m.k, m.v)]
		if !ok {
			r = -1
		}
		s.row[n], s.next[n] = r, ids[t]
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
				trainPos := span(k, len(text.train))
				m := newNgram(text.train, trainPos, k, text.v)
				train, val := m.prepare(text.train, trainPos), m.prepare(text.val, span(k, len(text.val)))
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
// TestLadder, in both languages, from the same seed, and from the neural model
// next to the counting one (step 8). The better the loss, the more the text
// looks like the language.
func TestSamples(t *testing.T) {
	testutil.Experiment(t)
	for _, name := range corpora {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			text := loadText(t, name)
			c := Count(text.train, text.v)
			neural := NewModel(text.v)
			neural.Train(c.Pairs(), Pairs{}, 30, 3000, 3000)
			models := []struct {
				name string
				p    *tensor.Tensor
			}{
				{"uniform", Count(nil, text.v).Probs(0)},
				{"unigram", unigramProbs(text.train, text.v, 0)},
				{"bigram, alpha 0", c.Probs(0)},
				{"bigram, alpha 1", c.Probs(1)},
				{"neural bigram, 3000 steps at lr 30 (cmd/bigram's defaults)", neural.Probs()},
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

// trainRuns trains a new model on train for each learning rate, all at once
// (the runs share nothing but the read-only pairs), and returns their logs.
func trainRuns(train, val Pairs, v int, rates []float32, steps, every int) [][]Point {
	logs := make([][]Point, len(rates))
	var wg sync.WaitGroup
	for k, lr := range rates {
		wg.Go(func() { logs[k] = NewModel(v).Train(train, val, lr, steps, every) })
	}
	wg.Wait()
	return logs
}

// lambdaMax returns the largest eigenvalue of H = diag(p) − ppᵀ, the Hessian of
// cross-entropy in the logits (derivation 6), by power iteration followed by
// the Rayleigh quotient xᵀHx. H is positive semi-definite and Hx is
// pⱼ(xⱼ − p·x), so no matrix is formed.
func lambdaMax(p []float64) float64 {
	hx := func(x []float64) []float64 {
		var dot float64
		for j := range x {
			dot += p[j] * x[j]
		}
		y := make([]float64, len(x))
		for j := range x {
			y[j] = p[j] * (x[j] - dot)
		}
		return y
	}
	x := make([]float64, len(p))
	for j := range x {
		x[j] = float64(j + 1) // not orthogonal to the top eigenvector in practice
	}
	for range 1000 {
		y := hx(x)
		var norm float64
		for _, yj := range y {
			norm += yj * yj
		}
		if norm == 0 {
			return 0
		}
		for j := range x {
			x[j] = y[j] / math.Sqrt(norm)
		}
	}
	var quotient float64
	for j, yj := range hx(x) {
		quotient += x[j] * yj
	}
	return quotient
}

// curvature returns maxᵢ (Nᵢ/N)·λ_max(diag(P̂ᵢ) − P̂ᵢP̂ᵢᵀ), the largest eigenvalue of
// the Hessian of the train loss at the counting model (derivation 8: the rows
// decouple), and the row it comes from. Gradient descent near the minimum is
// stable for lr < 2/curvature. Derivation 8's bound puts λ_max ≤ ½ instead.
func curvature(c *Counts) (float64, int) {
	mle := c.Probs(0)
	var worst float64
	var row int
	for i, share := range rowShares(c) { // a row without data has share 0
		p := make([]float64, c.V)
		for j := range p {
			p[j] = float64(mle.Data[i*c.V+j])
		}
		if h := share * lambdaMax(p); h > worst {
			worst, row = h, i
		}
	}
	return worst, row
}

// halfUnit is half a unit in the last digit of a printed number: the
// tolerance of a value that rounds to it, such as 0.0005 for "0.176".
func halfUnit(printed string) float64 {
	_, decimals, _ := strings.Cut(printed, ".")
	return 0.5 * math.Pow(10, -float64(len(decimals)))
}

// TestLearningRate is experiments 7(a) and 7(b), on the weighted pairs of both
// corpora: the gap between the train loss and its minimum, the counting
// model's (derivation 8), for lr = 3, 10, 30, 100 over 3,000 steps. Every rate
// here is below the local threshold of TestStabilityThreshold, so the loss
// falls at every step. The planning simulation's gaps are reproduced to the
// digits it printed; the gap depends on lr·t; and it falls about as 1/t.
func TestLearningRate(t *testing.T) {
	testutil.Experiment(t)
	rates := []float32{3, 10, 30, 100}
	reference := map[string]map[float32][3]string{ // gaps after 100, 1000, 3000 steps
		"shakespeare": {10: {"0.386", "0.064", "0.023"}, 30: {"0.176", "0.0234", "0.0083"}},
		"pan-tadeusz": {10: {"0.515", "0.085", "0.032"}, 30: {"0.234", "0.032", "0.0118"}},
	}
	for _, name := range corpora {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			text := loadText(t, name)
			c := Count(text.train, text.v)
			train := c.Pairs()
			minimum := NLL(c.Probs(0), text.train)
			logs := trainRuns(train, Pairs{}, text.v, rates, 3000, 1)
			logOf := map[float32][]Point{}
			for k, lr := range rates {
				logOf[lr] = logs[k]
			}
			gap := func(lr float32, step int) float64 { return logOf[lr][step].Train - minimum }
			t.Logf("%s: gap to the counting train loss %.4f", name, minimum)
			for _, lr := range rates {
				log := logOf[lr]
				t.Logf("  lr %3v: t = 10: %.4f, 100: %.4f, 1000: %.5f, 3000: %.5f", lr, gap(lr, 10), gap(lr, 100), gap(lr, 1000), gap(lr, 3000))
				if up := rises(log, len(text.train)-1); len(up) > 0 {
					t.Errorf("lr %v: the loss rose at steps %v", lr, up)
				}
			}

			for lr, gaps := range reference[name] {
				for k, step := range []int{100, 1000, 3000} {
					want, _ := strconv.ParseFloat(gaps[k], 64)
					if got := gap(lr, step); !(math.Abs(got-want) <= halfUnit(gaps[k])) {
						t.Errorf("lr %v, t = %d: gap %.5f, the planning simulation %s", lr, step, got, gaps[k])
					}
				}
			}
			// lr·t = 30,000 three ways, and 3,000 four ways.
			for _, same := range [][][2]int{{{10, 3000}, {30, 1000}, {100, 300}}, {{3, 1000}, {10, 300}, {30, 100}, {100, 30}}} {
				var parts []string
				var gaps []float64
				for _, run := range same {
					gaps = append(gaps, gap(float32(run[0]), run[1]))
					parts = append(parts, fmt.Sprintf("lr %d, t = %d: %.5f", run[0], run[1], gaps[len(gaps)-1]))
				}
				spread := (slices.Max(gaps) - slices.Min(gaps)) / slices.Min(gaps)
				t.Logf("  lr·t = %d: %s (spread %.1f%%)", same[0][0]*same[0][1], strings.Join(parts, "; "), 100*spread)
				if same[0][0]*same[0][1] == 30000 && !(spread <= 0.01) {
					t.Errorf("at lr·t = 30,000 the gaps differ by %.1f%%, want ≤ 1%%", 100*spread)
				}
			}
			// 1/t: from t = 1000 to 3000 the gap falls about 3 times; lr·t·gap
			// levels off.
			fall := gap(30, 1000) / gap(30, 3000)
			t.Logf("  lr 30: the gap falls %.2f times from t = 1000 to 3000; lr·t·gap at lr·t = 3·10⁴, 9·10⁴, 3·10⁵: %.0f, %.0f, %.0f",
				fall, 3e4*gap(30, 1000), 9e4*gap(30, 3000), 3e5*gap(100, 3000))
			if !(fall >= 2.5 && fall <= 3) {
				t.Errorf("the gap falls %.2f times from t = 1000 to 3000, want 2.5 to 3", fall)
			}
			if g := gap(30, 3000); !(g <= 0.02) {
				t.Errorf("lr 30, 3,000 steps: gap %v, want ≤ 0.02 (done-when item 2)", g)
			}
		})
	}
}

// TestStabilityThreshold is the rest of experiment 7(a): where gradient descent
// stops descending. Derivation 8's guarantee is lr < 4/maxᵢ(Nᵢ/N), from the
// worst curvature λ_max(H) ≤ ½. Near the minimum the curvature of row i is
// (Nᵢ/N)·λ_max(diag(P̂ᵢ) − P̂ᵢP̂ᵢᵀ), and gradient descent is stable for lr below 2
// over the largest of these. 10% below that, the loss falls at every one of
// 1,000 steps; 10% above, it rises.
func TestStabilityThreshold(t *testing.T) {
	testutil.Experiment(t)
	for _, name := range corpora {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			text := loadText(t, name)
			c := Count(text.train, text.v)
			h, row := curvature(c)
			threshold := 2 / h
			char, _ := text.tok.Decode([]int{row})
			t.Logf("%s: bound 4/maxᵢ(Nᵢ/N) = %.1f; curvature at the minimum %.4f (row %q), so 2/curvature = %.1f",
				name, descentBound(c), h, char, threshold)
			rates := []float32{float32(0.9 * threshold), float32(1.1 * threshold)}
			logs := trainRuns(c.Pairs(), Pairs{}, text.v, rates, 1000, 1)
			below, above := rises(logs[0], len(text.train)-1), rises(logs[1], len(text.train)-1)
			first := -1
			if len(above) > 0 {
				first = above[0]
			}
			t.Logf("  lr %.1f: the loss rose %d times; lr %.1f: %d times, first at step %d", rates[0], len(below), rates[1], len(above), first)
			if len(below) > 0 || len(above) == 0 {
				t.Errorf("lr 0.9 × %.1f rose %d times, lr 1.1 × it %d times; want 0 and some", threshold, len(below), len(above))
			}
		})
	}
}

// klRows returns, for every row with data, KL(P̂ᵢ ‖ pᵢ) = Σⱼ P̂ᵢⱼ ln(P̂ᵢⱼ/pᵢⱼ): how far
// the model's row is from the counting row, in nats. Row i adds (Nᵢ/N)·KLᵢ to
// the gap (derivation 8); a row without data gets NaN.
func klRows(c *Counts, p *tensor.Tensor) []float64 {
	mle := c.Probs(0)
	shares := rowShares(c)
	kl := make([]float64, c.V)
	for i := range c.V {
		if shares[i] == 0 {
			kl[i] = math.NaN()
			continue
		}
		for j := range c.V {
			if q := float64(mle.Data[i*c.V+j]); q > 0 {
				kl[i] += q * math.Log(q/float64(p.Data[i*c.V+j]))
			}
		}
	}
	return kl
}

// trainCheckpoints trains m on train at lr up to each checkpoint in turn,
// logging every 100 steps (the checkpoints are multiples of 100), and returns
// the whole log with the steps counted from the start, and m's Probs at each
// checkpoint. Train goes on from the current W, so the segments are one run;
// the first point of a segment repeats the last point of the one before, and
// is dropped.
func trainCheckpoints(m *Model, train, val Pairs, lr float32, checkpoints []int) (log []Point, probs []*tensor.Tensor) {
	done := 0
	for _, step := range checkpoints {
		segment := m.Train(train, val, lr, step-done, 100)
		if len(log) > 0 {
			segment = segment[1:]
		}
		for _, p := range segment {
			p.Step += done
			log = append(log, p)
		}
		done = step
		probs = append(probs, m.Probs())
	}
	return log, probs
}

// TestTrainingDynamics is experiments 7(b) to 7(d) from one long run on each
// corpus, at lr = 100 (below both thresholds) for 30,000 steps, which is
// lr·t = 3·10⁶, a hundred thousand steps at lr = 30:
//
//   - (b) lr·t·gap at the checkpoints, for the 1/t of derivation 8;
//   - (c) the rows: KL(P̂ᵢ ‖ pᵢ) of the most frequent and the rarest rows;
//   - (d) the val loss along the way, against the best smoothed counting model
//     (smoothedVal): the model stopped at its best val step is smoothed, since
//     it still puts mass on pairs it has not seen.
func TestTrainingDynamics(t *testing.T) {
	testutil.Experiment(t)
	const lr = 100
	checkpoints := []int{100, 1000, 3000, 10000, 30000}
	for _, name := range corpora {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			text := loadText(t, name)
			c := Count(text.train, text.v)
			train, val := c.Pairs(), Count(text.val, text.v).Pairs()
			minimum := NLL(c.Probs(0), text.train)

			order := make([]int, c.V) // rows with data, most frequent first
			shares := rowShares(c)
			for i := range order {
				order[i] = i
			}
			slices.SortStableFunc(order, func(a, b int) int { return cmp.Compare(shares[b], shares[a]) })
			order = slices.DeleteFunc(order, func(i int) bool { return shares[i] == 0 })
			top, rare := order[:10], order[len(order)-10:]

			log, probs := trainCheckpoints(NewModel(text.v), train, val, lr, checkpoints)
			kls := make([][]float64, len(checkpoints))
			for k, p := range probs {
				kls[k] = klRows(c, p)
			}

			// (b)
			var scaled []string
			for _, step := range checkpoints {
				g := log[slices.IndexFunc(log, func(p Point) bool { return p.Step == step })].Train - minimum
				scaled = append(scaled, fmt.Sprintf("%.0f", float64(lr*step)*g))
			}
			t.Logf("%s: lr·t·gap at t = %v: %s", name, checkpoints, strings.Join(scaled, ", "))

			// (c)
			describe := func(rows []int) string {
				var parts []string
				for _, i := range rows {
					char, _ := text.tok.Decode([]int{i})
					parts = append(parts, fmt.Sprintf("%q %.4f%%: %.3f / %.3f / %.4f",
						char, 100*shares[i], kls[0][i], kls[1][i], kls[3][i]))
				}
				return strings.Join(parts, "\n    ")
			}
			t.Logf("  KL of a row at t = 100 / 1000 / 10000, most frequent rows:\n    %s", describe(top[:5]))
			t.Logf("  rarest rows:\n    %s", describe(rare[5:]))
			median := func(rows []int, kl []float64) float64 {
				values := make([]float64, len(rows))
				for k, i := range rows {
					values[k] = kl[i]
				}
				slices.Sort(values)
				return (values[len(values)/2-1] + values[len(values)/2]) / 2
			}
			for k, step := range checkpoints {
				mt, mr := median(top, kls[k]), median(rare, kls[k])
				t.Logf("  t = %5d: median KL of the 10 most frequent rows %.5f, of the 10 rarest %.4f", step, mt, mr)
				if !(mt < mr) {
					t.Errorf("t = %d: the frequent rows are not ahead: %v against %v", step, mt, mr)
				}
			}

			// (d)
			bestCounting, _ := smoothedVal(text.train, text.val, text.v)
			best := 0
			for k, p := range log {
				if p.Val < log[best].Val {
					best = k
				}
			}
			last := log[len(log)-1]
			t.Logf("  val: best %.5f at t = %d (lr·t = %.1e), %.5f at t = %d; best smoothed counting %.5f; difference %+.5f",
				log[best].Val, log[best].Step, float64(lr*log[best].Step), last.Val, last.Step, bestCounting, log[best].Val-bestCounting)
			if !(last.Val > log[best].Val) {
				t.Errorf("the val loss has not turned up by t = %d", last.Step)
			}
			if !(math.Abs(log[best].Val-bestCounting) <= 0.005) {
				t.Errorf("early-stopped val %v, best counting %v: want within 0.005", log[best].Val, bestCounting)
			}
		})
	}
}

// BenchmarkStep is experiment 7(e): one step of gradient descent (LossGrad and
// the update of Train) on Shakespeare's train text, per example (AllPairs,
// 1,003,853 rows of logits) and weighted (Counts.Pairs, 1,380 rows).
//
//	go test -run '^$' -bench Step -benchtime 10x ./internal/bigram
func BenchmarkStep(b *testing.B) {
	text := loadText(b, "shakespeare")
	for _, name := range []string{"AllPairs", "Counts.Pairs"} {
		p := pairSets(text.train, text.v)[name]
		b.Run(name, func(b *testing.B) {
			m := NewModel(text.v)
			for b.Loop() {
				m.LossGrad(p)
				for i, g := range m.Grad.Data { // the update of Train
					m.W.Data[i] -= 30 * g
				}
			}
		})
	}
}

// smoothedVal returns the val loss of the counting model of train at the best α
// of TestSmoothing's grid widened by 5, and that α.
func smoothedVal(train, val []int, v int) (float64, float64) {
	alphas := []float64{0.01, 0.1, 0.5, 1, 2, 5}
	_, losses := sweep(Count(train, v).Probs, train, val, alphas)
	best := argmin(losses)
	return losses[best], alphas[best]
}

// TestLanguages is done-when item 4: English against Polish, with the counting
// model (the minimum of the neural one, step 7). The loss in bits per
// character, times characters per byte, is the loss in bits per byte of
// UTF-8; Polish spends 2 bytes on ą, ę, ł, ż, …, so per byte it looks more
// predictable even where per character it is less: the conversion measures the
// encoding, not the language.
func TestLanguages(t *testing.T) {
	testutil.Experiment(t)
	type row struct{ val, perByte float64 }
	results := map[string]row{}
	for _, name := range corpora {
		text := loadText(t, name)
		perByte := float64(text.chars) / float64(text.bytes)
		train := NLL(Count(text.train, text.v).Probs(0), text.train)
		val, alpha := smoothedVal(text.train, text.val, text.v)
		lnV := math.Log(float64(text.v))
		t.Logf("%s: V = %d, ln V = %.4f nats = %.3f bits; %d characters in %d bytes, %.4f characters per byte",
			name, text.v, lnV, bits(lnV), text.chars, text.bytes, perByte)
		for _, l := range []struct {
			what string
			nats float64
		}{{"train, alpha 0", train}, {fmt.Sprintf("val, alpha %v", alpha), val}} {
			t.Logf("  %-14s %.4f nats = %.3f bits per character = %.3f bits per byte",
				l.what, l.nats, bits(l.nats), bits(l.nats)*perByte)
		}
		results[name] = row{val, perByte}
	}
	en, pl := results["shakespeare"], results["pan-tadeusz"]
	if !(pl.val > en.val && bits(pl.val)*pl.perByte < bits(en.val)*en.perByte) {
		t.Errorf("val: Polish %.4f against English %.4f nats per character; per byte %.3f against %.3f bits;"+
			" want Polish higher per character and lower per byte", pl.val, en.val, bits(pl.val)*pl.perByte, bits(en.val)*en.perByte)
	}
}

// TestCorpusSize asks whether the 2.5× smaller Pan Tadeusz is at a
// disadvantage: Shakespeare's train text cut to Pan Tadeusz's 401,077
// characters, scored on the same val text by the best smoothed counting model.
// Which part is kept matters more than how much: the val text (the end of the
// file) is most like the text just before it. The whole text cut to Pan
// Tadeusz's length and split again is also logged; its val text is another
// passage, so its loss does not compare.
func TestCorpusSize(t *testing.T) {
	testutil.Experiment(t)
	full := loadText(t, "shakespeare")
	polish := loadText(t, "pan-tadeusz")
	cut := len(polish.train)
	cutTrain, cutVal := dataset.Split(slices.Concat(full.train, full.val)[:polish.chars], 0.1)
	losses := map[string]float64{}
	for _, run := range []struct {
		name       string
		train, val []int
	}{
		{"all of train", full.train, full.val},
		{"its beginning", full.train[:cut], full.val},
		{"its end", full.train[len(full.train)-cut:], full.val},
		{"text cut", cutTrain, cutVal},
	} {
		val, alpha := smoothedVal(run.train, run.val, full.v)
		n := unseenPairs(Count(run.train, full.v), run.val)
		t.Logf("%-13s train %7d, val %6d characters: val loss %.4f (alpha %v); val pairs unseen in train %4d (%.2f%%)",
			run.name, len(run.train), len(run.val), val, alpha, n, 100*float64(n)/float64(len(run.val)-1))
		losses[run.name] = val
	}
	if !(losses["its end"] < losses["its beginning"] && losses["its beginning"] > losses["all of train"]) {
		t.Errorf("val losses %v: want the beginning of train worse than all of it and than its end", losses)
	}
}
