package bigram

import (
	"math"
	"slices"
	"testing"

	"llm/internal/dataset"
	"llm/internal/testutil"
)

// The counting baselines of phase 4 (step 1 of tasks/04-mlp.md): the models of
// phase 3, counted and scored at the target positions of the chunked split.

// baselineAlphas is the grid of α of phase 4's counting baselines.
var baselineAlphas = []float64{0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 2}

// ladderRow is what TestBaselines records for one counting model.
type ladderRow struct {
	train      float64 // loss at the train positions, α = 0
	val, alpha float64 // loss at the val positions, at the best α of baselineAlphas
	unseen     float64 // the share of val positions whose context train never had, in %
}

// bestAlpha returns the smallest val(α) over baselineAlphas, and its α.
func bestAlpha(val func(alpha float64) float64) (loss, alpha float64) {
	vals := make([]float64, len(baselineAlphas))
	for i, alpha := range baselineAlphas {
		vals[i] = val(alpha)
	}
	best := argmin(vals)
	return vals[best], baselineAlphas[best]
}

// fitNgram counts the model with a context of k characters at the train
// positions of s and scores it at the train and val positions.
func fitNgram(ids []int, s dataset.Positions, k, v int) (*ngram, ladderRow) {
	m := newNgram(ids, s.Train, k, v)
	train, val := m.prepare(ids, s.Train), m.prepare(ids, s.Val)
	loss, alpha := bestAlpha(func(alpha float64) float64 { return m.nll(val, alpha) })
	return m, ladderRow{m.nll(train, 0), loss, alpha, 100 * val.unseen()}
}

// bigramBaseline is the val loss of the bigram counted at the train positions
// of s, at the best α of baselineAlphas: the baseline of done-when item 2 of
// tasks/04-mlp.md.
func bigramBaseline(ids []int, s dataset.Positions, v int) (val, alpha float64) {
	c := CountAt(ids, s.Train, v)
	return bestAlpha(func(alpha float64) float64 { return NLLAt(c.Probs(alpha), ids, s.Val) })
}

// contiguousSplit is D1's comparison: the first 80% of the positions are
// train, the next 10% val and the rest test, as in the planning simulation.
func contiguousSplit(total int) dataset.Positions {
	a := total * 8 / 10
	b := a + total/10
	return dataset.Positions{Train: span(0, a), Val: span(a, b), Test: span(b, total)}
}

// TestBaselines is the experiment of step 1 of tasks/04-mlp.md: the counting
// ladder of phase 3 (k = 0 is the unigram, k = 1 the bigram, then contexts up
// to k = 6) counted at the train positions of the chunked split (D1) from
// position 16 on, and scored at its val positions; and the same on a
// contiguous 80/10/10 split. These are the baselines that the MLP must beat
// (done-when item 2). The planning simulation counted them with other code, so
// the numbers must agree to the 4 decimals (2 for the shares) that its table
// prints. No test position is read (D1).
func TestBaselines(t *testing.T) {
	testutil.Experiment(t)
	tests := []struct {
		name       string
		ladder     [7]ladderRow // k = 0 … 6, on the chunked split
		contiguous [7]float64   // val at its best α, on the contiguous split
		contexts   []int        // distinct contexts in the chunked train part, if known
	}{
		{"shakespeare", [7]ladderRow{
			{3.3164, 3.3014, 0.001, 0},
			{2.4518, 2.4604, 0.01, 0},
			{1.9035, 1.9415, 0.03, 0},
			{1.4884, 1.6249, 0.03, 0.21},
			{1.2066, 1.6004, 0.03, 1.77},
			{0.9680, 1.8297, 0.03, 6.89},
			{0.7421, 2.2001, 0.03, 17.20},
		}, [7]float64{3.3074, 2.4950, 2.0235, 1.7312, 1.7174, 1.9549, 2.3287},
			[]int{1, 65, 1396, 11171, 47301, 127239, 248081}},
		{"pan-tadeusz", [7]ladderRow{
			{3.3903, 3.3924, 0.001, 0},
			{2.5452, 2.5531, 0.03, 0},
			{2.1035, 2.1625, 0.03, 0.04},
			{1.6559, 1.9921, 0.03, 0.82},
			{1.1938, 2.1936, 0.03, 5.58},
			{0.7689, 2.6908, 0.03, 18.95},
			{0.4650, 3.2053, 0.03, 39.14},
		}, [7]float64{3.3899, 2.5722, 2.1959, 2.0473, 2.2766, 2.7971, 3.3092}, nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			text := loadText(t, tt.name)
			chunked := dataset.ChunkSplit(len(text.ids), 1000, 0.1, 0.1, 1).From(16)
			contiguous := contiguousSplit(len(text.ids)).From(16)
			t.Logf("%s: V = %d, uniform %.4f nats; train / val positions: chunked %d / %d, contiguous %d / %d",
				tt.name, text.v, math.Log(float64(text.v)), len(chunked.Train), len(chunked.Val), len(contiguous.Train), len(contiguous.Val))
			for k, want := range tt.ladder {
				m, got := fitNgram(text.ids, chunked, k, text.v)
				_, cont := fitNgram(text.ids, contiguous, k, text.v)
				t.Logf("  k = %d: %6d contexts; train %.4f  val %.4f (alpha %-5v) %5.2f%% unseen; contiguous: train %.4f  val %.4f (alpha %v)",
					k, len(m.rows), got.train, got.val, got.alpha, got.unseen, cont.train, cont.val, cont.alpha)

				// Half a unit of the last printed decimal.
				if !(math.Abs(got.train-want.train) <= 5e-5) || !(math.Abs(got.val-want.val) <= 5e-5) ||
					got.alpha != want.alpha || !(math.Abs(got.unseen-want.unseen) <= 5e-3) {
					t.Errorf("k = %d, chunked: %+v, want %+v", k, got, want)
				}
				if !(math.Abs(cont.val-tt.contiguous[k]) <= 5e-5) {
					t.Errorf("k = %d, contiguous: val %.5f, want %.4f", k, cont.val, tt.contiguous[k])
				}
				if tt.contexts != nil && len(m.rows) != tt.contexts[k] {
					t.Errorf("k = %d: %d distinct contexts in train, want %d", k, len(m.rows), tt.contexts[k])
				}

				if k == 1 { // the same model as CountAt, scored by the other code
					c := CountAt(text.ids, chunked.Train, text.v)
					if want := NLLAt(c.Probs(got.alpha), text.ids, chunked.Val); !(math.Abs(got.val-want) <= 1e-5) {
						t.Errorf("k = 1 gives val loss %v, CountAt and NLLAt give %v", got.val, want)
					}
					if train, ent := NLLAt(c.Probs(0), text.ids, chunked.Train), entropyLoss(c); !(math.Abs(train-ent) <= 1e-6) {
						t.Errorf("train loss %.7f differs from the average row entropy %.7f", train, ent)
					}
				}
			}
		})
	}
}

// TestBaselineSpread is the rest of step 1's experiment: the bigram baseline
// over the seeds 1 … 8 of the split, for chunks of 100, 1,000 and 10,000
// characters (D1's choice of the chunk size). Larger chunks are fewer units to
// shuffle, so the val loss spreads more between seeds. The ranges are the
// planning simulation's, to 4 decimals and the rounding of Probs to float32.
func TestBaselineSpread(t *testing.T) {
	testutil.Experiment(t)
	chunks := []int{100, 1000, 10000}
	tests := []struct {
		name   string
		ranges [3][2]float64 // the lowest and the highest val loss, by chunk size
	}{
		{"shakespeare", [3][2]float64{{2.4493, 2.4563}, {2.4508, 2.4617}, {2.4495, 2.4689}}},
		{"pan-tadeusz", [3][2]float64{{2.5486, 2.5603}, {2.5395, 2.5555}, {2.5489, 2.5701}}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			text := loadText(t, tt.name)
			var spreads []float64
			for i, chunk := range chunks {
				var vals []float64
				for seed := uint64(1); seed <= 8; seed++ {
					val, _ := bigramBaseline(text.ids, dataset.ChunkSplit(len(text.ids), chunk, 0.1, 0.1, seed).From(16), text.v)
					vals = append(vals, val)
				}
				lo, hi := slices.Min(vals), slices.Max(vals)
				spreads = append(spreads, hi-lo)
				t.Logf("%s, chunks of %5d: bigram val %.4f … %.4f, a spread of %.4f", tt.name, chunk, lo, hi, hi-lo)
				if want := tt.ranges[i]; !(math.Abs(lo-want[0]) <= 6e-5) || !(math.Abs(hi-want[1]) <= 6e-5) {
					t.Errorf("chunks of %d: val %.5f … %.5f, want %.4f … %.4f", chunk, lo, hi, want[0], want[1])
				}
			}
			if !slices.IsSorted(spreads) {
				t.Errorf("the spread does not grow with the chunk size: %v", spreads)
			}
		})
	}
}
