package bigram

import (
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"

	"tolk/internal/dataset"
	"tolk/internal/nn"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
	"tolk/internal/tokenizer"
)

// The hand-computed text. Sorted by code point its characters are
// "!abcdr" = ids 0…5, so V = 6, and it has 11 pairs:
//
//	ab ×2, br ×2, ra ×2, ac, ca, ad, da, a!
//
// Row by row: a→{b:2, c:1, d:1, !:1} (Nₐ = 5), b→{r:2}, r→{a:2}, c→{a:1},
// d→{a:1}, and "!" is the last character, so its row is empty.
const abracadabra = "abracadabra!"

// vocabulary of abracadabra, in id order.
const abraChars = "!abcdr"

// abra is a text over a tokenizer, with helpers to name cells by characters.
type abra struct {
	tok *tokenizer.Char
	ids []int
}

func newAbra(t *testing.T) abra {
	t.Helper()
	tok := tokenizer.NewChar(abracadabra)
	ids, err := tok.Encode(abracadabra)
	if err != nil {
		t.Fatal(err)
	}
	return abra{tok, ids}
}

// abraPairs returns the V² pairs of characters of abracadabra, as two-character
// strings: "!!", "!a", …, "rr".
func abraPairs() []string {
	var pairs []string
	for _, x := range abraChars {
		for _, y := range abraChars {
			pairs = append(pairs, string([]rune{x, y}))
		}
	}
	return pairs
}

// cell returns the index into a V×V matrix of the pair of characters "xy".
func (a abra) cell(t *testing.T, pair string) int {
	t.Helper()
	ids, err := a.tok.Encode(pair)
	if err != nil || len(ids) != 2 {
		t.Fatalf("cell(%q): %v, %v", pair, ids, err)
	}
	return ids[0]*a.tok.Size() + ids[1]
}

func TestCount(t *testing.T) {
	a := newAbra(t)
	c := Count(a.ids, a.tok.Size())
	if c.V != 6 || len(c.C) != 36 {
		t.Fatalf("V = %d with %d cells, want 6 with 36", c.V, len(c.C))
	}
	want := map[string]int{"ab": 2, "br": 2, "ra": 2, "ac": 1, "ca": 1, "ad": 1, "da": 1, "a!": 1}
	for _, pair := range abraPairs() {
		if got := c.C[a.cell(t, pair)]; got != want[pair] {
			t.Errorf("C[%s] = %d, want %d", pair, got, want[pair])
		}
	}
}

func TestCountEdgeCases(t *testing.T) {
	sum := func(c *Counts) (n int) {
		for _, x := range c.C {
			n += x
		}
		return n
	}
	tests := []struct {
		name string
		ids  []int
		want int // Σ C
	}{
		{"empty text", nil, 0},
		{"one id has no pair", []int{2}, 0},
		{"two ids, one pair", []int{2, 2}, 1},
		{"N pairs for N+1 ids", []int{0, 1, 2, 0, 1, 2, 0}, 6},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := sum(Count(tt.ids, 3)); got != tt.want {
				t.Errorf("Σ C = %d, want %d", got, tt.want)
			}
		})
	}

	// An id equal to V would otherwise land on the cell (i+1, 0), silently.
	for _, ids := range [][]int{{3, 0}, {0, 3}, {0, -1}, {-1}, {0, 1, 7}} {
		testutil.MustPanic(t, "Count with an id outside the vocabulary", func() { Count(ids, 3) })
	}
}

// TestProbsHandComputed checks α = 0 (the maximum likelihood estimate, with the
// empty row of "!" uniform) and α = 1 (Laplace) against fractions worked out on
// paper, with the sums of derivation 3.
func TestProbsHandComputed(t *testing.T) {
	a := newAbra(t)
	c := Count(a.ids, a.tok.Size())
	tests := []struct {
		name  string
		alpha float64
		want  map[string]float64 // the cells that are not 0
	}{
		{"MLE", 0, map[string]float64{
			"ab": 2.0 / 5, "ac": 1.0 / 5, "ad": 1.0 / 5, "a!": 1.0 / 5, // Nₐ = 5
			"br": 1, "ra": 1, "ca": 1, "da": 1,
			"!!": 1.0 / 6, "!a": 1.0 / 6, "!b": 1.0 / 6, "!c": 1.0 / 6, "!d": 1.0 / 6, "!r": 1.0 / 6, // empty row
		}},
		{"Laplace", 1, map[string]float64{
			// row a: (C+1)/(5+6)
			"ab": 3.0 / 11, "ac": 2.0 / 11, "ad": 2.0 / 11, "a!": 2.0 / 11, "aa": 1.0 / 11, "ar": 1.0 / 11,
			// row b: (C+1)/(2+6); row r the same
			"br": 3.0 / 8, "bb": 1.0 / 8, "ba": 1.0 / 8, "b!": 1.0 / 8, "bc": 1.0 / 8, "bd": 1.0 / 8,
			"ra": 3.0 / 8, "rr": 1.0 / 8, "rb": 1.0 / 8, "r!": 1.0 / 8, "rc": 1.0 / 8, "rd": 1.0 / 8,
			// row c: (C+1)/(1+6); row d the same
			"ca": 2.0 / 7, "cb": 1.0 / 7, "cc": 1.0 / 7, "cd": 1.0 / 7, "cr": 1.0 / 7, "c!": 1.0 / 7,
			"da": 2.0 / 7, "db": 1.0 / 7, "dc": 1.0 / 7, "dd": 1.0 / 7, "dr": 1.0 / 7, "d!": 1.0 / 7,
			// the empty row of "!": 1/6
			"!!": 1.0 / 6, "!a": 1.0 / 6, "!b": 1.0 / 6, "!c": 1.0 / 6, "!d": 1.0 / 6, "!r": 1.0 / 6,
		}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			p := c.Probs(tt.alpha)
			for _, pair := range abraPairs() {
				if got, want := float64(p.Data[a.cell(t, pair)]), tt.want[pair]; !(math.Abs(got-want) <= 1e-6) {
					t.Errorf("P[%s] = %v, want %v", pair, got, want)
				}
			}
		})
	}
}

func TestProbsRowsSumToOne(t *testing.T) {
	a := newAbra(t)
	c := Count(a.ids, a.tok.Size())
	for _, alpha := range []float64{0, 1e-3, 0.5, 1, 10, 1e9} {
		p := c.Probs(alpha)
		for i := range c.V {
			var sum float64
			for j := range c.V {
				sum += float64(p.Data[i*c.V+j])
			}
			if !(math.Abs(sum-1) <= 1e-6) {
				t.Errorf("alpha = %v: row %d sums to %v", alpha, i, sum)
			}
		}
	}
}

func TestProbsLargeAlphaIsUniform(t *testing.T) {
	a := newAbra(t)
	p := Count(a.ids, a.tok.Size()).Probs(1e9)
	for k, x := range p.Data {
		if !(math.Abs(float64(x)-1.0/6) <= 1e-6) {
			t.Fatalf("P[%d] = %v, want 1/6", k, x)
		}
	}
}

func TestProbsBadAlphaPanics(t *testing.T) {
	c := Count([]int{0, 1, 2}, 3)
	for _, alpha := range []float64{-1, -1e-12, math.NaN(), math.Inf(1), math.Inf(-1), math.MaxFloat64} {
		testutil.MustPanic(t, "Probs with a bad alpha", func() { c.Probs(alpha) })
	}
}

func TestNLLUniformIsLnV(t *testing.T) {
	a := newAbra(t)
	v := a.tok.Size()
	uniform := map[string]*tensor.Tensor{
		"empty counts, alpha 0": Count(nil, v).Probs(0),
		"alpha → ∞":             Count(a.ids, v).Probs(1e9),
	}
	for name, p := range uniform {
		if got := NLL(p, a.ids); !(math.Abs(got-math.Log(float64(v))) <= 1e-6) {
			t.Errorf("%s: NLL = %v, want ln %d = %v", name, got, v, math.Log(float64(v)))
		}
	}
}

// TestNLLHandComputed: under the MLE the 11 pairs have probabilities
// 2/5 ×2 (ab), 1/5 ×3 (ac, ad, a!) and 1 ×6 (the rest), so
// L = −(2 ln ⅖ + 3 ln ⅕)/11.
func TestNLLHandComputed(t *testing.T) {
	a := newAbra(t)
	p := Count(a.ids, a.tok.Size()).Probs(0)
	want := -(2*math.Log(0.4) + 3*math.Log(0.2)) / 11
	if got := NLL(p, a.ids); !(math.Abs(got-want) <= 1e-6) {
		t.Errorf("NLL = %v, want %v", got, want)
	}
}

// entropyLoss is the training loss of the MLE by derivation 2,
// Σᵢ (Nᵢ/N) H(Pᵢ) = −Σᵢⱼ (Cᵢⱼ/N) ln(Cᵢⱼ/Nᵢ), computed from the counts alone: a
// different route to the number NLL walks the text for.
func entropyLoss(c *Counts) float64 {
	n := 0
	rows := make([]int, c.V)
	for i := range c.V {
		for j := range c.V {
			rows[i] += c.C[i*c.V+j]
		}
		n += rows[i]
	}
	var loss float64
	for i := range c.V {
		for j := range c.V {
			if cnt := c.C[i*c.V+j]; cnt > 0 {
				loss -= float64(cnt) / float64(n) * math.Log(float64(cnt)/float64(rows[i]))
			}
		}
	}
	return loss
}

func TestNLLOfMLEIsAverageRowEntropy(t *testing.T) {
	a := newAbra(t)
	c := Count(a.ids, a.tok.Size())
	if got, want := NLL(c.Probs(0), a.ids), entropyLoss(c); !(math.Abs(got-want) <= 1e-6) {
		t.Errorf("NLL = %v, Σ (Nᵢ/N) H(Pᵢ) = %v", got, want)
	}
}

// TestMLEMinimizesTrainingLoss is Gibbs' inequality (derivation 2): no
// row-stochastic matrix, smoothed or random, beats the MLE on the training text,
// and the training loss rises with α (derivation 3).
func TestMLEMinimizesTrainingLoss(t *testing.T) {
	a := newAbra(t)
	v := a.tok.Size()
	c := Count(a.ids, v)
	mle := NLL(c.Probs(0), a.ids)

	prev := mle
	for _, alpha := range []float64{0.01, 0.1, 0.5, 1, 2, 10} {
		loss := NLL(c.Probs(alpha), a.ids)
		if !(loss > prev) {
			t.Errorf("alpha = %v: train loss %v does not exceed %v at the previous alpha", alpha, loss, prev)
		}
		prev = loss
	}

	rng := tensor.NewRNG(1)
	for trial := range 50 {
		p := tensor.New(v, v)
		for i := range v {
			var sum float64
			for j := range v {
				x := rng.Float64() + 0.01
				p.Data[i*v+j] = float32(x)
				sum += x
			}
			for j := range v {
				p.Data[i*v+j] /= float32(sum)
			}
		}
		if loss := NLL(p, a.ids); !(loss >= mle) {
			t.Errorf("random matrix %d has loss %v below the MLE's %v", trial, loss, mle)
		}
	}
}

func TestNLLUnseenPair(t *testing.T) {
	a := newAbra(t)
	c := Count(a.ids, a.tok.Size())
	test, err := a.tok.Encode("abd") // "ab" occurs in the training text, "bd" does not
	if err != nil {
		t.Fatal(err)
	}
	if got := NLL(c.Probs(0), test); !math.IsInf(got, 1) {
		t.Errorf("alpha = 0: NLL = %v, want +Inf", got)
	}
	// alpha = 1: P[a][b] = 3/11 and P[b][d] = 1/8.
	want := -(math.Log(3.0/11) + math.Log(1.0/8)) / 2
	if got := NLL(c.Probs(1), test); !(math.Abs(got-want) <= 1e-6) {
		t.Errorf("alpha = 1: NLL = %v, want %v", got, want)
	}
}

func TestNLLFewerThanTwoIdsIsNaN(t *testing.T) {
	p := Count(nil, 3).Probs(0)
	for _, ids := range [][]int{nil, {1}} {
		if got := NLL(p, ids); !math.IsNaN(got) {
			t.Errorf("NLL of %v = %v, want NaN", ids, got)
		}
	}
}

// TestNLLReadsViews: the transpose of P, a view, scores a text like P scores the
// reversed text, because (Pᵀ)[x][y] = P[y][x].
func TestNLLReadsViews(t *testing.T) {
	a := newAbra(t)
	p := Count(a.ids, a.tok.Size()).Probs(0.5)
	rev := slices.Clone(a.ids)
	slices.Reverse(rev)
	got, want := NLL(p.Transpose(0, 1), a.ids), NLL(p, rev)
	if !(math.Abs(got-want) <= 1e-12) {
		t.Errorf("NLL(Pᵀ, ids) = %v, NLL(P, reversed ids) = %v", got, want)
	}
}

func TestNLLBadInputPanics(t *testing.T) {
	p := Count(nil, 3).Probs(0)
	testutil.MustPanic(t, "NLL of a 1-D tensor", func() { NLL(tensor.New(9), []int{0, 1}) })
	testutil.MustPanic(t, "NLL of a non-square matrix", func() { NLL(tensor.New(3, 4), []int{0, 1}) })
	// (1, -1) is the dangerous one: it would read the cell (0, V-1) without a panic.
	for _, ids := range [][]int{{0, 3}, {3, 0}, {-1, 0}, {0, -1}, {1, -1}, {0, 1, 9}} {
		testutil.MustPanic(t, "NLL with an id outside the vocabulary", func() { NLL(p, ids) })
	}
}

// TestCountAt: at the positions 1 … T−1 CountAt is Count. abracadabra! has a at
// positions 0, 3, 5, 7, 10, b at 1 and 8, c at 4, so the positions 1, 4 and 5
// end the pairs ab, ac and ca, and 8 ends ab again.
func TestCountAt(t *testing.T) {
	a := newAbra(t)
	v := a.tok.Size()
	if got, want := CountAt(a.ids, testutil.Span(1, len(a.ids)), v), Count(a.ids, v); got.V != want.V || !slices.Equal(got.C, want.C) {
		t.Errorf("CountAt at the positions 1 … T−1 = %v, Count = %v", got, want)
	}
	tests := []struct {
		name string
		pos  []int
		want map[string]int
	}{
		{"positions 1, 4, 5", []int{1, 4, 5}, map[string]int{"ab": 1, "ac": 1, "ca": 1}},
		{"a position listed twice counts twice", []int{1, 8, 1}, map[string]int{"ab": 3}},
		{"no positions", nil, nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c := CountAt(a.ids, tt.pos, v)
			for _, pair := range abraPairs() {
				if got := c.C[a.cell(t, pair)]; got != tt.want[pair] {
					t.Errorf("C[%s] = %d, want %d", pair, got, tt.want[pair])
				}
			}
		})
	}
}

func TestCountAtBadInputPanics(t *testing.T) {
	ids := []int{0, 1, 2, 0}
	for _, pos := range [][]int{{0}, {4}, {-1}, {1, 2, 9}} {
		testutil.MustPanic(t, fmt.Sprintf("CountAt at the positions %v", pos), func() { CountAt(ids, pos, 3) })
	}
	for _, ids := range [][]int{{0, 3}, {3, 0}, {-1, 0}, {0, -1}} {
		testutil.MustPanic(t, fmt.Sprintf("CountAt with the ids %v", ids), func() { CountAt(ids, []int{1}, 3) })
	}
}

// TestNLLAtIsNLL: at the positions 1 … T−1 NLLAt adds the same terms as NLL in
// the same order, so the two agree bit for bit, also for a view and for +Inf.
func TestNLLAtIsNLL(t *testing.T) {
	a := newAbra(t)
	c := Count(a.ids, a.tok.Size())
	unseen, err := a.tok.Encode("abd") // "bd" never occurs in the text: +Inf under the MLE
	if err != nil {
		t.Fatal(err)
	}
	tests := []struct {
		name string
		p    *tensor.Tensor
		ids  []int
	}{
		{"MLE", c.Probs(0), a.ids},
		{"alpha 0.5", c.Probs(0.5), a.ids},
		{"a transposed view", c.Probs(0.5).Transpose(0, 1), a.ids},
		{"an unseen pair", c.Probs(0), unseen},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got, want := NLLAt(tt.p, tt.ids, testutil.Span(1, len(tt.ids))), NLL(tt.p, tt.ids); got != want {
				t.Errorf("NLLAt at the positions 1 … T−1 = %v, NLL = %v", got, want)
			}
		})
	}
	if got := NLLAt(c.Probs(0), a.ids, nil); !math.IsNaN(got) {
		t.Errorf("NLLAt at no positions = %v, want NaN", got)
	}
}

// TestNLLAtHandComputed: under the MLE the pairs ending at the positions 1, 4
// and 5 (ab, ac, ca; see TestCountAt) have probabilities 2/5, 1/5 and 1.
func TestNLLAtHandComputed(t *testing.T) {
	a := newAbra(t)
	p := Count(a.ids, a.tok.Size()).Probs(0)
	want := -(math.Log(0.4) + math.Log(0.2)) / 3
	if got := NLLAt(p, a.ids, []int{1, 4, 5}); !(math.Abs(got-want) <= 1e-6) {
		t.Errorf("NLLAt = %v, want %v", got, want)
	}
}

// TestNLLAtOfMLEIsAverageRowEntropy is TestNLLOfMLEIsAverageRowEntropy at a
// subset of the positions: the MLE of the counts at the positions scores them
// with the average row entropy of those counts.
func TestNLLAtOfMLEIsAverageRowEntropy(t *testing.T) {
	a := newAbra(t)
	pos := []int{1, 2, 3, 5, 8, 9, 11}
	c := CountAt(a.ids, pos, a.tok.Size())
	if got, want := NLLAt(c.Probs(0), a.ids, pos), entropyLoss(c); !(math.Abs(got-want) <= 1e-6) {
		t.Errorf("NLLAt = %v, Σ (Nᵢ/N) H(Pᵢ) = %v", got, want)
	}
}

func TestNLLAtBadInputPanics(t *testing.T) {
	ids := []int{0, 1, 2, 0}
	p := Count(ids, 3).Probs(0)
	testutil.MustPanic(t, "NLLAt of a 1-D tensor", func() { NLLAt(tensor.New(9), ids, []int{1}) })
	testutil.MustPanic(t, "NLLAt of a non-square matrix", func() { NLLAt(tensor.New(3, 4), ids, []int{1}) })
	for _, pos := range [][]int{{0}, {4}, {-1}, {1, 2, 9}} {
		testutil.MustPanic(t, fmt.Sprintf("NLLAt at the positions %v", pos), func() { NLLAt(p, ids, pos) })
	}
	for _, ids := range [][]int{{0, 3}, {3, 0}, {-1, 0}, {1, -1}} {
		testutil.MustPanic(t, fmt.Sprintf("NLLAt with the ids %v", ids), func() { NLLAt(p, ids, []int{1}) })
	}
}

// TestBaseline: the lowest val loss over alphas of the bigram counted at the
// train positions, and its α. In abracadabra! the train positions 1, 4, 6 end
// ab, ac, ad, so row a has 3 counts. At position 8 (ab again) a small α wins,
// at 11 (a!, never seen) the largest, and three of 8 with one of 11 put the
// best α inside the grid, at 0.3.
func TestBaseline(t *testing.T) {
	a := newAbra(t)
	v := a.tok.Size()
	train := []int{1, 2, 4, 6, 7, 9}
	for _, tt := range []struct {
		val   []int
		alpha float64
	}{{[]int{8}, 0.001}, {[]int{11}, 2}, {[]int{8, 8, 8, 11}, 0.3}} {
		want := math.Inf(1)
		for _, alpha := range alphas {
			want = min(want, NLLAt(CountAt(a.ids, train, v).Probs(alpha), a.ids, tt.val))
		}
		if got, alpha := Baseline(a.ids, train, tt.val, v); got != want || alpha != tt.alpha {
			t.Errorf("val %v: Baseline = %v at α %v, want %v at α %v", tt.val, got, alpha, want, tt.alpha)
		}
	}
}

// TestRanges: CountRanges, NLLRanges and BaselineRanges give what CountAt,
// NLLAt and Baseline give on the same text as ints at the list of the same
// positions, bit for bit: over runs with gaps, over runs of one position, from
// position 1, with no train position, where every row is uniform, and with a val
// pair that train never had, which is +Inf at α = 0. Losses are NLLAt of each
// position alone, and their mean in order is NLLAt's, bit for bit; a pair that
// train never had is +Inf there too, the positions need not ascend, and a view
// of P, Pᵀ, is read as the matrix it shows.
func TestRanges(t *testing.T) {
	const v = 5
	text := testutil.RandomText(tensor.NewRNG(1), 300, v)
	text[251], text[252] = 4, 4 // no other pair (4, 4) of the text but this one
	for i := 1; i < len(text); i++ {
		if i != 252 && text[i-1] == 4 && text[i] == 4 {
			text[i] = 3
		}
	}
	ids := dataset.Ints(text)
	for _, tt := range []struct {
		name       string
		train, val dataset.Ranges
	}{
		{"runs with gaps", ranges(1, 40, 50, 51, 60, 200), ranges(200, 230, 240, 300)},
		{"one position each", ranges(1, 2, 7, 8), ranges(299, 300)},
		{"no train", dataset.Ranges{}, ranges(10, 300)},
	} {
		t.Run(tt.name, func(t *testing.T) {
			c, want := CountRanges(text, tt.train, v), CountAt(ids, tt.train.List(), v)
			if c.V != v || !slices.Equal(c.C, want.C) {
				t.Errorf("CountRanges = %v, CountAt = %v", c.C, want.C)
			}
			for _, alpha := range []float64{0, 0.01, 1} {
				p := c.Probs(alpha)
				got, want := NLLRanges(p, text, tt.val), NLLAt(p, ids, tt.val.List())
				if math.Float64bits(got) != math.Float64bits(want) {
					t.Errorf("α %v: NLLRanges = %v, NLLAt = %v", alpha, got, want)
				}
				losses := Losses(p, text, tt.val.List())
				var sum float64
				for k, l := range losses {
					sum += l
					if pos := tt.val.List()[k]; l != NLLAt(p, ids, []int{pos}) {
						t.Errorf("α %v: Losses at position %d = %v, NLLAt of it alone %v", alpha, pos, l, NLLAt(p, ids, []int{pos}))
					}
				}
				if mean := sum / float64(len(losses)); len(losses) != tt.val.Len() || math.Float64bits(mean) != math.Float64bits(want) {
					t.Errorf("α %v: %d Losses of mean %v, want %d of NLLAt's %v", alpha, len(losses), mean, tt.val.Len(), want)
				}
			}
			loss, alpha := BaselineRanges(text, tt.train, tt.val, v)
			wantLoss, wantAlpha := Baseline(ids, tt.train.List(), tt.val.List(), v)
			if math.Float64bits(loss) != math.Float64bits(wantLoss) || alpha != wantAlpha {
				t.Errorf("BaselineRanges = %v at α %v, Baseline = %v at α %v", loss, alpha, wantLoss, wantAlpha)
			}
		})
	}
	if got := NLLRanges(CountRanges(text, ranges(1, 250), v).Probs(0), text, ranges(252, 253)); !math.IsInf(got, 1) {
		t.Errorf("a val pair that train never had: NLLRanges = %v at α = 0, want +Inf", got)
	}
	if got := NLLRanges(Count(ids, v).Probs(1), text, dataset.Ranges{}); !math.IsNaN(got) {
		t.Errorf("no val position: NLLRanges = %v, want NaN", got)
	}
	p := CountRanges(text, ranges(1, 250), v).Probs(0)
	if got := Losses(p, text, []int{252, 251}); !math.IsInf(got[0], 1) || math.IsInf(got[1], 0) {
		t.Errorf("Losses of a pair that train never had, then of one it had = %v, want +Inf and a number", got)
	}
	if got := Losses(p, text, nil); len(got) != 0 {
		t.Errorf("no position: Losses = %v, want none", got)
	}
	p = CountRanges(text, ranges(1, 300), v).Probs(1)
	for k, l := range Losses(p.Transpose(0, 1), text, []int{5, 6}) { // Pᵀ[i, j] = P[j, i]
		at := []int{5, 6}[k]
		if want := -math.Log(float64(p.Data[int(text[at])*v+int(text[at-1])])); l != want {
			t.Errorf("Losses of Pᵀ at position %d = %v, want −ln P[%d, %d] = %v", at, l, text[at], text[at-1], want)
		}
	}
}

// ranges returns the runs [bounds[0], bounds[1]), [bounds[2], bounds[3]), ….
func ranges(bounds ...int) dataset.Ranges {
	var runs []dataset.Range
	for i := 0; i+1 < len(bounds); i += 2 {
		runs = append(runs, dataset.Range{Lo: bounds[i], Hi: bounds[i+1]})
	}
	return dataset.NewRanges(runs...)
}

// TestRangesBadInputPanics: a position outside [1, len(text)), an id outside
// [0, v) and a matrix that is not square panic with the message of the
// function that was called, of the runs or of Losses.
func TestRangesBadInputPanics(t *testing.T) {
	text := []uint16{0, 1, 2, 0}
	p := Count(dataset.Ints(text), 3).Probs(0)
	for _, tt := range []struct {
		name string
		f    func()
		want string
	}{
		{"CountRanges at position 0", func() { CountRanges(text, ranges(0, 2), 3) }, "bigram: CountRanges: position 0 is outside [1, 4)"},
		{"CountRanges past the text", func() { CountRanges(text, ranges(2, 5), 3) }, "bigram: CountRanges: position 4 is outside [1, 4)"},
		{"CountRanges of an id outside V", func() { CountRanges([]uint16{0, 3}, ranges(1, 2), 3) }, "bigram: CountRanges: pair (0, 3) at position 1 is outside [0, 3)"},
		{"NLLRanges at position 0", func() { NLLRanges(p, text, ranges(0, 1)) }, "bigram: NLLRanges: position 0 is outside [1, 4)"},
		{"NLLRanges past the text", func() { NLLRanges(p, text, ranges(3, 5)) }, "bigram: NLLRanges: position 4 is outside [1, 4)"},
		{"NLLRanges of an id outside V", func() { NLLRanges(p, []uint16{3, 0}, ranges(1, 2)) }, "bigram: NLLRanges: pair (3, 0) at position 1 is outside [0, 3)"},
		{"NLLRanges of a matrix that is not square", func() { NLLRanges(tensor.New(3, 4), text, ranges(1, 2)) }, "bigram: NLLRanges: P has shape [3 4]"},
		{"Losses at position 0", func() { Losses(p, text, []int{1, 0}) }, "bigram: Losses: position 0 is outside [1, 4)"},
		{"Losses past the text", func() { Losses(p, text, []int{4}) }, "bigram: Losses: position 4 is outside [1, 4)"},
		{"Losses of an id outside V", func() { Losses(p, []uint16{3, 0}, []int{1}) }, "bigram: Losses: pair (3, 0) at position 1 is outside [0, 3)"},
		{"Losses of a matrix that is not square", func() { Losses(tensor.New(3, 4), text, []int{1}) }, "bigram: Losses: P has shape [3 4]"},
	} {
		func() {
			defer func() {
				if r := fmt.Sprint(recover()); !strings.HasPrefix(r, tt.want) {
					t.Errorf("%s: panic %q, want %q", tt.name, r, tt.want)
				}
			}()
			tt.f()
		}()
	}
}

// TestBestAlpha: the lowest loss over alphas and its α, wherever it is in the
// grid; the first α of a tie; a NaN never wins against a number; the first α
// when every loss is +Inf or NaN.
func TestBestAlpha(t *testing.T) {
	for _, best := range alphas {
		distance := func(a float64) float64 { return math.Abs(math.Log(a / best)) }
		if loss, alpha := bestAlpha(distance); loss != 0 || alpha != best {
			t.Errorf("the distance from %v: bestAlpha = %v at α %v, want 0 at α %v", best, loss, alpha, best)
		}
	}
	tests := []struct {
		name            string
		val             func(alpha float64) float64
		loss, wantAlpha float64
	}{
		{"a tie", func(a float64) float64 { return min(1, a) }, 0.001, 0.001},
		{"a tie at the end", func(a float64) float64 { return -min(1, a) }, -1, 1},
		{"NaN at the start", func(a float64) float64 {
			if a < 0.01 {
				return math.NaN()
			}
			return a
		}, 0.01, 0.01},
		{"+Inf everywhere", func(float64) float64 { return math.Inf(1) }, math.Inf(1), 0.001},
	}
	for _, tt := range tests {
		if loss, alpha := bestAlpha(tt.val); loss != tt.loss || alpha != tt.wantAlpha {
			t.Errorf("%s: bestAlpha = %v at α %v, want %v at α %v", tt.name, loss, alpha, tt.loss, tt.wantAlpha)
		}
	}
	if loss, alpha := bestAlpha(func(float64) float64 { return math.NaN() }); !math.IsNaN(loss) || alpha != 0.001 {
		t.Errorf("NaN everywhere: bestAlpha = %v at α %v, want NaN at the first α", loss, alpha)
	}
}

// unseenPairs returns how many consecutive pairs of ids have a count of 0 in c:
// the pairs that the MLE of c gives probability 0.
func unseenPairs(c *Counts, ids []int) int {
	n := 0
	for t := 0; t+1 < len(ids); t++ {
		if c.C[ids[t]*c.V+ids[t+1]] == 0 {
			n++
		}
	}
	return n
}

// realText is a corpus cut into ids, with the 90/10 split of D3.
type realText struct {
	tok          *tokenizer.Char
	v            int
	ids          []int // the whole text, for the chunked split of tasks/04-mlp.md
	train, val   []int
	chars, bytes int // the length of the cleaned text in characters and in UTF-8 bytes
}

func loadText(t testing.TB, name string) realText {
	t.Helper()
	text := testutil.Corpus(t, name)
	tok := tokenizer.NewChar(text)
	ids, err := tok.Encode(text)
	if err != nil {
		t.Fatal(err)
	}
	train, val := dataset.Split(ids, 0.1)
	return realText{tok, tok.Size(), ids, train, val, len(ids), len(text)}
}

// TestCountingReferenceValues reproduces the numbers of the planning simulation
// (the reference table of tasks/03-bigram.md): two independent programs must
// agree, to the 4 decimals that the table prints (plus float32 rounding).
func TestCountingReferenceValues(t *testing.T) {
	tests := []struct {
		name                   string
		v                      int
		trainPairs, valPairs   int
		uniquePairs, valUnseen int
		maxRowShare            float64
		trainLoss              float64
		valLoss                map[float64]float64 // by alpha
	}{
		{"shakespeare", 65, 1003853, 111539, 1380, 187, 0.1527, 2.4519,
			map[float64]float64{0.01: 2.4875, 0.1: 2.4838, 1: 2.4819, 2: 2.4829}},
		{"pan-tadeusz", 87, 401076, 44564, 1594, 31, 0.1419, 2.5456,
			map[float64]float64{0.01: 2.5528, 0.1: 2.5523, 1: 2.5607, 2: 2.5700}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			text := loadText(t, tt.name)
			if text.v != tt.v || len(text.train)-1 != tt.trainPairs || len(text.val)-1 != tt.valPairs {
				t.Fatalf("V = %d, train / val pairs = %d / %d, want %d, %d / %d",
					text.v, len(text.train)-1, len(text.val)-1, tt.v, tt.trainPairs, tt.valPairs)
			}
			c := Count(text.train, text.v)

			unique, maxRow := 0, 0
			for i := range c.V {
				row := 0
				for j := range c.V {
					if c.C[i*c.V+j] > 0 {
						unique++
					}
					row += c.C[i*c.V+j]
				}
				maxRow = max(maxRow, row)
			}
			if unique != tt.uniquePairs {
				t.Errorf("%d distinct pairs in train, want %d", unique, tt.uniquePairs)
			}
			if share := float64(maxRow) / float64(tt.trainPairs); !(math.Abs(share-tt.maxRowShare) <= 5e-5) {
				t.Errorf("largest Nᵢ/N = %.4f, want %.4f", share, tt.maxRowShare)
			}
			if unseen := unseenPairs(c, text.val); unseen != tt.valUnseen {
				t.Errorf("%d val pairs unseen in train, want %d", unseen, tt.valUnseen)
			}

			if got := NLL(c.Probs(0), text.train); !(math.Abs(got-tt.trainLoss) <= 6e-5) {
				t.Errorf("train loss at alpha 0 = %.5f, want %.4f", got, tt.trainLoss)
			}
			if got := NLL(c.Probs(0), text.val); !math.IsInf(got, 1) {
				t.Errorf("val loss at alpha 0 = %v, want +Inf", got)
			}
			for alpha, want := range tt.valLoss {
				if got := NLL(c.Probs(alpha), text.val); !(math.Abs(got-want) <= 6e-5) {
					t.Errorf("val loss at alpha %v = %.5f, want %.4f", alpha, got, want)
				}
			}
			if got, want := NLL(c.Probs(0), text.train), entropyLoss(c); !(math.Abs(got-want) <= 1e-6) {
				t.Errorf("train loss %.7f differs from the average row entropy %.7f", got, want)
			}
		})
	}
}

// TestSampleDeterministicMatrix: a matrix with a single 1 in each row has no
// randomness, so the sample is a fixed walk: here the cycle 0 → 1 → 2 → 0, and
// 3 is a fixed point.
func TestSampleDeterministicMatrix(t *testing.T) {
	p := tensor.FromSlice([]float32{
		0, 1, 0, 0,
		0, 0, 1, 0,
		1, 0, 0, 0,
		0, 0, 0, 1,
	}, 4, 4)
	tests := []struct {
		first, n int
		want     []int
	}{
		{0, 7, []int{1, 2, 0, 1, 2, 0, 1}},
		{2, 4, []int{0, 1, 2, 0}},
		{3, 3, []int{3, 3, 3}},
		{1, 1, []int{2}},
		{1, 0, []int{}},
	}
	for _, tt := range tests {
		got := Sample(p, tensor.NewRNG(1), tt.first, tt.n)
		if !slices.Equal(got, tt.want) {
			t.Errorf("Sample(first = %d, n = %d) = %v, want %v", tt.first, tt.n, got, tt.want)
		}
	}
}

// TestSampleReadsViews: the transpose of the cycle above is the cycle backwards.
func TestSampleReadsViews(t *testing.T) {
	cycle := tensor.FromSlice([]float32{
		0, 1, 0,
		0, 0, 1,
		1, 0, 0,
	}, 3, 3)
	got := Sample(cycle.Transpose(0, 1), tensor.NewRNG(1), 0, 4)
	if want := []int{2, 1, 0, 2}; !slices.Equal(got, want) {
		t.Errorf("Sample of the transposed matrix = %v, want %v", got, want)
	}
}

func TestSampleSameSeed(t *testing.T) {
	a := newAbra(t)
	v := a.tok.Size()
	p := Count(a.ids, v).Probs(1)
	same1 := Sample(p, tensor.NewRNG(7), 1, 200)
	same2 := Sample(p, tensor.NewRNG(7), 1, 200)
	other := Sample(p, tensor.NewRNG(8), 1, 200)
	if !slices.Equal(same1, same2) {
		t.Error("the same seed gave two different samples")
	}
	if slices.Equal(same1, other) {
		t.Error("two seeds gave the same sample of 200 ids")
	}
	// The draws are consecutive values of rng.Float64, one per id.
	rng := tensor.NewRNG(7)
	var want []int
	prev := 1
	for range 200 {
		prev = nn.Draw(p.Data[prev*v:(prev+1)*v], rng.Float64())
		want = append(want, prev)
	}
	if !slices.Equal(same1, want) {
		t.Error("Sample does not draw one Float64 per id, in order")
	}
}

func TestSampleBadInputPanics(t *testing.T) {
	p := tensor.FromSlice([]float32{0, 1, 1, 0}, 2, 2)
	rng := tensor.NewRNG(1)
	testutil.MustPanic(t, "Sample of a 1-D tensor", func() { Sample(tensor.New(4), rng, 0, 1) })
	testutil.MustPanic(t, "Sample of a non-square matrix", func() { Sample(tensor.New(2, 3), rng, 0, 1) })
	// n = 0: no row is read, so only the check of first can panic.
	testutil.MustPanic(t, "Sample with first = V", func() { Sample(p, rng, 2, 0) })
	testutil.MustPanic(t, "Sample with first < 0", func() { Sample(p, rng, -1, 0) })
	testutil.MustPanic(t, "Sample with n < 0", func() { Sample(p, rng, 0, -1) })
	testutil.MustPanic(t, "Sample of a zero row", func() { Sample(tensor.New(2, 2), rng, 0, 1) })
}

// minExpected is the smallest expected count at which a cell is compared with
// its probability: below it a count has a heavy Poisson tail and a 5σ band is
// not a safe test (step 4 of the plan: at 20, a planning run reached 4.8σ).
const minExpected = 100

// maxTransitionZ compares the transitions of walk with p. Given that the walk
// is in i exactly Nᵢ times, the successors are Nᵢ independent draws from row
// i (the Markov property), so the count of j is Binomial(Nᵢ, Pᵢⱼ). It returns
// the largest |z|, z = (count − NᵢPᵢⱼ)/√(NᵢPᵢⱼ(1−Pᵢⱼ)), over the cells with
// 0 < P < 1 and NᵢP ≥ minExpected, and the number of such cells. A transition
// with P = 0 is an impossible event: maxZ = +Inf.
func maxTransitionZ(p *tensor.Tensor, walk []int) (maxZ float64, cells int) {
	v := p.Shape[0]
	visits := make([]int, v)
	seen := make([]int, v*v)
	for t := 0; t+1 < len(walk); t++ {
		visits[walk[t]]++
		seen[walk[t]*v+walk[t+1]]++
	}
	for i := range v {
		for j := range v {
			prob, count := float64(p.Data[i*v+j]), float64(seen[i*v+j])
			expected := float64(visits[i]) * prob
			switch {
			case prob == 0 && count > 0:
				maxZ = math.Inf(1)
			case prob > 0 && prob < 1 && expected >= minExpected:
				maxZ = max(maxZ, math.Abs(count-expected)/math.Sqrt(expected*(1-prob)))
				cells++
			}
		}
	}
	return maxZ, cells
}

// maxLetterZ compares the frequency of every id in walk with freq: the largest
// |z|, z = (count − nπ)/√(nπ(1−π)), over the ids with nπ ≥ minExpected. It is
// the z-score of independent draws; the steps of a walk are correlated, so
// the true standard error is somewhat larger, and the 5σ band is the check.
func maxLetterZ(walk []int, freq []float64) float64 {
	n := float64(len(walk))
	count := make([]int, len(freq))
	for _, id := range walk {
		count[id]++
	}
	var maxZ float64
	for j, pi := range freq {
		if expected := n * pi; pi < 1 && expected >= minExpected {
			maxZ = max(maxZ, math.Abs(float64(count[j])-expected)/math.Sqrt(expected*(1-pi)))
		}
	}
	return maxZ
}

// frequencies returns the share of every id of [0, v) in ids.
func frequencies(ids []int, v int) []float64 {
	count := make([]int, v)
	for _, id := range ids {
		count[id]++
	}
	freq := make([]float64, v)
	for j, c := range count {
		freq[j] = float64(c) / float64(len(ids))
	}
	return freq
}

// walkOf is the sample with its first id in front: the whole walk.
func walkOf(p *tensor.Tensor, seed uint64, first, n int) []int {
	return append([]int{first}, Sample(p, tensor.NewRNG(seed), first, n)...)
}

// TestSampleFrequencies draws 10⁵ ids from the MLE of abracadabra!: each
// cell of p is within 5 standard errors of its frequency in the walk, and the
// impossible pairs (P = 0) never occur.
func TestSampleFrequencies(t *testing.T) {
	a := newAbra(t)
	p := Count(a.ids, a.tok.Size()).Probs(0)
	walk := walkOf(p, 1, a.ids[0], 100_000)
	maxZ, cells := maxTransitionZ(p, walk)
	// Row a has 4 cells with 0 < P < 1; row "!", which has no counts, is
	// uniform and has 6; the other rows are deterministic.
	if cells != 10 {
		t.Errorf("compared %d cells, want 10", cells)
	}
	t.Logf("largest z over %d cells: %.2f", cells, maxZ)
	if !(maxZ <= 5) {
		t.Errorf("largest z = %v, want ≤ 5", maxZ)
	}
}

// TestSampleChecksCatchWrongModels: the test above can fail. Walks drawn from a
// matrix that differs from p are far outside 5 standard errors: a smoothed one
// (it enters the cells with P = 0), and one whose row a has the probabilities
// ⅒, ½, ⅕, ⅕ instead of ⅕, ⅖, ⅕, ⅕ for "!", b, c, d.
func TestSampleChecksCatchWrongModels(t *testing.T) {
	a := newAbra(t)
	c := Count(a.ids, a.tok.Size())
	biased := c.Probs(0)
	biased.Data[a.cell(t, "a!")] = 0.1
	biased.Data[a.cell(t, "ab")] = 0.5
	for name, wrong := range map[string]*tensor.Tensor{"smoothed": c.Probs(0.5), "biased": biased} {
		walk := walkOf(wrong, 1, a.ids[0], 100_000)
		if maxZ, _ := maxTransitionZ(c.Probs(0), walk); !(maxZ > 5) {
			t.Errorf("%s walk: largest z = %v, want > 5", name, maxZ)
		}
	}
}

// TestZScores checks the two statistics by hand.
func TestZScores(t *testing.T) {
	// 0→0 ×300, 0→1 ×100, 1→0 ×100: the walk is in 0 400 times, so the cells
	// (0,0) and (0,1) of P = [[½, ½], [1, 0]] expect 200 each, with σ =
	// √(400·¼) = 10, and z = ±100/10. The row of 1 is deterministic: skipped.
	p := tensor.FromSlice([]float32{0.5, 0.5, 1, 0}, 2, 2)
	walk := slices.Repeat([]int{0}, 301)
	walk = append(walk, slices.Repeat([]int{1, 0}, 100)...)
	if maxZ, cells := maxTransitionZ(p, walk); maxZ != 10 || cells != 2 {
		t.Errorf("maxTransitionZ = %v over %d cells, want 10 over 2", maxZ, cells)
	}
	if maxZ, _ := maxTransitionZ(p, []int{0, 1, 1}); !math.IsInf(maxZ, 1) {
		t.Errorf("a transition with P = 0 gives z = %v, want +Inf", maxZ)
	}

	// 300 zeros and 100 ones against (½, ½): expected 200 each, σ = √(200·½) = 10.
	// Against (0.9, 0.1) the one expects 40 < 100, so it is skipped; the zero
	// expects 360 with σ = √(360·0.1) = 6, and sees 300: z = −10.
	walk = append(slices.Repeat([]int{0}, 300), slices.Repeat([]int{1}, 100)...)
	for _, tt := range []struct {
		freq []float64
		want float64
	}{
		{[]float64{0.5, 0.5}, 10},
		{[]float64{0.75, 0.25}, 0},
		{[]float64{0.9, 0.1}, 10},
	} {
		if got := maxLetterZ(walk, tt.freq); !(math.Abs(got-tt.want) <= 1e-9) {
			t.Errorf("maxLetterZ(freq %v) = %v, want %v", tt.freq, got, tt.want)
		}
	}
}

// sampleStats is derivation 4 on a real corpus: 10⁶ ids drawn from the MLE of
// the train text, starting from "\n" (D2).
type sampleStats struct {
	condZ   float64 // largest |z| of a transition (maxTransitionZ)
	cells   int     // how many cells it compared
	letterZ float64 // largest |z| of a letter frequency (maxLetterZ)
	gap     float64 // the loss of the sample under P minus the train loss
}

// startID is the id of "\n", where the samples start (D2).
func startID(t testing.TB, text realText) int {
	t.Helper()
	ids, err := text.tok.Encode("\n")
	if err != nil {
		t.Fatal(err)
	}
	return ids[0]
}

// sampleCorpus draws the walk of sampleStats from text with seed and measures it.
func sampleCorpus(t testing.TB, text realText, seed uint64) sampleStats {
	t.Helper()
	p := Count(text.train, text.v).Probs(0)
	walk := walkOf(p, seed, startID(t, text), 1_000_000)
	var s sampleStats
	s.condZ, s.cells = maxTransitionZ(p, walk)
	s.letterZ = maxLetterZ(walk, frequencies(text.train, text.v))
	s.gap = NLL(p, walk) - NLL(p, text.train)
	return s
}

// check fails t unless the sample is within 5 standard errors of P and of the
// corpus, and within 0.01 nats of the train loss.
func (s sampleStats) check(t testing.TB) {
	t.Helper()
	if s.cells < 100 {
		t.Errorf("only %d cells were compared", s.cells)
	}
	if !(s.condZ <= 5) {
		t.Errorf("a conditional frequency is %.2f standard errors from P, want ≤ 5", s.condZ)
	}
	if !(s.letterZ <= 5) {
		t.Errorf("a letter frequency is %.2f standard errors from the corpus, want ≤ 5", s.letterZ)
	}
	if !(math.Abs(s.gap) <= 0.01) {
		t.Errorf("the loss of the sample is %+.5f from the train loss, want within 0.01", s.gap)
	}
}

// TestSampleCorpus (derivation 4): 10⁶ characters drawn from the counting model
// of a corpus have its conditional frequencies, its letter frequencies, and
// the loss that the model predicts for them (the entropy rate, which for the
// MLE is the train loss).
func TestSampleCorpus(t *testing.T) {
	for _, name := range corpora {
		t.Run(name, func(t *testing.T) {
			s := sampleCorpus(t, loadText(t, name), 1)
			t.Logf("%d cells, largest z: transitions %.2f, letters %.2f; loss gap %+.5f", s.cells, s.condZ, s.letterZ, s.gap)
			s.check(t)
		})
	}
}
