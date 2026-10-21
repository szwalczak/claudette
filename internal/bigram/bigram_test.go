package bigram

import (
	"math"
	"slices"
	"testing"

	"llm/internal/dataset"
	"llm/internal/tensor"
	"llm/internal/testutil"
	"llm/internal/tokenizer"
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

// realText is a corpus cut into ids, with the 90/10 split of D3.
type realText struct {
	v          int
	train, val []int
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
	return realText{tok.Size(), train, val}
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
			unseen := 0
			for s := 0; s+1 < len(text.val); s++ {
				if c.C[text.val[s]*c.V+text.val[s+1]] == 0 {
					unseen++
				}
			}
			if unseen != tt.valUnseen {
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
