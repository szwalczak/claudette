package recipe

import (
	"fmt"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"tolk/internal/dataset"
	"tolk/internal/gpt"
	"tolk/internal/nn"
	"tolk/internal/plot"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
	"tolk/internal/tokenizer"
	"tolk/internal/tokenizer/tokentest"
)

// softmax64 returns the softmax of z in float64, with no shift: the reference
// of TestPredict, for logits small enough not to overflow.
func softmax64(z []float32, tau float64) []float64 {
	p := make([]float64, len(z))
	var s float64
	for j, v := range z {
		p[j] = math.Exp(float64(v) / tau)
		s += p[j]
	}
	for j := range p {
		p[j] /= s
	}
	return p
}

// TestLossAt: the loss at τ is −ln of the softmax of z/τ at y; at τ = 1 it is
// nn.SoftmaxCrossEntropy's. Logits of ±1000 give a finite loss, since the
// exponents are shifted by the largest.
func TestLossAt(t *testing.T) {
	z := []float32{1, 2, 3, -1}
	for _, tau := range []float64{0.5, 1, 2} {
		for y := range z {
			want := -math.Log(softmax64(z, tau)[y])
			if got := lossAt(z, y, tau); !(math.Abs(got-want) <= 1e-12) {
				t.Errorf("τ %v, y %d: %v, want %v", tau, y, got, want)
			}
		}
	}
	ce := nn.SoftmaxCrossEntropy(tensor.FromSlice(z, 1, 4), []int{1}, nil, nil)
	if got := lossAt(z, 1, 1); !(math.Abs(got-ce) <= 1e-12) {
		t.Errorf("τ 1: %v, want SoftmaxCrossEntropy's %v", got, ce)
	}
	want := math.Log(1+math.Exp(-1)+math.Exp(-2000)) + 1 // y is 1 below the largest
	if got := lossAt([]float32{1000, 999, -1000}, 1, 1); !(math.Abs(got-want) <= 1e-12) {
		t.Errorf("logits of ±1000: %v, want %v", got, want)
	}
}

// TestPredict: on a row of V = 50 whose probabilities are 0.45, 0.25, 0.12,
// 0.12 and 46 of 0.06/46, at the ids 49, 48, 47, 46 and 0 … 45, so that the
// order is not the ids', the prediction of each true id has the softmax's
// probability, entropy and losses at every τ, its rank in the order (the tie of
// 47 and 46 goes to 46), the mass of the last 10, and the nuclei of 2, 3, 4 and
// 12 ids, whose running sums 0.45, 0.70, 0.82, 0.94 and then 0.94 + 8·0.06/46
// pass 0.5, 0.8, 0.9 and 0.95 with room. The scratch is left in that order.
// At V = 3 nothing is outside the top 40. A flat row of 4 sums to exactly 0.5
// at 2 ids, which is then the nucleus of 0.5: the first sum that reaches p, as
// nn.Sampler's TopP keeps. A scratch of another length panics.
func TestPredict(t *testing.T) {
	const v = 50
	probs := append([]float64{0.45, 0.25, 0.12, 0.12}, slices.Repeat([]float64{0.06 / 46}, 46)...)
	z := make([]float32, v)
	for j, p := range probs { // the j-th most probable, at 49 … 46 for j < 4 and at j − 4 after
		id := j - 4
		if j < 4 {
			id = v - 1 - j
		}
		z[id] = float32(math.Log(p) + 3)
	}
	wantOrder := append([]int{49, 48, 46, 47}, testutil.Span(0, 46)...)
	pz := softmax64(z, 1)
	var entropy float64
	for _, p := range pz {
		entropy -= p * math.Log(p)
	}
	ranks := map[int]int{49: 1, 48: 2, 46: 3, 47: 4, 0: 5, 45: 50}
	for y, rank := range ranks {
		order := make([]int, v)
		q := predict(z, y, order)
		if !slices.Equal(order, wantOrder) {
			t.Fatalf("y %d: the order is %v, want %v", y, order, wantOrder)
		}
		if q.rank != rank || q.nucleus != [len(distNuclei)]int{2, 3, 4, 12} {
			t.Errorf("y %d: rank %d, nuclei %v; want %d, [2 3 4 12]", y, q.rank, q.nucleus, rank)
		}
		near := func(name string, got, want float64) {
			if !(math.Abs(got-want) <= 1e-12) {
				t.Errorf("y %d: %s %v, want %v", y, name, got, want)
			}
		}
		near("p", q.p, pz[y])
		near("entropy", q.entropy, entropy)
		near("outside", q.outside, 10*pz[45])
		for i, tau := range distTaus {
			near(fmt.Sprintf("loss at τ %v", tau), q.nll[i], -math.Log(softmax64(z, tau)[y]))
		}
	}
	small := []float32{2, 1, 0}
	q := predict(small, 2, make([]int, 3))
	if q.rank != 3 || q.outside != 0 || q.nucleus != [len(distNuclei)]int{1, 2, 2, 3} {
		t.Errorf("V = 3: rank %d, outside %v, nuclei %v; want 3, 0, [1 2 2 3]", q.rank, q.outside, q.nucleus)
	}
	if q := predict([]float32{0, 0, 0, 0}, 2, make([]int, 4)); q.rank != 3 || q.nucleus != [len(distNuclei)]int{2, 4, 4, 4} {
		t.Errorf("a flat row: rank %d, nuclei %v; want 3, [2 4 4 4]", q.rank, q.nucleus)
	}
	e := math.Exp(-1) // logits of ±1000, shifted by the largest: e^(−2000) is 0
	if q := predict([]float32{1000, 999, -1000}, 1, make([]int, 3)); q.rank != 2 || !(math.Abs(q.p-e/(1+e)) <= 1e-12) ||
		!(math.Abs(q.entropy-math.Log(1+e)-e/(1+e)) <= 1e-12) {
		t.Errorf("logits of ±1000: rank %d, p %v, entropy %v; want 2, %v, %v", q.rank, q.p, q.entropy, e/(1+e), math.Log(1+e)+e/(1+e))
	}
	testutil.MustPanicWith(t, "a short scratch", "recipe: predict: a scratch of 2 ids for 3 logits", func() {
		predict(small, 0, make([]int, 2))
	})
}

// TestTally: a tally counts a true id in the top k at a rank of k, and inside a
// nucleus at a rank of its size; it sums the rest.
func TestTally(t *testing.T) {
	var tl tally
	tl.add(prediction{nll: [len(distTaus)]float64{1: 2}, p: 0.25, rank: 5, entropy: 1, outside: 0.5, nucleus: [len(distNuclei)]int{4, 5, 6, 7}})
	tl.add(prediction{nll: [len(distTaus)]float64{1: 3}, p: 0.5, rank: 1, entropy: 2, outside: 0.25, nucleus: [len(distNuclei)]int{1, 1, 1, 1}})
	want := tally{n: 2, nll: [len(distTaus)]float64{1: 5}, p: 0.75, entropy: 3, outside: 0.75,
		top: [len(distTops)]int{1, 2, 2}, in: [len(distNuclei)]int{1, 2, 2, 2}, size: [len(distNuclei)]int{5, 6, 7, 8}}
	if tl != want {
		t.Errorf("%+v, want %+v", tl, want)
	}
	if unitTau < 0 || distTaus[unitTau] != 1 {
		t.Errorf("unitTau %d is not τ = 1 in %v", unitTau, distTaus)
	}
}

// TestBucket: the buckets of the context are 1, 2, 3–4, 5–8, … 65–128, 129–192,
// 193–256, 257–384 and 385 on, each cut at T; a curve puts a bucket that holds
// a row at log₂ of its geometric middle, and leaves out one that holds none.
func TestBucket(t *testing.T) {
	for c, want := range map[int]int{1: 0, 2: 1, 3: 2, 4: 2, 5: 3, 8: 3, 9: 4, 128: 7, 129: 8, 192: 8, 193: 9, 256: 9, 257: 10, 384: 10, 385: 11, 1024: 11} {
		if got := bucket(c); got != want {
			t.Errorf("bucket(%d) = %d, want %d", c, got, want)
		}
	}
	for _, tt := range []struct{ i, T, lo, hi int }{{0, 8, 1, 1}, {3, 8, 5, 8}, {3, 6, 5, 6}, {9, 256, 193, 256}, {11, 512, 385, 512}, {11, 1024, 385, 1024}} {
		if lo, hi := bucketSpan(tt.i, tt.T); lo != tt.lo || hi != tt.hi {
			t.Errorf("bucketSpan(%d, %d) = %d–%d, want %d–%d", tt.i, tt.T, lo, hi, tt.lo, tt.hi)
		}
	}
	x, y := curve([]mean{{2, 1}, {}, {6, 2}}, 4)
	if !slices.Equal(x, []float64{0, math.Log2(math.Sqrt(12))}) || !slices.Equal(y, []float64{2, 3}) {
		t.Errorf("curve: %v, %v; want [0 log₂ √12], [2 3]", x, y)
	}
}

// TestParabolaMin: a parabola 2(x − 0.98)² + 1.5 read at 0.95, 1 and 1.05 is
// least 0.02 below 1, 0.0008 below its value there (derivation 5); a line and a
// parabola that opens downward have no least point.
func TestParabolaMin(t *testing.T) {
	f := func(x float64) float64 { return 2*(x-0.98)*(x-0.98) + 1.5 }
	if delta, depth := parabolaMin(0.05, f(0.95), f(1), f(1.05)); !(math.Abs(delta+0.02) <= 1e-12 && math.Abs(depth-0.0008) <= 1e-12) {
		t.Errorf("δ %v, depth %v; want −0.02, 0.0008", delta, depth)
	}
	for _, ys := range [][3]float64{{1, 2, 3}, {1, 2, 1}} {
		if delta, depth := parabolaMin(1, ys[0], ys[1], ys[2]); !math.IsNaN(delta) || !math.IsNaN(depth) {
			t.Errorf("%v: δ %v, depth %v; want NaN", ys, delta, depth)
		}
	}
}

// namePieces are the pieces of TestNamer's vocabulary, by id.
var namePieces = []string{"\n", " Tom", " saw", ".", " I", " T", "Tom", " Łucja", " tom", " A1", " ", "\xe2\x80", "\x93", " Ab", ","}

// TestNamer: a name's piece is a space, a capital and a letter; a mention is a
// name's id after some text whose last character other than a space ends no
// sentence, first if its id has not come before, as a name or not, and
// repeated if it has. A character split across ids is whole in the text, and
// half a character ends no sentence.
func TestNamer(t *testing.T) {
	nm := namerOf(namePieces)
	var names []int
	for id, name := range nm.name {
		if name {
			names = append(names, id)
		}
	}
	if !slices.Equal(names, []int{1, 7, 13}) {
		t.Errorf("the names are the ids %v, want [1 7 13]: \" Tom\", \" Łucja\", \" Ab\"", names)
	}
	const no, first, again = noName, firstMention, repeatedMention
	for _, tt := range []struct {
		name string
		ids  []uint16
		want []mention
	}{
		{"the start of the text", []uint16{1}, []mention{no}},
		{"mid-sentence, then again", []uint16{2, 1, 2, 1}, []mention{no, first, no, again}},
		{"after the same id as no name", []uint16{1, 2, 1}, []mention{no, no, again}},
		{"two names", []uint16{2, 7, 14, 13, 2, 7, 1}, []mention{no, first, no, first, no, again, first}},
		{"after a line break", []uint16{2, 0, 1}, []mention{no, no, no}},
		{"after spaces", []uint16{2, 10, 10, 1}, []mention{no, no, no, first}},
		{"after a full stop and spaces", []uint16{2, 3, 10, 1}, []mention{no, no, no, no}},
		{"after a dash split across ids", []uint16{2, 11, 12, 1}, []mention{no, no, no, no}},
		{"after half a dash", []uint16{2, 11, 1}, []mention{no, no, first}},
		{"no names", []uint16{4, 5, 6, 8, 9}, []mention{no, no, no, no, no}},
	} {
		if got := nm.mentions(tt.ids); !slices.Equal(got, tt.want) {
			t.Errorf("%s: %v, want %v", tt.name, got, tt.want)
		}
	}
	for _, end := range sentenceEnds {
		if got := namerOf([]string{" saw", string(end), " Tom"}).mentions([]uint16{0, 1, 2}); got[2] != noName {
			t.Errorf("after %q: %v, want no name", end, got[2])
		}
	}
}

// TestNewNamer: a namer's pieces are its corpus's Decode, but that on a corpus
// of stories <|endoftext|> is a line break.
func TestNewNamer(t *testing.T) {
	dir := t.TempDir()
	tokentest.Stories(t, dir, "polishstories", storyTexts(400), storiesV)
	stories, err := Load(dir, smallStories("polishstories"))
	if err != nil {
		t.Fatal(err)
	}
	chars, err := Load(testutil.CorpusDir(t, abText), smallGPT())
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []*Corpus{stories, chars} {
		nm := newNamer(c)
		for id, piece := range nm.pieces {
			want, _ := c.Tok.Decode([]int{id})
			if c.Ends(uint16(id)) {
				want = "\n"
			}
			if piece != want {
				t.Errorf("%s: id %d is %q, want %q", c.Name, id, piece, want)
			}
		}
	}
	if end, _ := stories.Tok.(*tokenizer.BPE).Special(tokenizer.EndOfText); newNamer(stories).pieces[end] != "\n" {
		t.Errorf("%s: <|endoftext|> is %q", stories.Name, newNamer(stories).pieces[end])
	}
}

// windowCorpus is a corpus of four stories at <|endoftext|> = 9, the first,
// the second and the fourth in val, from position 1, as Load's split starts
// after position 0 (at FirstTarget).
func windowCorpus() *Corpus {
	return &Corpus{
		IDs:     []uint16{1, 2, 9, 3, 4, 5, 6, 9, 7, 9, 8, 8, 8, 8, 8, 8, 9},
		Starts:  []int{0, 3, 8, 10},
		Split:   dataset.Positions{Val: dataset.NewRanges(dataset.Range{Lo: 1, Hi: 8}, dataset.Range{Lo: 10, Hi: 17})},
		Stories: true,
		end:     9,
	}
}

// TestStoryWindows: a window holds the <|endoftext|> before a val story and
// the story with its own, cut to T ids after the first; the first story has
// none before it, and is left out. They come in the order of
// dataset.ShuffledSegments, the first k.
func TestStoryWindows(t *testing.T) {
	c := windowCorpus()
	of := map[int]map[int]dataset.Range{ // by T, the window of each story
		4: {1: {Lo: 2, Hi: 7}, 3: {Lo: 9, Hi: 14}},
		8: {1: {Lo: 2, Hi: 8}, 3: {Lo: 9, Hi: 17}},
	}
	for _, seed := range []uint64{1, 2, 3} {
		var order []int // the val stories but the first, as ShuffledSegments draws them
		for _, s := range dataset.ShuffledSegments(c.Split.Val, c.Starts, seed) {
			if s != 0 {
				order = append(order, s)
			}
		}
		for tt, windows := range of {
			for k := range 4 {
				var want []dataset.Range
				for _, s := range order[:min(k, len(order))] {
					want = append(want, windows[s])
				}
				if got := storyWindows(c, tt, k, seed); !slices.Equal(got, want) {
					t.Errorf("seed %d, T %d, k %d: %v, want %v", seed, tt, k, got, want)
				}
			}
		}
	}
}

// TestRandomWindows: a window starts one before a val position from which T
// targets fit in the text, the one that tensor.RNG.IntN draws of them with the
// seed, so that every such position is drawn, and another seed draws other
// windows. A T that fits nowhere panics.
func TestRandomWindows(t *testing.T) {
	c := windowCorpus()
	fits := append(testutil.Span(1, 8), testutil.Span(10, 14)...) // p + 4 ≤ 17
	starts := randomWindows(c, 4, 300, 1)
	rng := tensor.NewRNG(1)
	drawn := map[int]bool{}
	for i, a := range starts {
		if want := fits[rng.IntN(len(fits))] - 1; a != want {
			t.Fatalf("window %d starts at %d, want %d", i, a, want)
		}
		drawn[a+1] = true
	}
	if len(drawn) != len(fits) {
		t.Errorf("%d of the %d positions that fit drawn", len(drawn), len(fits))
	}
	if slices.Equal(randomWindows(c, 4, 300, 2), starts) {
		t.Error("seed 2 draws the windows of seed 1")
	}
	testutil.MustPanic(t, "no position fits", func() { randomWindows(c, 17, 1, 1) })
}

// tales returns n stories with names: "Tom" in mid-sentence, first and then
// again, and at the start of a sentence, where it is none, " Ala" for the first
// time after "to", and then again; of three lengths, so that a window of 16
// cuts some and not others.
func tales(n int) []string {
	stories := make([]string, n)
	for k := range stories {
		stories[k] = fmt.Sprintf("Ala saw Tom and %s. Then Tom ran.%s", nameOf(k), strings.Repeat(" Tom ran to Ala.", k%3))
	}
	return stories
}

// TestMeasure walks TestDistribution's path on a GPT of T = 16 on a corpus of
// stories with names, in under a second. Each loss at τ = 1 that measure sums
// is the model's own (gpt.Model.Losses) of a row of a window, and lands where
// it belongs: every row of the stories, by the bucket of its context, at a
// name's first or repeated mention (namer.mentions), counted by the name's
// piece; and the rows of the random windows whose targets are in val, by
// bucket. Some stories are cut at T and some are not, and both kinds of
// mention come up. The shares of the true id in the top k and in the nuclei
// grow with k and p, and so do the nuclei. It logs, and draws its three charts
// once a model is measured.
func TestMeasure(t *testing.T) {
	dir := t.TempDir()
	tokentest.Stories(t, dir, "polishstories", tales(400), storiesV)
	r := smallStories("polishstories")
	r.Context, r.Eval = 16, 100
	c, err := Load(dir, r)
	if err != nil {
		t.Fatal(err)
	}
	m := New(r, c).Model.(*gpt.Model)
	tt := m.Config.T
	stories, places := storyWindows(c, tt, 12, 1), randomWindows(c, tt, 10, 1)
	d := measure(m, c, stories, places)

	// The same sums from the model's Losses, row by row.
	var all mean
	var byKind [3]mean // by mention: noName, firstMention, repeatedMention
	byStart, byPlace := make([]mean, bucket(tt)+1), make([]mean, bucket(tt)+1)
	names := map[string]int{}
	nm := newNamer(c)
	cut := 0
	for _, w := range stories {
		ids := c.IDs[w.Lo:w.Hi]
		n := len(ids) - 1
		if n == tt {
			cut++
		}
		kinds := nm.mentions(ids)
		for i, l := range m.Losses(ids, testutil.Span(1, n+1)) {
			all.add(l)
			byStart[bucket(i+1)].add(l)
			byKind[kinds[i+1]].add(l)
			if kinds[i+1] != noName {
				names[nm.pieces[ids[i+1]]]++
			}
		}
	}
	if cut == 0 || cut == len(stories) || byKind[firstMention].n == 0 || byKind[repeatedMention].n == 0 {
		t.Fatalf("%d of %d stories cut at T, %d first and %d repeated mentions; the test needs both of each",
			cut, len(stories), byKind[firstMention].n, byKind[repeatedMention].n)
	}
	for _, a := range places {
		var pos []int
		for p := a + 1; p <= a+tt; p++ {
			if c.Split.Val.Contains(p) {
				pos = append(pos, p-a)
			}
		}
		for i, l := range m.Losses(c.IDs[a:a+tt+1], pos) {
			byPlace[bucket(pos[i])].add(l)
		}
	}

	same := func(name string, got, want mean) {
		t.Helper()
		if got.n != want.n || !(math.Abs(got.sum-want.sum) <= 1e-9*math.Abs(want.sum)) {
			t.Errorf("%s: %d rows of loss %v, want %d of %v", name, got.n, got.sum, want.n, want.sum)
		}
	}
	unit := func(c tally) mean { return mean{c.nll[unitTau], c.n} }
	same("the stories", unit(d.all), all)
	same("the first mentions", unit(d.first), byKind[firstMention])
	same("the repeated mentions", unit(d.repeated), byKind[repeatedMention])
	if len(d.start) != len(byStart) || len(d.random) != len(byPlace) {
		t.Fatalf("%d and %d buckets, want %d", len(d.start), len(d.random), len(byStart))
	}
	for i := range byStart {
		same(fmt.Sprintf("the stories at bucket %d", i), d.start[i], byStart[i])
		same(fmt.Sprintf("the random windows at bucket %d", i), d.random[i], byPlace[i])
	}
	if !maps.Equal(d.names, names) || d.stories != len(stories) || d.T != tt {
		t.Errorf("names %v, %d stories, T %d; want %v, %d, %d", d.names, d.stories, d.T, names, len(stories), tt)
	}
	for _, col := range []tally{d.all, d.first, d.repeated} {
		if !slices.IsSorted(col.top[:]) || col.top[len(distTops)-1] > col.n || !slices.IsSorted(col.in[:]) || col.in[len(distNuclei)-1] > col.n ||
			!slices.IsSorted(col.size[:]) {
			t.Errorf("not growing with k and p: %+v", col)
		}
	}

	logDistribution(t, "a tiny GPT", d)
	temp, atRandom, fromStart := distSeries("tiny", d)
	var above []float64 // the loss against τ above its value at τ = 1
	for _, l := range d.all.nll {
		above = append(above, (l-d.all.nll[unitTau])/float64(d.all.n))
	}
	if !slices.Equal(temp.X, distTaus[:]) || !slices.Equal(temp.Y, above) || temp.Name != "tiny" {
		t.Errorf("the line of τ is %v at %v, want %v", temp.Y, temp.X, above)
	}
	for _, tt := range []struct {
		name string
		line plot.Series
		ms   []mean
	}{{"at random places", atRandom, d.random}, {"from a story's start", fromStart, d.start}} {
		x, y := curve(tt.ms, d.T)
		if !slices.Equal(tt.line.X, x) || !slices.Equal(tt.line.Y, y) || len(x) != len(d.start) || tt.line.Name != "tiny" {
			t.Errorf("the line %s is %v at %v, want %v at %v, a point a bucket", tt.name, tt.line.Y, tt.line.X, y, x)
		}
	}
	charts := t.TempDir()
	t.Setenv("LLM_CHARTS", charts)
	drawDistribution(t, nil, nil, nil)
	if files, _ := os.ReadDir(charts); len(files) != 0 {
		t.Errorf("no model measured, and %d charts drawn", len(files))
	}
	three := func(line plot.Series) []plot.Series { return slices.Repeat([]plot.Series{line}, 3) }
	drawDistribution(t, three(temp), three(atRandom), three(fromStart))
	for _, name := range []string{"distribution-temperature", "distribution-context", "distribution-position"} {
		if _, err := os.Stat(filepath.Join(charts, name+".svg")); err != nil {
			t.Error(err)
		}
	}
}
