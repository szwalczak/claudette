package gpt2

import (
	"cmp"
	"errors"
	"math"
	"slices"
	"strings"
	"testing"
	"testing/iotest"
	"unicode"

	"tolk/internal/gpt"
	"tolk/internal/nn"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
	"tolk/internal/tokenizer"
)

// TestSplitLAMBADA: lm-eval's lambada_openai and _encode_pair on cases by
// hand, each written as Python cuts it: text.split(' ') for the last word,
// then rstrip of the context. Whitespace before the last space moves to the
// target, a tab or a line break is no place to cut, and a text whose last
// word is empty has a target of one space. A text without a space, or of an
// empty context, is an error.
func TestSplitLAMBADA(t *testing.T) {
	for _, tt := range []struct{ text, context, target string }{
		{"a b", "a", " b"},
		{"He said it was the dog", "He said it was the", " dog"},
		{"\"Who?\"\n\nShe looked at Tom.", "\"Who?\"\n\nShe looked at", " Tom."},
		{"a b ", "a b", " "},
		{"a\tb c", "a\tb", " c"},
		{"a  b", "a", "  b"},
		{"a\n b", "a", "\n b"},
		{"a \t\n b", "a", " \t\n b"},
		{"a\u00a0 b", "a", "\u00a0 b"},
		{"a\x1f b", "a", "\x1f b"},
		{"a\x1b b", "a\x1b", " b"},
		{"a\u200b b", "a\u200b", " b"},
	} {
		context, target, err := splitLAMBADA(tt.text)
		if context != tt.context || target != tt.target || err != nil {
			t.Errorf("splitLAMBADA(%q) = %q, %q, %v; want %q, %q", tt.text, context, target, err, tt.context, tt.target)
		}
	}
	for _, text := range []string{"", "ab", "a\tb", "a\nb", " b", "\n b", "  "} {
		if context, target, err := splitLAMBADA(text); err == nil {
			t.Errorf("splitLAMBADA(%q) = %q, %q; want an error", text, context, target)
		}
	}
}

// pythonSpaces are the characters for which Python's str.isspace is true,
// from Python 3: the c in range(0x110000) for which chr(c).isspace().
const pythonSpaces = "\t\n\v\f\r\x1c\x1d\x1e\x1f \u0085\u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005" +
	"\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000"

// TestIsSpace: isSpace is Python's str.isspace at every code point.
func TestIsSpace(t *testing.T) {
	for r := range rune(unicode.MaxRune + 1) {
		if got, want := isSpace(r), strings.ContainsRune(pythonSpaces, r); got != want {
			t.Errorf("isSpace(%U) = %v, want %v", r, got, want)
		}
	}
}

// byteIDs is an Encode whose ids are the bytes of s, so that a context's ids
// always start the whole text's.
func byteIDs(s string) ([]int, error) {
	ids := make([]int, len(s))
	for i := range len(s) {
		ids[i] = int(s[i])
	}
	return ids, nil
}

// gluing is byteIDs with "x " one id, 300: a token across the end of the
// context, which GPT-2's split never makes.
func gluing(s string) ([]int, error) {
	var ids []int
	for i := 0; i < len(s); i++ {
		if strings.HasPrefix(s[i:], "x ") {
			ids = append(ids, 300)
			i++
			continue
		}
		ids = append(ids, int(s[i]))
	}
	return ids, nil
}

// TestEncodeLAMBADA: the ids are the context's and then the whole text's past
// as many, and Prefix says whether the context's start the whole's. Under
// gluing they do not, and the ids are lm-eval's all the same: the context's
// "a", "x", then the whole's past two, "y", so the space is lost. A target of
// no ids, an error of encode or of the split is an error, and an id past
// dataset.MaxVocab panics.
func TestEncodeLAMBADA(t *testing.T) {
	for _, tt := range []struct {
		name   string
		encode func(string) ([]int, error)
		text   string
		want   Passage
	}{
		{"bytes", byteIDs, "ab cd", Passage{IDs: []uint16{'a', 'b', ' ', 'c', 'd'}, Context: 2, Prefix: true}},
		{"bytes, the whitespace moved", byteIDs, "a\n b", Passage{IDs: []uint16{'a', '\n', ' ', 'b'}, Context: 1, Prefix: true}},
		{"gluing", gluing, "ax y", Passage{IDs: []uint16{'a', 'x', 'y'}, Context: 2, Prefix: false}},
		{"gluing elsewhere", gluing, "x ax y", Passage{IDs: []uint16{300, 'a', 'x', 'y'}, Context: 3, Prefix: false}},
	} {
		got, err := encodeLAMBADA(tt.encode, tt.text)
		if err != nil || !slices.Equal(got.IDs, tt.want.IDs) || got.Context != tt.want.Context || got.Prefix != tt.want.Prefix {
			t.Errorf("%s: %+v, %v; want %+v", tt.name, got, err, tt.want)
		}
	}
	one := func(string) ([]int, error) { return []int{1}, nil }
	if _, err := encodeLAMBADA(one, "a b"); err == nil || !strings.Contains(err.Error(), "a target of no ids") {
		t.Errorf("a target of no ids: %v", err)
	}
	boom := errors.New("boom")
	for k := range 2 { // the context's encoding fails, or the whole text's alone
		calls := 0
		failing := func(s string) ([]int, error) {
			if calls++; calls == k+1 {
				return nil, boom
			}
			return byteIDs(s)
		}
		if _, err := encodeLAMBADA(failing, "a b"); !errors.Is(err, boom) {
			t.Errorf("encode fails at call %d: %v, want %v", k+1, err, boom)
		}
	}
	if _, err := encodeLAMBADA(byteIDs, "ab"); err == nil {
		t.Errorf("a passage without a space: no error")
	}
	large := func(s string) ([]int, error) {
		ids, _ := byteIDs(s)
		ids[0] = 70_000
		return ids, nil
	}
	testutil.MustPanicWith(t, "an id past MaxVocab", "dataset: Uint16s: ", func() { encodeLAMBADA(large, "a bc") })
}

// TestReadLAMBADA: the passages of a file of JSON lines, in its order, each as
// encodeLAMBADA gives it, with or without a line break at the end. A line that
// is not {"text": …}, or a passage that encodeLAMBADA refuses, is an error
// naming its line; so are a reader's error and a file of no passages.
func TestReadLAMBADA(t *testing.T) {
	for _, file := range []string{"{\"text\": \"a b\"}\n{\"text\": \"Who, Tom\"}\n", "{\"text\": \"a b\"}\n{\"text\": \"Who, Tom\"}"} {
		ps, err := ReadLAMBADA(strings.NewReader(file), byteIDs)
		if err != nil || len(ps) != 2 {
			t.Fatalf("%q: %d passages, %v; want 2", file, len(ps), err)
		}
		for k, text := range []string{"a b", "Who, Tom"} {
			if want, _ := encodeLAMBADA(byteIDs, text); !slices.Equal(ps[k].IDs, want.IDs) || ps[k].Context != want.Context || !ps[k].Prefix {
				t.Errorf("%q: passage %d is %+v, want %+v", file, k, ps[k], want)
			}
		}
	}
	good := "{\"text\": \"a b\"}\n"
	for _, tt := range []struct{ name, file, want string }{
		{"not JSON", good + "a b\n", "line 2: "},
		{"an empty line", good + "\n" + good, "line 2: "},
		{"a text of a number", "{\"text\": 5}\n", "line 1: "},
		{"no text", good + good + "{\"words\": \"a b\"}\n", "line 3: no text"},
		{"a null text", "{\"text\": null}\n", "line 1: no text"},
		{"a passage without a space", good + "{\"text\": \"ab\"}\n", "line 2: a passage without a space"},
		{"no passages", "", "no passages"},
	} {
		if ps, err := ReadLAMBADA(strings.NewReader(tt.file), byteIDs); err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("%s: %d passages, %v; want an error with %q", tt.name, len(ps), err, tt.want)
		}
	}
	boom := errors.New("boom")
	if _, err := ReadLAMBADA(iotest.ErrReader(boom), byteIDs); !errors.Is(err, boom) {
		t.Errorf("a reader's error: %v, want %v", err, boom)
	}
}

// TestLAMBADABatches: lambadaBatches by hand, and on 3,000 lengths of LAMBADA's
// range under GPT-2's EvalWindows, where every batch is sorted, within its
// windows, and as large as they allow, and the batch of the most rows runs
// first and the others from the longest down. By hand, windows(t) = ⌊10/t⌋: the
// lengths 1, 2, 2 make a batch, which a fourth passage, of 3, would break; 3
// and 5 make one, of the most rows, 10; 7 is alone. Windows of 0 put each
// passage alone: of 1, 2, 3 and 4 ids, 4 has the most rows; of 2, 2 and 1, the
// later 2 runs first, the first of the run. Under windows(t) = ⌊2/t⌋, 1 and 1
// tie with 2 for the most rows, and 2, the longer, runs first.
func TestLAMBADABatches(t *testing.T) {
	tenth := func(t int) int { return 10 / t }
	for _, tt := range []struct {
		lens    []int
		windows func(int) int
		want    [][]int
	}{
		{[]int{5, 1, 3, 2, 2, 7}, tenth, [][]int{{2, 0}, {5}, {1, 3, 4}}},
		{[]int{1, 2, 3, 4}, func(int) int { return 0 }, [][]int{{3}, {2}, {1}, {0}}},
		{[]int{2, 2, 1}, func(int) int { return 0 }, [][]int{{1}, {0}, {2}}},
		{[]int{1, 1, 2}, func(t int) int { return 2 / t }, [][]int{{2}, {0, 1}}},
		{[]int{4}, tenth, [][]int{{0}}},
		{nil, tenth, nil},
	} {
		if got := lambadaBatches(tt.lens, tt.windows); !slices.EqualFunc(got, tt.want, slices.Equal) {
			t.Errorf("lambadaBatches(%v) = %v, want %v", tt.lens, got, tt.want)
		}
	}

	rng := tensor.NewRNG(1)
	lens := make([]int, 3000)
	for k := range lens {
		lens[k] = 57 + rng.IntN(224-57+1)
	}
	windows := gpt2Shape.EvalWindows
	byLength := func(a, b int) int { return cmp.Or(cmp.Compare(lens[a], lens[b]), cmp.Compare(a, b)) }
	byFirst := func(a, b []int) int { return byLength(a[0], b[0]) }
	run := lambadaBatches(lens, windows)
	batches := slices.SortedFunc(slices.Values(run), byFirst) // as they were cut
	order := slices.Concat(batches...)
	if !slices.Equal(slices.Sorted(slices.Values(order)), testutil.Span(0, len(lens))) {
		t.Fatalf("the batches hold %d indices, not each of %d once", len(order), len(lens))
	}
	if !slices.IsSortedFunc(order, byLength) {
		t.Errorf("the passages are not sorted by length, then index")
	}
	for k, b := range batches {
		w := windows(lens[b[len(b)-1]])
		if len(b) > w || k+1 < len(batches) && len(b)+1 <= windows(lens[batches[k+1][0]]) {
			t.Errorf("batch %d: %d passages up to %d ids, %d windows at that length", k, len(b), lens[b[len(b)-1]], w)
		}
	}
	rows := func(b []int) int { return len(b) * lens[b[len(b)-1]] }
	for k, b := range run[1:] {
		if rows(b) > rows(run[0]) {
			t.Errorf("batch %d of the run has %d rows, more than the first's %d", k+1, rows(b), rows(run[0]))
		}
	}
	if !slices.IsSortedFunc(run[1:], func(a, b []int) int { return byFirst(b, a) }) {
		t.Errorf("the batches after the first do not run from the longest down")
	}
	t.Logf("%d passages of 57 to 224 ids: %d batches, the first %d of %d ids", len(lens), len(batches), len(run[0]), lens[run[0][len(run[0])-1]])
}

// lambadaShape is a small GPT for the tests of ScoreLAMBADA, whose passages
// are 2 to T = 12 ids.
var lambadaShape = gpt.Config{V: 11, T: 12, D: 12, Heads: 3, L: 2}

// randomPassages returns n passages of random ids for c, of 2 to T ids, each
// of a context of at least one id and a target of at least one.
func randomPassages(seed uint64, n int, c gpt.Config) []Passage {
	rng := tensor.NewRNG(seed)
	ps := make([]Passage, n)
	for k := range ps {
		l := 2 + rng.IntN(c.T-1)
		ps[k] = Passage{IDs: testutil.RandomText(rng, l, c.V), Context: 1 + rng.IntN(l-1), Prefix: true}
	}
	return ps
}

// alone scores a passage by hand: a Forward of its ids alone, every row through
// the head, the loss of each target id by nn.SoftmaxCrossEntropy of its row,
// its argmax by a loop that keeps the first, and the best other logit by a
// loop that skips the target, for the margin: the least over the ids it gets,
// or the largest over those it misses.
func alone(m *gpt.Model, p Passage) Scored {
	v := m.Config.V
	z := m.Forward(p.IDs, len(p.IDs))
	s := Scored{Correct: true}
	var gets, misses []float64
	for j := p.Context; j < len(p.IDs); j++ {
		row, y := z.Data[(j-1)*v:j*v], int(p.IDs[j])
		s.NLL += nn.SoftmaxCrossEntropy(tensor.FromSlice(row, 1, v), []int{y}, nil, nil)
		best, other := 0, math.Inf(-1)
		for i, x := range row {
			if x > row[best] {
				best = i
			}
			if i != y && float64(x) > other {
				other = float64(x)
			}
		}
		if gap := float64(row[y]) - other; best == y {
			gets = append(gets, gap)
		} else {
			misses = append(misses, -gap)
		}
	}
	if s.Correct = len(misses) == 0; s.Correct {
		s.Margin = slices.Min(gets)
	} else {
		s.Margin = slices.Max(misses)
	}
	return s
}

// TestScoreLAMBADA: on a small random model, tied and untied, 40 passages of 2
// to 12 ids score in two batches, 32 and 8, padded with 0 or with V − 1, as
// each scores alone (alone), to the bit, in the order given. Some are
// correct and some not, each by a margin above 0. With a head of zeros every
// logit is 0: the argmax is id 0, the first, each target id costs ln V, and
// every margin is 0. No passages score as none.
// A logit of NaN in every row, in an untied head, makes every passage
// incorrect, of an NLL of NaN. A passage of no context, of no target or longer
// than T panics, as does an id outside the vocabulary, and a pad outside it
// even where no batch needs one.
func TestScoreLAMBADA(t *testing.T) {
	for _, untied := range []bool{false, true} {
		c := lambadaShape
		c.Untied = untied
		m := gpt.New(c, tensor.NewRNG(1))
		ps := randomPassages(2, 40, c)
		want := make([]Scored, len(ps))
		for k, p := range ps {
			want[k] = alone(m, p)
		}
		if correct, _ := Metrics(want); correct == 0 || correct == len(ps) {
			t.Fatalf("untied = %v: %d of %d passages correct, want some of each", untied, correct, len(ps))
		}
		for k, s := range want {
			if !(s.Margin > 0) {
				t.Errorf("untied = %v: passage %d has the margin %v, want one above 0 with random logits", untied, k, s.Margin)
			}
		}
		lens := make([]int, len(ps))
		for k, p := range ps {
			lens[k] = len(p.IDs)
		}
		if b := lambadaBatches(lens, c.EvalWindows); len(b) != 2 || len(b[0]) != 32 || len(b[1]) != 8 {
			t.Fatalf("untied = %v: %d batches, want 32 passages and then 8", untied, len(b))
		}
		for _, pad := range []uint16{0, uint16(c.V - 1)} {
			got := ScoreLAMBADA(m, ps, pad)
			for k := range ps {
				if got[k] != want[k] {
					t.Errorf("untied = %v, pad %d: passage %d %+v, alone %+v", untied, pad, k, got[k], want[k])
				}
			}
		}
	}

	m := gpt.New(lambadaShape, tensor.NewRNG(1))
	clear(m.Head.W.Data) // tied: the embedding too
	ln := math.Log(float64(lambadaShape.V))
	ps := []Passage{{IDs: []uint16{3, 0, 0}, Context: 1}, {IDs: []uint16{3, 0, 2}, Context: 1}, {IDs: []uint16{5, 4, 0}, Context: 2}}
	if got, want := ScoreLAMBADA(m, ps, 0), []Scored{{2 * ln, true, 0}, {2 * ln, false, 0}, {ln, true, 0}}; !slices.Equal(got, want) {
		t.Errorf("a head of zeros: %+v, want %+v", got, want)
	}
	if got := ScoreLAMBADA(m, nil, 0); len(got) != 0 {
		t.Errorf("no passages: %+v", got)
	}
	c := lambadaShape
	c.Untied = true
	nan := gpt.New(c, tensor.NewRNG(1))
	nan.Head.W.Data[2*c.D] = float32(math.NaN()) // id 2's logit is NaN in every row
	for k, s := range ScoreLAMBADA(nan, append(ps, Passage{IDs: []uint16{3, 2}, Context: 1}), 0) {
		if s.Correct || !math.IsNaN(s.NLL) {
			t.Errorf("a NaN logit, passage %d: %+v, want incorrect and NaN", k, s)
		}
	}

	good := Passage{IDs: []uint16{1, 2, 3}, Context: 1}
	for _, tt := range []struct {
		name string
		p    Passage
	}{
		{"no context", Passage{IDs: []uint16{1, 2}, Context: 0}},
		{"no target", Passage{IDs: []uint16{1, 2}, Context: 2}},
		{"longer than T", Passage{IDs: make([]uint16, lambadaShape.T+1), Context: 1}},
	} {
		testutil.MustPanicWith(t, tt.name, "gpt2: ScoreLAMBADA: ", func() { ScoreLAMBADA(m, []Passage{good, tt.p}, 0) })
	}
	testutil.MustPanicWith(t, "a pad of V, unused", "gpt2: ScoreLAMBADA: ", func() {
		ScoreLAMBADA(m, []Passage{good, good}, uint16(lambadaShape.V))
	})
	testutil.MustPanic(t, "an id of V", func() {
		ScoreLAMBADA(m, []Passage{good, {IDs: []uint16{1, uint16(lambadaShape.V)}, Context: 1}}, 0)
	})
}

// TestMetrics: the passages correct, and exp of the mean NLL; of none, 0 and
// NaN.
func TestMetrics(t *testing.T) {
	if correct, ppl := Metrics([]Scored{{NLL: 1, Correct: true}, {NLL: 2}, {NLL: 3, Correct: true}}); correct != 2 || ppl != math.Exp(2) {
		t.Errorf("Metrics = %d, %v; want 2, e²", correct, ppl)
	}
	if correct, ppl := Metrics(nil); correct != 0 || !math.IsNaN(ppl) {
		t.Errorf("Metrics(nil) = %d, %v; want 0, NaN", correct, ppl)
	}
}

// realLAMBADA returns the passages of OpenAI's LAMBADA in GPT-2's ids, read
// from DataDir by ReadLAMBADA, or skips t without the files.
func realLAMBADA(t *testing.T) (*gpt.Model, *tokenizer.BPE, []Passage) {
	t.Helper()
	f := testutil.Fetched(t, "lambada")
	m, tok := realGPT2(t)
	ps, err := ReadLAMBADA(f, tok.Encode)
	if err != nil {
		t.Fatal(err)
	}
	return m, tok, ps
}

// TestGPT2LAMBADAFile: OpenAI's LAMBADA in GPT-2's ids is D9's: 5,153
// passages of 57 to 224 ids, 430,230 in all, whose targets are 6,573 ids,
// 1,143 of them two ids or more, and every context's ids start the whole
// text's, as GPT-2's split makes them. Skips without the files.
func TestGPT2LAMBADAFile(t *testing.T) {
	_, _, ps := realLAMBADA(t)
	ids, targets, long, shortest, longest, prefix := 0, 0, 0, math.MaxInt, 0, 0
	for _, p := range ps {
		n := len(p.IDs) - p.Context
		ids, targets = ids+len(p.IDs), targets+n
		if n >= 2 {
			long++
		}
		if p.Prefix {
			prefix++
		}
		shortest, longest = min(shortest, len(p.IDs)), max(longest, len(p.IDs))
	}
	if len(ps) != 5153 || ids != 430_230 || targets != 6573 || long != 1143 || shortest != 57 || longest != 224 || prefix != len(ps) {
		t.Errorf("%d passages of %d to %d ids, %d in all; targets %d ids, %d of two or more; %d contexts a prefix\n"+
			"want 5,153 of 57 to 224, 430,230; 6,573, 1,143; all", len(ps), shortest, longest, ids, targets, long, prefix)
	}
}

// TestGPT2PaddedBatch: derivation 5 of tasks/10-gpt2.md on GPT-2's weights. 20
// passages of LAMBADA, spread over its lengths from the longest, 224 ids, to
// the shortest, 57, score in batches padded with <|endoftext|> or with id 0 as
// each alone, to the bit: two batches, the first cut by EvalWindows. Skips
// without the files, and under the race detector, as TestGPT2Cache does.
func TestGPT2PaddedBatch(t *testing.T) {
	if testutil.RaceDetector {
		t.Skip("the race detector: TestScoreLAMBADA runs the same code")
	}
	m, tok, all := realLAMBADA(t)
	paddedBatch(t, m, tok, all)
}

// paddedBatch is TestGPT2PaddedBatch on the model m, of GPT-2's shape, and
// the passages all of LAMBADA.
func paddedBatch(t *testing.T, m Scorer, tok *tokenizer.BPE, all []Passage) {
	byLength := slices.SortedStableFunc(slices.Values(testutil.Span(0, len(all))), func(a, b int) int {
		return cmp.Compare(len(all[a].IDs), len(all[b].IDs))
	})
	var ps []Passage
	for k := 19; k >= 0; k-- {
		ps = append(ps, all[byLength[k*(len(all)-1)/19]])
	}
	lens := make([]int, len(ps))
	want := make([]Scored, len(ps))
	for k, p := range ps {
		lens[k] = len(p.IDs)
		want[k] = ScoreLAMBADA(m, ps[k:k+1], 0)[0]
	}
	eot, _ := tok.Special(tokenizer.EndOfText)
	batches := lambadaBatches(lens, m.Shape().EvalWindows)
	t.Logf("%d passages of %d to %d ids, in %d batches", len(ps), slices.Min(lens), slices.Max(lens), len(batches))
	for _, pad := range []uint16{uint16(eot), 0} {
		got := ScoreLAMBADA(m, ps, pad)
		for k := range ps {
			if got[k] != want[k] {
				t.Errorf("pad %d: passage %d %+v, alone %+v", pad, k, got[k], want[k])
			}
		}
	}
}
