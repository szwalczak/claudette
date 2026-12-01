package recipe

import (
	"math"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	"tolk/internal/dataset"
	"tolk/internal/nn"
	"tolk/internal/plot"
	"tolk/internal/tensor"
	"tolk/internal/tokenizer/tokentest"
)

// TestSweepSettings: the 13 settings of D12 pass Check and have the names of
// the grid, and closer orders them from plain sampling to greedy: τ = 1, then
// the larger k at p = 1, then the larger p, then the lower τ.
func TestSweepSettings(t *testing.T) {
	var labels []string
	for _, s := range sweepSettings {
		if err := s.Check(); err != nil {
			t.Errorf("%+v: %v", s, err)
		}
		labels = append(labels, settingLabel(s))
	}
	want := []string{"τ = 1", "τ = 0.9", "τ = 0.8", "τ = 0.7", "τ = 0.6", "τ = 0.5",
		"top-p 0.95", "top-p 0.9", "top-p 0.8", "top-p 0.5", "top-k 40", "top-k 10", "greedy"}
	if !slices.Equal(labels, want) {
		t.Errorf("labels %q, want %q", labels, want)
	}
	byCloser := slices.SortedFunc(slices.Values(sweepSettings), closer)
	var got []string
	for _, s := range byCloser {
		got = append(got, settingLabel(s))
	}
	want = []string{"τ = 1", "top-k 40", "top-k 10", "top-p 0.95", "top-p 0.9", "top-p 0.8", "top-p 0.5",
		"τ = 0.9", "τ = 0.8", "τ = 0.7", "τ = 0.6", "τ = 0.5", "greedy"}
	if !slices.Equal(got, want) {
		t.Errorf("by closer: %q, want %q", got, want)
	}
	for _, s := range sweepSettings {
		if c := closer(s, s); c != 0 {
			t.Errorf("closer(%s, itself) = %d", settingLabel(s), c)
		}
	}
}

// sweepCorpus returns a corpus of openingStories, with a GPT of T = 16 on it,
// and models copies of the GPT, each built by New from the same recipe.
func sweepCorpus(t *testing.T, models int) (*Corpus, []Model) {
	t.Helper()
	dir := t.TempDir()
	stories, _ := openingStories(400)
	tokentest.Stories(t, dir, "polishstories", stories, storiesV)
	r := smallStories("polishstories")
	r.Context, r.Eval = 16, 100
	c, err := Load(dir, r)
	if err != nil {
		t.Fatal(err)
	}
	ms := make([]Model, models)
	for i := range ms {
		ms[i] = New(r, c).Model
	}
	return c, ms
}

// sweepStarts returns the starts of two prompts on c, as Prompt pads them to
// one id (promptStarts).
func sweepStarts(t *testing.T, c *Corpus) [][]uint16 {
	t.Helper()
	return promptStarts(t, c, []string{"Ala ma", "Jaś i kot"}, 1)
}

// TestSweep: each continuation of the sweep is Continue's at its setting, its
// start and its seed, on a GPT whose window of 16 the continuations pass, with
// its text; and three workers draw what one draws.
func TestSweep(t *testing.T) {
	c, models := sweepCorpus(t, 3)
	starts := sweepStarts(t, c)
	settings := []nn.Sampler{{Temp: 1, TopP: 1}, {Temp: 1, TopK: 3, TopP: 1}, {Temp: 0.5, TopP: 0.8}, {Temp: 0, TopP: 1}}
	const k, n = 3, 24
	out := sweep(c, models, settings, starts, k, n)
	if len(out) != len(settings) {
		t.Fatalf("%d rows, want %d", len(out), len(settings))
	}
	for i, s := range settings {
		if len(out[i]) != len(starts)*k {
			t.Fatalf("setting %d: %d continuations, want %d", i, len(out[i]), len(starts)*k)
		}
		for j, start := range starts {
			for seed := range k {
				got := out[i][j*k+seed]
				ids, ended := c.Continue(models[0], tensor.NewRNG(ContinueSeed+uint64(seed)), start, n, &s)
				want := sample{start: start, ids: ids, ended: ended, text: textOf(c, ids)}
				if !reflect.DeepEqual(got, want) {
					t.Errorf("setting %d, start %d, seed %d: %+v, want Continue's %+v", i, j, ContinueSeed+seed, got, want)
				}
			}
		}
	}
	if one := sweep(c, models[:1], settings, starts, k, n); !reflect.DeepEqual(one, out) {
		t.Errorf("one worker draws other continuations than three")
	}
}

// TestTextOf: the text of ids is Decode's, with U+FFFD for a byte that is not
// UTF-8, as PrintContinuations prints it.
func TestTextOf(t *testing.T) {
	c, _ := sweepCorpus(t, 0)
	ids, err := c.Tok.Encode("Ćma 🌸")
	if err != nil {
		t.Fatal(err)
	}
	if got := textOf(c, dataset.Uint16s(ids)); got != "Ćma 🌸" {
		t.Errorf("textOf = %q", got)
	}
	if got := textOf(c, []uint16{'a', 0xC4, 'b'}); got != "a�b" { // the bytes are the first 256 ids
		t.Errorf("textOf of a byte that is not UTF-8 = %q", got)
	}
}

// TestRealStories: each real story is the opening of a val story, as openings
// gives it, after <|endoftext|>, and then its rest: all of it, ended, when it
// has fewer ids than the limit, and else as many ids as the limit, not ended.
// Asking for more stories than val holds gives all it holds.
func TestRealStories(t *testing.T) {
	c, _ := sweepCorpus(t, 0)
	const n = 8
	openings, err := c.openings(n, OpeningWords, OpeningSeed)
	if err != nil {
		t.Fatal(err)
	}
	var whole []longStory // the stories of the openings
	for s := range c.longStories(OpeningWords, OpeningSeed) {
		if whole = append(whole, s); len(whole) == n {
			break
		}
	}
	short, long := 0, 0 // the rests of fewer ids than the limit, and of more
	const limit = 12
	for _, lim := range []int{limit, 1000} {
		got := realStories(c, n, OpeningWords, lim, OpeningSeed)
		if len(got) != n {
			t.Fatalf("limit %d: %d stories, want %d", lim, len(got), n)
		}
		for i, s := range got {
			if s.start[0] != uint16(c.end) || textOf(c, s.start[1:]) != openings[i] {
				t.Errorf("limit %d, story %d: start %q, want <|endoftext|> and %q", lim, i, textOf(c, s.start), openings[i])
			}
			rest := whole[i].ids[len(s.start)-1:]
			want := rest[:min(len(rest), lim)]
			if !slices.Equal(s.ids, want) || s.ended != (len(rest) < lim) || s.text != textOf(c, want) {
				t.Errorf("limit %d, story %d: %d ids, ended %v, %q; want %d, %v", lim, i, len(s.ids), s.ended, s.text, len(want), len(rest) < lim)
			}
			if lim == limit && len(rest) < lim {
				short++
			} else if lim == limit {
				long++
			}
		}
	}
	if short == 0 || long == 0 {
		t.Fatalf("%d rests shorter than %d ids and %d longer: the test needs both", short, limit, long)
	}
	all := 0
	for range c.longStories(OpeningWords, OpeningSeed) {
		all++
	}
	if got := realStories(c, all+1, OpeningWords, limit, OpeningSeed); len(got) != all {
		t.Errorf("%d stories asked of %d: got %d", all+1, all, len(got))
	}
}

// storyPieces are the pieces of a vocabulary for the tests of D12's names: id 0 is
// <|endoftext|> as newNamer reads it, and id 11 is "Tom" as a prompt opens with it.
var storyPieces = []string{"\n", " Tom", " ran", ".", " Ala", " saw", " Kot", " a", " b", " c", " d",
	"Tom", " MacTom", " Tomek"}

// pieceSample returns the sample of start and ids over storyPieces, its text
// the pieces of ids joined.
func pieceSample(start, ids []uint16, ended bool) sample {
	var b strings.Builder
	for _, id := range ids {
		b.WriteString(storyPieces[id])
	}
	return sample{start: start, ids: ids, ended: ended, text: b.String()}
}

// TestEncodedIn: a continuation in another vocabulary is read in c's ids: its
// start is its prompt's on c, k seeds to a prompt, and its ids are its text,
// U+FFFD and an empty text among them, encoded by c's tokenizer, which decode
// to the text; its text and its end are its own.
func TestEncodedIn(t *testing.T) {
	c, _ := sweepCorpus(t, 1)
	starts := sweepStarts(t, c)
	other := []sample{ // ids of another vocabulary, which encodedIn does not read
		{start: []uint16{9}, ids: []uint16{1, 2}, ended: true, text: " Ala ma kota."},
		{start: []uint16{9}, ids: []uint16{3}, ended: false, text: ""},
		{start: []uint16{8}, ids: []uint16{4, 5, 6}, ended: false, text: " Jaś\n\nzzz\uFFFDb"},
		{start: []uint16{8}, ids: []uint16{7}, ended: true, text: " i kot."},
	}
	got := encodedIn(c, other, starts, 2)
	if len(got) != len(other) {
		t.Fatalf("%d samples, want %d", len(got), len(other))
	}
	for r, s := range got {
		text, err := c.Tok.Decode(dataset.Ints(s.ids))
		if !slices.Equal(s.start, starts[r/2]) || err != nil || text != other[r].text || s.text != other[r].text || s.ended != other[r].ended {
			t.Errorf("sample %d: start %v, ids %v that decode to %q (%v), text %q, ended %v; want the start %v and %+v",
				r, s.start, s.ids, text, err, s.text, s.ended, starts[r/2], other[r])
		}
	}
	if n := len(got[0].ids); n == 0 || n >= len(other[0].text) {
		t.Errorf("%q is %d ids of c's, want fewer than its bytes", other[0].text, n)
	}
}

// TestUnseenCounts: the words of the samples that never holds, lowercased as
// words reads them, from the most frequent, ties alphabetically, with a count
// past one; a word that never lacks, and one of never that no sample has, are
// not listed.
func TestUnseenCounts(t *testing.T) {
	samples := []sample{{text: "Zzz kot, ala. Kot zzz qq"}, {text: "qq yy"}}
	want := []string{"kot ×2", "qq ×2", "zzz ×2", "yy"}
	if got := unseenCounts([]string{"kot", "qq", "ww", "yy", "zzz"}, samples); !slices.Equal(got, want) {
		t.Errorf("unseenCounts = %q, want %q", got, want)
	}
	if got := unseenCounts([]string{"kot"}, nil); len(got) != 0 {
		t.Errorf("unseenCounts of none = %q", got)
	}
}

// TestNewNames: a name is new unless a word of start begins with it, wherever
// the word is, whatever its id; it is read after start, so a capital after
// start's full stop starts a sentence; and each id counts once.
func TestNewNames(t *testing.T) {
	nm := namerOf(storyPieces)
	tests := []struct {
		start, ids []uint16
		want       int
	}{
		{[]uint16{0, 4, 5}, []uint16{1}, 1},                 // "Ala saw▸ Tom"
		{[]uint16{0, 4, 5}, []uint16{1, 5, 1, 5, 6}, 2},     // Tom twice, then Kot
		{[]uint16{0, 1}, []uint16{5, 1}, 0},                 // Tom starts the start's sentence, and is held by it
		{[]uint16{0, 11, 2}, []uint16{5, 1}, 0},             // "Tom ran▸ saw Tom": the prompt opens with Tom, another id
		{[]uint16{0, 12}, []uint16{5, 1}, 1},                // " MacTom▸ saw Tom": Tom inside a word is not held
		{[]uint16{0, 13}, []uint16{5, 1}, 0},                // " Tomek▸ saw Tom": a word that begins as Tom holds it
		{[]uint16{0, 4, 3}, []uint16{1}, 0},                 // "Ala.▸ Tom" starts a sentence
		{[]uint16{0, 4, 5}, []uint16{3, 6, 2, 5, 6}, 1},     // Kot first at a sentence's start, then a name
		{[]uint16{0, 5}, []uint16{4, 2, 5, 4}, 1},           // Ala at "saw▸ Ala", then again
		{[]uint16{0, 4, 5}, nil, 0},                         // nothing drawn
		{[]uint16{0, 4, 5}, []uint16{7, 8, 9, 10, 2, 3}, 0}, // no capital
	}
	for _, tt := range tests {
		if got := newNames(nm, tt.start, tt.ids); got != tt.want {
			t.Errorf("newNames(%v, %v) = %d, want %d", tt.start, tt.ids, got, tt.want)
		}
	}
}

// TestScore: the proxies of three samples, counted by hand. The first has new
// names, Tom and Kot, a word that train never contains, "kot", twice, and
// "kot ran saw" twice but no 4-gram twice; the second repeats two 4-grams of
// its six; the third has one of them once, which is no repetition.
func TestScore(t *testing.T) {
	samples := []sample{
		pieceSample([]uint16{0, 4, 5}, []uint16{1, 2, 3, 6, 2, 5, 6, 2, 5, 4, 5, 1, 3}, true), // " Tom ran. Kot ran saw Kot ran saw Ala saw Tom."
		pieceSample([]uint16{0}, []uint16{7, 8, 9, 10, 7, 8, 9, 10, 7}, false),                // " a b c d a b c d a"
		pieceSample([]uint16{0}, []uint16{7, 8, 9, 10}, true),                                 // " a b c d"
	}
	got := score(namerOf(storyPieces), []string{"kot", "zzz"}, samples)
	want := proxies{samples: 3, ended: 2, ids: 26, words: 24, unseen: 2, grams: 15, repeated: 2, names: 2}
	if got != want {
		t.Errorf("score = %+v, want %+v", got, want)
	}
	if got := score(namerOf(storyPieces), nil, nil); got != (proxies{}) {
		t.Errorf("score of none = %+v", got)
	}
}

// TestDiversity: the bigrams of each start's k continuations, and the distinct
// ones among them: two of the same text give half, two that end in the same
// word are still two, and a text of one word gives none.
func TestDiversity(t *testing.T) {
	texts := []string{"a b c", "a, b c!", "x y", "z y", "z", "x y"}
	samples := make([]sample, len(texts))
	for i, text := range texts {
		samples[i].text = text
	}
	if pairs, distinct := diversity(samples, 2); pairs != 7 || distinct != 5 {
		// start 1: ab bc twice, 2 of 4; start 2: xy zy, 2 of 2; start 3: xy, 1 of 1
		t.Errorf("diversity at k = 2: %d pairs, %d distinct; want 7 and 5", pairs, distinct)
	}
	if pairs, distinct := diversity(samples, 6); pairs != 7 || distinct != 4 {
		t.Errorf("diversity at k = 6: %d pairs, %d distinct; want 7 and 4", pairs, distinct)
	}
}

// TestShareRatio: shares and their ratios, 0 for an empty set, +Inf over a
// share of 0, and a ratio of exactly 1.5 that a quotient of two shares misses.
func TestShareRatio(t *testing.T) {
	if share(3, 4) != 0.75 || share(0, 0) != 0 {
		t.Errorf("share(3, 4) = %v, share(0, 0) = %v", share(3, 4), share(0, 0))
	}
	tests := []struct {
		a, b, c, d int
		want       float64
	}{
		{0, 0, 1, 2, 0},
		{0, 5, 0, 0, 0},
		{1, 2, 0, 4, math.Inf(1)},
		{3, 20, 1, 10, 1.5}, // 0.15/0.1 is 1.4999999999999998 in float64
		{2, 3, 1, 3, 2},
		{1, 4, 1, 2, 0.5},
	}
	for _, tt := range tests {
		if got := ratio(tt.a, tt.b, tt.c, tt.d); got != tt.want {
			t.Errorf("ratio(%d, %d, %d, %d) = %v, want %v", tt.a, tt.b, tt.c, tt.d, got, tt.want)
		}
	}
}

// realLine is the real stories of the tests of the rule: 10% of their 4-grams
// repeated, and 2 new names per 100 words.
var realLine = proxies{samples: 100, ended: 100, words: 1000, grams: 100, repeated: 10, names: 20}

// with returns realLine changed by f: a setting's proxies, in a test.
func with(f func(p *proxies)) proxies {
	p := realLine
	p.samples, p.ended = 1000, 1000
	f(&p)
	return p
}

// TestPasses: against gives the ratio of repetition per 4-gram and of names per
// word, in that order; each bound of the rule holds at its edge, and fails one
// past it.
func TestPasses(t *testing.T) {
	if rep, names := with(func(p *proxies) { p.repeated, p.names, p.words = 15, 10, 2000 }).against(realLine); rep != 1.5 || names != 0.25 {
		t.Errorf("against = %v, %v; want 1.5 and 0.25", rep, names)
	}
	tests := []struct {
		name string
		p    proxies
		want bool
	}{
		{"as the real stories", with(func(p *proxies) {}), true},
		{"90% ended", with(func(p *proxies) { p.ended = 900 }), true},
		{"89.9% ended", with(func(p *proxies) { p.ended = 899 }), false},
		{"1.5 times the repetition", with(func(p *proxies) { p.repeated = 15 }), true},
		{"1.6 times the repetition", with(func(p *proxies) { p.repeated = 16 }), false},
		{"1.5 times the repetition, of twice the 4-grams", with(func(p *proxies) { p.repeated, p.grams = 30, 200 }), true},
		{"1.5 times the new names", with(func(p *proxies) { p.names = 30 }), true},
		{"1.55 times the new names", with(func(p *proxies) { p.names = 31 }), false},
		{"1.5 times the new names, in twice the words", with(func(p *proxies) { p.names, p.words = 60, 2000 }), true},
		{"no repetition, no names", with(func(p *proxies) { p.repeated, p.names = 0, 0 }), true},
	}
	for _, tt := range tests {
		if got := tt.p.passes(realLine); got != tt.want {
			t.Errorf("%s: passes = %v, want %v", tt.name, got, tt.want)
		}
	}
}

// TestRuleOrder: the settings that pass come first, wherever they stand in the
// grid, by fewer words that train never contains, the same share going to the
// closer to plain; then those that do not, by the larger of their two ratios,
// a tie going to the closer.
func TestRuleOrder(t *testing.T) {
	plain, t09, p09, k40, greedy := sweepSettings[0], sweepSettings[1], sweepSettings[7], sweepSettings[10], sweepSettings[12]
	settings := []nn.Sampler{plain, t09, p09, k40, greedy}
	label := func(order []int) []string {
		var s []string
		for _, i := range order {
			s = append(s, settingLabel(settings[i]))
		}
		return s
	}
	ps := []proxies{
		with(func(p *proxies) { p.unseen, p.names = 30, 40 }),   // plain: 2 times the names
		with(func(p *proxies) { p.unseen = 20 }),                // τ = 0.9: passes, 2%
		with(func(p *proxies) { p.unseen, p.words = 40, 2000 }), // top-p 0.9: passes, 2% too, and the closer, at τ = 1
		with(func(p *proxies) { p.ended = 500 }),                // top-k 40: ends half, ratios 1
		with(func(p *proxies) { p.unseen, p.repeated = 0, 15 }), // greedy: passes at 1.5 times the repetition, no word unseen
	}
	want := []string{"greedy", "top-p 0.9", "τ = 0.9", "top-k 40", "τ = 1"}
	if got := label(ruleOrder(settings, ps, realLine)); !slices.Equal(got, want) {
		t.Errorf("order %q, want %q", got, want)
	}

	ps = []proxies{
		with(func(p *proxies) { p.repeated = 20 }),              // plain: 2 times the repetition
		with(func(p *proxies) { p.names = 40 }),                 // τ = 0.9: 2 times the names, and plain is the closer
		with(func(p *proxies) { p.repeated, p.names = 18, 18 }), // top-p 0.9: 1.8 times, the larger of 1.8 and 0.9
		with(func(p *proxies) { p.repeated, p.names = 10, 50 }), // top-k 40: 1 and 2.5 times
		with(func(p *proxies) { p.repeated, p.ended = 16, 0 }),  // greedy: 1.6 times, and ends none
	}
	want = []string{"greedy", "top-p 0.9", "τ = 1", "τ = 0.9", "top-k 40"}
	if got := label(ruleOrder(settings, ps, realLine)); !slices.Equal(got, want) {
		t.Errorf("none passes: order %q, want %q", got, want)
	}
}

// TestScoreSweep: on texts written for it, over the corpus of TestSweep, the
// words that train never contains are those of all the texts, "qux" of the
// continuations and "xyzzy" of the real stories. Each setting's proxies are
// score's with its diversity, the real stories' are counted by hand, plain
// sampling's at the first seed are score's of its first continuation of each
// start, and the order is ruleOrder's against the real stories.
func TestScoreSweep(t *testing.T) {
	c, _ := sweepCorpus(t, 0)
	starts := sweepStarts(t, c) // "Ala ma" and "Jaś i kot"
	of := func(start []uint16, text string, ended bool) sample {
		ids, err := c.Tok.Encode(text)
		if err != nil {
			t.Fatal(err)
		}
		return sample{start: start, ids: dataset.Uint16s(ids), ended: ended, text: text}
	}
	const k = 2
	samples := make([][]sample, len(sweepSettings))
	for i := range samples {
		for _, start := range starts {
			for s := range k { // a run of 1 to 5 "kot", Jaś, and 0 to 2 "qux"
				text := " " + strings.Repeat("kot ", 1+(i+s)%5) + "Jaś" + strings.Repeat(" qux", i%3) + "."
				samples[i] = append(samples[i], of(start, text, (i+s)%2 == 0))
			}
		}
	}
	var stories []sample
	for _, start := range starts {
		stories = append(stories, of(start, " kot kot kot kot kot Jaś łąka xyzzy.", true))
	}
	res := scoreSweep(c, samples, stories, k)
	if !reflect.DeepEqual(res.samples, samples) || !reflect.DeepEqual(res.real, stories) {
		t.Errorf("the samples are not those given")
	}
	// Each story has 8 words, of which "xyzzy" is never in train, and 5 4-grams, of
	// which "kot kot kot kot" comes again; Jaś is new after "Ala ma" alone.
	want := proxies{samples: 2, ended: 2, ids: 2 * len(stories[0].ids), words: 16, unseen: 2, grams: 10, repeated: 2, names: 1}
	if res.line != want {
		t.Errorf("the real stories' proxies %+v, want %+v", res.line, want)
	}
	never, nm := []string{"qux", "xyzzy"}, newNamer(c)
	for i, ss := range samples {
		want := score(nm, never, ss)
		want.pairs, want.distinct = diversity(ss, k)
		if res.ps[i] != want {
			t.Errorf("setting %d: proxies %+v, want %+v", i, res.ps[i], want)
		}
	}
	if want := score(nm, never, []sample{samples[0][0], samples[0][k]}); res.first != want {
		t.Errorf("plain at the first seed: %+v, want %+v", res.first, want)
	}
	if want := ruleOrder(sweepSettings, res.ps, res.line); !slices.Equal(res.order, want) {
		t.Errorf("order %v, want %v", res.order, want)
	}
	if slices.Equal(res.order, ruleOrder(sweepSettings, res.ps, res.ps[0])) {
		t.Fatalf("the order against plain sampling is the order against the real stories: the test needs another")
	}
}

// TestProxyRow: a row of the table, with each ratio to the real stories, and
// the real stories' own, without ratios or diversity.
func TestProxyRow(t *testing.T) {
	p := proxies{samples: 4, ended: 3, ids: 50, words: 40, unseen: 2, grams: 20, repeated: 3, names: 2, pairs: 10, distinct: 7}
	if got, want := proxyRow(p, &realLine), "  75.0%    5.00%  15.00% (1.50×)    5.00 (2.50×)       12.5  0.700"; got != want {
		t.Errorf("proxyRow =\n%q, want\n%q", got, want)
	}
	line := proxies{samples: 2, ended: 1, ids: 9, words: 8, grams: 4, repeated: 1, names: 1}
	if got, want := proxyRow(line, nil), "  50.0%    0.00%  25.00%            12.50               4.5  –"; got != want {
		t.Errorf("proxyRow of the real stories =\n%q, want\n%q", got, want)
	}
}

// TestSweepPoints: the real stories first, then each setting by its label, at
// its shares of repeated 4-grams (X) and of words that train never contains
// (Y), in percent.
func TestSweepPoints(t *testing.T) {
	res := sweepResult{ps: make([]proxies, len(sweepSettings)), line: proxies{words: 8, unseen: 1, grams: 4, repeated: 1}}
	res.ps[len(res.ps)-1] = proxies{words: 4, unseen: 1, grams: 2, repeated: 1}
	want := []plot.Point{{X: 25, Y: 12.5, Label: "real stories"}}
	for _, s := range sweepSettings {
		want = append(want, plot.Point{Label: settingLabel(s)})
	}
	want[len(want)-1].X, want[len(want)-1].Y = 50, 25
	if got := sweepPoints(res); !slices.Equal(got, want) {
		t.Errorf("sweepPoints = %v, want %v", got, want)
	}
}

// TestRunSweep walks TestSamplingSweep's path on a GPT of T = 16, in under a
// second: runSweep on two workers is scoreSweep of sweep's continuations on
// one worker and of realStories'. It logs, and draws the chart.
func TestRunSweep(t *testing.T) {
	c, models := sweepCorpus(t, 2)
	starts := sweepStarts(t, c)
	const k, n = 2, 20
	res := runSweep(c, models, starts, k, n, OpeningWords)
	samples, stories := sweep(c, models[:1], sweepSettings, starts, k, n), realStories(c, len(starts)*k, OpeningWords, n, OpeningSeed)
	if want := scoreSweep(c, samples, stories, k); !reflect.DeepEqual(res, want) {
		t.Errorf("runSweep is not scoreSweep of sweep's continuations on one worker and of realStories'")
	}
	logSweep(t, "tiny", res)
	charts := t.TempDir()
	t.Setenv("LLM_CHARTS", charts)
	drawSweep(t, "tiny", "A tiny GPT's settings", res)
	if _, err := os.Stat(filepath.Join(charts, "sampling-tiny.svg")); err != nil {
		t.Errorf("the chart: %v", err)
	}
}
