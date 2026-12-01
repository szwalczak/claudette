package recipe

import (
	"errors"
	"fmt"
	"io/fs"
	"iter"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"tolk/internal/cli"
	"tolk/internal/dataset"
	"tolk/internal/fetch"
	"tolk/internal/nn"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
	"tolk/internal/tokenizer"
	"tolk/internal/tokenizer/tokentest"
	"tolk/internal/trainer"
)

// TestWords: a word is a run of letters, of any script, lowercased; anything
// else, a byte that is not UTF-8 included, ends it. Breaking off the loop
// stops the words.
func TestWords(t *testing.T) {
	for _, tt := range []struct {
		text string
		want []string
	}{
		{"", nil},
		{" \n.,!", nil},
		{"Once upon a time", []string{"once", "upon", "a", "time"}},
		{"Don't go!", []string{"don", "t", "go"}},
		{"“Hi,” said Lily’s mom…", []string{"hi", "said", "lily", "s", "mom"}},
		{"Zażółć GĘŚLĄ jaźń", []string{"zażółć", "gęślą", "jaźń"}},
		{"ÉCOLE", []string{"école"}},
		{"a1b 22 c_d", []string{"a", "b", "c", "d"}},
		{"x\xffy", []string{"x", "y"}},
		{"🌸end🦋", []string{"end"}},
	} {
		if got := slices.Collect(Words(tt.text)); !slices.Equal(got, tt.want) {
			t.Errorf("Words(%q) = %q, want %q", tt.text, got, tt.want)
		}
	}
	var first []string
	for w := range Words("one two three") {
		first = append(first, w)
		break
	}
	if !slices.Equal(first, []string{"one"}) {
		t.Errorf("the words before a break: %q", first)
	}
}

// TestRepeats: a 4-gram is four words in a row, and it is repeated each time
// it comes again, overlapping or not; three words or fewer hold none.
func TestRepeats(t *testing.T) {
	for _, tt := range []struct {
		text            string
		grams, repeated int
	}{
		{"", 0, 0},
		{"one two three", 0, 0},
		{"one two three four", 1, 0},
		{"a b c d a b c d", 5, 1},
		{"a a a a a a", 3, 2},
		{"x y z w x y z v x y z w", 9, 1},
		{"the cat sat on the mat and the cat sat on the hat", 10, 2},
	} {
		grams, repeated := Repeats(slices.Collect(Words(tt.text)))
		if grams != tt.grams || repeated != tt.repeated {
			t.Errorf("Repeats(%q) = %d, %d; want %d, %d", tt.text, grams, repeated, tt.grams, tt.repeated)
		}
	}
}

// nameOf returns a word of letters that names the number k, and is no word of
// storyTexts: "zab" for 1, "zba" for 26.
func nameOf(k int) string {
	name := []byte{'z'}
	for {
		name = append(name, byte('a'+k%26))
		if k /= 26; k == 0 {
			return string(name)
		}
	}
}

// namedStories returns n stories, each ending in a word of its own, nameOf its
// number, with no white space or punctuation after it: the next story's first
// word would join it if a train text were not cut at <|endoftext|>.
func namedStories(n int) []string {
	stories := make([]string, n)
	for k := range stories {
		stories[k] = fmt.Sprintf("Ala ma kota, a kot ma Alę i %s", nameOf(k))
	}
	return stories
}

// inTrainPart reports whether story k of c is in the train that TrainFrac keeps,
// by its last position, its <|endoftext|>: the first FirstTarget positions are
// nobody's.
func inTrainPart(c *Corpus, k int) bool {
	return c.Train.Contains(dataset.SegmentSpan(c.Starts, len(c.IDs), k).Hi - 1)
}

// TestUnseen: the words that train never contains are the words of the stories
// that are not in the train that TrainFrac keeps, val's and test's among them,
// the words that two stories would make if one text ran into the next, and
// "endoftext", which a train text would hold if it kept <|endoftext|>'s name.
// Every word of a train story is seen, whatever its case.
func TestUnseen(t *testing.T) {
	dir := t.TempDir()
	stories := namedStories(400)
	tokentest.Stories(t, dir, "polishstories", stories, storiesV)
	r := smallStories("polishstories")
	r.TrainFrac = 0.5
	c, err := Load(dir, r)
	if err != nil {
		t.Fatal(err)
	}
	var texts, want []string
	inTrain := 0
	for k := range stories {
		name := nameOf(k)
		texts = append(texts, strings.ToUpper(name), name+"ala")
		want = append(want, name+"ala")
		if !inTrainPart(c, k) {
			want = append(want, name)
		} else {
			inTrain++
		}
	}
	texts = append(texts, "ALA ma KOTA, a kot ma alę.", tokenizer.EndOfText)
	want = append(want, "endoftext")
	slices.Sort(want)
	if got := c.unseen(texts); !slices.Equal(got, want) {
		t.Errorf("unseen = %q,\nwant %q", got, want)
	}
	if inTrain == 0 || inTrain == len(stories) {
		t.Errorf("%d of %d stories in train: the test needs some in and some out", inTrain, len(stories))
	}
	if got := c.unseen(nil); got != nil {
		t.Errorf("unseen(nil) = %q", got)
	}
}

// TestPrintPrompts (D15 of tasks/08-tinystories.md): each prompt is continued by
// Sample after <|endoftext|> and the prompt, with tensor.NewRNG(ContinueSeed),
// cut at the first <|endoftext|>, whose count of ids and whether it ended head
// it. The continuation of a prompt does not depend on the prompts before it.
// The two last lines count the continuations that ended, and the words that no
// story of train holds, which they list, a single one too (at n = 4).
func TestPrintPrompts(t *testing.T) {
	dir := t.TempDir()
	stories := namedStories(400)
	tokentest.Stories(t, dir, "polishstories", stories, storiesV)
	r := smallStories("polishstories")
	r.Steps, r.Eval = 100, 100
	c, err := Load(dir, r)
	if err != nil {
		t.Fatal(err)
	}
	x := New(r, c)
	log := trainer.Run(x.Model, c.IDs, x.Train, x.Val, x.Opt, x.TC)
	train := map[string]bool{} // the words of the train stories, from their texts
	for k, s := range stories {
		if inTrainPart(c, k) {
			for w := range Words(s) {
				train[w] = true
			}
		}
	}
	prompts := []string{"Ala ma", "", "Zebra i kot\n\nma", "Alę i"}
	endings, single := map[bool]int{}, false // over both n: the continuations that ended and not, and whether one n has one unseen word
	for _, n := range []int{4, 60} {
		var blocks []string
		ended, all, count, never := 0, 0, 0, map[string]bool{}
		for k, p := range prompts {
			start, err := c.Prompt(p, 1)
			if err != nil {
				t.Fatal(err)
			}
			ids := x.Model.Sample(tensor.NewRNG(ContinueSeed), start, n, nil)
			end, how := len(ids), "did not end"
			if i := slices.Index(ids, uint16(c.end)); i >= 0 {
				end, how = i, "ended"
				ended++
			}
			endings[end < len(ids)]++
			text, err := c.Tok.Decode(dataset.Ints(ids[:end]))
			if err != nil {
				t.Fatal(err)
			}
			text = strings.ToValidUTF8(text, "\uFFFD")
			blocks = append(blocks, fmt.Sprintf("\n%d. %d tokens, %s:\n%s▸%s\n", k+1, end, how, p, text))
			for w := range Words(text) {
				all++
				if !train[w] {
					never[w] = true
					count++
				}
			}
		}
		single = single || len(never) == 1
		want := fmt.Sprintf("\ncontinuations of 4 prompts, each after <|endoftext|>, of at most %d tokens drawn with the seed 1, cut at the first <|endoftext|>:\n", n) +
			strings.Join(blocks, "") +
			fmt.Sprintf("\nended within %d tokens: %d of 4 (%.1f%%)\n", n, ended, 100*float64(ended)/4) +
			fmt.Sprintf("words that train never contains: %d of %d (%.1f%%)", count, all, 100*float64(count)/float64(all))
		if count > 0 {
			want += ": " + strings.Join(slices.Sorted(maps.Keys(never)), ", ")
		}
		want += "\n"
		var b strings.Builder
		if err := x.PrintPrompts(cli.NewPrinter(&b), c, log[len(log)-1], prompts, n); err != nil {
			t.Fatal(err)
		}
		if got := b.String(); got != want {
			t.Errorf("n = %d: the continuations are\n%s\nwant\n%s", n, got, want)
		}
		b.Reset()
		if err := x.PrintPrompts(cli.NewPrinter(&b), c, log[len(log)-1], prompts[2:3], n); err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(b.String(), strings.Replace(blocks[2], "\n3. ", "\n1. ", 1)) {
			t.Errorf("n = %d: the third prompt alone is continued as\n%s\nwant\n%s", n, b.String(), blocks[2])
		}
	}
	if endings[true] == 0 || endings[false] == 0 || !single {
		t.Errorf("%d continuations ended and %d did not, and an n with one unseen word: %v; the test needs both endings and that n",
			endings[true], endings[false], single)
	}
}

// TestPrintPromptsEdges: a model that diverged gets a line and no draw; no
// prompts and n = 0 print counts of none; a corpus that is not of stories and
// n < 0 panic.
func TestPrintPromptsEdges(t *testing.T) {
	dir := t.TempDir()
	tokentest.Stories(t, dir, "polishstories", storyTexts(400), storiesV)
	r := smallStories("polishstories")
	r.Eval = 100
	c, err := Load(dir, r)
	if err != nil {
		t.Fatal(err)
	}
	x := New(r, c)
	print := func(last trainer.Point, prompts []string, n int) string {
		var b strings.Builder
		if err := x.PrintPrompts(cli.NewPrinter(&b), c, last, prompts, n); err != nil {
			t.Fatal(err)
		}
		return b.String()
	}
	if got := print(trainer.Point{Val: math.NaN()}, []string{"Ala"}, 10); got != "\nno continuations from a model that diverged\n" {
		t.Errorf("a model that diverged: %q", got)
	}
	if got, want := print(trainer.Point{}, nil, 10), "\ncontinuations of 0 prompts, each after <|endoftext|>, of at most 10 tokens drawn with the seed 1, cut at the first <|endoftext|>:\n"+
		"\nended within 10 tokens: 0 of 0 (-)\nwords that train never contains: 0 of 0 (-)\n"; got != want {
		t.Errorf("no prompts: %q, want %q", got, want)
	}
	if got := print(trainer.Point{}, []string{"Ala"}, 0); !strings.Contains(got, "\n1. 0 tokens, did not end:\nAla▸\n\nended within 0 tokens: 0 of 1 (0.0%)\nwords that train never contains: 0 of 0 (-)\n") {
		t.Errorf("n = 0: %q", got)
	}
	chars := testutil.CorpusDir(t, abText)
	rc := smallGPT()
	cc, err := Load(chars, rc)
	if err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct {
		name string
		x    *Run
		c    *Corpus
		n    int
		want string
	}{
		{"n < 0", x, c, -1, "recipe: PrintContinuations: on polishstories with n = -1"},
		{"not stories", New(rc, cc), cc, 1, "recipe: PrintContinuations: on shakespeare with n = 1"},
	} {
		func() {
			defer func() {
				if p := recover(); !strings.HasPrefix(fmt.Sprint(p), tt.want) {
					t.Errorf("%s: panic %v, want one that starts with %q", tt.name, p, tt.want)
				}
			}()
			_ = tt.x.PrintPrompts(cli.NewPrinter(&strings.Builder{}), tt.c, trainer.Point{}, nil, tt.n)
		}()
	}
}

// TestPrintContinuations (D13 of tasks/09-inference.md): k continuations of
// each prompt, prompt by prompt, each drawn by the Continuer with a generator
// of its seed, 1 to k, after the prompt's ids padded, and printed with its
// seed, its ids and whether it ended; the counts are over all of them. A
// prompt that does not encode is an error before anything is printed, and a
// continuation that does not decode an error after the header.
func TestPrintContinuations(t *testing.T) {
	dir := t.TempDir()
	tokentest.Stories(t, dir, "polishstories", storyTexts(400), storiesV)
	c, err := Load(dir, smallStories("polishstories"))
	if err != nil {
		t.Fatal(err)
	}
	prompts := []string{"Ala", "kot\nma"}
	const pad = 8 // longer than either prompt, so that both are padded
	calls := 0
	cont := func(rng *tensor.RNG, start []uint16, n int) ([]uint16, bool) {
		prompt, seed := prompts[calls/2], uint64(calls%2+1)
		want, err := c.Prompt(prompt, pad)
		if err != nil {
			t.Fatal(err)
		}
		if got, wantU := rng.Float64(), tensor.NewRNG(seed).Float64(); got != wantU || !slices.Equal(start, want) || len(start) != pad || n != 5 {
			t.Errorf("call %d: the generator's first value %v, start %v, n = %d; want %v (seed %d), %v, 5", calls, got, start, n, wantU, seed, want)
		}
		ids, err := c.Tok.Encode(fmt.Sprintf(" zzz %d", calls))
		if err != nil {
			t.Fatal(err)
		}
		calls++
		return dataset.Uint16s(ids), calls%2 == 0
	}
	var b strings.Builder
	if err := c.PrintContinuations(cli.NewPrinter(&b), prompts, pad, 5, 2, cont); err != nil {
		t.Fatal(err)
	}
	ids := func(k int) int { e, _ := c.Tok.Encode(fmt.Sprint(" zzz ", k)); return len(e) }
	want := "\ncontinuations of 2 prompts, each after <|endoftext|>, of at most 5 tokens drawn with the seeds 1 to 2, cut at the first <|endoftext|>:\n" +
		fmt.Sprintf("\n1. seed 1, %d tokens, did not end:\nAla▸ zzz 0\n", ids(0)) +
		fmt.Sprintf("\n1. seed 2, %d tokens, ended:\nAla▸ zzz 1\n", ids(1)) +
		fmt.Sprintf("\n2. seed 1, %d tokens, did not end:\nkot\nma▸ zzz 2\n", ids(2)) +
		fmt.Sprintf("\n2. seed 2, %d tokens, ended:\nkot\nma▸ zzz 3\n", ids(3)) +
		"\nended within 5 tokens: 2 of 4 (50.0%)\nwords that train never contains: 4 of 4 (100.0%): zzz\n"
	if got := b.String(); got != want || calls != 4 {
		t.Errorf("%d calls, and the continuations\n%s\nwant 4 and\n%s", calls, got, want)
	}

	chars := *c
	chars.Tok = tokenizer.NewChar("Ala ma kota\n")
	b.Reset()
	if err := chars.PrintContinuations(cli.NewPrinter(&b), []string{"Ala", "Zosia"}, 1, 5, 1, cont); err == nil ||
		!strings.Contains(err.Error(), `prompt "Zosia"`) || b.Len() != 0 {
		t.Errorf("a prompt that does not encode: %v, and printed %q", err, b.String())
	}
	far := func(*tensor.RNG, []uint16, int) ([]uint16, bool) { return []uint16{storiesV}, false }
	b.Reset()
	if err := c.PrintContinuations(cli.NewPrinter(&b), prompts, 1, 5, 1, far); err == nil || !strings.HasPrefix(b.String(), "\ncontinuations of 2 prompts") {
		t.Errorf("an id outside the vocabulary: %v, and printed %q", err, b.String())
	}
	testutil.MustPanicWith(t, "k = 0", "recipe: PrintContinuations: on polishstories with n = 5 and k = 0",
		func() { _ = c.PrintContinuations(cli.NewPrinter(&b), prompts, 1, 5, 0, cont) })
}

// TestCut: Cut keeps the ids before the first <|endoftext|> of a corpus of
// stories and says that one ended them; on other text no id ends a sample.
func TestCut(t *testing.T) {
	dir := t.TempDir()
	tokentest.Stories(t, dir, "polishstories", storyTexts(400), storiesV)
	c, err := Load(dir, smallStories("polishstories"))
	if err != nil {
		t.Fatal(err)
	}
	end := uint16(c.end)
	chars, err := Load(testutil.CorpusDir(t, abText), smallGPT())
	if err != nil {
		t.Fatal(err)
	}
	unset := uint16(chars.end) // 0 off stories: an id of the text, which must not end it
	for _, tt := range []struct {
		c     *Corpus
		ids   []uint16
		want  []uint16
		ended bool
	}{
		{c, []uint16{5, 6, end, 7, end}, []uint16{5, 6}, true},
		{c, []uint16{end}, []uint16{}, true},
		{c, []uint16{5, 6}, []uint16{5, 6}, false},
		{c, nil, nil, false},
		{chars, []uint16{1, unset, 2}, []uint16{1, unset, 2}, false},
	} {
		if got, ended := tt.c.Cut(tt.ids); !slices.Equal(got, tt.want) || ended != tt.ended {
			t.Errorf("%s: Cut(%v) = %v, %v; want %v, %v", tt.c.Name, tt.ids, got, ended, tt.want, tt.ended)
		}
	}
	if chars.Ends(unset) || !c.Ends(end) || c.Ends(end+1) {
		t.Error("Ends: <|endoftext|> ends a sample of stories alone, and no id one of other text")
	}
}

// scripted is a Model whose Generate yields the ids of its script and counts
// in drawn the ids it has made, each before it yields it, as a model draws a
// number before it yields an id. Every other method is the nil Model's, which
// Continue does not call.
type scripted struct {
	Model
	script []uint16
	drawn  int // the ids made, over every range
	calls  int // the calls of Generate
}

func (m *scripted) Generate(*tensor.RNG, []uint16, *nn.Sampler) iter.Seq[uint16] {
	m.calls++
	return func(yield func(uint16) bool) {
		for _, id := range m.script {
			m.drawn++
			if !yield(id) {
				return
			}
		}
	}
}

// TestContinueScripted (D4 of tasks/09-inference.md): on a corpus of stories
// whose <|endoftext|> is 9, Continue stops at the first 9, drops it and says
// the sample ended, also when it is the nth id or the first; a sample that
// does not reach it within n is n ids that did not end. It reads no id past
// the last it needs. n = 0 reads none, but calls Generate, which checks the
// prompt and the sampler. On a corpus of other text, 9 is an id like any other.
func TestContinueScripted(t *testing.T) {
	stories, other := &Corpus{Stories: true, end: 9}, &Corpus{end: 9}
	for _, tt := range []struct {
		name   string
		c      *Corpus
		script []uint16
		n      int
		want   []uint16
		ended  bool
	}{
		{"an end within n", stories, []uint16{3, 4, 9, 5, 6}, 4, []uint16{3, 4}, true},
		{"the end as the nth id", stories, []uint16{3, 4, 9, 5}, 3, []uint16{3, 4}, true},
		{"the end as the first id", stories, []uint16{9, 3}, 2, []uint16{}, true},
		{"the end after n", stories, []uint16{3, 4, 5, 9}, 3, []uint16{3, 4, 5}, false},
		{"a second end", stories, []uint16{3, 9, 4, 9}, 4, []uint16{3}, true},
		{"n = 0", stories, []uint16{9}, 0, []uint16{}, false},
		{"another corpus", other, []uint16{3, 9, 0, 4, 5}, 4, []uint16{3, 9, 0, 4}, false},
	} {
		m := &scripted{script: tt.script}
		ids, ended := tt.c.Continue(m, nil, nil, tt.n, nil)
		if !slices.Equal(ids, tt.want) || ids == nil || ended != tt.ended {
			t.Errorf("%s: %#v, ended %v; want %v, %v", tt.name, ids, ended, tt.want, tt.ended)
		}
		drawn := len(tt.want)
		if tt.ended {
			drawn++
		}
		if m.drawn != drawn || m.calls != 1 {
			t.Errorf("%s: %d ids made in %d calls of Generate, want %d in 1", tt.name, m.drawn, m.calls, drawn)
		}
	}
	testutil.MustPanicWith(t, "n = -1", "nn: TakeUntil: n = -1", func() { stories.Continue(&scripted{}, nil, nil, -1, nil) })
	// The function, with an end of its own: GPT-2's in the studio (step 10 of
	// tasks/10-gpt2.md).
	m := &scripted{script: []uint16{3, 9, 4, 7, 5}}
	if ids, ended := Continue(m, func(id uint16) bool { return id == 7 }, nil, nil, 5, nil); !slices.Equal(ids, []uint16{3, 9, 4}) ||
		!ended || m.drawn != 4 {
		t.Errorf("ending at 7: %v, ended %v, %d made; want [3 9 4], true, 4", ids, ended, m.drawn)
	}
}

// TestContinue (D4 of tasks/09-inference.md): on a corpus of stories, and a
// model trained so that some continuations end and some do not, the ids of
// Continue are Generate's first n, at every setting, up to the first
// <|endoftext|>, and it says whether that came within n. It draws one number
// per id it reads, the <|endoftext|> included, and none after. On a corpus of
// other text, Continue is Generate's first n. A bad sampler panics as Generate
// does, at n = 0 too. The model's T is 8, so most continuations pass it, where
// Generate's window shifts (D7 there).
func TestContinue(t *testing.T) {
	dir := t.TempDir()
	tokentest.Stories(t, dir, "polishstories", namedStories(400), storiesV)
	r := smallStories("polishstories")
	r.Steps, r.Eval = 100, 100
	c, err := Load(dir, r)
	if err != nil {
		t.Fatal(err)
	}
	x := New(r, c)
	trainer.Run(x.Model, c.IDs, x.Train, x.Val, x.Opt, x.TC)
	endings := map[bool]int{} // over the settings, prompts and seeds at n = 30
	for _, s := range []*nn.Sampler{nil, {Temp: 0.8, TopP: 0.9}, {Temp: 1.2, TopK: 20, TopP: 1}, {TopP: 1}} {
		for _, prompt := range []string{"Ala ma", "", "kot"} {
			start, err := c.Prompt(prompt, 1)
			if err != nil {
				t.Fatal(err)
			}
			for seed := range uint64(4) {
				for _, n := range []int{0, 1, 30} {
					sample := nn.Take(x.Model.Generate(tensor.NewRNG(seed), start, s), n)
					want, wantEnded := sample, false
					if i := slices.Index(sample, uint16(c.end)); i >= 0 {
						want, wantEnded = sample[:i], true
					}
					rng := tensor.NewRNG(seed)
					ids, ended := c.Continue(x.Model, rng, start, n, s)
					if !slices.Equal(ids, want) || ended != wantEnded {
						t.Errorf("%v, %q, seed %d, n = %d: %v, ended %v; want %v, %v", s, prompt, seed, n, ids, ended, want, wantEnded)
					}
					read := len(want) // the ids Continue read, an <|endoftext|> included
					if wantEnded {
						read++
					}
					if rng.Float64() != testutil.RNGAfter(seed, read).Float64() {
						t.Errorf("%v, %q, seed %d, n = %d: not one draw per id read, %d", s, prompt, seed, n, read)
					}
					if n == 30 {
						endings[ended]++
					}
				}
			}
		}
	}
	if endings[true] == 0 || endings[false] == 0 {
		t.Errorf("%d continuations ended and %d did not; the test needs both", endings[true], endings[false])
	}

	chars := testutil.CorpusDir(t, abText)
	rc := smallGPT()
	cc, err := Load(chars, rc)
	if err != nil {
		t.Fatal(err)
	}
	m := New(rc, cc).Model
	start := []uint16{0, 1}
	if ids, ended := cc.Continue(m, tensor.NewRNG(1), start, 40, nil); !slices.Equal(ids, nn.Take(m.Generate(tensor.NewRNG(1), start, nil), 40)) || ended {
		t.Errorf("%s: %v, ended %v; want Generate's 40 ids, not ended", cc.Name, ids, ended)
	}
	testutil.MustPanicWith(t, "the zero sampler, n = 0", "gpt: Generate: topp = 0,", func() {
		c.Continue(x.Model, tensor.NewRNG(1), start, 0, &nn.Sampler{})
	})
}

// TestPrompts: tinystories has the prompts of its file, polishstories the
// openings of its val stories (TestOpenings), and the other corpora none, which
// is an error that names the corpus; a missing file says to fetch it.
func TestPrompts(t *testing.T) {
	dir := t.TempDir()
	src, _ := fetch.Lookup("tinystories-prompts")
	if err := os.WriteFile(filepath.Join(dir, src.File), []byte("---\n- |-\n  Once upon a time\n- |-\n  Lily\n\n  saw"), 0o644); err != nil {
		t.Fatal(err)
	}
	tiny := &Corpus{Name: "tinystories"}
	if got, err := Prompts(dir, tiny); err != nil || !slices.Equal(got, []string{"Once upon a time", "Lily\n\nsaw"}) {
		t.Errorf("tinystories: %q, %v", got, err)
	}
	for _, name := range []string{"shakespeare", "pan-tadeusz", "shakespeare, its first 10003 characters"} {
		if got, err := Prompts(dir, &Corpus{Name: name}); err == nil || got != nil || !strings.HasPrefix(err.Error(), name+" has no evaluation prompts") {
			t.Errorf("%s: %q, %v", name, got, err)
		}
	}
	if _, err := Prompts(t.TempDir(), tiny); !errors.Is(err, fs.ErrNotExist) || !strings.Contains(err.Error(), "cmd/fetch tinystories-prompts") {
		t.Errorf("a missing file: %v", err)
	}
}

// openingStories returns n distinct stories whose words, and what lies between
// them, are known, and by k the opening of each story k that has more than
// OpeningWords words: its first OpeningWords words and the separators between
// them. Story k has 10 words if k%4 = 1 and OpeningWords if k%4 = 2, so that
// neither has an opening, and OpeningWords + 1 + k%7 otherwise. Its first word
// is nameOf(k), and the others are Polish. The separators are of spaces,
// punctuation, an empty line, an apostrophe and an emoji, so that no
// separator is a word, and a story ends with ".".
func openingStories(n int) (stories []string, opening map[int]string) {
	vocab := []string{"Ala", "żółw", "Ćma", "kot", "zając", "Jaś", "łąka"}
	seps := []string{" ", ", ", "! ", "\n\n", "'", " 🌸 ", " — "}
	stories, opening = make([]string, n), map[int]string{}
	for k := range stories {
		m := OpeningWords + 1 + k%7
		switch k % 4 {
		case 1:
			m = 10
		case 2:
			m = OpeningWords
		}
		var b strings.Builder
		b.WriteString(nameOf(k))
		for j := 1; j < m; j++ {
			b.WriteString(seps[(j+k)%len(seps)] + vocab[(3*j+k)%len(vocab)])
			if j == OpeningWords-1 && m > OpeningWords {
				opening[k] = b.String()
			}
		}
		stories[k] = b.String() + "."
	}
	return stories, opening
}

// TestOpenings (D15 of tasks/08-tinystories.md): the prompts of polishstories
// are the openings of the first PolishPrompts val stories, in the order of
// dataset.ShuffledSegments with OpeningSeed, that have more than OpeningWords
// words: their first OpeningWords words and what lies between them. Stories of
// fewer words, and of exactly as many, are passed over, and train holds none of
// the stories taken. Another seed draws other stories, and asking for more
// than val holds is an error that counts them.
func TestOpenings(t *testing.T) {
	dir := t.TempDir()
	stories, opening := openingStories(1600)
	tokentest.Stories(t, dir, "polishstories", stories, storiesV)
	c, err := Load(dir, smallStories("polishstories"))
	if err != nil {
		t.Fatal(err)
	}
	var want []string
	passed := map[int]bool{} // the kinds k%4 of the stories passed over before the last taken
	for _, s := range dataset.ShuffledSegments(c.Split.Val, c.Starts, OpeningSeed) {
		if len(want) == PolishPrompts {
			break
		}
		if inTrainPart(c, s) {
			t.Errorf("story %d, of val, is in train", s)
		}
		if o, ok := opening[s]; ok {
			want = append(want, o)
		} else {
			passed[s%4] = true
		}
	}
	if len(want) != PolishPrompts || !passed[1] || !passed[2] {
		t.Fatalf("%d openings, and stories of the kinds %v passed over: the test needs %d, and kinds 1 and 2", len(want), passed, PolishPrompts)
	}
	got, err := Prompts(dir, c)
	if err != nil || !slices.Equal(got, want) {
		t.Errorf("the prompts of polishstories:\n%q, %v\nwant\n%q", got, err, want)
	}
	if other, err := c.openings(PolishPrompts, OpeningWords, OpeningSeed+1); err != nil || slices.Equal(other, got) {
		t.Errorf("seed %d gives the openings of seed %d: %v", OpeningSeed+1, OpeningSeed, err)
	}
	all := 0 // the val stories that have an opening
	for k := range stories {
		if _, ok := opening[k]; ok && c.Split.Val.Contains(c.Starts[k]) {
			all++
		}
	}
	wantErr := fmt.Sprintf("polishstories has %d val stories of more than %d words, want %d", all, OpeningWords, all+1)
	if got, err := c.openings(all+1, OpeningWords, OpeningSeed); got != nil || err == nil || err.Error() != wantErr {
		t.Errorf("one more than val holds: %q, %v, want the error %q", got, err, wantErr)
	}
	if got, err := c.openings(all, OpeningWords, OpeningSeed); err != nil || len(got) != all {
		t.Errorf("all that val holds: %d, %v, want %d", len(got), err, all)
	}
}

// TestRealPolishPrompts: the prompts of the real PolishStories, at V = 4096, are
// 20 distinct openings of OpeningWords words each, and each is the start of a val
// story of dataset.Stories, which goes on past it. They are logged, to be read.
func TestRealPolishPrompts(t *testing.T) {
	r := smallStories("polishstories")
	r.Vocab = 4096
	c, err := Load(testutil.DataDir, r)
	if errors.Is(err, fs.ErrNotExist) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatal(err)
	}
	prompts, err := Prompts(testutil.DataDir, c)
	if err != nil {
		t.Fatal(err)
	}
	stories := testutil.Stories(t, "polishstories")
	if len(prompts) != PolishPrompts || len(slices.Compact(slices.Sorted(slices.Values(prompts)))) != PolishPrompts {
		t.Errorf("%d prompts, want %d distinct", len(prompts), PolishPrompts)
	}
	for i, p := range prompts {
		if n := len(slices.Collect(Words(p))); n != OpeningWords {
			t.Errorf("prompt %d has %d words, want %d: %q", i+1, n, OpeningWords, p)
		}
		k := slices.IndexFunc(stories, func(s string) bool { return strings.HasPrefix(s, p) })
		if k < 0 || !c.Split.Val.Contains(c.Starts[k]) || len(stories[k]) == len(p) {
			t.Errorf("prompt %d starts story %d, which is not a val story that goes on past it: %q", i+1, k, p)
		}
		t.Logf("%d. story %d: %q", i+1, k, p)
	}
}

// TestWordSpans: the bytes of each word in text, its letters of two bytes
// included, and what a byte that is not UTF-8 or an emoji leaves out. Breaking
// off the loop stops the spans.
func TestWordSpans(t *testing.T) {
	for _, tt := range []struct {
		text string
		want [][2]int
	}{
		{"", nil},
		{"Don't go!", [][2]int{{0, 3}, {4, 5}, {6, 8}}},
		{"'Hi,' she said.", [][2]int{{1, 3}, {6, 9}, {10, 14}}}, // an apostrophe after no letter starts no word
		{"Zażółć jaźń.", [][2]int{{0, 10}, {11, 17}}},
		{"x\xffy", [][2]int{{0, 1}, {2, 3}}},
		{" 🌸a", [][2]int{{5, 6}}},
	} {
		var got [][2]int
		for lo, hi := range wordSpans(tt.text) {
			got = append(got, [2]int{lo, hi})
		}
		if !slices.Equal(got, tt.want) {
			t.Errorf("wordSpans(%q) = %v, want %v", tt.text, got, tt.want)
		}
	}
	var first [][2]int
	for lo, hi := range wordSpans("one two") {
		first = append(first, [2]int{lo, hi})
		break
	}
	if !slices.Equal(first, [][2]int{{0, 3}}) {
		t.Errorf("the spans before a break: %v", first)
	}
}

// TestAfterWords: the byte past the kth word, and whether a word follows; a
// text of k words or fewer, with or without what follows its last, ends at
// that word, and k = 0 at 0.
func TestAfterWords(t *testing.T) {
	for _, tt := range []struct {
		text string
		k    int
		end  int
		ok   bool
	}{
		{"one two three", 2, 7, true},
		{"one, two! three", 2, 8, true},
		{"Don't stop", 1, 3, true},
		{"x\xffy z", 2, 3, true},
		{"one two", 2, 7, false},
		{"one two.", 2, 7, false},
		{"one", 3, 3, false},
		{"", 1, 0, false},
		{"one two", 0, 0, true},
		{"…", 0, 0, false},
	} {
		if end, ok := afterWords(tt.text, tt.k); end != tt.end || ok != tt.ok {
			t.Errorf("afterWords(%q, %d) = %d, %v, want %d, %v", tt.text, tt.k, end, ok, tt.end, tt.ok)
		}
	}
}
