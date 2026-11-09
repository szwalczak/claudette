package recipe

import (
	"errors"
	"fmt"
	"io/fs"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"llm/internal/cli"
	"llm/internal/dataset"
	"llm/internal/fetch"
	"llm/internal/tensor"
	"llm/internal/testutil"
	"llm/internal/tokenizer"
	"llm/internal/tokenizer/tokentest"
	"llm/internal/trainer"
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
		if got := slices.Collect(words(tt.text)); !slices.Equal(got, tt.want) {
			t.Errorf("words(%q) = %q, want %q", tt.text, got, tt.want)
		}
	}
	var first []string
	for w := range words("one two three") {
		first = append(first, w)
		break
	}
	if !slices.Equal(first, []string{"one"}) {
		t.Errorf("the words before a break: %q", first)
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
	end := len(c.IDs)
	if k+1 < len(c.Starts) {
		end = c.Starts[k+1]
	}
	return c.Train.Contains(end - 1)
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
			for w := range words(s) {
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
			ids := x.Model.Sample(tensor.NewRNG(ContinueSeed), start, n)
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
			for w := range words(text) {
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
		{"n < 0", x, c, -1, "recipe: PrintPrompts: on polishstories with n = -1"},
		{"not stories", New(rc, cc), cc, 1, "recipe: PrintPrompts: on shakespeare with n = 1"},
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

// TestPrompts: tinystories has the prompts of its file, and the other corpora
// none, which is an error that names the corpus; a missing file says to fetch it.
func TestPrompts(t *testing.T) {
	dir := t.TempDir()
	src, _ := fetch.Lookup("tinystories-prompts")
	if err := os.WriteFile(filepath.Join(dir, src.File), []byte("---\n- |-\n  Once upon a time\n- |-\n  Lily\n\n  saw"), 0o644); err != nil {
		t.Fatal(err)
	}
	if got, err := Prompts(dir, "tinystories"); err != nil || !slices.Equal(got, []string{"Once upon a time", "Lily\n\nsaw"}) {
		t.Errorf("tinystories: %q, %v", got, err)
	}
	for _, corpus := range []string{"polishstories", "shakespeare"} {
		if got, err := Prompts(dir, corpus); err == nil || got != nil || !strings.HasPrefix(err.Error(), corpus+" has no evaluation prompts") {
			t.Errorf("%s: %q, %v", corpus, got, err)
		}
	}
	if _, err := Prompts(t.TempDir(), "tinystories"); !errors.Is(err, fs.ErrNotExist) || !strings.Contains(err.Error(), "cmd/fetch tinystories-prompts") {
		t.Errorf("a missing file: %v", err)
	}
}
