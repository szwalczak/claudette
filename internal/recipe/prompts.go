package recipe

import (
	"fmt"
	"iter"
	"slices"
	"strings"
	"unicode"

	"llm/internal/cli"
	"llm/internal/dataset"
	"llm/internal/nn"
	"llm/internal/tensor"
	"llm/internal/tokenizer"
	"llm/internal/trainer"
)

// How a model continues the evaluation prompts of a corpus of stories (D15 of
// tasks/08-tinystories.md): at most ContinueIDs ids after each prompt, drawn
// with a generator of the seed ContinueSeed of its own, so that a
// continuation does not depend on the prompts before it.
const (
	ContinueIDs  = 400
	ContinueSeed = 1
)

// The prompts of PolishStories (D15 of tasks/08-tinystories.md): the openings
// of PolishPrompts val stories drawn with OpeningSeed, each cut after its first
// OpeningWords words.
const (
	PolishPrompts = 20
	OpeningWords  = 25
	OpeningSeed   = 1
)

// Prompts returns the evaluation prompts of c (D15 of tasks/08-tinystories.md):
// on tinystories the 44 of the TinyStories paper, read from dir
// (dataset.TinyStoriesPrompts); on polishstories the openings of PolishPrompts
// of its val stories (Corpus.openings), which train does not hold and nobody
// has to write. Any other corpus has none, which is an error.
func Prompts(dir string, c *Corpus) ([]string, error) {
	switch c.Name {
	case "tinystories":
		return dataset.TinyStoriesPrompts(dir)
	case "polishstories":
		return c.openings(PolishPrompts, OpeningWords, OpeningSeed)
	}
	return nil, fmt.Errorf("%s has no evaluation prompts: tinystories has the 44 of its paper, and polishstories the openings of %d val stories (D15 of tasks/08-tinystories.md)",
		c.Name, PolishPrompts)
}

// openings returns the openings of n val stories of c, a corpus of stories. It
// takes the val stories in the order of dataset.ShuffledSegments with seed, and
// of each that has more than k words (words) the text up to the end of its kth
// (afterWords), until it has n. A story is its segment (dataset.SegmentSpan)
// decoded without its <|endoftext|>. So an opening stops after a word,
// mid-sentence most often, as the TinyStories paper's prompts do, and its story
// goes on past it. It is an error if val holds fewer than n such stories.
func (c *Corpus) openings(n, k int, seed uint64) ([]string, error) {
	var list []string
	for _, s := range dataset.ShuffledSegments(c.Split.Val, c.Starts, seed) {
		if len(list) == n {
			break
		}
		story := dataset.SegmentSpan(c.Starts, len(c.IDs), s)
		text, _ := c.Tok.Decode(dataset.Ints(c.IDs[story.Lo : story.Hi-1])) // ids of the vocabulary decode; Hi−1 is its <|endoftext|> (D4)
		if end, ok := afterWords(text, k); ok {
			list = append(list, text[:end])
		}
	}
	if len(list) < n {
		return nil, fmt.Errorf("%s has %d val stories of more than %d words, want %d", c.Name, len(list), k, n)
	}
	return list, nil
}

// afterWords returns the byte just past the kth word of text (wordSpans), and
// whether another word follows: where an opening of k words ends, if its story
// goes on. A text of k words or fewer gives the end of its last word, if any,
// and false; k = 0 gives 0, and whether text has a word.
func afterWords(text string, k int) (int, bool) {
	i, end := 0, 0 // the words read, and the byte past the last of them
	for _, hi := range wordSpans(text) {
		if i == k {
			return end, true
		}
		i, end = i+1, hi
	}
	return end, false
}

// continuation is what a model wrote after a prompt.
type continuation struct {
	text  string // up to its first <|endoftext|>, without it, and U+FFFD where it is not UTF-8
	ids   int    // the ids that text decodes from
	ended bool   // whether the model wrote <|endoftext|> within the ids drawn
}

// PrintPrompts writes to out the continuations of prompts by the model of a
// run whose last point is last, on the corpus of stories c (D15 of
// tasks/08-tinystories.md), and then two numbers that need no reader: how many
// of them ended, and how many of their words no train text of c contains.
//
// Each prompt starts with <|endoftext|>, which c.Prompt puts before it, as every
// story follows one in training. Then n ids are drawn by Sample, plain, with
// tensor.NewRNG(ContinueSeed), a generator of its own, and the continuation is
// cut at the first <|endoftext|>. By causality that is what a sampler that
// stopped there would give: no later draw changes an earlier one. It is
// Sample's and not Continue's, so that the report stays phase 8's to the byte:
// past T, Generate will shift its window (D3 and D7 of tasks/09-inference.md).
// Each is printed as its number, its ids and whether it ended, then the
// prompt, "▸" and the continuation. A word is what words finds, and the words
// that train never contains (unseen) are listed once each, sorted. A model
// that diverged gets a line that says so, and nothing is drawn.
//
// It returns an error if a prompt cannot be encoded (c.Prompt) or a
// continuation decoded, before anything is printed. Panics if c is not a corpus
// of stories, or n < 0.
func (x *Run) PrintPrompts(out *cli.Printer, c *Corpus, last trainer.Point, prompts []string, n int) error {
	if !c.Stories || n < 0 {
		panic(fmt.Sprintf("recipe: PrintPrompts: on %s with n = %d, want a corpus of stories and n ≥ 0", c.Name, n))
	}
	if last.Diverged() {
		out.Printf("\nno continuations from a model that diverged\n")
		return nil
	}
	cs := make([]continuation, len(prompts))
	for k, prompt := range prompts {
		start, err := c.Prompt(prompt, x.Recipe.Pad())
		if err != nil {
			return err
		}
		ids := x.Model.Sample(tensor.NewRNG(ContinueSeed), start, n, nil)
		end := slices.Index(ids, uint16(c.end))
		if end < 0 {
			end = len(ids)
		}
		text, err := c.Tok.Decode(dataset.Ints(ids[:end]))
		if err != nil {
			return err
		}
		cs[k] = continuation{strings.ToValidUTF8(text, "\uFFFD"), end, end < len(ids)}
	}
	out.Printf("\ncontinuations of %d prompts, each after %s, of at most %d %ss drawn with the seed %d, cut at the first %s:\n",
		len(prompts), tokenizer.EndOfText, n, c.Unit, ContinueSeed, tokenizer.EndOfText)
	texts := make([]string, len(cs))
	ended := 0
	for k, cont := range cs {
		how := "did not end"
		if cont.ended {
			how, ended = "ended", ended+1
		}
		out.Printf("\n%d. %d %ss, %s:\n%s▸%s\n", k+1, cont.ids, c.Unit, how, prompts[k], cont.text)
		texts[k] = cont.text
	}
	never := c.unseen(texts)
	all, count := 0, 0 // the words of the continuations, and those that train never contains
	for _, text := range texts {
		for w := range words(text) {
			if _, ok := slices.BinarySearch(never, w); ok {
				count++
			}
			all++
		}
	}
	out.Printf("\nended within %d %ss: %d of %d (%s)\n", n, c.Unit, ended, len(cs), percent(ended, len(cs)))
	out.Printf("words that train never contains: %d of %d (%s)", count, all, percent(count, all))
	if len(never) > 0 {
		out.Printf(": %s", strings.Join(never, ", "))
	}
	out.Printf("\n")
	return nil
}

// Continue draws at most n ids after start from m's Generate with rng and s,
// and returns them with whether the sample ended (D4 of tasks/09-inference.md).
// On a corpus of stories the first <|endoftext|> ends it: Continue stops there,
// drops it, and says that the sample ended. By causality that is PrintPrompts'
// cut of n ids at the first <|endoftext|>, without drawing the ids after it. On
// any other corpus nothing ends a sample early, and it draws n ids.
//
// Contract:
//   - ids are those of Generate's first n up to the first <|endoftext|>, which
//     ended says came within the n; ended is false on a corpus of other text
//   - it draws one value of rng per id, an <|endoftext|> included, and none
//     after the last id it reads
//   - n = 0 draws nothing, and the sample has not ended
//
// Panics if n < 0, and as m.Generate does.
func (c *Corpus) Continue(m Model, rng *tensor.RNG, start []uint16, n int, s *nn.Sampler) (ids []uint16, ended bool) {
	if n < 0 {
		panic(fmt.Sprintf("recipe: Continue: n = %d, want ≥ 0", n))
	}
	gen := m.Generate(rng, start, s) // it checks start and s now, even for n = 0
	ids = make([]uint16, 0, n)
	if n == 0 {
		return ids, false
	}
	for id := range gen {
		if c.Stories && int(id) == c.end {
			return ids, true
		}
		if ids = append(ids, id); len(ids) == n {
			break
		}
	}
	return ids, false
}

// percent returns k of n as a percentage with one decimal, "12.5%", or "-"
// for n = 0.
func percent(k, n int) string {
	if n == 0 {
		return "-"
	}
	return fmt.Sprintf("%.1f%%", 100*float64(k)/float64(n))
}

// words yields the words of text (wordSpans) in order, each lowercased, so that
// the first word of a sentence is the word it is elsewhere.
func words(text string) iter.Seq[string] {
	return func(yield func(string) bool) {
		for lo, hi := range wordSpans(text) {
			if !yield(strings.ToLower(text[lo:hi])) {
				return
			}
		}
	}
}

// wordSpans yields the words of text in order, each as the bytes [lo, hi) that
// it takes in text: its maximal runs of letters (unicode.IsLetter), so that
// "Don't" is "Don" and "t", and a byte that is not UTF-8 ends a word as a
// space would.
func wordSpans(text string) iter.Seq2[int, int] {
	return func(yield func(lo, hi int) bool) {
		start := -1 // the first byte of the word being read; -1 between words
		for i, r := range text {
			switch {
			case unicode.IsLetter(r) && start < 0:
				start = i
			case !unicode.IsLetter(r) && start >= 0:
				if !yield(start, i) {
					return
				}
				start = -1
			}
		}
		if start >= 0 {
			yield(start, len(text))
		}
	}
}

// unseen returns the words of texts that no train text of c, a corpus of
// stories, contains, each once, sorted. A train text is the ids of a run of
// c.Train decoded, cut at every <|endoftext|>, so that no word spans two
// stories, and without the token's name. It decodes all of train: 2.2 GB on
// TinyStories. Only the words of texts are kept, so its memory is theirs.
func (c *Corpus) unseen(texts []string) []string {
	seen := map[string]bool{} // the words of texts, true once a train text holds one
	for _, text := range texts {
		for w := range words(text) {
			seen[w] = false
		}
	}
	tokens := make([]string, c.Tok.Size()) // the text of each id
	for id := range tokens {
		tokens[id], _ = c.Tok.Decode([]int{id}) // an id of the vocabulary decodes
	}
	var b []byte // the train text being read
	scan := func() {
		for w := range words(string(b)) {
			if _, ok := seen[w]; ok {
				seen[w] = true
			}
		}
		b = b[:0]
	}
	for _, run := range c.Train.Runs() {
		for _, id := range c.IDs[run.Lo:run.Hi] {
			if int(id) == c.end {
				scan()
				continue
			}
			b = append(b, tokens[id]...)
		}
		scan() // b is empty, since a run is whole stories; the scan keeps a run that is not from running into the next
	}
	var never []string
	for w, ok := range seen {
		if !ok {
			never = append(never, w)
		}
	}
	slices.Sort(never)
	return never
}
