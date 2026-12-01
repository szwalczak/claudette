package recipe

import (
	"fmt"
	"iter"
	"slices"
	"strings"
	"unicode"

	"tolk/internal/cli"
	"tolk/internal/dataset"
	"tolk/internal/nn"
	"tolk/internal/tensor"
	"tolk/internal/tokenizer"
	"tolk/internal/trainer"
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

// openings returns the openings of n val stories of c, a corpus of stories:
// the text of each of the first n of longStories up to the end of its kth
// word. So an opening stops after a word, mid-sentence most often, as the
// TinyStories paper's prompts do, and its story goes on past it. It is an error
// if val holds fewer than n such stories.
func (c *Corpus) openings(n, k int, seed uint64) ([]string, error) {
	var list []string
	for s := range c.longStories(k, seed) {
		if len(list) == n {
			break
		}
		list = append(list, s.text[:s.end])
	}
	if len(list) < n {
		return nil, fmt.Errorf("%s has %d val stories of more than %d words, want %d", c.Name, len(list), k, n)
	}
	return list, nil
}

// longStory is a story that goes on past its kth word: its ids without its
// <|endoftext|>, their text, and the byte of the text just past the kth word
// (afterWords), where its opening ends.
type longStory struct {
	ids  []uint16
	text string
	end  int
}

// longStories yields the val stories of c, a corpus of stories, in the order
// of dataset.ShuffledSegments with seed, that have more than k words (words).
// A story is its segment (dataset.SegmentSpan) without its <|endoftext|>, and
// its ids are c.IDs, not copied. These are the stories whose openings are the
// prompts of polishstories (openings), and whose rest is step 10's line of real
// stories (D12 of tasks/09-inference.md).
func (c *Corpus) longStories(k int, seed uint64) iter.Seq[longStory] {
	return func(yield func(longStory) bool) {
		for _, s := range dataset.ShuffledSegments(c.Split.Val, c.Starts, seed) {
			span := dataset.SegmentSpan(c.Starts, len(c.IDs), s)
			ids := c.IDs[span.Lo : span.Hi-1]          // Hi−1 is its <|endoftext|> (D4)
			text, _ := c.Tok.Decode(dataset.Ints(ids)) // ids of the vocabulary decode
			if end, ok := afterWords(text, k); ok && !yield(longStory{ids, text, end}) {
				return
			}
		}
	}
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

// A Continuer continues the ids start, a prompt that Corpus.Prompt gave, by at
// most n ids drawn with rng, and returns them up to the end of the story, with
// whether it ended within the n: the contract of Continue, which draws through
// Generate, and of Cut of Sample's n ids.
type Continuer func(rng *tensor.RNG, start []uint16, n int) (ids []uint16, ended bool)

// PrintPrompts writes to out the continuations of prompts by the model of a
// run whose last point is last, on the corpus of stories c (D15 of
// tasks/08-tinystories.md), and then two numbers that need no reader: how many
// of them ended, and how many of their words no train text of c contains.
//
// It is PrintContinuations at one seed, ContinueSeed, of n ids drawn by Sample,
// plain, and cut at the first <|endoftext|> (Cut). By causality that is what a
// sampler that stopped there would give: no later draw changes an earlier one.
// It is Sample's and not Continue's, so that the report stays phase 8's to the
// byte: past T, Generate shifts its window (D3 and D7 of
// tasks/09-inference.md). A model that diverged gets a line that says so, and
// nothing is drawn.
//
// It returns an error as PrintContinuations does. Panics as it does, unless the
// model diverged.
func (x *Run) PrintPrompts(out *cli.Printer, c *Corpus, last trainer.Point, prompts []string, n int) error {
	if last.Diverged() {
		out.Printf("\nno continuations from a model that diverged\n")
		return nil
	}
	sampled := func(rng *tensor.RNG, start []uint16, n int) ([]uint16, bool) {
		return c.Cut(x.Model.Sample(rng, start, n, nil))
	}
	return c.PrintContinuations(out, prompts, x.Recipe.Pad(), n, 1, sampled)
}

// PrintContinuations writes to out k continuations of each of prompts on the
// corpus of stories c, drawn by cont with the generators of the seeds
// ContinueSeed … ContinueSeed + k − 1, at most n ids each (D15 of
// tasks/08-tinystories.md, D13 of tasks/09-inference.md); and then two numbers
// that need no reader: how many of them ended, and how many of their words no
// train text of c contains.
//
// Each prompt is c.Prompt's ids of it, padded to pad ids, which start with
// <|endoftext|>, as every story follows one in training. A continuation draws
// from a generator of its own, so that it does not depend on the ones before
// it. After a header, each is printed as soon as it is drawn: its number, its
// seed at k > 1, its ids and whether it ended, then the prompt, "▸" and the
// continuation, with U+FFFD where it is not UTF-8. They come prompt by prompt,
// and the seeds of a prompt together. A word is what words finds, and the words
// that train never contains (unseen) are listed once each, sorted. At k = 1
// this is phase 8's report.
//
// It returns an error if a prompt cannot be encoded (c.Prompt), before anything
// is printed, or a continuation decoded, which ids of the vocabulary always
// are. Panics if c is not a corpus of stories, n < 0 or k < 1.
func (c *Corpus) PrintContinuations(out *cli.Printer, prompts []string, pad, n, k int, cont Continuer) error {
	if !c.Stories || n < 0 || k < 1 {
		panic(fmt.Sprintf("recipe: PrintContinuations: on %s with n = %d and k = %d, want a corpus of stories, n ≥ 0 and k ≥ 1",
			c.Name, n, k))
	}
	starts := make([][]uint16, len(prompts))
	for i, prompt := range prompts {
		var err error
		if starts[i], err = c.Prompt(prompt, pad); err != nil {
			return err
		}
	}
	seeds := fmt.Sprintf("the seed %d", ContinueSeed)
	if k > 1 {
		seeds = fmt.Sprintf("the seeds %d to %d", ContinueSeed, ContinueSeed+k-1)
	}
	out.Printf("\ncontinuations of %d prompts, each after %s, of at most %d %ss drawn with %s, cut at the first %s:\n",
		len(prompts), tokenizer.EndOfText, n, c.Unit, seeds, tokenizer.EndOfText)
	texts := make([]string, 0, len(prompts)*k)
	ended := 0
	for i, start := range starts {
		for seed := uint64(ContinueSeed); seed < ContinueSeed+uint64(k); seed++ {
			ids, end := cont(tensor.NewRNG(seed), start, n)
			text, err := c.Tok.Decode(dataset.Ints(ids))
			if err != nil {
				return err
			}
			text = strings.ToValidUTF8(text, "\uFFFD")
			label, how := "", "did not end"
			if k > 1 {
				label = fmt.Sprintf("seed %d, ", seed)
			}
			if end {
				how, ended = "ended", ended+1
			}
			out.Printf("\n%d. %s%d %ss, %s:\n%s▸%s\n", i+1, label, len(ids), c.Unit, how, prompts[i], text)
			texts = append(texts, text)
		}
	}
	never := c.unseen(texts)
	all, count := 0, 0 // the words of the continuations, and those that train never contains
	for _, text := range texts {
		for w := range Words(text) {
			if _, ok := slices.BinarySearch(never, w); ok {
				count++
			}
			all++
		}
	}
	out.Printf("\nended within %d %ss: %d of %d (%s)\n", n, c.Unit, ended, len(texts), percent(ended, len(texts)))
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
// drops it, and says that the sample ended. By causality that is the Cut of
// Generate's first n ids, without drawing the ids after the end. On any other
// corpus nothing ends a sample early, and it draws n ids. Bound to m and s, it
// is a Continuer. It is the function Continue with c's Ends.
//
// Panics if n < 0, and as m.Generate does.
func (c *Corpus) Continue(m Model, rng *tensor.RNG, start []uint16, n int, s *nn.Sampler) (ids []uint16, ended bool) {
	return Continue(m, c.Ends, rng, start, n, s)
}

// Continue draws at most n ids after start from m's Generate with rng and s,
// and stops at the first id that ends reports, which it drops, with ended true
// (D4 of tasks/09-inference.md): a corpus's Ends, or GPT-2's <|endoftext|> in
// the studio (step 10 of tasks/10-gpt2.md).
//
// Contract:
//   - ids are those of Generate's first n up to the first that ends, which
//     ended says came within the n; ended is false if none of the n did
//   - it draws one value of rng per id, the one that ends included, and none
//     after the last id it reads
//   - n = 0 draws nothing, and the sample has not ended
//
// Panics if n < 0, and as m.Generate does.
func Continue(m Model, ends func(id uint16) bool, rng *tensor.RNG, start []uint16, n int, s *nn.Sampler) (ids []uint16, ended bool) {
	last := func(ids []uint16) bool { return ends(ids[len(ids)-1]) }
	ids = nn.TakeUntil(m.Generate(rng, start, s), n, last) // Generate checks start and s now, even for n = 0
	if ended = len(ids) > 0 && last(ids); ended {
		ids = ids[:len(ids)-1]
	}
	return ids, ended
}

// Ends reports whether id ends a sample on c (D4 of tasks/09-inference.md):
// <|endoftext|> on a corpus of stories, and no id on any other.
func (c *Corpus) Ends(id uint16) bool { return c.Stories && int(id) == c.end }

// Cut returns ids up to the first that Ends a sample, without it, and whether
// one did: a sample of n ids cut where Continue would have stopped. ids are
// not copied.
func (c *Corpus) Cut(ids []uint16) ([]uint16, bool) {
	if i := slices.IndexFunc(ids, c.Ends); i >= 0 {
		return ids[:i], true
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

// Words yields the words of text (wordSpans) in order, each lowercased, so that
// the first word of a sentence is the word it is elsewhere: phase 9's word, by
// which its proxies count (D12 of tasks/09-inference.md), and phase 12's
// (derivation 11 of tasks/12-finetune.md).
func Words(text string) iter.Seq[string] {
	return func(yield func(string) bool) {
		for lo, hi := range wordSpans(text) {
			if !yield(strings.ToLower(text[lo:hi])) {
				return
			}
		}
	}
}

// Repeats returns how many 4-grams ws holds, four of its words in a row, and
// how many of those occurred earlier in ws: phase 9's repetition (D12 of
// tasks/09-inference.md), repeated/grams. Fewer than four words hold none.
func Repeats(ws []string) (grams, repeated int) {
	seen := map[[4]string]bool{}
	for i := 3; i < len(ws); i++ {
		g := [4]string(ws[i-3 : i+1])
		if seen[g] {
			repeated++
		}
		seen[g] = true
	}
	return max(len(ws)-3, 0), repeated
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
		for w := range Words(text) {
			seen[w] = false
		}
	}
	tokens := make([]string, c.Tok.Size()) // the text of each id
	for id := range tokens {
		tokens[id], _ = c.Tok.Decode([]int{id}) // an id of the vocabulary decodes
	}
	var b []byte // the train text being read
	scan := func() {
		for w := range Words(string(b)) {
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
