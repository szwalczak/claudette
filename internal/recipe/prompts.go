package recipe

import (
	"fmt"
	"iter"
	"slices"
	"strings"
	"unicode"

	"llm/internal/cli"
	"llm/internal/dataset"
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

// Prompts returns the evaluation prompts of the corpus called corpus, read
// from dir: on tinystories the 44 of the TinyStories paper
// (dataset.TinyStoriesPrompts). Any other corpus has none, which is an error.
func Prompts(dir, corpus string) ([]string, error) {
	if corpus != "tinystories" {
		return nil, fmt.Errorf("%s has no evaluation prompts: tinystories has the 44 of its paper (D15 of tasks/08-tinystories.md)", corpus)
	}
	return dataset.TinyStoriesPrompts(dir)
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
// story follows one in training. Then n ids are drawn by Sample with
// tensor.NewRNG(ContinueSeed), a generator of its own, and the continuation is
// cut at the first <|endoftext|>. By causality that is what a sampler that
// stopped there would give: no later draw changes an earlier one. Each is
// printed as its number, its ids and whether it ended, then the prompt, "▸" and
// the continuation. A word is what words finds, and the words that train never
// contains (unseen) are listed once each, sorted. A model that diverged gets a
// line that says so, and nothing is drawn.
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
		ids := x.Model.Sample(tensor.NewRNG(ContinueSeed), start, n)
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

// percent returns k of n as a percentage with one decimal, "12.5%", or "-"
// for n = 0.
func percent(k, n int) string {
	if n == 0 {
		return "-"
	}
	return fmt.Sprintf("%.1f%%", 100*float64(k)/float64(n))
}

// words yields the words of text in order, each lowercased: its maximal runs of
// letters (unicode.IsLetter), so that "Don't" is "don" and "t", and a byte
// that is not UTF-8 ends a word as a space would. Lowercase makes the first
// word of a sentence the word it is elsewhere.
func words(text string) iter.Seq[string] {
	return func(yield func(string) bool) {
		start := -1 // the first byte of the word being read; -1 between words
		for i, r := range text {
			switch {
			case unicode.IsLetter(r) && start < 0:
				start = i
			case !unicode.IsLetter(r) && start >= 0:
				if !yield(strings.ToLower(text[start:i])) {
					return
				}
				start = -1
			}
		}
		if start >= 0 {
			yield(strings.ToLower(text[start:]))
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
