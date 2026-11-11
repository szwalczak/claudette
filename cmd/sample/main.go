// Command sample streams a sample from the model of a checkpoint, at any
// setting of the sampler, through the cache (D13 of tasks/09-inference.md).
//
// Usage:
//
//	go run ./cmd/sample -ckpt file [flags]
//
// -ckpt is a checkpoint of either model, as cmd/train -save and the studio
// write them. recipe.Resume loads it with the corpus and the tokenizer that its
// recipe names, from -data, as cmd/train -resume does. The model draws each id
// by nn.Sampler at the temperature -temp τ (1; 0 draws the most probable id),
// -topk k (0 keeps every id) and -topp p (1 keeps every id).
//
// The sample continues -prompt, in which \n stands for a newline, by at most -n
// ids drawn with the seed -seed. A prompt is padded as cmd/train pads it (D10
// of tasks/07-gpt.md), and on a corpus of stories it follows <|endoftext|>, as
// every story does in training; with -stop, the default, the first
// <|endoftext|> that the model writes ends the sample (D4). The ids are drawn
// by the model's Generate, through the cache, or with -cache=false by Sample,
// which computes the window again for every id: the reference, to compare.
// While the text fits in the window of T ids, the two draw the same ids (D3).
//
// The text is printed as it is drawn: the prompt, "▸", and each character once
// its bytes are complete, since a token can end inside one (stream). A byte
// that cannot be UTF-8 prints as U+FFFD, as cmd/train prints a sample. The last
// line gives the ids drawn, the prefill's time, which is the time to the first
// id, then the time an id and the ids a second. Sample draws its n ids before
// any is printed and has no prefill, so its line gives the time an id of all
// n, the ids after an <|endoftext|> included.
//
// -prompts continues the corpus's evaluation prompts instead: the 44 of the
// TinyStories paper on tinystories, and the openings of 20 val stories on
// polishstories (recipe.Prompts). Each is continued -seeds k times, with the
// seeds 1 to k, as the sweep of D12 draws them, and printed as
// recipe.PrintContinuations prints them, each as soon as it is drawn: with
// -cache=false at the defaults, that is phase 8's report from its line
// "continuations of" on, byte for byte. The line before the last reads all of
// train's words, 20 s on TinyStories. The last line gives the ids drawn and
// their time, the prefills included. -prompts takes no -prompt, no -seed and
// no -stop=false, and -seeds needs -prompts.
//
// Every flag is checked before anything loads; a bad one, a checkpoint that
// Resume refuses, a model that diverged, a prompt that the vocabulary cannot
// encode and a corpus without evaluation prompts are errors before anything is
// printed. For example:
//
//	go run ./cmd/sample -ckpt checkpoints/mw85.ckpt -prompt 'Once upon a time' -temp 0.8 -topp 0.95
//	go run ./cmd/sample -ckpt checkpoints/mw85.ckpt -prompts -temp 0.7 -seeds 10   # the 44, as the sweep draws them
//	go run ./cmd/sample -ckpt checkpoints/mw85.ckpt -prompt 'Once' -n 1000 -cache=false   # through Sample, to compare
package main

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"
	"time"

	"llm/internal/cli"
	"llm/internal/nn"
	"llm/internal/recipe"
	"llm/internal/tensor"
	"llm/internal/tokenizer"
)

// config holds the flag values, and the clock of the last line.
type config struct {
	ckpt, data string
	prompt     string           // the text the sample continues, with \n for a newline
	n          int              // the most ids that a sample draws
	seed       uint64           // the seed of the one sample
	sampler    nn.Sampler       // -temp, -topk and -topp
	stop       bool             // on a corpus of stories, end a sample at its first <|endoftext|>
	cache      bool             // draw by Generate; false: by Sample
	prompts    bool             // continue the corpus's evaluation prompts instead of -prompt
	seeds      int              // with prompts, continue each with the seeds 1 … seeds
	clock      func() time.Time // times the draws; nil: no time, so that a test's output repeats
}

func main() {
	cfg, err := parse(os.Args[1:])
	if errors.Is(err, flag.ErrHelp) {
		os.Exit(0)
	}
	if err != nil {
		os.Exit(2) // parse has printed the error and the usage
	}
	cfg.clock = time.Now
	if err := run(os.Stdout, cfg); err != nil {
		fmt.Fprintln(os.Stderr, "sample:", err)
		os.Exit(2)
	}
}

// parse returns the config of the command-line flags args. An error is the
// flag package's, which it has printed to stderr with the usage; -h gives
// flag.ErrHelp. Arguments after the flags are ignored. The values are checked
// by run (config.check).
func parse(args []string) (config, error) {
	var cfg config
	s := &cfg.sampler
	fs := flag.NewFlagSet(os.Args[0], flag.ContinueOnError) // as flag.CommandLine, for the usage
	fs.StringVar(&cfg.ckpt, "ckpt", "", "the checkpoint of the model, as cmd/train -save and the studio write it")
	fs.StringVar(&cfg.data, "data", "data", "directory with the corpora, and the tokens of cmd/tokenize in its tokens/")
	fs.StringVar(&cfg.prompt, "prompt", "", `the text that the sample continues; \n stands for a newline`)
	fs.IntVar(&cfg.n, "n", recipe.ContinueIDs, "the most ids that a sample draws")
	fs.Uint64Var(&cfg.seed, "seed", 1, "random seed of the sample")
	fs.Float64Var(&s.Temp, "temp", 1, "temperature τ ≥ 0, which divides the logits; 0 draws the most probable id")
	fs.IntVar(&s.TopK, "topk", 0, "keep the k most probable ids; 0 keeps them all")
	fs.Float64Var(&s.TopP, "topp", 1, "keep the fewest most probable ids whose mass reaches p of theirs, in (0, 1]; 1 keeps them all")
	fs.BoolVar(&cfg.stop, "stop", true, "on a corpus of stories, end the sample at the first <|endoftext|> that the model writes")
	fs.BoolVar(&cfg.cache, "cache", true, "draw through the cache; false: by Sample, which computes the window again for every id")
	fs.BoolVar(&cfg.prompts, "prompts", false, "continue the corpus's evaluation prompts instead: the 44 of the TinyStories paper on tinystories, the openings of 20 val stories on polishstories")
	fs.IntVar(&cfg.seeds, "seeds", 1, "with -prompts, continue each prompt with the seeds 1 to this")
	return cfg, fs.Parse(args)
}

// check returns an error unless cfg is a sample that run can draw: a
// checkpoint, a sampler that passes Check, which names the field by its flag,
// n ≥ 0 and seeds ≥ 1; with -prompts no -prompt, no other -seed than 1 and no
// -stop=false, which it would not read; and without it no other -seeds than 1.
func (cfg config) check() error {
	switch {
	case cfg.ckpt == "":
		return errors.New("no -ckpt: want the checkpoint of a model, as cmd/train -save writes it")
	case cfg.n < 0:
		return fmt.Errorf("n = %d, want ≥ 0", cfg.n)
	case cfg.seeds < 1:
		return fmt.Errorf("seeds = %d, want ≥ 1", cfg.seeds)
	case !cfg.prompts && cfg.seeds != 1:
		return fmt.Errorf("seeds = %d without -prompts: one sample takes its seed from -seed", cfg.seeds)
	case cfg.prompts && cfg.prompt != "":
		return errors.New("-prompt with -prompts, which continues the corpus's evaluation prompts")
	case cfg.prompts && cfg.seed != 1:
		return fmt.Errorf("seed = %d with -prompts, whose seeds are 1 to -seeds", cfg.seed)
	case cfg.prompts && !cfg.stop:
		return fmt.Errorf("-stop=false with -prompts, whose continuations end at the first %s (D4 of tasks/09-inference.md)",
			tokenizer.EndOfText)
	}
	return cfg.sampler.Check()
}

// run loads the checkpoint of cfg and writes to w its sample, or with -prompts
// the continuations of its corpus's evaluation prompts. The first line names
// the checkpoint, its model and its corpus, and the second the setting; then
// the text, and the last line. It returns an error for flags that check
// refuses, before anything loads; for a checkpoint that recipe.Resume refuses,
// whose model diverged, a prompt that the vocabulary cannot encode, or -prompts
// on a corpus whose evaluation prompts recipe.Prompts cannot give, before
// anything is printed; and the first failed write.
func run(w io.Writer, cfg config) error {
	if err := cfg.check(); err != nil {
		return err
	}
	x, c, err := recipe.Resume(cfg.ckpt, cfg.data)
	if err != nil {
		return err
	}
	log := x.TC.From.Log
	last := log[len(log)-1] // State.Check refuses an empty log
	if last.Diverged() {
		return fmt.Errorf("%s: the model diverged at step %d, and its logits have no distribution to draw from", cfg.ckpt, last.Step)
	}
	prompt := strings.ReplaceAll(cfg.prompt, `\n`, "\n")
	var start []uint16
	var prompts []string
	if cfg.prompts {
		if prompts, err = recipe.Prompts(cfg.data, c); err != nil {
			return fmt.Errorf("-prompts: %w", err)
		}
	} else if start, err = c.Prompt(prompt, x.Recipe.Pad()); err != nil {
		return err
	}
	r, out := x.Recipe, cli.NewPrinter(w)
	out.Printf("%s: %s on %s at step %d, %s: %d parameters\n",
		cfg.ckpt, strings.ToUpper(r.Model), c.Name, last.Step, r.Shape(), x.Model.NumParams())
	d := drawer{cfg: cfg, m: x.Model, c: c}
	if cfg.prompts {
		err = d.continuations(out, prompts, r.Pad())
	} else {
		d.sample(out, start, prompt)
	}
	return errors.Join(err, out.Err())
}

// drawer draws from the model m of a checkpoint, on its corpus c, by the flags
// of cfg, and times the draws by cfg.clock.
type drawer struct {
	cfg config
	m   recipe.Model
	c   *recipe.Corpus
}

// tally is what the last line says of the ids drawn.
type tally struct {
	drawn   int           // the ids drawn, an <|endoftext|> that ended a sample included
	ended   bool          // whether an <|endoftext|> ended the one sample
	prefill time.Duration // Generate's time to the first id: the prefill of the prompt and one draw
	spent   time.Duration // the time of all the draws, the prefill included
}

// now returns the time by cfg.clock, or the zero time without one.
func (d *drawer) now() time.Time {
	if d.cfg.clock == nil {
		return time.Time{}
	}
	return d.cfg.clock()
}

// piece returns the bytes of the token id, which the model drew: an id of the
// vocabulary, which decodes.
func (d *drawer) piece(id uint16) string {
	s, _ := d.c.Tok.Decode([]int{int(id)})
	return s
}

// by names the method that draws: Generate, through the cache, or Sample.
func (d *drawer) by() string {
	if d.cfg.cache {
		return "Generate"
	}
	return "Sample"
}

// drawn returns the start of the last line, which counts the ids of t:
// "153 tokens drawn by Generate".
func (d *drawer) drawn(t tally) string {
	return fmt.Sprintf("%d %ss drawn by %s", t.drawn, d.c.Unit, d.by())
}

// sample streams to out the sample after the ids start, which are the text
// prompt padded: the setting, the prompt, "▸" and the text, each character once
// its bytes are complete (stream), and then the last line.
func (d *drawer) sample(out *cli.Printer, start []uint16, prompt string) {
	cfg, c := &d.cfg, d.c
	stops, until := cfg.stop && c.Stories, ""
	if stops {
		until = ", to the first " + tokenizer.EndOfText
	}
	out.Printf("%v, seed %d, at most %d %ss by %s%s:\n%s▸", &cfg.sampler, cfg.seed, cfg.n, c.Unit, d.by(), until, prompt)
	text := &stream{out: out}
	draw := d.generate
	if !cfg.cache {
		draw = d.sampled
	}
	t := draw(text, start, stops)
	text.end()
	line := d.drawn(t)
	if t.ended {
		line += ", ended by " + tokenizer.EndOfText
	}
	switch {
	case cfg.clock == nil || t.drawn == 0:
	case !cfg.cache:
		line += ": " + rate(t.spent, t.drawn, c.Unit)
	case t.drawn == 1:
		line += ": the prefill " + ms(t.prefill)
	default:
		line += ": the prefill " + ms(t.prefill) + ", then " + rate(t.spent-t.prefill, t.drawn-1, c.Unit)
	}
	out.Printf("\n%s\n", line)
}

// generate writes into text the ids that Generate draws, at most n, up to the
// first <|endoftext|> if stops, which ends the sample unwritten, and returns
// their tally. An id's time runs from the end of the last one's writing to its
// arrival, so that writing is not counted; the first id's is the prefill.
func (d *drawer) generate(text *stream, start []uint16, stops bool) tally {
	var t tally
	if d.cfg.n == 0 {
		return t
	}
	last := d.now()
	for id := range d.m.Generate(tensor.NewRNG(d.cfg.seed), start, &d.cfg.sampler) {
		took := d.now().Sub(last)
		if t.drawn == 0 {
			t.prefill = took
		}
		t.spent += took
		t.drawn++
		if stops && d.c.Ends(id) {
			t.ended = true
			break
		}
		text.write(d.piece(id))
		if t.drawn == d.cfg.n {
			break
		}
		last = d.now()
	}
	return t
}

// sampled writes into text the n ids that Sample draws, cut at the first
// <|endoftext|> if stops (recipe.Corpus.Cut), and returns their tally, which
// counts all n.
func (d *drawer) sampled(text *stream, start []uint16, stops bool) tally {
	began := d.now()
	ids := d.m.Sample(tensor.NewRNG(d.cfg.seed), start, d.cfg.n, &d.cfg.sampler)
	t := tally{drawn: len(ids), spent: d.now().Sub(began)}
	if stops {
		ids, t.ended = d.c.Cut(ids)
	}
	for _, id := range ids {
		text.write(d.piece(id))
	}
	return t
}

// continuations writes to out the setting, then -seeds continuations of each
// of prompts, as recipe.PrintContinuations prints them, each drawn by
// Corpus.Continue through Generate, or by Sample and cut (Corpus.Cut); and then
// the last line, the ids drawn and their time, the prefills included. Sample
// draws n ids for each. It returns an error as PrintContinuations does.
func (d *drawer) continuations(out *cli.Printer, prompts []string, pad int) error {
	cfg, c, s := &d.cfg, d.c, &d.cfg.sampler
	out.Printf("%v, by %s\n", s, d.by())
	var t tally
	cont := func(rng *tensor.RNG, start []uint16, n int) ([]uint16, bool) {
		began := d.now()
		defer func() { t.spent += d.now().Sub(began) }()
		if !cfg.cache {
			t.drawn += n
			return c.Cut(d.m.Sample(rng, start, n, s))
		}
		ids, ended := c.Continue(d.m, rng, start, n, s)
		t.drawn += len(ids)
		if ended {
			t.drawn++ // the <|endoftext|>
		}
		return ids, ended
	}
	if err := c.PrintContinuations(out, prompts, pad, cfg.n, cfg.seeds, cont); err != nil {
		return err
	}
	line := d.drawn(t)
	if cfg.clock != nil && t.drawn > 0 {
		line += fmt.Sprintf(" in %.2f s: %s", t.spent.Seconds(), rate(t.spent, t.drawn, c.Unit))
	}
	out.Printf("\n%s\n", line)
	return nil
}

// rate returns the time an id of n ids that took d in all, and the ids a
// second: "0.541 ms a token, 1848 tokens a second".
func rate(d time.Duration, n int, unit string) string {
	return fmt.Sprintf("%s a %s, %.0f %ss a second", ms(d/time.Duration(n)), unit, float64(n)/d.Seconds(), unit)
}

// ms returns d in milliseconds, to the microsecond: "0.541 ms".
func ms(d time.Duration) string { return fmt.Sprintf("%.3f ms", d.Seconds()*1000) }
