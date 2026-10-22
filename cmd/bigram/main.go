// Command bigram builds a bigram language model of a corpus, reports how well
// it predicts the text, and writes a sample of text from it.
//
// Usage:
//
//	go run ./cmd/bigram [flags]
//
// The corpus (-corpus shakespeare or pan-tadeusz) is read from -data, which
// cmd/fetch fills, cleaned and cut into characters; the last 10% of it is held
// out (D3 in tasks/03-bigram.md). Both models give the probability of each
// character given the previous one, learned from the first 90%:
//
//   - -model count estimates it from the counts, smoothed by adding -alpha to
//     every count (derivations 2 and 3);
//   - -model neural learns a table of logits by -steps steps of gradient descent
//     from zero at learning rate -lr (derivations 6 to 8), and prints the train
//     and val loss at every tenth of the steps; -csv writes them all, as
//     step,train,val, to a file.
//
// The program prints the size of the vocabulary V, the loss of the model on the
// train and the held-out text in nats, in bits per character and in bits per
// byte of UTF-8 (+Inf on the held-out text if -alpha 0 leaves a pair that it
// contains with probability 0), and then -n characters sampled from the model
// (derivation 4), starting from a newline. For example:
//
//	go run ./cmd/bigram
//	go run ./cmd/bigram -corpus pan-tadeusz -alpha 0.1 -n 300
//	go run ./cmd/bigram -model neural -lr 30 -steps 3000 -csv loss.csv
package main

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"io/fs"
	"math"
	"os"

	"llm/internal/bigram"
	"llm/internal/dataset"
	"llm/internal/tensor"
	"llm/internal/tokenizer"
)

const (
	valFrac   = 0.1  // the share of the text that is held out (D3)
	startText = "\n" // the character that a sample starts from (D2)
	// maxAlpha bounds -alpha. Any larger value gives the uniform matrix anyway,
	// and α·V must stay finite.
	maxAlpha = 1e100
	// logPoints is about how many points the neural model logs (and -csv
	// writes); every tenth of them is printed.
	logPoints = 100
)

// config holds the flag values.
type config struct {
	data   string  // directory with the downloaded corpora
	corpus string  // fetch source name
	model  string  // "count" or "neural"
	alpha  float64 // smoothing constant of the count model
	lr     float64 // learning rate of the neural model
	steps  int     // gradient descent steps of the neural model
	seed   uint64  // seeds the sample
	n      int     // length of the sample
	csv    string  // file for the neural model's log; "" for none
}

func main() {
	var cfg config
	flag.StringVar(&cfg.data, "data", "data", "directory with the corpora (go run ./cmd/fetch fills it)")
	flag.StringVar(&cfg.corpus, "corpus", "shakespeare", "corpus: shakespeare or pan-tadeusz")
	flag.StringVar(&cfg.model, "model", "count", "model: count or neural")
	flag.Float64Var(&cfg.alpha, "alpha", 1, "count model: smoothing constant added to every count")
	flag.Float64Var(&cfg.lr, "lr", 30, "neural model: learning rate")
	flag.IntVar(&cfg.steps, "steps", 3000, "neural model: number of gradient descent steps")
	flag.Uint64Var(&cfg.seed, "seed", 1, "random seed for the sample")
	flag.IntVar(&cfg.n, "n", 500, "number of characters to sample")
	flag.StringVar(&cfg.csv, "csv", "", "neural model: write the loss curve to this CSV file")
	flag.Parse()
	if err := run(os.Stdout, cfg); err != nil {
		fmt.Fprintln(os.Stderr, "bigram:", err)
		os.Exit(2)
	}
}

// validate returns an error for flag values that the models cannot take.
func validate(cfg config) error {
	switch {
	case cfg.model != "count" && cfg.model != "neural":
		return fmt.Errorf("unknown model %q: want count or neural", cfg.model)
	case !(0 <= cfg.alpha && cfg.alpha <= maxAlpha):
		return fmt.Errorf("alpha = %v, want a number from 0 to %g", cfg.alpha, maxAlpha)
	case !(cfg.lr > 0 && cfg.lr <= math.MaxFloat32):
		return fmt.Errorf("lr = %v, want a positive number up to %g", cfg.lr, math.MaxFloat32)
	case cfg.steps < 0:
		return fmt.Errorf("negative number of steps %d", cfg.steps)
	case cfg.lr*float64(cfg.steps) > math.MaxFloat32:
		// Every entry of ∂L/∂W is a sum of weights wₖ/W times numbers in
		// [−1, 1], so a step moves an entry of W by at most lr. Within this
		// bound W stays a finite float32, and so do the probabilities.
		return fmt.Errorf("lr × steps = %g: W could overflow float32 (a step moves it by up to lr)", cfg.lr*float64(cfg.steps))
	case cfg.n < 0:
		return fmt.Errorf("negative sample length %d", cfg.n)
	case cfg.csv != "" && cfg.model != "neural":
		return errors.New("-csv writes the loss curve of training: it needs -model neural")
	}
	return nil
}

// corpus is a cleaned text cut into character ids, with the split of D3.
type corpus struct {
	tok          *tokenizer.Char
	chars, bytes int // the length of the text in characters and in UTF-8 bytes
	train, val   []int
}

// load reads, cleans and tokenizes the corpus name in dir. A missing file gets
// a hint to run cmd/fetch.
func load(dir, name string) (*corpus, error) {
	text, err := dataset.Load(dir, name)
	if errors.Is(err, fs.ErrNotExist) {
		err = fmt.Errorf("%w (run go run ./cmd/fetch)", err)
	}
	if err != nil {
		return nil, err
	}
	tok := tokenizer.NewChar(text)
	ids, err := tok.Encode(text)
	if err != nil {
		return nil, err
	}
	train, val := dataset.Split(ids, valFrac)
	return &corpus{tok: tok, chars: len(ids), bytes: len(text), train: train, val: val}, nil
}

// fit returns the transition matrix of the model that cfg names, learned from
// the counts of the train text, and for the neural model its training log (D4:
// both models are then reported and sampled by the same code). The neural
// model trains on the weighted pairs of D7 and logs its val loss on them too.
func fit(cfg config, counts *bigram.Counts, val []int) (*tensor.Tensor, []bigram.Point) {
	if cfg.model == "count" {
		return counts.Probs(cfg.alpha), nil
	}
	m := bigram.NewModel(counts.V)
	every := max(1, cfg.steps/logPoints)
	log := m.Train(counts.Pairs(), bigram.Count(val, counts.V).Pairs(), float32(cfg.lr), cfg.steps, every)
	return m.Probs(), log
}

// run builds the model that cfg describes and writes the report to w: the
// corpus and its vocabulary, the split, for the neural model its training, the
// losses, and a sample; with -csv it also writes the training log to that
// file. It returns an error for an invalid cfg, a corpus that cannot be loaded
// or has no newline to start the sample from, or the first failed write.
func run(w io.Writer, cfg config) error {
	if err := validate(cfg); err != nil {
		return err
	}
	c, err := load(cfg.data, cfg.corpus)
	if err != nil {
		return err
	}
	start, err := c.tok.Encode(startText)
	if err != nil {
		return fmt.Errorf("the sample starts from %q: %w", startText, err)
	}
	v := c.tok.Size()
	counts := bigram.Count(c.train, v)
	p, log := fit(cfg, counts, c.val)
	sample, err := c.tok.Decode(bigram.Sample(p, tensor.NewRNG(cfg.seed), start[0], cfg.n))
	if err != nil {
		return err
	}

	out := &printer{w: w}
	out.printf("%s: %d characters in %d bytes, V = %d distinct (ln V = %.4f nats)\n",
		cfg.corpus, c.chars, c.bytes, v, math.Log(float64(v)))
	out.printf("train: the first %d characters, val: the last %d\n", len(c.train), len(c.val))
	if cfg.model == "count" {
		out.printf("count model, alpha = %v\n", cfg.alpha)
	} else {
		out.printf("neural model: %d steps of gradient descent from W = 0, lr = %v\n", cfg.steps, cfg.lr)
		digits := len(fmt.Sprint(cfg.steps))
		for k, point := range log {
			if k%10 == 0 || k == len(log)-1 {
				out.printf("step %*d  train %.4f  val %.4f\n", digits, point.Step, point.Train, point.Val)
			}
		}
		minimum := bigram.NLL(counts.Probs(0), c.train)
		out.printf("the minimum, the count model with alpha = 0: train %.4f\n", minimum)
	}
	for _, part := range []struct {
		name string
		ids  []int
	}{{"train", c.train}, {"val", c.val}} {
		nats := bigram.NLL(p, part.ids)
		bits := nats / math.Ln2
		out.printf("%-5s loss %.4f nats = %.3f bits per character = %.3f bits per byte\n",
			part.name, nats, bits, bits*float64(c.chars)/float64(c.bytes))
	}
	out.printf("\nsample of %d characters, seed %d:\n%s\n", cfg.n, cfg.seed, sample)
	if out.err != nil {
		return out.err
	}
	if cfg.csv != "" {
		return writeCSV(cfg.csv, log)
	}
	return nil
}

// writeCSV writes log to the file path with bigram.WriteCSV, creating or
// truncating it. It returns the errors of writing and of closing the file.
func writeCSV(path string, log []bigram.Point) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	return errors.Join(bigram.WriteCSV(f, log), f.Close())
}

// printer writes formatted text to w. After the first failed write it writes
// nothing more, and err keeps that error, so that run can check it once.
type printer struct {
	w   io.Writer
	err error
}

func (p *printer) printf(format string, args ...any) {
	if p.err == nil {
		_, p.err = fmt.Fprintf(p.w, format, args...)
	}
}
