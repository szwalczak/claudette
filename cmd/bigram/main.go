// Command bigram builds the bigram language model of a corpus, reports how
// well it predicts the text, and writes a sample of text from it.
//
// Usage:
//
//	go run ./cmd/bigram [flags]
//
// The corpus (-corpus shakespeare or pan-tadeusz) is read from -data, which
// cmd/fetch fills, cleaned and cut into characters; the last 10% of it is held
// out (D3 in tasks/03-bigram.md). The count model estimates the probability of
// each character given the previous one from the counts of the first 90%,
// smoothed by adding -alpha to every count (derivations 2 and 3). The program
// prints the size of the vocabulary V, the loss of the model on the train and
// the held-out text in nats and in bits per character (+Inf on the held-out
// text if -alpha 0 leaves a pair that it contains with probability 0), and then
// -n characters sampled from the model (derivation 4), starting from a newline.
// For example:
//
//	go run ./cmd/bigram
//	go run ./cmd/bigram -corpus pan-tadeusz -alpha 0.1 -n 300
//	go run ./cmd/bigram -alpha 0 -seed 7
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
)

// config holds the flag values.
type config struct {
	data   string  // directory with the downloaded corpora
	corpus string  // fetch source name
	model  string  // only "count" for now
	alpha  float64 // smoothing constant of the count model
	seed   uint64  // seeds the sample
	n      int     // length of the sample
}

func main() {
	var cfg config
	flag.StringVar(&cfg.data, "data", "data", "directory with the corpora (go run ./cmd/fetch fills it)")
	flag.StringVar(&cfg.corpus, "corpus", "shakespeare", "corpus: shakespeare or pan-tadeusz")
	flag.StringVar(&cfg.model, "model", "count", "model: count")
	flag.Float64Var(&cfg.alpha, "alpha", 1, "smoothing constant added to every count")
	flag.Uint64Var(&cfg.seed, "seed", 1, "random seed for the sample")
	flag.IntVar(&cfg.n, "n", 500, "number of characters to sample")
	flag.Parse()
	if err := run(os.Stdout, cfg); err != nil {
		fmt.Fprintln(os.Stderr, "bigram:", err)
		os.Exit(2)
	}
}

// run builds the model that cfg describes and writes the report to w: the
// corpus and its vocabulary, the split, the losses, and a sample. It returns
// an error for an invalid cfg, a corpus that cannot be loaded or has no
// newline to start the sample from, or the first failed write.
func run(w io.Writer, cfg config) error {
	if cfg.model != "count" {
		return fmt.Errorf("unknown model %q: want count", cfg.model)
	}
	if !(0 <= cfg.alpha && cfg.alpha <= maxAlpha) {
		return fmt.Errorf("alpha = %v, want a number from 0 to %g", cfg.alpha, maxAlpha)
	}
	if cfg.n < 0 {
		return fmt.Errorf("negative sample length %d", cfg.n)
	}

	text, err := dataset.Load(cfg.data, cfg.corpus)
	if errors.Is(err, fs.ErrNotExist) {
		err = fmt.Errorf("%w (run go run ./cmd/fetch)", err)
	}
	if err != nil {
		return err
	}
	tok := tokenizer.NewChar(text)
	ids, err := tok.Encode(text)
	if err != nil {
		return err
	}
	train, val := dataset.Split(ids, valFrac)
	v := tok.Size()
	p := bigram.Count(train, v).Probs(cfg.alpha)

	start, err := tok.Encode(startText)
	if err != nil {
		return fmt.Errorf("the sample starts from %q: %w", startText, err)
	}
	sample, err := tok.Decode(bigram.Sample(p, tensor.NewRNG(cfg.seed), start[0], cfg.n))
	if err != nil {
		return err
	}

	out := &printer{w: w}
	out.printf("%s: %d characters, V = %d distinct (ln V = %.4f nats)\n", cfg.corpus, len(ids), v, math.Log(float64(v)))
	out.printf("train: the first %d characters, val: the last %d\n", len(train), len(val))
	out.printf("count model, alpha = %v\n", cfg.alpha)
	for _, part := range []struct {
		name string
		ids  []int
	}{{"train", train}, {"val", val}} {
		nats := bigram.NLL(p, part.ids)
		out.printf("%-5s loss %.4f nats = %.3f bits per character\n", part.name, nats, nats/math.Ln2)
	}
	out.printf("\nsample of %d characters, seed %d:\n%s\n", cfg.n, cfg.seed, sample)
	return out.err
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
