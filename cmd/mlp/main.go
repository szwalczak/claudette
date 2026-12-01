// Command mlp trains the character language model of Bengio et al. (2003) on a
// corpus and reports how well it predicts held-out text (tasks/04-mlp.md; the
// deep model of tasks/05-deep.md).
//
// Usage:
//
//	go run ./cmd/mlp [flags]
//
// The corpus (-corpus shakespeare or pan-tadeusz) is read from -data, which
// cmd/fetch fills, cleaned, cut to its first -cut characters if -cut > 0
// (D12), and cut into characters. Its positions are split by chunks of 1,000
// characters into train, val and test, 80/10/10 (D1), and the first 16
// positions are nobody's target. With -train-frac f < 1 the model trains on a
// random ⌊f·K⌋ of the K train chunks, whole (step 10), and the baseline is
// counted on them too. The model reads -context characters, each as an
// embedding of -emb numbers, through -layers hidden layers of -hidden units of
// -act (tanh or gelu), each normalized before its activation by -norm (none,
// layer, a LayerNorm, or batch, a BatchNorm, which needs -batch ≥ 2), to the
// logits of the next character (derivation 1 of both plans). With -residual
// every layer above the first adds its output into the stream of the layer
// below (derivation 7 of tasks/05-deep.md); one layer has no skip, and
// -residual with -layers 1 is an error. It is initialized with -seed by D5 of
// tasks/04-mlp.md and D3 of tasks/05-deep.md: the weights of layers 2 … L
// from N(0, g²/H) with the gain g = -gain, or the activation's own for
// -gain 0; with one layer there are no such weights, and -gain is an error.
// It trains by -steps steps on minibatches (D7): -batch train positions drawn
// per step with the seed -seed + 1, in -accum micro-batches of -batch/-accum,
// whose gradients add up to the batch's (D11 of tasks/08-tinystories.md) but
// under -norm batch, which normalizes each micro-batch by its own statistics,
// at the rates of the schedule -sched (D9 of tasks/05-deep.md): drop, -lr for the first -drop of the steps and -lr/10
// after them, or cosine, a linear warmup to -lr over -warmup steps and a
// cosine decay to -lr/10 at the last step (derivation 11 there); with the
// gradient of every step clipped at the global norm -clip, if -clip > 0 (D10,
// derivation 12); and with the optimizer -opt (D8): sgd, with the momentum
// -momentum (derivation 8), or adam or adamw (derivations 9 and 10), with
// β₁ = 0.9 and β₂ = -beta2. sgd and adam take the L2 regularization -l2, adamw
// the decoupled weight decay -wd, each on the weights and embeddings only. A
// flag set for another optimizer than -opt, or for another schedule than
// -sched, is an error, not ignored, and so is adam or adamw without -lr, whose
// default is SGD's rate of phase 4. The flags that fix a run are a recipe of
// internal/recipe (D4 of tasks/05b-studio.md), which cmd/studio runs too.
//
// The program prints the size of the vocabulary V, the split, the baseline
// (the counted bigram at the α that suits val best), the model and its number
// of parameters, and every -every steps a line with the mean minibatch loss
// since the last line, the loss on a sample of train as large as val (all of
// train if it is not larger), and the val loss; with -eval k > 0, both on samples
// of whole chunks of at least k positions, drawn with the seeds -seed + 3 for val
// and -seed + 4 for train, and the report then ends with all of val (D13 of
// tasks/08-tinystories.md); with -clip, also the mean and
// the largest gradient norm of the steps since the last line, before
// clipping, and how many of them were clipped. At the end it prints the train
// (sample) and val loss in nats, bits per character and bits per byte of
// UTF-8, the latter over the bytes of the positions that each loss scored (D16
// of tasks/06-bpe.md), and -n characters sampled from the model with the seed
// -seed + 2 after -prompt (D9), in which \n stands for a newline; a prompt
// shorter than the context is padded with newlines in front. A minibatch loss
// that is not finite stops training, and is reported; a model that stopped, or
// whose val loss is not finite, gives no sample. -csv writes the log as
// step,batch,train,val,norm,max_norm,clipped, whatever -clip, and -svg draws
// its losses (cmd/plot -cols draws the other columns). The test split is read
// only with -test, once, for a model chosen without it (D1): after val, the test
// loss with its perplexity per character and per byte, the counted bigram's
// test loss, and test − val of both, each with its standard error by chunks and
// that of test alone (D9, D10 and derivation 10 of tasks/09-inference.md). For
// example:
//
//	go run ./cmd/mlp
//	go run ./cmd/mlp -corpus pan-tadeusz -act gelu -csv loss.csv -svg loss.svg
//	go run ./cmd/mlp -steps 0 -n 100 -prompt 'ROMEO:\n'
//	go run ./cmd/mlp -train-frac 0.03 -emb 24 -hidden 512 -drop 1 -steps 30000
//	go run ./cmd/mlp -layers 8 -hidden 128
//	go run ./cmd/mlp -layers 8 -hidden 128 -norm layer -lr 0.1
//	go run ./cmd/mlp -layers 8 -hidden 128 -norm batch -lr 0.1
//	go run ./cmd/mlp -layers 8 -hidden 128 -norm layer -residual -lr 0.1
//	go run ./cmd/mlp -layers 8 -hidden 128 -norm layer -residual -momentum 0.9 -lr 0.01
//	go run ./cmd/mlp -layers 8 -hidden 128 -norm layer -residual -opt adamw -lr 3e-3 -wd 0.01
//	go run ./cmd/mlp -layers 8 -hidden 128 -norm layer -residual -opt adamw -lr 3e-3 -wd 0.01 -sched cosine -warmup 500 -clip 2
package main

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"

	"tolk/internal/cli"
	"tolk/internal/mlp"
	"tolk/internal/nn"
	"tolk/internal/optim"
	"tolk/internal/recipe"
)

// config holds the flag values.
type config struct {
	data, corpus         string
	cut                  int     // the characters kept from the start of the text; 0: all (D12)
	trainFrac            float64 // the share of the train chunks trained on
	test                 bool    // whether to read the test split
	context, emb, hidden int
	layers               int     // the hidden layers L
	residual             bool    // whether the layers above the first add into a stream
	gain                 float64 // the g of W₂ … W_L; 0: the activation's own
	act, norm            string
	batch, steps, every  int
	accum                int // the micro-batches of a step
	eval                 int // the positions of each column of the log; 0: all of val
	lr, drop             float64
	lrGiven              bool    // whether -lr was given: Adam has no default rate
	sched                string  // the schedule: drop or cosine
	warmup               int     // the steps of warmup before the cosine
	clip                 float64 // the global norm of the gradient's clipping; 0: never
	opt                  string  // the optimizer: sgd, adam or adamw
	momentum, beta2      float64
	l2, wd               float64 // the L2 of sgd and adam, the decoupled decay of adamw
	seed                 uint64  // seeds the initialization, seed + 1 the batches and seed + 2 the sample
	n                    int     // the length of the sample
	prompt               string  // the text the sample continues, with \n for a newline
	csv, svg             string  // files for the log and its chart; "" for none
}

func main() {
	cfg, err := parse(os.Args[1:])
	if errors.Is(err, flag.ErrHelp) {
		os.Exit(0)
	}
	if err != nil {
		os.Exit(2) // parse has printed the error and the usage
	}
	if err := run(os.Stdout, cfg); err != nil {
		fmt.Fprintln(os.Stderr, "mlp:", err)
		os.Exit(2)
	}
}

// parse returns the config of the command-line flags args, with lrGiven set
// if -lr is among them. An error is the flag package's, which it has printed
// to stderr with the usage; -h gives flag.ErrHelp. Arguments after the flags
// are ignored.
func parse(args []string) (config, error) {
	var cfg config
	fs := newFlags(&cfg)
	err := fs.Parse(args)
	cfg.lrGiven = given(fs, "lr")
	return cfg, err
}

// newFlags returns cmd/mlp's flags, which parse into cfg, with phase 4's
// recipe and cmd/mlp's own settings as their defaults. An error of Parse is
// returned, not fatal.
func newFlags(cfg *config) *flag.FlagSet {
	def := recipe.Phase4()
	fs := flag.NewFlagSet(os.Args[0], flag.ContinueOnError) // as flag.CommandLine, for the usage
	fs.StringVar(&cfg.data, "data", "data", "directory with the corpora (go run ./cmd/fetch fills it)")
	fs.StringVar(&cfg.corpus, "corpus", def.Corpus, "corpus: shakespeare or pan-tadeusz")
	fs.IntVar(&cfg.cut, "cut", def.Cut, "keep only the first cut characters of the corpus; 0: all")
	fs.Float64Var(&cfg.trainFrac, "train-frac", def.TrainFrac, "train on this share of the train chunks, in (0, 1], drawn at random and whole")
	fs.BoolVar(&cfg.test, "test", false, "also read the test split, once, for a model chosen on val: its loss and perplexity, the bigram's, and test - val")
	fs.IntVar(&cfg.context, "context", def.Context, fmt.Sprintf("characters of context n, 1 to %d", mlp.MaxContext))
	fs.IntVar(&cfg.emb, "emb", def.Emb, "numbers per embedding d")
	fs.IntVar(&cfg.hidden, "hidden", def.Hidden, "hidden units H per layer")
	fs.IntVar(&cfg.layers, "layers", def.Layers, "hidden layers L")
	fs.BoolVar(&cfg.residual, "residual", def.Residual, "residual connections: every layer above the first adds its output into the stream (needs -layers ≥ 2)")
	fs.Float64Var(&cfg.gain, "gain", def.Gain, fmt.Sprintf("gain g of the weights of layers 2 … L, drawn from N(0, g²/H); 0: the activation's own (%v for tanh, %v for gelu)",
		nn.TanhGain, nn.GELUGain))
	fs.StringVar(&cfg.act, "act", def.Act, "activation of the hidden layers: tanh or gelu")
	fs.StringVar(&cfg.norm, "norm", def.Norm, "normalization of the input of every activation: none, layer (LayerNorm) or batch (BatchNorm)")
	fs.IntVar(&cfg.batch, "batch", def.Batch, "positions per minibatch B")
	fs.IntVar(&cfg.accum, "accum", def.Accum, "micro-batches of B/accum positions per step, whose gradients add up to the batch's; a divisor of B")
	fs.Float64Var(&cfg.lr, "lr", def.LR, "learning rate η; required with -opt adam or adamw")
	fs.StringVar(&cfg.sched, "sched", def.Sched, "learning-rate schedule: drop (to η/10 after -drop of the steps) or cosine (after -warmup steps, to η/10 at the end)")
	fs.Float64Var(&cfg.drop, "drop", def.Drop, "the share of the steps before the rate drops to η/10, in (0, 1]; 1: no drop (-sched drop)")
	fs.IntVar(&cfg.warmup, "warmup", def.Warmup, "steps of linear warmup to η before the cosine decay (-sched cosine)")
	fs.Float64Var(&cfg.clip, "clip", def.Clip, "clip the gradient of every step at this global norm; 0: never")
	fs.StringVar(&cfg.opt, "opt", def.Opt, "optimizer: sgd, adam or adamw")
	fs.Float64Var(&cfg.momentum, "momentum", def.Momentum, "momentum μ of sgd, in [0, 1)")
	fs.Float64Var(&cfg.beta2, "beta2", optim.AdamBeta2, fmt.Sprintf("β₂ of adam and adamw, in [0, 1); their β₁ is %v", optim.AdamBeta1))
	fs.Float64Var(&cfg.l2, "l2", def.L2, "L2 regularization λ of sgd and adam, on the weights and embeddings")
	fs.Float64Var(&cfg.wd, "wd", def.WD, "decoupled weight decay λ of adamw, on the weights and embeddings")
	fs.IntVar(&cfg.steps, "steps", def.Steps, "number of training steps")
	fs.IntVar(&cfg.every, "every", def.Every, "steps between two lines of the log")
	fs.IntVar(&cfg.eval, "eval", def.Eval, "score each line's train and val on samples of whole chunks of at least this many positions; 0: all of val")
	fs.Uint64Var(&cfg.seed, "seed", def.Seed, "random seed of the initialization; seed + 1 draws the batches, seed + 2 the sample")
	fs.IntVar(&cfg.n, "n", 500, "number of characters to sample")
	fs.StringVar(&cfg.prompt, "prompt", "\n", `the text that the sample continues; \n stands for a newline`)
	fs.StringVar(&cfg.csv, "csv", "", "write the training log to this CSV file")
	fs.StringVar(&cfg.svg, "svg", "", "draw the training log as an SVG chart into this file")
	return fs
}

// given reports whether the flag name was set when fs was parsed, even to
// its default.
func given(fs *flag.FlagSet, name string) bool {
	set := false
	fs.Visit(func(f *flag.Flag) { set = set || f.Name == name })
	return set
}

// recipe returns the recipe of cfg's flags. A recipe has 0 for a setting
// that its optimizer or schedule does not read, so -beta2 with sgd and -drop
// with cosine become 0, whatever their values: their defaults are not 0, and
// check refuses them if they were moved from there. The other such flags
// default to 0, and are kept for Check to refuse.
func (cfg config) recipe() recipe.Recipe {
	r := recipe.Recipe{Corpus: cfg.corpus, Cut: cfg.cut, TrainFrac: cfg.trainFrac, Model: recipe.MLP,
		Context: cfg.context, Emb: cfg.emb, Layers: cfg.layers, Hidden: cfg.hidden, Norm: cfg.norm,
		Residual: cfg.residual, Gain: cfg.gain, Act: cfg.act,
		Opt: cfg.opt, LR: cfg.lr, Momentum: cfg.momentum, Beta2: cfg.beta2, L2: cfg.l2, WD: cfg.wd,
		Sched: cfg.sched, Drop: cfg.drop, Warmup: cfg.warmup, Clip: cfg.clip,
		Batch: cfg.batch, Accum: cfg.accum, Steps: cfg.steps, Every: cfg.every, Eval: cfg.eval, Seed: cfg.seed}
	if r.Opt == "sgd" {
		r.Beta2 = 0
	}
	if r.Sched != "drop" {
		r.Drop = 0
	}
	return r
}

// check returns an error for flag values that cmd/mlp cannot run: those whose
// recipe fails Check, and those that only a command line can get wrong:
// -beta2 with sgd or -drop with cosine moved from their defaults, which the
// recipe has as 0 (with the messages that Check gives a recipe with them);
// adam or adamw without -lr; and a negative -n.
func check(cfg config) error {
	if err := cfg.recipe().Check(); err != nil {
		return err
	}
	switch {
	case cfg.opt == "sgd" && cfg.beta2 != optim.AdamBeta2:
		return fmt.Errorf("beta2 = %v with -opt sgd: β₂ is adam's and adamw's", cfg.beta2)
	case cfg.sched != "drop" && cfg.drop != recipe.Phase4().Drop:
		return fmt.Errorf("drop = %v with -sched %s: the drop is -sched drop's", cfg.drop, cfg.sched)
	case cfg.opt != "sgd" && !cfg.lrGiven:
		return fmt.Errorf("-opt %s without -lr: its default, %v, is sgd's, and would blow Adam up", cfg.opt, recipe.Phase4().LR)
	case cfg.n < 0:
		return fmt.Errorf("n = %d, want ≥ 0", cfg.n)
	}
	return nil
}

// run trains the model of cfg's recipe on its corpus and writes the report
// to w, the progress lines as training goes, and a sample at the end; with
// -csv and -svg it also writes the log and its chart to those files. It
// returns an error for flags that check refuses, a corpus that cannot be
// loaded, is too short to split or keeps no train chunk (recipe.Load), a
// prompt that the vocabulary cannot encode, or the first failed write.
func run(w io.Writer, cfg config) error {
	if err := check(cfg); err != nil {
		return err
	}
	r := cfg.recipe()
	c, err := recipe.Load(cfg.data, r)
	if err != nil {
		return err
	}
	prompt := strings.ReplaceAll(cfg.prompt, `\n`, "\n")
	start, err := c.Prompt(prompt, r.Context)
	if err != nil {
		return err
	}
	x := recipe.New(r, c)
	out := cli.NewPrinter(w)
	log := x.TrainAndReport(out, c)
	if cfg.test {
		c.PrintTest(out, func(pos []int) []float64 { return x.Model.Losses(c.IDs, pos) }, "")
	}
	if err := x.PrintSample(out, c, log[len(log)-1], start, prompt, cfg.n); err != nil {
		return err
	}
	if err := out.Err(); err != nil {
		return err
	}
	return x.WriteFiles(cfg.csv, cfg.svg, c, log)
}
