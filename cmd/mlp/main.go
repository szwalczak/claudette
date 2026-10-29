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
// per step with the seed -seed + 1, at the rates of the schedule -sched (D9 of
// tasks/05-deep.md): drop, -lr for the first -drop of the steps and -lr/10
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
// train if it is not larger), and the val loss; with -clip, also the mean and
// the largest gradient norm of the steps since the last line, before
// clipping, and how many of them were clipped. At the end it prints the train
// (sample) and val loss in nats, bits per character and bits per byte of
// UTF-8, and -n characters sampled from the model with the seed -seed + 2
// after -prompt (D9), in which \n stands for a newline; a prompt shorter than
// the context is padded with newlines in front. A minibatch loss that is not
// finite stops training, and is reported; a model that stopped, or whose val
// loss is not finite, gives no sample. -csv writes the log as
// step,batch,train,val,norm,max_norm,clipped, whatever -clip, and -svg draws
// its losses (cmd/plot -cols draws the other columns). The test split is read
// only with -test, which also prints the test loss: once, for a model chosen
// without it (D1). For example:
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
	"math"
	"os"
	"strings"

	"llm/internal/dataset"
	"llm/internal/mlp"
	"llm/internal/nn"
	"llm/internal/optim"
	"llm/internal/plot"
	"llm/internal/recipe"
	"llm/internal/tensor"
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
	fs.BoolVar(&cfg.test, "test", false, "also print the test loss: read the test split once, for the model chosen on val")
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
	r := recipe.Recipe{Corpus: cfg.corpus, Cut: cfg.cut, TrainFrac: cfg.trainFrac,
		Context: cfg.context, Emb: cfg.emb, Layers: cfg.layers, Hidden: cfg.hidden, Norm: cfg.norm,
		Residual: cfg.residual, Gain: cfg.gain, Act: cfg.act,
		Opt: cfg.opt, LR: cfg.lr, Momentum: cfg.momentum, Beta2: cfg.beta2, L2: cfg.l2, WD: cfg.wd,
		Sched: cfg.sched, Drop: cfg.drop, Warmup: cfg.warmup, Clip: cfg.clip,
		Batch: cfg.batch, Steps: cfg.steps, Every: cfg.every, Seed: cfg.seed}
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
	baseline, alpha := c.Baseline()
	x := recipe.New(r, c)
	v, s := c.Tok.Size(), c.Split

	out := &printer{w: w}
	out.printf("%s: %d characters in %d bytes, V = %d distinct (ln V = %.4f nats)\n",
		c.Name, len(c.IDs), c.Bytes, v, math.Log(float64(v)))
	out.printf("split by chunks of %d from position %d: train %d, val %d, test %d positions\n",
		dataset.Chunk, recipe.FirstTarget, len(s.Train), len(s.Val), len(s.Test))
	if r.TrainFrac < 1 {
		out.printf("train-frac %v: %d of the %d train positions, in whole chunks\n", r.TrainFrac, len(c.Train), len(s.Train))
	}
	out.printf("baseline: the counted bigram, alpha = %v: val %.4f\n", alpha, baseline)
	out.printf("model: %s: %d parameters\n", r.Shape(), x.Model.NumParams())
	out.printf("training: %d steps of %d positions (%.2f epochs), lr %v%s", r.Steps, r.Batch,
		float64(r.Steps)*float64(r.Batch)/float64(len(c.Train)), r.LR, x.When)
	name := x.Name
	if name != "" {
		name = ", " + name // as the training line and the chart's title name it
	}
	clip := ""
	if r.Clip > 0 {
		clip = fmt.Sprintf(", clip at norm %v", r.Clip)
	}
	out.printf("%s, %s%s, seed %d\n", name, x.Decay, clip, r.Seed)

	digits := len(fmt.Sprint(r.Steps))
	tc := x.TC
	tc.Report = func(p mlp.Point) {
		line := fmt.Sprintf("step %*d  batch %6.4f  train %.4f  val %.4f", digits, p.Step, p.Batch, p.Train, p.Val)
		if r.Clip > 0 {
			line += fmt.Sprintf("  norm %6.3f  max %6.3f  clipped %d", p.Norm, p.MaxNorm, p.Clipped)
		}
		out.printf("%s\n", line)
	}
	log := x.Model.Train(c.IDs, c.Train, s.Val, x.Opt, tc)
	last := log[len(log)-1]
	if last.Stopped() {
		out.printf("training stopped at step %d: the minibatch loss is not finite\n", last.Step)
	}
	type part struct {
		name string
		nats float64
		note string
	}
	parts := []part{{"train", last.Train, fmt.Sprintf(" (a sample of %d positions)", len(s.Val))}, {"val", last.Val, ""}}
	if len(c.Train) <= len(s.Val) { // the sample is all of train (D7)
		parts[0].note = fmt.Sprintf(" (all %d positions)", len(c.Train))
	}
	if cfg.test {
		parts = append(parts, part{"test", x.Model.Loss(c.IDs, s.Test), ""})
	}
	for _, p := range parts {
		bits := p.nats / math.Ln2
		out.printf("%-5s loss %.4f nats = %.3f bits per character = %.3f bits per byte%s\n",
			p.name, p.nats, bits, bits*float64(len(c.IDs))/float64(c.Bytes), p.note)
	}
	if last.Diverged() {
		out.printf("\nno sample from a model that diverged\n")
	} else {
		sample, err := c.Tok.Decode(x.Model.Sample(tensor.NewRNG(r.Seed+2), start, cfg.n))
		if err != nil {
			return err
		}
		out.printf("\nsample of %d characters after %q, seed %d:\n%s\n", cfg.n, prompt, r.Seed+2, sample)
	}
	if out.err != nil {
		return out.err
	}
	if cfg.csv != "" {
		if err := writeCSV(cfg.csv, log); err != nil {
			return err
		}
	}
	if cfg.svg != "" {
		title := fmt.Sprintf("MLP on %s: %s%s, lr %v", c.Name, r.Shape(), name, r.LR)
		return writeSVG(cfg.svg, title, log)
	}
	return nil
}

// writeCSV writes log to the file path with mlp.WriteCSV, creating or
// truncating it. It returns the errors of writing and of closing the file.
func writeCSV(path string, log []mlp.Point) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	return errors.Join(mlp.WriteCSV(f, log), f.Close())
}

// writeSVG draws log with plot.Lines into the file path, creating or
// truncating it: the three losses against the step. It returns the errors of
// writing and of closing the file.
func writeSVG(path, title string, log []mlp.Point) error {
	x := make([]float64, len(log))
	batch, train, val := make([]float64, len(log)), make([]float64, len(log)), make([]float64, len(log))
	for k, p := range log {
		x[k], batch[k], train[k], val[k] = float64(p.Step), p.Batch, p.Train, p.Val
	}
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	series := []plot.Series{{Name: "batch", Y: batch}, {Name: "train", Y: train}, {Name: "val", Y: val}}
	return errors.Join(plot.Lines(f, title, "step", "loss (nats)", x, series), f.Close())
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
