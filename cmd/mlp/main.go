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
// default is SGD's rate of phase 4.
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
	"io/fs"
	"math"
	"os"
	"slices"
	"strings"

	"llm/internal/bigram"
	"llm/internal/dataset"
	"llm/internal/mlp"
	"llm/internal/nn"
	"llm/internal/optim"
	"llm/internal/plot"
	"llm/internal/tensor"
	"llm/internal/tokenizer"
)

// The split of D1.
const (
	chunk             = 1000
	valFrac, testFrac = 0.1, 0.1
	splitSeed         = 1              // also of the train chunks that -train-frac keeps
	firstTarget       = mlp.MaxContext // the positions below it are nobody's target
)

// sgdRate is -lr's default, phase 4's rate for SGD; Adam takes no default.
// dropShare is -drop's default, phase 4's drop at 80% of the steps (its D7).
const (
	sgdRate   = 0.3
	dropShare = 0.8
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
	var cfg config
	flag.StringVar(&cfg.data, "data", "data", "directory with the corpora (go run ./cmd/fetch fills it)")
	flag.StringVar(&cfg.corpus, "corpus", "shakespeare", "corpus: shakespeare or pan-tadeusz")
	flag.IntVar(&cfg.cut, "cut", 0, "keep only the first cut characters of the corpus; 0: all")
	flag.Float64Var(&cfg.trainFrac, "train-frac", 1, "train on this share of the train chunks, in (0, 1], drawn at random and whole")
	flag.BoolVar(&cfg.test, "test", false, "also print the test loss: read the test split once, for the model chosen on val")
	flag.IntVar(&cfg.context, "context", 8, fmt.Sprintf("characters of context n, 1 to %d", mlp.MaxContext))
	flag.IntVar(&cfg.emb, "emb", 16, "numbers per embedding d")
	flag.IntVar(&cfg.hidden, "hidden", 256, "hidden units H per layer")
	flag.IntVar(&cfg.layers, "layers", 1, "hidden layers L")
	flag.BoolVar(&cfg.residual, "residual", false, "residual connections: every layer above the first adds its output into the stream (needs -layers ≥ 2)")
	flag.Float64Var(&cfg.gain, "gain", 0, fmt.Sprintf("gain g of the weights of layers 2 … L, drawn from N(0, g²/H); 0: the activation's own (%v for tanh, %v for gelu)",
		nn.TanhGain, nn.GELUGain))
	flag.StringVar(&cfg.act, "act", "tanh", "activation of the hidden layers: tanh or gelu")
	flag.StringVar(&cfg.norm, "norm", "none", "normalization of the input of every activation: none, layer (LayerNorm) or batch (BatchNorm)")
	flag.IntVar(&cfg.batch, "batch", 64, "positions per minibatch B")
	flag.Float64Var(&cfg.lr, "lr", sgdRate, "learning rate η; required with -opt adam or adamw")
	flag.StringVar(&cfg.sched, "sched", "drop", "learning-rate schedule: drop (to η/10 after -drop of the steps) or cosine (after -warmup steps, to η/10 at the end)")
	flag.Float64Var(&cfg.drop, "drop", dropShare, "the share of the steps before the rate drops to η/10, in (0, 1]; 1: no drop (-sched drop)")
	flag.IntVar(&cfg.warmup, "warmup", 0, "steps of linear warmup to η before the cosine decay (-sched cosine)")
	flag.Float64Var(&cfg.clip, "clip", 0, "clip the gradient of every step at this global norm; 0: never")
	flag.StringVar(&cfg.opt, "opt", "sgd", "optimizer: sgd, adam or adamw")
	flag.Float64Var(&cfg.momentum, "momentum", 0, "momentum μ of sgd, in [0, 1)")
	flag.Float64Var(&cfg.beta2, "beta2", optim.AdamBeta2, fmt.Sprintf("β₂ of adam and adamw, in [0, 1); their β₁ is %v", optim.AdamBeta1))
	flag.Float64Var(&cfg.l2, "l2", 0, "L2 regularization λ of sgd and adam, on the weights and embeddings")
	flag.Float64Var(&cfg.wd, "wd", 0, "decoupled weight decay λ of adamw, on the weights and embeddings")
	flag.IntVar(&cfg.steps, "steps", 50000, "number of training steps")
	flag.IntVar(&cfg.every, "every", 2500, "steps between two lines of the log")
	flag.Uint64Var(&cfg.seed, "seed", 1, "random seed of the initialization; seed + 1 draws the batches, seed + 2 the sample")
	flag.IntVar(&cfg.n, "n", 500, "number of characters to sample")
	flag.StringVar(&cfg.prompt, "prompt", "\n", `the text that the sample continues; \n stands for a newline`)
	flag.StringVar(&cfg.csv, "csv", "", "write the training log to this CSV file")
	flag.StringVar(&cfg.svg, "svg", "", "draw the training log as an SVG chart into this file")
	flag.Parse()
	cfg.lrGiven = given(flag.CommandLine, "lr")
	if err := run(os.Stdout, cfg); err != nil {
		fmt.Fprintln(os.Stderr, "mlp:", err)
		os.Exit(2)
	}
}

// given reports whether the flag name was set when fs was parsed, even to
// its default.
func given(fs *flag.FlagSet, name string) bool {
	set := false
	fs.Visit(func(f *flag.Flag) { set = set || f.Name == name })
	return set
}

// validate returns an error for flag values that the model or the training
// cannot take.
func validate(cfg config) error {
	switch {
	case cfg.act != "tanh" && cfg.act != "gelu":
		return fmt.Errorf("unknown activation %q: want tanh or gelu", cfg.act)
	case cfg.norm != "none" && cfg.norm != "layer" && cfg.norm != "batch":
		return fmt.Errorf("unknown normalization %q: want none, layer or batch", cfg.norm)
	case cfg.opt != "sgd" && cfg.opt != "adam" && cfg.opt != "adamw":
		return fmt.Errorf("unknown optimizer %q: want sgd, adam or adamw", cfg.opt)
	case cfg.sched != "drop" && cfg.sched != "cosine":
		return fmt.Errorf("unknown schedule %q: want drop or cosine", cfg.sched)
	case cfg.context < 1 || cfg.context > mlp.MaxContext:
		return fmt.Errorf("context = %d, want 1 to %d", cfg.context, mlp.MaxContext)
	case cfg.emb < 1 || cfg.hidden < 1 || cfg.layers < 1 || cfg.batch < 1 || cfg.every < 1:
		return fmt.Errorf("emb = %d, hidden = %d, layers = %d, batch = %d, every = %d: want each ≥ 1",
			cfg.emb, cfg.hidden, cfg.layers, cfg.batch, cfg.every)
	case !(cfg.gain >= 0 && cfg.gain <= math.MaxFloat32):
		return fmt.Errorf("gain = %v, want a number from 0 to %g", cfg.gain, math.MaxFloat32)
	case cfg.norm == "batch" && cfg.batch < 2:
		return fmt.Errorf("batch = %d with BatchNorm, want ≥ 2: a batch of one has no variance", cfg.batch)
	case cfg.gain > 0 && cfg.layers == 1:
		return fmt.Errorf("gain = %v with layers = 1: the gain is that of layers 2 … L, and there are none", cfg.gain)
	case cfg.residual && cfg.layers == 1:
		return errors.New("residual with layers = 1: a network of one layer has no skip")
	case cfg.steps < 0:
		return fmt.Errorf("negative number of steps %d", cfg.steps)
	case cfg.cut < 0 || cfg.n < 0:
		return fmt.Errorf("cut = %d, n = %d: want each ≥ 0", cfg.cut, cfg.n)
	case !(float32(cfg.lr)/10 > 0 && cfg.lr <= math.MaxFloat32): // both schedules end at lr/10 in float32
		return fmt.Errorf("lr = %v, want a positive number up to %g whose tenth is above 0 in float32", cfg.lr, math.MaxFloat32)
	case !(cfg.drop > 0 && cfg.drop <= 1):
		return fmt.Errorf("drop = %v, want a share of the steps in (0, 1]", cfg.drop)
	case !(cfg.trainFrac > 0 && cfg.trainFrac <= 1):
		return fmt.Errorf("train-frac = %v, want a share of the train chunks in (0, 1]", cfg.trainFrac)
	case !(cfg.l2 >= 0 && cfg.l2 <= math.MaxFloat32):
		return fmt.Errorf("l2 = %v, want a number from 0 to %g", cfg.l2, math.MaxFloat32)
	case !(cfg.wd >= 0 && cfg.wd <= math.MaxFloat32):
		return fmt.Errorf("wd = %v, want a number from 0 to %g", cfg.wd, math.MaxFloat32)
	case !(cfg.momentum >= 0 && float32(cfg.momentum) < 1): // SGD's μ is a float32
		return fmt.Errorf("momentum = %v, want 0 ≤ μ < 1 in float32", cfg.momentum)
	case !(cfg.beta2 >= 0 && cfg.beta2 < 1):
		return fmt.Errorf("beta2 = %v, want 0 ≤ β₂ < 1", cfg.beta2)
	case cfg.momentum != 0 && cfg.opt != "sgd":
		return fmt.Errorf("momentum = %v with -opt %s: momentum is sgd's (Adam's β₁ is %v)", cfg.momentum, cfg.opt, optim.AdamBeta1)
	case cfg.beta2 != optim.AdamBeta2 && cfg.opt == "sgd":
		return fmt.Errorf("beta2 = %v with -opt sgd: β₂ is adam's and adamw's", cfg.beta2)
	case cfg.l2 != 0 && cfg.opt == "adamw":
		return fmt.Errorf("l2 = %v with -opt adamw: adamw decays by -wd", cfg.l2)
	case cfg.wd != 0 && cfg.opt != "adamw":
		return fmt.Errorf("wd = %v with -opt %s: decoupled weight decay is adamw's; %s takes -l2", cfg.wd, cfg.opt, cfg.opt)
	case !(cfg.clip >= 0 && cfg.clip <= math.MaxFloat64):
		return fmt.Errorf("clip = %v, want a finite norm ≥ 0 (0: never)", cfg.clip)
	case cfg.warmup < 0 || cfg.warmup > cfg.steps:
		return fmt.Errorf("warmup = %d, want 0 to steps = %d", cfg.warmup, cfg.steps)
	case cfg.drop != dropShare && cfg.sched != "drop":
		return fmt.Errorf("drop = %v with -sched %s: the drop is -sched drop's", cfg.drop, cfg.sched)
	case cfg.warmup != 0 && cfg.sched != "cosine":
		return fmt.Errorf("warmup = %d with -sched %s: warmup is -sched cosine's", cfg.warmup, cfg.sched)
	case cfg.opt != "sgd" && !cfg.lrGiven:
		return fmt.Errorf("-opt %s without -lr: its default, %v, is sgd's, and would blow Adam up", cfg.opt, sgdRate)
	}
	return nil
}

// optimizer returns the optimizer of cfg over params (D8 of tasks/05-deep.md),
// with its name and its regularization as the report gives them: the name
// "momentum 0.9", "Adam, β₂ 0.999" or "AdamW, β₂ 0.999", and "" for SGD without
// momentum, so that phase 4's report and chart stay as they were; and "l2 0.01"
// or, for AdamW, "weight decay 0.01".
func optimizer(cfg config, params []*nn.Param) (opt optim.Optimizer, name, decay string) {
	switch cfg.opt {
	case "adam":
		return optim.NewAdam(params, optim.AdamBeta1, cfg.beta2, cfg.l2), fmt.Sprintf("Adam, β₂ %v", cfg.beta2), fmt.Sprintf("l2 %v", cfg.l2)
	case "adamw":
		return optim.NewAdamW(params, optim.AdamBeta1, cfg.beta2, cfg.wd), fmt.Sprintf("AdamW, β₂ %v", cfg.beta2), fmt.Sprintf("weight decay %v", cfg.wd)
	}
	if cfg.momentum != 0 {
		name = fmt.Sprintf("momentum %v", cfg.momentum)
	}
	return optim.NewSGD(params, float32(cfg.momentum), float32(cfg.l2)), name, fmt.Sprintf("l2 %v", cfg.l2)
}

// schedule returns the schedule of cfg (D9 of tasks/05-deep.md), with what the
// training line says of it after the rate. drop is -lr until step
// round(drop·steps) and -lr/10 from it, ", lr/10 from step 40000", or nothing
// if that step is 0 (which Drop takes as never) or the end; cosine is a warmup
// over -warmup steps and a cosine decay to -lr/10 at the last step,
// ", warmup 500 steps, cosine to lr/10 at step 50000", without the warmup's
// part for -warmup 0.
func schedule(cfg config) (sched optim.Schedule, when string) {
	lr := float32(cfg.lr)
	if cfg.sched == "cosine" {
		when = fmt.Sprintf(", cosine to lr/10 at step %d", cfg.steps)
		if cfg.warmup > 0 {
			when = fmt.Sprintf(", warmup %d steps", cfg.warmup) + when
		}
		return optim.WarmupCosine(lr, lr/10, cfg.warmup, cfg.steps), when
	}
	at := int(math.Round(cfg.drop * float64(cfg.steps)))
	if at > 0 && at < cfg.steps {
		when = fmt.Sprintf(", lr/10 from step %d", at)
	}
	return optim.Drop(lr, at), when
}

// corpus is a cleaned text cut into character ids, with the split of D1.
type corpus struct {
	name  string // the corpus, and its cut if any
	tok   *tokenizer.Char
	ids   []int
	bytes int // the length of the text in UTF-8 bytes
	split dataset.Positions
}

// load reads and cleans the corpus name in dir, keeps its first cut
// characters if cut > 0 (D12), and tokenizes and splits what is left; the
// vocabulary is that of the text kept. A missing file gets a hint to run
// cmd/fetch; a cut longer than the text and a text too short for a val split
// are errors.
func load(dir, name string, cut int) (*corpus, error) {
	text, err := dataset.Load(dir, name)
	if errors.Is(err, fs.ErrNotExist) {
		err = fmt.Errorf("%w (run go run ./cmd/fetch)", err)
	}
	if err != nil {
		return nil, err
	}
	if cut > 0 {
		runes := []rune(text)
		if cut > len(runes) {
			return nil, fmt.Errorf("cut = %d, but %s has %d characters", cut, name, len(runes))
		}
		text = string(runes[:cut])
		name = fmt.Sprintf("%s, its first %d characters", name, cut)
	}
	tok := tokenizer.NewChar(text)
	ids, err := tok.Encode(text)
	if err != nil {
		return nil, err
	}
	split := dataset.ChunkSplit(len(ids), chunk, valFrac, testFrac, splitSeed).From(firstTarget)
	if len(split.Val) == 0 {
		return nil, fmt.Errorf("%s has %d characters, too few for a val split: D1 puts a tenth of its chunks of %d characters there",
			name, len(ids), chunk)
	}
	return &corpus{name: name, tok: tok, ids: ids, bytes: len(text), split: split}, nil
}

// promptIDs returns the ids that a sample continues (D9): the prompt as ids of
// tok, padded in front with the id of "\n" to n ids if it is shorter. It
// returns an error for a character of the prompt outside the vocabulary, or
// for a prompt that needs padding in a vocabulary without "\n".
func promptIDs(tok *tokenizer.Char, prompt string, n int) ([]int, error) {
	ids, err := tok.Encode(prompt)
	if err != nil {
		return nil, fmt.Errorf("prompt %q: %w", prompt, err)
	}
	if len(ids) >= n {
		return ids, nil
	}
	newline, err := tok.Encode("\n")
	if err != nil {
		return nil, fmt.Errorf("prompt %q is shorter than the context of %d, and padding it needs \"\\n\": %w", prompt, n, err)
	}
	return append(slices.Repeat(newline, n-len(ids)), ids...), nil
}

// run trains the model that cfg describes on its corpus and writes the report
// to w, the progress lines as training goes, and a sample at the end; with
// -csv and -svg it also writes the log and its chart to those files. It
// returns an error for an invalid cfg, a schedule that gives a step a rate
// that is 0 in float32 (the first of a long warmup from a tiny -lr), a corpus
// that cannot be loaded or is too short to split, a -train-frac that keeps no
// train chunk, a prompt that the vocabulary cannot encode, or the first failed
// write.
func run(w io.Writer, cfg config) error {
	if err := validate(cfg); err != nil {
		return err
	}
	sched, when := schedule(cfg)
	for s := range cfg.steps {
		if lr := sched(s); !optim.ValidRate(lr) {
			return fmt.Errorf("lr = %v gives step %d the rate %v in float32, want a positive one", cfg.lr, s, lr)
		}
	}
	c, err := load(cfg.data, cfg.corpus, cfg.cut)
	if err != nil {
		return err
	}
	v, s := c.tok.Size(), c.split
	train := dataset.KeepChunks(s.Train, chunk, cfg.trainFrac, splitSeed)
	if len(train) == 0 {
		return fmt.Errorf("train-frac = %v keeps none of the train chunks of %s", cfg.trainFrac, c.name)
	}
	prompt := strings.ReplaceAll(cfg.prompt, `\n`, "\n")
	start, err := promptIDs(c.tok, prompt, cfg.context)
	if err != nil {
		return err
	}
	baseline, alpha := bigram.Baseline(c.ids, train, s.Val, v)
	m := mlp.New(mlp.Config{V: v, Context: cfg.context, Emb: cfg.emb, Hidden: cfg.hidden, Layers: cfg.layers,
		Act: cfg.act, Norm: cfg.norm, Residual: cfg.residual, Gain: cfg.gain}, tensor.NewRNG(cfg.seed))
	opt, name, decay := optimizer(cfg, m.Params())

	out := &printer{w: w}
	out.printf("%s: %d characters in %d bytes, V = %d distinct (ln V = %.4f nats)\n",
		c.name, len(c.ids), c.bytes, v, math.Log(float64(v)))
	out.printf("split by chunks of %d from position %d: train %d, val %d, test %d positions\n",
		chunk, firstTarget, len(s.Train), len(s.Val), len(s.Test))
	if cfg.trainFrac < 1 {
		out.printf("train-frac %v: %d of the %d train positions, in whole chunks\n", cfg.trainFrac, len(train), len(s.Train))
	}
	out.printf("baseline: the counted bigram, alpha = %v: val %.4f\n", alpha, baseline)
	out.printf("model: %s: %d parameters\n", shape(cfg), m.NumParams())
	out.printf("training: %d steps of %d positions (%.2f epochs), lr %v%s", cfg.steps, cfg.batch,
		float64(cfg.steps)*float64(cfg.batch)/float64(len(train)), cfg.lr, when)
	if name != "" {
		name = ", " + name // as the training line and the chart's title name it
	}
	clip := ""
	if cfg.clip > 0 {
		clip = fmt.Sprintf(", clip at norm %v", cfg.clip)
	}
	out.printf("%s, %s%s, seed %d\n", name, decay, clip, cfg.seed)

	digits := len(fmt.Sprint(cfg.steps))
	log := m.Train(c.ids, train, s.Val, opt, mlp.TrainConfig{
		Batch: cfg.batch, Steps: cfg.steps, Every: cfg.every,
		LR: sched, Clip: cfg.clip, Seed: cfg.seed + 1,
		Report: func(p mlp.Point) {
			line := fmt.Sprintf("step %*d  batch %6.4f  train %.4f  val %.4f", digits, p.Step, p.Batch, p.Train, p.Val)
			if cfg.clip > 0 {
				line += fmt.Sprintf("  norm %6.3f  max %6.3f  clipped %d", p.Norm, p.MaxNorm, p.Clipped)
			}
			out.printf("%s\n", line)
		},
	})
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
	if len(train) <= len(s.Val) { // the sample is all of train (D7)
		parts[0].note = fmt.Sprintf(" (all %d positions)", len(train))
	}
	if cfg.test {
		parts = append(parts, part{"test", m.Loss(c.ids, s.Test), ""})
	}
	for _, p := range parts {
		bits := p.nats / math.Ln2
		out.printf("%-5s loss %.4f nats = %.3f bits per character = %.3f bits per byte%s\n",
			p.name, p.nats, bits, bits*float64(len(c.ids))/float64(c.bytes), p.note)
	}
	if last.Diverged() {
		out.printf("\nno sample from a model that diverged\n")
	} else {
		sample, err := c.tok.Decode(m.Sample(tensor.NewRNG(cfg.seed+2), start, cfg.n))
		if err != nil {
			return err
		}
		out.printf("\nsample of %d characters after %q, seed %d:\n%s\n", cfg.n, prompt, cfg.seed+2, sample)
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
		title := fmt.Sprintf("MLP on %s: %s%s, lr %v", c.name, shape(cfg), name, cfg.lr)
		return writeSVG(cfg.svg, title, log)
	}
	return nil
}

// shape describes the model of cfg as the report and the chart's title name
// it: n, d and H; L, the skips, the gain and the norm only where they are not
// phase 4's (one layer, no skip, the activation's own gain, no norm), so that
// phase 4's report stays as it was; and the activation. For example "n = 8,
// d = 16, H = 128, L = 8, residual, LayerNorm, tanh" or "…, L = 8, BatchNorm,
// tanh".
func shape(cfg config) string {
	s := fmt.Sprintf("n = %d, d = %d, H = %d", cfg.context, cfg.emb, cfg.hidden)
	if cfg.layers > 1 {
		s += fmt.Sprintf(", L = %d", cfg.layers)
	}
	if cfg.residual {
		s += ", residual"
	}
	if cfg.gain > 0 {
		s += fmt.Sprintf(", gain %v", cfg.gain)
	}
	switch cfg.norm {
	case "layer":
		s += ", LayerNorm"
	case "batch":
		s += ", BatchNorm"
	}
	return s + ", " + cfg.act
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
