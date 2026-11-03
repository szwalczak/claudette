// Package recipe is what fixes a training run of a language model, the MLP of
// internal/mlp or the GPT of internal/gpt: the corpus and its split, the
// model's shape, the optimizer, the schedule of the rate, the clipping, the
// batch, the steps and the seed (D4 of tasks/05b-studio.md, D10 of
// tasks/07-gpt.md). cmd/mlp and cmd/train read a recipe from their flags and
// cmd/studio from a page, and each loads its corpus with Load and builds its
// run with New, so that the same recipe gives the same log in all of them; Args
// is the command line that runs it, and Run.TrainAndReport the report the two
// commands share (report.go). The split and the baseline are those of D1 and step 1 of
// tasks/04-mlp.md, the optimizers and schedules those of tasks/05-deep.md, and
// bits per byte, in which the programs report a loss, and the token files
// those of tasks/06-bpe.md.
package recipe

import (
	"errors"
	"fmt"
	"io"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"

	"llm/internal/bigram"
	"llm/internal/dataset"
	"llm/internal/gpt"
	"llm/internal/mlp"
	"llm/internal/nn"
	"llm/internal/optim"
	"llm/internal/tensor"
	"llm/internal/tokenizer"
	"llm/internal/trainer"
)

// FirstTarget completes the split of D1 of tasks/04-mlp.md, whose constants
// are dataset's: the text is cut into chunks of dataset.Chunk characters, and
// a tenth of them go to val and a tenth to test, drawn with dataset.SplitSeed,
// which also draws the train chunks that TrainFrac keeps. The positions below
// FirstTarget are nobody's target, so that every model of phases 4 to 7,
// whatever its context, is scored on the same positions.
const FirstTarget = mlp.MaxContext

// The models of a recipe, the values of Recipe.Model.
const (
	MLP = "mlp"
	GPT = "gpt"
)

// Recipe is what fixes a training run: one field per flag of cmd/mlp or
// cmd/train that does, whose JSON key is the flag's name; Model is which of the
// two programs. A field that the choice of model, optimizer or schedule does
// not read is 0: Hidden, Norm, Residual, Gain and Act for a GPT, Vocab, Heads,
// Untied and Dropout for an MLP, Momentum for adam and adamw, Beta2 for sgd, L2
// for adamw, WD for sgd and adam, Drop for cosine and Warmup for drop (Check refuses
// anything else, so that a recipe says only what it does). Context, Emb and
// Layers mean T, d and L for a GPT.
type Recipe struct {
	Corpus    string  `json:"corpus"`     // shakespeare or pan-tadeusz
	Cut       int     `json:"cut"`        // the characters kept from the start of the text; 0: all (D12 of tasks/04-mlp.md)
	TrainFrac float64 `json:"train-frac"` // the share of the train chunks trained on, in (0, 1], drawn whole
	Vocab     int     `json:"vocab"`      // a GPT's: the V of a BPE tokenizer that cmd/tokenize wrote; 0: characters
	Model     string  `json:"model"`      // mlp or gpt
	Context   int     `json:"context"`    // n, 1 to mlp.MaxContext; a GPT's T
	Emb       int     `json:"emb"`        // d
	Layers    int     `json:"layers"`     // L
	Heads     int     `json:"heads"`      // a GPT's h, a divisor of d
	Untied    bool    `json:"untied"`     // a GPT's: the head has a table of its own (D5 of tasks/07-gpt.md)
	Dropout   float64 `json:"dropout"`    // a GPT's p, in [0, 1) in float32 (D11 of tasks/07-gpt.md)
	Hidden    int     `json:"hidden"`     // H
	Norm      string  `json:"norm"`       // none, layer or batch
	Residual  bool    `json:"residual"`   // the skips of derivation 7 of tasks/05-deep.md; needs L ≥ 2
	Gain      float64 `json:"gain"`       // the g of W₂ … W_L; 0: the activation's own; needs L ≥ 2 if above 0
	Act       string  `json:"act"`        // tanh or gelu
	Opt       string  `json:"opt"`        // sgd, adam or adamw
	LR        float64 `json:"lr"`         // η, the peak of the schedule
	Momentum  float64 `json:"momentum"`   // sgd's μ, in [0, 1)
	Beta2     float64 `json:"beta2"`      // adam's and adamw's β₂, in [0, 1); their β₁ is optim.AdamBeta1
	L2        float64 `json:"l2"`         // sgd's and adam's λ, on the weights and embeddings
	WD        float64 `json:"wd"`         // adamw's decoupled λ, on the weights and embeddings
	Sched     string  `json:"sched"`      // drop or cosine
	Drop      float64 `json:"drop"`       // drop's share of the steps at η before η/10, in (0, 1]
	Warmup    int     `json:"warmup"`     // cosine's steps of warmup, 0 to Steps
	Clip      float64 `json:"clip"`       // the global norm of the gradient's clipping; 0: never
	Batch     int     `json:"batch"`      // B
	Steps     int     `json:"steps"`      // the steps of training
	Every     int     `json:"every"`      // the steps between two points of the log
	Seed      uint64  `json:"seed"`       // draws the initialization and a GPT's masks, Seed + 1 the batches and a report's sample Seed + 2
}

// Phase4 returns phase 4's main model (D6 of tasks/04-mlp.md), which is
// cmd/mlp's defaults: n = 8, d = 16, H = 256, one tanh layer, SGD at 0.3 for
// 50,000 steps of 64 positions, dropping to 0.03 after 80% of them, a point
// every 2,500 steps.
func Phase4() Recipe {
	return Recipe{Corpus: "shakespeare", TrainFrac: 1, Model: MLP, Context: 8, Emb: 16, Layers: 1, Hidden: 256, Norm: "none", Act: "tanh",
		Opt: "sgd", LR: 0.3, Sched: "drop", Drop: 0.8, Batch: 64, Steps: 50000, Every: 2500, Seed: 1}
}

// Phase5 returns phase 5's recipe (step 10 of tasks/05-deep.md), the command
// in CLAUDE.md: eight layers of 128 GELU units with LayerNorm and residual
// connections, AdamW at 3·10⁻³ with a decay of 0.01, a warmup of 500 steps
// and a cosine to η/10, and the gradient clipped at norm 2.
func Phase5() Recipe {
	r := Phase4()
	r.Layers, r.Hidden, r.Norm, r.Residual, r.Act = 8, 128, "layer", true, "gelu"
	r.Opt, r.LR, r.Beta2, r.WD = "adamw", 3e-3, optim.AdamBeta2, 0.01
	r.Sched, r.Drop, r.Warmup, r.Clip = "cosine", 0, 500, 2
	return r
}

// Phase7 returns the last row of D12 of tasks/07-gpt.md, which is cmd/train's
// defaults: a GPT of T = 64, d = 128, h = 4 and L = 4 on Shakespeare's tokens at
// V = 1024 with dropout 0.1, AdamW at 3·10⁻³ with a decay of 0.01, a warmup of 400
// steps and a cosine to η/10, the gradient clipped at norm 2, 4000 steps of 32
// windows and a point every 500.
func Phase7() Recipe {
	return Recipe{Corpus: "shakespeare", TrainFrac: 1, Vocab: 1024, Model: GPT, Context: 64, Emb: 128, Layers: 4, Heads: 4, Dropout: 0.1,
		Opt: "adamw", LR: 3e-3, Beta2: optim.AdamBeta2, WD: 0.01, Sched: "cosine", Warmup: 400, Clip: 2,
		Batch: 32, Steps: 4000, Every: 500, Seed: 1}
}

// Phase7Sweep returns the first row of D12 of tasks/07-gpt.md, the model of the
// sweeps of steps 6 and 7, and the GPT the studio starts from, where the last row's
// steps are too long to watch: Phase7 at d = 64 on Shakespeare's characters, without
// dropout, for 3000 steps with a warmup of 300.
func Phase7Sweep() Recipe {
	r := Phase7()
	r.Vocab, r.Emb, r.Dropout, r.Warmup, r.Steps = 0, 64, 0, 300, 3000
	return r
}

// config returns the shape of r's MLP over a vocabulary of v ids.
func (r Recipe) config(v int) mlp.Config {
	return mlp.Config{V: v, Context: r.Context, Emb: r.Emb, Hidden: r.Hidden, Layers: r.Layers,
		Act: r.Act, Norm: r.Norm, Residual: r.Residual, Gain: r.Gain}
}

// gptConfig returns the shape of r's GPT over a vocabulary of v ids, at the
// model's own init (D6 of tasks/07-gpt.md).
func (r Recipe) gptConfig(v int) gpt.Config {
	return gpt.Config{V: v, T: r.Context, D: r.Emb, Heads: r.Heads, L: r.Layers, Untied: r.Untied, Dropout: float32(r.Dropout)}
}

// Pad returns the length a prompt is padded to (D10 of tasks/07-gpt.md): the
// context of an MLP, whose Sample and Losses read that many ids, and 1 for a GPT,
// which needs no padding but one id to start from.
func (r Recipe) Pad() int {
	if r.Model == GPT {
		return 1
	}
	return r.Context
}

// checkModel returns an error unless r's model is one that New can build: an
// unknown model; a shape that mlp.Config.Check or gpt.Config.Check refuses (D5);
// a field that the model does not read and is not 0; a Vocab that is not 0 or the
// 256 bytes and more, which is what cmd/tokenize writes; and a Cut on tokens,
// since a Cut counts characters.
func (r Recipe) checkModel() error {
	// The vocabulary is the corpus's, which has at least one id once Load has
	// split it, so any V ≥ 1 checks the rest of the shape.
	switch r.Model {
	case MLP:
		switch {
		case r.Vocab != 0:
			return fmt.Errorf("vocab = %d with model mlp: tokens are a GPT's", r.Vocab)
		case r.Heads != 0:
			return fmt.Errorf("heads = %d with model mlp: heads are a GPT's", r.Heads)
		case r.Untied:
			return errors.New("untied = true with model mlp: the head's table is a GPT's")
		case r.Dropout != 0:
			return fmt.Errorf("dropout = %v with model mlp: dropout is a GPT's", r.Dropout)
		}
		return r.config(1).Check()
	case GPT:
		switch {
		case r.Hidden != 0:
			return fmt.Errorf("hidden = %d with model gpt: H is an MLP's", r.Hidden)
		case r.Norm != "":
			return fmt.Errorf("norm = %q with model gpt: a GPT's norm is fixed", r.Norm)
		case r.Residual:
			return errors.New("residual = true with model gpt: a GPT's skips are fixed")
		case r.Gain != 0:
			return fmt.Errorf("gain = %v with model gpt: the gain is an MLP's", r.Gain)
		case r.Act != "":
			return fmt.Errorf("act = %q with model gpt: a GPT's activation is fixed", r.Act)
		case r.Vocab != 0 && r.Vocab < 256:
			return fmt.Errorf("vocab = %d, want 0 for characters, or at least the 256 bytes", r.Vocab)
		case r.Vocab != 0 && r.Cut != 0:
			return fmt.Errorf("cut = %d with vocab = %d: a cut counts characters", r.Cut, r.Vocab)
		}
		return r.gptConfig(1).Check()
	}
	return fmt.Errorf("unknown model %q: want mlp or gpt", r.Model)
}

// Check returns an error unless r is a recipe that New can build and
// trainer.Run can run, naming the first field that fails as the flags do: what
// checkModel refuses; an unknown optimizer or schedule; a batch or every below
// 1, a BatchNorm on batches of one, a gain or skips with one layer, negative
// steps or cut, a train fraction outside (0, 1], a rate
// whose tenth (where both schedules end) is not a positive float32, a clip
// that is not a finite norm ≥ 0; a setting of the optimizer or the schedule
// out of its range if it is read, and not 0 if it is not; and a schedule that
// gives some step a rate that is 0 in float32, such as the first of a long
// warmup from a tiny rate.
func (r Recipe) Check() error {
	if err := r.checkModel(); err != nil {
		return err
	}
	switch {
	case r.Opt != "sgd" && r.Opt != "adam" && r.Opt != "adamw":
		return fmt.Errorf("unknown optimizer %q: want sgd, adam or adamw", r.Opt)
	case r.Sched != "drop" && r.Sched != "cosine":
		return fmt.Errorf("unknown schedule %q: want drop or cosine", r.Sched)
	case r.Batch < 1:
		return fmt.Errorf("batch = %d, want ≥ 1", r.Batch)
	case r.Every < 1:
		return fmt.Errorf("every = %d, want ≥ 1", r.Every)
	case r.Norm == "batch" && r.Batch < 2:
		return fmt.Errorf("batch = %d with BatchNorm, want ≥ 2: a batch of one has no variance", r.Batch)
	case r.Gain > 0 && r.Layers == 1:
		return fmt.Errorf("gain = %v with layers = 1: the gain is that of layers 2 … L, and there are none", r.Gain)
	case r.Residual && r.Layers == 1:
		return errors.New("residual with layers = 1: a network of one layer has no skip")
	case r.Steps < 0:
		return fmt.Errorf("negative number of steps %d", r.Steps)
	case r.Cut < 0:
		return fmt.Errorf("cut = %d, want ≥ 0", r.Cut)
	case !(r.TrainFrac > 0 && r.TrainFrac <= 1):
		return fmt.Errorf("train-frac = %v, want a share of the train chunks in (0, 1]", r.TrainFrac)
	case !(float32(r.LR)/10 > 0 && r.LR <= math.MaxFloat32): // both schedules end at lr/10 in float32
		return fmt.Errorf("lr = %v, want a positive number up to %g whose tenth is above 0 in float32", r.LR, math.MaxFloat32)
	case !(r.Clip >= 0 && r.Clip <= math.MaxFloat64):
		return fmt.Errorf("clip = %v, want a finite norm ≥ 0 (0: never)", r.Clip)

	// The optimizer's settings: in range where it reads them, 0 where not.
	case r.Opt == "sgd" && !(r.Momentum >= 0 && float32(r.Momentum) < 1): // SGD's μ is a float32
		return fmt.Errorf("momentum = %v, want 0 ≤ μ < 1 in float32", r.Momentum)
	case r.Opt != "sgd" && r.Momentum != 0:
		return fmt.Errorf("momentum = %v with -opt %s: momentum is sgd's (Adam's β₁ is %v)", r.Momentum, r.Opt, optim.AdamBeta1)
	case r.Opt != "sgd" && !(r.Beta2 >= 0 && r.Beta2 < 1):
		return fmt.Errorf("beta2 = %v, want 0 ≤ β₂ < 1", r.Beta2)
	case r.Opt == "sgd" && r.Beta2 != 0:
		return fmt.Errorf("beta2 = %v with -opt sgd: β₂ is adam's and adamw's", r.Beta2)
	case r.Opt != "adamw" && !(r.L2 >= 0 && r.L2 <= math.MaxFloat32):
		return fmt.Errorf("l2 = %v, want a number from 0 to %g", r.L2, math.MaxFloat32)
	case r.Opt == "adamw" && r.L2 != 0:
		return fmt.Errorf("l2 = %v with -opt adamw: adamw decays by -wd", r.L2)
	case r.Opt == "adamw" && !(r.WD >= 0 && r.WD <= math.MaxFloat32):
		return fmt.Errorf("wd = %v, want a number from 0 to %g", r.WD, math.MaxFloat32)
	case r.Opt != "adamw" && r.WD != 0:
		return fmt.Errorf("wd = %v with -opt %s: decoupled weight decay is adamw's; %s takes -l2", r.WD, r.Opt, r.Opt)

	// The schedule's, the same way.
	case r.Sched == "drop" && !(r.Drop > 0 && r.Drop <= 1):
		return fmt.Errorf("drop = %v, want a share of the steps in (0, 1]", r.Drop)
	case r.Sched != "drop" && r.Drop != 0:
		return fmt.Errorf("drop = %v with -sched %s: the drop is -sched drop's", r.Drop, r.Sched)
	case r.Sched == "cosine" && (r.Warmup < 0 || r.Warmup > r.Steps):
		return fmt.Errorf("warmup = %d, want 0 to steps = %d", r.Warmup, r.Steps)
	case r.Sched != "cosine" && r.Warmup != 0:
		return fmt.Errorf("warmup = %d with -sched %s: warmup is -sched cosine's", r.Warmup, r.Sched)
	}
	sched, _ := r.schedule()
	for s := range r.Steps {
		if lr := sched(s); !optim.ValidRate(lr) {
			return fmt.Errorf("lr = %v gives step %d the rate %v in float32, want a positive one", r.LR, s, lr)
		}
	}
	return nil
}

// Args returns the flags that run r, a recipe that passes Check, on the program
// of its model: cmd/mlp or cmd/train. They leave out -data and the flags of the
// sample and the files, which no recipe has. It lists only the flags whose value
// is not the program's default, in the order of the command in CLAUDE.md, so
// that Phase4().Args() and Phase7().Args() are empty and Phase5().Args() is that
// command; -lr is always there for adam and adamw on cmd/mlp, which runs them only
// with it. A float is written in the fewest digits that read back as the same
// float64, a bool flag without a value.
func (r Recipe) Args() []string {
	d, lr := Phase7(), g(Phase7().LR)
	if r.Model == MLP { // cmd/mlp's defaults, as the recipe of r's choices has them
		d, lr = Phase4(), g(Phase4().LR)
		if r.Opt != "sgd" {
			d.Beta2 = optim.AdamBeta2
			lr = "" // which no rate is written as
		}
		if r.Sched != "drop" {
			d.Drop = 0
		}
	}
	itoa := strconv.Itoa
	var args []string
	for _, f := range []struct{ name, value, def string }{
		{"corpus", r.Corpus, d.Corpus},
		{"cut", itoa(r.Cut), itoa(d.Cut)},
		{"train-frac", g(r.TrainFrac), g(d.TrainFrac)},
		{"vocab", itoa(r.Vocab), itoa(d.Vocab)},
		{"context", itoa(r.Context), itoa(d.Context)},
		{"emb", itoa(r.Emb), itoa(d.Emb)},
		{"layers", itoa(r.Layers), itoa(d.Layers)},
		{"heads", itoa(r.Heads), itoa(d.Heads)},
		{"untied", strconv.FormatBool(r.Untied), strconv.FormatBool(d.Untied)},
		{"dropout", g(r.Dropout), g(d.Dropout)},
		{"hidden", itoa(r.Hidden), itoa(d.Hidden)},
		{"norm", r.Norm, d.Norm},
		{"residual", strconv.FormatBool(r.Residual), strconv.FormatBool(d.Residual)},
		{"gain", g(r.Gain), g(d.Gain)},
		{"act", r.Act, d.Act},
		{"opt", r.Opt, d.Opt},
		{"lr", g(r.LR), lr},
		{"momentum", g(r.Momentum), g(d.Momentum)},
		{"beta2", g(r.Beta2), g(d.Beta2)},
		{"l2", g(r.L2), g(d.L2)},
		{"wd", g(r.WD), g(d.WD)},
		{"sched", r.Sched, d.Sched},
		{"drop", g(r.Drop), g(d.Drop)},
		{"warmup", itoa(r.Warmup), itoa(d.Warmup)},
		{"clip", g(r.Clip), g(d.Clip)},
		{"batch", itoa(r.Batch), itoa(d.Batch)},
		{"steps", itoa(r.Steps), itoa(d.Steps)},
		{"every", itoa(r.Every), itoa(d.Every)},
		{"seed", strconv.FormatUint(r.Seed, 10), strconv.FormatUint(d.Seed, 10)},
	} {
		switch {
		case f.value == f.def:
		case f.name == "residual", f.name == "untied": // true, since the default is false
			args = append(args, "-"+f.name)
		default:
			args = append(args, "-"+f.name, f.value)
		}
	}
	return args
}

// g writes x in the fewest digits that read back as x, as fmt's %v does.
func g(x float64) string { return strconv.FormatFloat(x, 'g', -1, 64) }

// Shape describes r's model as a report and its chart's title name it. An MLP:
// n, d and H; L, the skips, the gain and the norm only where they are not
// phase 4's (one layer, no skip, the activation's own gain, no norm), so that
// phase 4's report stays as it was; and the activation. For example "n = 8,
// d = 16, H = 128, L = 8, residual, LayerNorm, gelu" or "…, L = 8, BatchNorm,
// tanh". A GPT: T, d, h and L, V on tokens, "untied" for an untied head and the
// dropout if any, as "T = 64, d = 128, h = 4, L = 4, V = 1024, untied, dropout 0.2".
func (r Recipe) Shape() string {
	if r.Model == GPT {
		s := fmt.Sprintf("T = %d, d = %d, h = %d, L = %d", r.Context, r.Emb, r.Heads, r.Layers)
		if r.Vocab > 0 {
			s += fmt.Sprintf(", V = %d", r.Vocab)
		}
		if r.Untied {
			s += ", untied"
		}
		if r.Dropout > 0 {
			s += fmt.Sprintf(", dropout %v", r.Dropout)
		}
		return s
	}
	s := fmt.Sprintf("n = %d, d = %d, H = %d", r.Context, r.Emb, r.Hidden)
	if r.Layers > 1 {
		s += fmt.Sprintf(", L = %d", r.Layers)
	}
	if r.Residual {
		s += ", residual"
	}
	if r.Gain > 0 {
		s += fmt.Sprintf(", gain %v", r.Gain)
	}
	switch r.Norm {
	case "layer":
		s += ", LayerNorm"
	case "batch":
		s += ", BatchNorm"
	}
	return s + ", " + r.Act
}

// optimizer returns r's optimizer over params (D8 of tasks/05-deep.md), with
// its name and its regularization as a report gives them: the name
// "momentum 0.9", "Adam, β₂ 0.999" or "AdamW, β₂ 0.999", and "" for SGD
// without momentum, so that phase 4's report and chart stay as they were;
// and "l2 0.01" or, for AdamW, "weight decay 0.01".
func (r Recipe) optimizer(params []*nn.Param) (opt optim.Optimizer, name, decay string) {
	switch r.Opt {
	case "adam":
		return optim.NewAdam(params, optim.AdamBeta1, r.Beta2, r.L2), fmt.Sprintf("Adam, β₂ %v", r.Beta2), fmt.Sprintf("l2 %v", r.L2)
	case "adamw":
		return optim.NewAdamW(params, optim.AdamBeta1, r.Beta2, r.WD), fmt.Sprintf("AdamW, β₂ %v", r.Beta2), fmt.Sprintf("weight decay %v", r.WD)
	}
	if r.Momentum != 0 {
		name = fmt.Sprintf("momentum %v", r.Momentum)
	}
	return optim.NewSGD(params, float32(r.Momentum), float32(r.L2)), name, fmt.Sprintf("l2 %v", r.L2)
}

// schedule returns r's schedule (D9 of tasks/05-deep.md), with what a report's
// training line says of it after the rate. drop is LR until step
// round(Drop·Steps) and LR/10 from it, ", lr/10 from step 40000", or nothing
// if that step is 0 (which Drop takes as never) or the end; cosine is a
// warmup over Warmup steps and a cosine decay to LR/10 at the last step,
// ", warmup 500 steps, cosine to lr/10 at step 50000", without the warmup's
// part for Warmup 0.
func (r Recipe) schedule() (sched optim.Schedule, when string) {
	lr := float32(r.LR)
	if r.Sched == "cosine" {
		when = fmt.Sprintf(", cosine to lr/10 at step %d", r.Steps)
		if r.Warmup > 0 {
			when = fmt.Sprintf(", warmup %d steps", r.Warmup) + when
		}
		return optim.WarmupCosine(lr, lr/10, r.Warmup, r.Steps), when
	}
	at := int(math.Round(r.Drop * float64(r.Steps)))
	if at > 0 && at < r.Steps {
		when = fmt.Sprintf(", lr/10 from step %d", at)
	}
	return optim.Drop(lr, at), when
}

// Corpus is a recipe's text, cleaned, cut and split: its ids, characters or
// tokens, with the split of D1 of tasks/04-mlp.md and the train positions that
// the recipe's TrainFrac keeps.
type Corpus struct {
	Name  string // the corpus, and its cut if any: "shakespeare, its first 10003 characters"
	Unit  string // what an id is: "character" or "token"
	Tok   tokenizer.Tokenizer
	IDs   []int
	Bytes int               // the length of the text in UTF-8 bytes
	Split dataset.Positions // train, val and test, from FirstTarget
	Train []int             // the positions of Split.Train in the chunks that TrainFrac keeps (step 10 of tasks/04-mlp.md)
}

// Load reads r's corpus from dir, the text of readText or at r.Vocab > 0 the
// tokens of readTokens, on the same chunks either way. Train is the whole train
// chunks that r.TrainFrac keeps, drawn with the split's seed. It reads only
// r.Corpus, r.Cut, r.Vocab, r.TrainFrac, and for a GPT r.Context, which must pass
// Check. A missing file gets a hint to run cmd/fetch or cmd/tokenize; a text too
// short for a val split, a train fraction that keeps no train chunk and a GPT
// with no window inside the train chunks are errors, and so is what the readers
// refuse.
func Load(dir string, r Recipe) (*Corpus, error) {
	read := readText
	if r.Vocab > 0 {
		read = readTokens
	}
	c, err := read(dir, r)
	if err != nil {
		return nil, err
	}
	if len(c.Split.Val) == 0 {
		return nil, fmt.Errorf("%s has %d %ss, too few for a val split: D1 puts a tenth of its chunks of %d characters there",
			c.Name, len(c.IDs), c.Unit, dataset.Chunk)
	}
	if len(c.Train) == 0 {
		return nil, fmt.Errorf("train-frac = %v keeps none of the train chunks of %s", r.TrainFrac, c.Name)
	}
	if r.Model == GPT && len(gpt.Windows(c.Train, r.Context)) == 0 {
		return nil, fmt.Errorf("context = %d: no window of that length lies inside the train chunks of %s", r.Context, c.Name)
	}
	return c, nil
}

// readText returns r's corpus as characters: the text cleaned, cut to its first
// r.Cut characters if r.Cut > 0 (D12 of tasks/04-mlp.md), tokenized and split. The
// vocabulary is that of the text kept. A cut longer than the text is an error.
func readText(dir string, r Recipe) (*Corpus, error) {
	name := r.Corpus
	text, err := dataset.Load(dir, name)
	if err != nil {
		return nil, err
	}
	if r.Cut > 0 {
		runes := []rune(text)
		if r.Cut > len(runes) {
			return nil, fmt.Errorf("cut = %d, but %s has %d characters", r.Cut, name, len(runes))
		}
		text = string(runes[:r.Cut])
		name = fmt.Sprintf("%s, its first %d characters", name, r.Cut)
	}
	tok := tokenizer.NewChar(text)
	ids, err := tok.Encode(text)
	if err != nil {
		return nil, err
	}
	split := dataset.ChunkSplit(len(ids), dataset.Chunk, dataset.ValFrac, dataset.TestFrac, dataset.SplitSeed).From(FirstTarget)
	train := dataset.KeepChunks(split.Train, dataset.Chunk, r.TrainFrac, dataset.SplitSeed)
	return &Corpus{Name: name, Unit: "character", Tok: tok, IDs: ids, Bytes: len(text), Split: split, Train: train}, nil
}

// readTokens returns r's corpus as tokens (D10 of tasks/07-gpt.md), from the
// files of cmd/tokenize in dir/tokens: the tokenizer <corpus>-<V>.bpe and the
// tokens <corpus>-<V>.<corpus>.tok, split by their segments. Segment c is the
// tokens of chunk c, so each part holds the bytes of the same chunks as on
// characters, and so does Train. An unknown corpus is an error, as dataset.Load's
// is, since r.Corpus goes into a path and the command of a hint; a missing file, a
// token file of another tokenizer and files of another V than r.Vocab are errors
// that name the command which writes them.
func readTokens(dir string, r Recipe) (*Corpus, error) {
	if !slices.Contains(dataset.Corpora(), r.Corpus) {
		return nil, fmt.Errorf("unknown corpus %q: want one of %v", r.Corpus, dataset.Corpora())
	}
	base := fmt.Sprintf("%s-%d", r.Corpus, r.Vocab)
	path := filepath.Join(dir, "tokens", base)
	command := fmt.Sprintf("go run ./cmd/tokenize -corpus %s -vocab %d -out data/tokens", r.Corpus, r.Vocab)
	tok, err := readFile(path+".bpe", command, tokenizer.ReadBPE)
	if err != nil {
		return nil, err
	}
	toks, err := readFile(path+"."+r.Corpus+".tok", command, dataset.ReadTokens)
	if err != nil {
		return nil, err
	}
	if hash := tokenizer.Hash(tok); toks.Tokenizer != hash {
		return nil, fmt.Errorf("the tokens of %s were made by the tokenizer %x, not by %x, which %s.bpe holds (run %s)",
			base, toks.Tokenizer, hash, base, command)
	}
	if toks.V != r.Vocab || tok.Size() != r.Vocab {
		return nil, fmt.Errorf("the files of %s have V = %d and %d, want vocab = %d (run %s)", base, tok.Size(), toks.V, r.Vocab, command)
	}
	text, err := tok.Decode(toks.IDs)
	if err != nil {
		return nil, err
	}
	split := dataset.SegmentSplit(toks.Starts, len(toks.IDs), dataset.ValFrac, dataset.TestFrac, dataset.SplitSeed).From(FirstTarget)
	train := dataset.KeepSegments(split.Train, toks.Starts, r.TrainFrac, dataset.SplitSeed)
	return &Corpus{Name: r.Corpus, Unit: "token", Tok: tok, IDs: toks.IDs, Bytes: len(text), Split: split, Train: train}, nil
}

// readFile reads the file path with parse. A missing file gets a hint to run
// command, and an error of parse names the file.
func readFile[T any](path, command string, parse func(io.Reader) (T, error)) (T, error) {
	var none T
	f, err := os.Open(path)
	if errors.Is(err, fs.ErrNotExist) {
		return none, fmt.Errorf("%w (run %s)", err, command)
	}
	if err != nil {
		return none, err
	}
	defer f.Close()
	v, err := parse(f)
	if err != nil {
		return none, fmt.Errorf("%s: %w", path, err)
	}
	return v, nil
}

// Prompt returns the ids that a sample continues (D9 of tasks/04-mlp.md):
// text as ids of c's vocabulary, padded in front with the id of "\n" to n
// ids if it is shorter. It returns an error for a character of text outside
// the vocabulary, or for a text that needs padding in a vocabulary without
// "\n".
func (c *Corpus) Prompt(text string, n int) ([]int, error) {
	ids, err := c.Tok.Encode(text)
	if err != nil {
		return nil, fmt.Errorf("prompt %q: %w", text, err)
	}
	if len(ids) >= n {
		return ids, nil
	}
	newline, err := c.Tok.Encode("\n")
	if err != nil {
		return nil, fmt.Errorf("prompt %q is shorter than the context of %d, and padding it needs \"\\n\": %w", text, n, err)
	}
	return append(slices.Repeat(newline, n-len(ids)), ids...), nil
}

// Baseline returns the val loss of the counted bigram on c's train positions
// at the α that suits val best, and that α (bigram.Baseline): the line that
// the model has to beat.
func (c *Corpus) Baseline() (val, alpha float64) {
	return bigram.Baseline(c.IDs, c.Train, c.Split.Val, c.Tok.Size())
}

// BitsPerNat returns what a mean loss of 1 nat at the positions pos of c's ids
// is in bits per byte of text, so that a report multiplies a loss in nats by
// it (tokenizer.BitsPerByte, derivation 6 of tasks/06-bpe.md). It counts the
// bytes of those positions, so each set of positions has its own: the poem's
// val has 1.07789 bytes per character, and the whole poem 1.07975 (D16).
//
// Panics if pos is outside c's ids.
func (c *Corpus) BitsPerNat(pos []int) float64 {
	bits, err := tokenizer.BitsPerByte(c.Tok, c.IDs, pos, 1)
	if err != nil {
		panic("recipe: BitsPerNat: " + err.Error()) // it cannot be: c's ids are of c's vocabulary
	}
	return bits
}

// Model is what a program does with a model of either kind (D10 of
// tasks/07-gpt.md): mlp.Model and gpt.Model both are one.
type Model interface {
	trainer.Model
	NumParams() int
	Losses(ids, pos []int) []float64
	Sample(rng *tensor.RNG, prompt []int, n int) []int
}

// Run is a recipe built: a fresh model, its optimizer, and the settings of
// its training, with what a report says of them.
type Run struct {
	Recipe Recipe
	Model  Model
	Opt    optim.Optimizer
	Train  []int          // what trainer.Run draws batches from: the corpus's Train for an MLP, the ends of the windows inside it for a GPT
	TC     trainer.Config // the recipe's Batch, Steps, Every, schedule, Clip, and Seed + 1; for a GPT a train column in runs (D9 of tasks/07-gpt.md); the hooks are the caller's
	Name   string         // the optimizer, "" for SGD without momentum (optimizer)
	Decay  string         // its regularization, "l2 0" or "weight decay 0.01"
	When   string         // the schedule after the rate, ", lr/10 from step 40000" (schedule)
}

// New builds r on c, which is Load's corpus of r: the model of r's shape over
// c's vocabulary, initialized from r.Seed (D5 of tasks/04-mlp.md, D3 of
// tasks/05-deep.md, D6 of tasks/07-gpt.md), its optimizer, and the training
// settings. The same r and c give the same model and, trained on c with TC, the
// same log. Panics unless r passes Check.
func New(r Recipe, c *Corpus) *Run {
	if err := r.Check(); err != nil {
		panic("recipe: New: " + err.Error())
	}
	sched, when := r.schedule()
	tc := trainer.Config{Batch: r.Batch, Steps: r.Steps, Every: r.Every, LR: sched, Clip: r.Clip, Seed: r.Seed + 1}
	rng, train := tensor.NewRNG(r.Seed), c.Train
	var m Model
	if r.Model == GPT {
		shape := r.gptConfig(c.Tok.Size())
		m, train = gpt.New(shape, rng), gpt.Windows(c.Train, r.Context)
		tc.TrainSample = gpt.Runs(train, shape.LogStride(), len(c.Split.Val), tc.Seed)
	} else {
		m = mlp.New(r.config(c.Tok.Size()), rng)
	}
	opt, name, decay := r.optimizer(m.Params())
	return &Run{Recipe: r, Model: m, Opt: opt, Train: train, TC: tc, Name: name, Decay: decay, When: when}
}
