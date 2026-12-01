package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"runtime/pprof"
	"slices"
	"strings"
	"testing"
	"time"

	"tolk/internal/cli"
	"tolk/internal/dataset"
	"tolk/internal/fetch"
	"tolk/internal/gpt"
	"tolk/internal/recipe"
	"tolk/internal/studio"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
	"tolk/internal/tokenizer/tokentest"
	"tolk/internal/trainer"
)

// abText is 4,000 lines "ąb", 12,000 characters in 16,000 bytes; V = 3. Its 12
// chunks of 1,000 put one in val, one in test and ten in train, as cmd/mlp's tests
// have it.
var abText = strings.Repeat("ąb\n", 4000)

// tokensV is the V of the tokenizer of the tests on tokens: the 256 bytes and 2
// merges.
const tokensV = 258

// smallConfig is a small GPT on the characters of the corpus in dir, trained for 6
// steps, and a sample of 20 characters after the default prompt.
func smallConfig(dir string) config {
	r := recipe.Phase7()
	r.Vocab, r.Context, r.Emb, r.Heads, r.Layers = 0, 8, 8, 2, 1
	r.Batch, r.Steps, r.Warmup, r.Every = 4, 6, 2, 3
	return config{data: dir, recipe: r, n: 20, prompt: `\n`}
}

func output(t *testing.T, cfg config) string {
	t.Helper()
	var b strings.Builder
	if err := run(&b, cfg); err != nil {
		t.Fatalf("run(%+v): %v", cfg, err)
	}
	return b.String()
}

// TestRun: the report of a small GPT, on characters and on tokens, and with
// RMSNorm, with SwiGLU and with RoPE, ends as a report should: val at the
// stride of 1, which is LossAt of the model trained as recipe.New trains it,
// and the model's sample after the prompt, with the seed + 2. Its model line
// names RMSNorm where the model has it, with its parameters: 3·d fewer at
// L = 1, (V + T)·d + 2d + 12d² + 13d = 976 on characters less 24. SwiGLU's MLP
// at d = 8 has h = 16 units, 9·32 + 17·8 = 424 numbers in the place of GELU's
// 9·32 + 33·8 = 552. RoPE has no table of T·d = 64. The same flags give the
// same output to the byte, and another seed another.
func TestRun(t *testing.T) {
	dir := testutil.CorpusDir(t, abText)
	tokentest.Files(t, dir, abText, tokensV)
	for _, tt := range []struct {
		name  string
		vocab int
		norm  string
		act   string
		pos   string
		unit  string
		first string // the report's first line
		model string // its model line
	}{
		{"characters", 0, "", "", "", "character", "shakespeare: 12000 characters in 16000 bytes, V = 3 distinct (ln V = 1.0986 nats)\n",
			"model: T = 8, d = 8, h = 2, L = 1, dropout 0.1: 976 parameters\n"},
		{"tokens", tokensV, "", "", "", "token", "shakespeare: ", "model: T = 8, d = 8, h = 2, L = 1, V = 258, dropout 0.1: 3016 parameters\n"},
		{"RMSNorm", 0, "rms", "", "", "character", "shakespeare: 12000 characters in 16000 bytes, V = 3 distinct (ln V = 1.0986 nats)\n",
			"model: T = 8, d = 8, h = 2, L = 1, dropout 0.1, RMSNorm: 952 parameters\n"},
		{"SwiGLU", 0, "", "swiglu", "", "character", "shakespeare: 12000 characters in 16000 bytes, V = 3 distinct (ln V = 1.0986 nats)\n",
			"model: T = 8, d = 8, h = 2, L = 1, dropout 0.1, SwiGLU: 848 parameters\n"},
		{"RoPE", 0, "", "", "rope", "character", "shakespeare: 12000 characters in 16000 bytes, V = 3 distinct (ln V = 1.0986 nats)\n",
			"model: T = 8, d = 8, h = 2, L = 1, dropout 0.1, RoPE: 912 parameters\n"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			cfg := smallConfig(dir)
			cfg.recipe.Vocab, cfg.recipe.Norm, cfg.recipe.Act, cfg.recipe.Pos = tt.vocab, tt.norm, tt.act, tt.pos
			out := output(t, cfg)
			if !strings.HasPrefix(out, tt.first) {
				t.Errorf("the report starts\n%.200s\nwant %q", out, tt.first)
			}
			c, err := recipe.Load(dir, cfg.recipe)
			if err != nil {
				t.Fatal(err)
			}
			x := recipe.New(cfg.recipe, c)
			log := trainer.Run(x.Model, c.IDs, x.Train, c.Split.Val.List(), x.Opt, x.TC)
			val := x.Model.(*gpt.Model).LossAt(c.IDs, c.Split.Val.List(), 1)
			start, err := c.Prompt("\n", 1)
			if err != nil {
				t.Fatal(err)
			}
			sample, err := c.Tok.Decode(dataset.Ints(x.Model.Sample(tensor.NewRNG(3), start, 20, nil)))
			if err != nil {
				t.Fatal(err)
			}
			last := log[len(log)-1]
			for _, want := range []string{
				tt.model,
				fmt.Sprintf("step 6  batch %6.4f  train %.4f  val %.4f", last.Batch, last.Train, last.Val),
				fmt.Sprintf("val   loss %.4f nats", last.Val),
				fmt.Sprintf(" bits per byte (S = 4)\nval   loss %.4f nats = %.3f bits per %s = %.3f bits per byte (S = 1)\n",
					val, val/math.Ln2, tt.unit, val*c.BitsPerNat(c.Split.Val.List())),
			} {
				if !strings.Contains(out, want) {
					t.Errorf("no %q in\n%s", want, out)
				}
			}
			if want := fmt.Sprintf("\nsample of 20 %ss after %q, seed 3:\n%s\n", tt.unit, "\n", strings.ToValidUTF8(sample, "\uFFFD")); !strings.HasSuffix(out, want) {
				t.Errorf("the report ends\n%s\nwant\n%s", out, want)
			}
			if again := output(t, cfg); again != out {
				t.Errorf("the same flags give another report:\n%s\nand\n%s", out, again)
			}
			cfg.recipe.Seed = 2
			if other := output(t, cfg); other == out {
				t.Error("another seed gives the same report")
			}
		})
	}
}

// TestRunPrompt: \n in -prompt stands for a newline; an empty prompt starts from one
// line break, and a prompt is not padded past it, so it reads back in the report.
func TestRunPrompt(t *testing.T) {
	dir := testutil.CorpusDir(t, abText)
	cfg := smallConfig(dir)
	cfg.prompt = `ą\nb`
	if out := output(t, cfg); !strings.Contains(out, fmt.Sprintf("after %q", "ą\nb")) {
		t.Errorf("no prompt in\n%s", out)
	}
	cfg.prompt = ""
	if out := output(t, cfg); !strings.Contains(out, `after ""`) {
		t.Errorf("no empty prompt in\n%s", out)
	}
}

// TestRunFiles: -csv is the log of recipe.New's run, to the byte, which is what the
// same recipe gives twice (Args round-trips in TestRecipeArgs); and -svg writes a chart.
func TestRunFiles(t *testing.T) {
	dir := testutil.CorpusDir(t, abText)
	out := t.TempDir()
	cfg := smallConfig(dir)
	cfg.csv, cfg.svg = filepath.Join(out, "loss.csv"), filepath.Join(out, "loss.svg")
	if err := run(io.Discard, cfg); err != nil {
		t.Fatal(err)
	}
	c, err := recipe.Load(dir, cfg.recipe)
	if err != nil {
		t.Fatal(err)
	}
	x := recipe.New(cfg.recipe, c)
	var want bytes.Buffer
	if err := trainer.WriteCSV(&want, trainer.Run(x.Model, c.IDs, x.Train, c.Split.Val.List(), x.Opt, x.TC)); err != nil {
		t.Fatal(err)
	}
	if got, err := os.ReadFile(cfg.csv); err != nil || !bytes.Equal(got, want.Bytes()) {
		t.Errorf("the CSV is\n%s (%v)\nwant\n%s", got, err, want.Bytes())
	}
	if got, err := os.ReadFile(cfg.svg); err != nil || !bytes.Contains(got, []byte("<svg")) || !bytes.Contains(got, []byte("GPT on shakespeare")) {
		t.Errorf("the chart: %.100s (%v)", got, err)
	}
}

// TestRecipeFlags: the flags of cmd/train that fix a run are the JSON keys of a recipe
// that a GPT reads: all but the model, which is the program, and an MLP's three; and
// -epochs, which sets the steps (D10 of tasks/12-finetune.md). The others, own, are
// -data and those of the sample, the files, the profiles and the checkpoints. The
// recipe has a precision, a base, a budget, a prompt loss and a LoRA, which its JSON leaves
// out at their zero values.
// With no flag the recipe is phase 7's, which Check accepts, with a
// sample of 500 ids after a line break, read from data/, no epochs and no checkpoint.
func TestRecipeFlags(t *testing.T) {
	b, err := json.Marshal(recipe.Recipe{Precision: "bf16", Base: "gpt2", Budget: 1, PromptLoss: true, LoRA: 1})
	if err != nil {
		t.Fatal(err)
	}
	var keys map[string]any
	if err := json.Unmarshal(b, &keys); err != nil {
		t.Fatal(err)
	}
	unread := map[string]bool{"model": true, "hidden": true, "residual": true, "gain": true}
	var flags, fields []string
	newFlags(&config{}).VisitAll(func(f *flag.Flag) {
		if !own[f.Name] {
			flags = append(flags, f.Name)
		}
	})
	for k := range keys {
		if !unread[k] {
			fields = append(fields, k)
		}
	}
	fields = append(fields, "epochs")
	slices.Sort(fields) // VisitAll goes in the order of the names
	if !slices.Equal(flags, fields) {
		t.Errorf("the flags that fix a run are %v, the keys a GPT reads %v", flags, fields)
	}
	cfg, err := parse(nil)
	if err != nil || cfg.recipe != recipe.Phase7() || cfg.recipe.Check() != nil {
		t.Errorf("no flags: %v, recipe %+v; want phase 7's", err, cfg.recipe)
	}
	if cfg.data != "data" || cfg.n != 500 || cfg.prompt != "\n" || cfg.csv != "" || cfg.svg != "" || cfg.cpuprofile != "" || cfg.memprofile != "" ||
		cfg.save != "" || cfg.resume != "" || cfg.gpu || cfg.epochs != 0 {
		t.Errorf("no flags: %+v", cfg)
	}
}

// TestRunProfiles: -cpuprofile writes a CPU profile that testutil.ReadProfile reads,
// and -memprofile a profile of the allocations, gzipped as runtime/pprof writes every
// profile, and the report is the one without them. A CPU profile that is already
// running is an error before anything is printed. Either way the run leaves no
// file open.
func TestRunProfiles(t *testing.T) {
	if err := pprof.StartCPUProfile(io.Discard); err != nil {
		t.Skip(err) // go test -cpuprofile holds the profiler
	}
	pprof.StopCPUProfile()
	dir := testutil.CorpusDir(t, abText)
	cfg := smallConfig(dir)
	plain := output(t, cfg)
	out := t.TempDir()
	cfg.cpuprofile, cfg.memprofile = filepath.Join(out, "cpu.prof"), filepath.Join(out, "mem.prof")
	files := testutil.OpenFiles()
	if got := output(t, cfg); got != plain {
		t.Errorf("with profiles the report is\n%s\nwant\n%s", got, plain)
	}
	if n := testutil.OpenFiles(); n != files {
		t.Errorf("%d files open after a run with profiles, %d before", n, files)
	}
	f, err := os.Open(cfg.cpuprofile)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if _, err := testutil.ReadProfile(f); err != nil {
		t.Errorf("the CPU profile: %v", err)
	}
	if mem, err := os.ReadFile(cfg.memprofile); err != nil || !bytes.HasPrefix(mem, []byte{0x1f, 0x8b}) {
		t.Errorf("the profile of allocations starts %x (%v), want gzip's 1f8b", mem[:min(len(mem), 2)], err)
	}

	if err := pprof.StartCPUProfile(io.Discard); err != nil {
		t.Fatal(err)
	}
	defer pprof.StopCPUProfile()
	files = testutil.OpenFiles()
	var b strings.Builder
	if err := run(&b, cfg); err == nil || !strings.Contains(err.Error(), "cpu profiling already in use") || b.Len() != 0 {
		t.Errorf("a second CPU profile: run = %v, printed %q", err, b.String())
	}
	if n := testutil.OpenFiles(); n != files {
		t.Errorf("%d files open after a second CPU profile, %d before", n, files)
	}
}

// TestRecipeArgs: Args, parsed by cmd/train's flags, gives back the recipe, which
// Check accepts: phase 7's, none; characters and a cut, without dropout; an untied
// head; every shape flag, with another dropout, RMSNorm, SwiGLU, RoPE, two
// heads of keys and values for its eight of queries, and bf16 weights rounded
// stochastically; sgd, adam, and a drop,
// whose settings away from Phase7's Args has to list; and a fine-tune of GPT-2
// with its base, budget and prompt loss, and one by LoRA of rank 8.
func TestRecipeArgs(t *testing.T) {
	chars := recipe.Phase7()
	chars.Vocab, chars.Dropout, chars.Cut, chars.TrainFrac, chars.Corpus = 0, 0, 10003, 0.25, "pan-tadeusz"
	shape := recipe.Phase7()
	shape.Context, shape.Emb, shape.Layers, shape.Heads, shape.Untied, shape.Dropout, shape.Norm, shape.Act, shape.Pos = 32, 64, 6, 8, true, 0.3, "rms", "swiglu", "rope"
	shape.KVHeads, shape.Precision = 2, "bf16-weights-sr"
	sgd := recipe.Phase7()
	sgd.Opt, sgd.Beta2, sgd.WD, sgd.Momentum, sgd.L2, sgd.LR = "sgd", 0, 0, 0.9, 1e-4, 0.1
	adam := recipe.Phase7()
	adam.Opt, adam.WD, adam.L2, adam.Beta2, adam.Seed = "adam", 0, 0.01, 0.95, 1<<63+1
	drop := recipe.Phase7()
	drop.Sched, drop.Drop, drop.Warmup, drop.Clip, drop.Batch, drop.Steps, drop.Every = "drop", 0.5, 0, 0, 16, 800, 40
	stories := recipe.Phase7()
	stories.Corpus, stories.Vocab, stories.Context, stories.Accum, stories.Eval = "tinystories", 4096, 256, 4, 262144
	finetune := recipe.Phase7()
	finetune.Corpus, finetune.Base, finetune.Vocab, finetune.Context, finetune.Emb, finetune.Layers, finetune.Heads = "oasst", "gpt2", 50260, 1024, 768, 12, 12
	finetune.Dropout, finetune.Batch, finetune.Budget, finetune.PromptLoss, finetune.LR, finetune.WD = 0, 1, 4096, true, 1e-4, 0
	finetune.Steps, finetune.Every, finetune.Warmup = 930, 31, 28 // after -prompt-loss, which a value there would end
	lora := finetune
	lora.PromptLoss, lora.LoRA, lora.LR = false, 8, 1e-3
	for _, tt := range []struct {
		name string
		r    recipe.Recipe
	}{{"phase 7", recipe.Phase7()}, {"the sweep model", recipe.Phase7Sweep()}, {"characters", chars}, {"shape", shape},
		{"sgd", sgd}, {"adam", adam}, {"drop", drop}, {"stories", stories}, {"a fine-tune", finetune}, {"LoRA", lora}} {
		if err := tt.r.Check(); err != nil {
			t.Fatalf("%s: Check = %v", tt.name, err)
		}
		cfg, err := parse(tt.r.Args())
		if err != nil || cfg.recipe != tt.r {
			t.Errorf("%s: the flags %q parse to %+v (%v), want %+v", tt.name, tt.r.Args(), cfg.recipe, err, tt.r)
		}
	}
	if args := recipe.Phase7().Args(); len(args) != 0 {
		t.Errorf("Phase7().Args() = %q, want none: phase 7's recipe is cmd/train's defaults", args)
	}
}

// TestRecipeCSV: a recipe's command line gives the log of recipe.New to the byte: the
// first link of done-when 6 of tasks/07-gpt.md, on tokens, and with micro-batches and
// samples of the log (D11 and D13 of tasks/08-tinystories.md), with which the log
// scores the run's own val column.
func TestRecipeCSV(t *testing.T) {
	dir := testutil.CorpusDir(t, abText)
	tokentest.Files(t, dir, abText, tokensV)
	plain := smallConfig(dir).recipe
	plain.Vocab = tokensV
	sampled := plain
	sampled.Accum, sampled.Eval = 2, 1500
	for _, r := range []recipe.Recipe{plain, sampled} {
		path := filepath.Join(t.TempDir(), "loss.csv")
		cfg, err := parse(append(r.Args(), "-data", dir, "-csv", path, "-n", "0"))
		if err != nil {
			t.Fatal(err)
		}
		if err := run(io.Discard, cfg); err != nil {
			t.Fatal(err)
		}
		c, err := recipe.Load(dir, r)
		if err != nil {
			t.Fatal(err)
		}
		x := recipe.New(r, c)
		var want bytes.Buffer
		if err := trainer.WriteCSV(&want, trainer.Run(x.Model, c.IDs, x.Train, x.Val, x.Opt, x.TC)); err != nil {
			t.Fatal(err)
		}
		if got, err := os.ReadFile(path); err != nil || !bytes.Equal(got, want.Bytes()) {
			t.Errorf("cmd/train %q wrote\n%s (%v)\nwant recipe.New's log:\n%s", r.Args(), got, err, want.Bytes())
		}
	}
}

// TestRunEval (D13 and D15 of tasks/08-tinystories.md): on a corpus of stories with
// -eval and -accum the report says stories and micro-batches, has no val at a stride
// of 1, which on TinyStories would take days, and ends with all of val at T/2 and then
// with the sample, drawn after <|endoftext|> and the prompt.
func TestRunEval(t *testing.T) {
	dir := t.TempDir()
	stories := make([]string, 400)
	for k := range stories {
		stories[k] = fmt.Sprintf("Story %d. Ala ma kota, a kot ma Alę.", k)
	}
	tokentest.Stories(t, dir, "polishstories", stories, 300)
	cfg := smallConfig(dir)
	r := &cfg.recipe
	r.Corpus, r.Vocab, r.Eval, r.Accum = "polishstories", 300, 100, 2
	cfg.prompt = "Story"
	out := output(t, cfg)
	c, err := recipe.Load(dir, *r)
	if err != nil {
		t.Fatal(err)
	}
	x := recipe.New(*r, c)
	trainer.Run(x.Model, c.IDs, x.Train, x.Val, x.Opt, x.TC)
	start, err := c.Prompt("Story", 1)
	if err != nil {
		t.Fatal(err)
	}
	sample, err := c.Tok.Decode(dataset.Ints(x.Model.Sample(tensor.NewRNG(3), start, 20, nil)))
	if err != nil {
		t.Fatal(err)
	}
	all := c.Split.Val.List()
	if want := fmt.Sprintf("(all %d positions, S = 4)\n\nsample of 20 tokens after %q, seed 3:\n%s\n", len(all), "Story",
		strings.ToValidUTF8(sample, "\uFFFD")); !strings.HasSuffix(out, want) {
		t.Errorf("the report ends\n%s\nwant\n%s", out, want)
	}
	for _, want := range []string{"split by stories", "4 windows of 8 in 2 micro-batches", "log: samples of whole stories"} {
		if !strings.Contains(out, want) {
			t.Errorf("no %q in\n%s", want, out)
		}
	}
	if strings.Contains(out, "(S = 1)") {
		t.Errorf("a val at a stride of 1 at -eval > 0:\n%s", out)
	}
}

// TestRunTest (D10 of tasks/09-inference.md): -test adds recipe.PrintTest's lines of
// the model that recipe.New trains, scored by LossesAt at the stride of the last
// line of val: right after val at S = 1 on characters, and after all of val at T/2
// on stories with -eval, each before the sample. TestRun's report, without it, has
// no test line, and TestRunDiverges none for a model that diverged.
func TestRunTest(t *testing.T) {
	dir := t.TempDir()
	stories := make([]string, 400)
	for k := range stories {
		stories[k] = fmt.Sprintf("Story %d. Ala ma kota, a kot ma Alę.", k)
	}
	tokentest.Stories(t, dir, "polishstories", stories, 300)
	for _, tt := range []struct {
		name   string
		dir    string
		change func(r *recipe.Recipe)
		stride int
		val    string // the end of the last line of val
	}{
		{"characters", testutil.CorpusDir(t, abText), func(*recipe.Recipe) {}, 1, " (S = 1)\n"},
		{"stories", dir, func(r *recipe.Recipe) { r.Corpus, r.Vocab, r.Eval = "polishstories", 300, 100 }, 4, ", S = 4)\n"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			cfg := smallConfig(tt.dir)
			tt.change(&cfg.recipe)
			cfg.test = true
			out := output(t, cfg)
			c, err := recipe.Load(tt.dir, cfg.recipe)
			if err != nil {
				t.Fatal(err)
			}
			x := recipe.New(cfg.recipe, c)
			trainer.Run(x.Model, c.IDs, x.Train, x.Val, x.Opt, x.TC)
			var test strings.Builder
			c.PrintTest(cli.NewPrinter(&test), func(pos []int) []float64 {
				return x.Model.(*gpt.Model).LossesAt(c.IDs, pos, tt.stride)
			}, fmt.Sprintf(" (S = %d)", tt.stride))
			if want := tt.val + test.String() + "\nsample of 20 "; !strings.Contains(out, want) {
				t.Errorf("no %q in\n%s", want, out)
			}
		})
	}
}

// TestRunPrompts (D15 of tasks/08-tinystories.md): -prompts ends the report, after
// the sample, with recipe.PrintPrompts of the prompts' file on the model that
// recipe.New trains; -resume from the last point continues them the same, which
// is how the prompts of a long run are continued once it is over. Without the
// file it is an error before anything is printed.
func TestRunPrompts(t *testing.T) {
	dir := t.TempDir()
	stories := make([]string, dataset.TinyStoriesValid+300)
	for k := range stories {
		stories[k] = fmt.Sprintf("Tom had %d.", k)
	}
	tokentest.Stories(t, dir, "tinystories", stories, 300)
	src, _ := fetch.Lookup("tinystories-prompts")
	yaml := filepath.Join(dir, src.File)
	if err := os.WriteFile(yaml, []byte("---\n- |-\n  Tom had\n- |-\n  Lily\n\n  had"), 0o644); err != nil {
		t.Fatal(err)
	}
	cfg := smallConfig(dir)
	r := &cfg.recipe
	r.Corpus, r.Vocab, r.Eval = "tinystories", 300, 100
	cfg.prompts, cfg.n, cfg.save = true, 5, filepath.Join(t.TempDir(), "run.ckpt")
	out := output(t, cfg)

	c, err := recipe.Load(dir, *r)
	if err != nil {
		t.Fatal(err)
	}
	x := recipe.New(*r, c)
	log := trainer.Run(x.Model, c.IDs, x.Train, x.Val, x.Opt, x.TC)
	var b strings.Builder
	if err := x.PrintPrompts(cli.NewPrinter(&b), c, log[len(log)-1], []string{"Tom had", "Lily\n\nhad"}, recipe.ContinueIDs); err != nil {
		t.Fatal(err)
	}
	want := b.String()
	if !strings.HasSuffix(out, "\n"+want) || !strings.Contains(out, "\nsample of 5 tokens after") || !strings.Contains(want, "Lily\n\nhad▸") {
		t.Errorf("the report ends\n%s\nwant\n%s", out, want)
	}
	resumed := output(t, config{data: dir, resume: cfg.save, prompts: true})
	if !strings.HasSuffix(resumed, "\n"+want) || !strings.Contains(resumed, "resumed at step 6") {
		t.Errorf("resumed with -prompts, the report is\n%s\nwant it to end with\n%s", resumed, want)
	}

	if err := os.Remove(yaml); err != nil {
		t.Fatal(err)
	}
	b.Reset()
	if err := run(&b, cfg); !errors.Is(err, fs.ErrNotExist) || !strings.Contains(err.Error(), "-prompts: dataset: tinystories-prompts: ") ||
		!strings.Contains(err.Error(), "cmd/fetch tinystories-prompts") || b.Len() != 0 {
		t.Errorf("no file of prompts: %v, and printed %q", err, b.String())
	}
}

// TestRunPolishPrompts: on polishstories, -prompts continues the openings of
// val stories that recipe.Prompts gives, and the report ends with what
// PrintPrompts writes of them. Too few val stories of more than 25 words for
// the prompts is an error before anything is printed.
func TestRunPolishPrompts(t *testing.T) {
	dir := t.TempDir()
	stories := make([]string, 800)
	for k := range stories {
		stories[k] = fmt.Sprintf("Ola %d ma psa.%s Koniec.", k, strings.Repeat(" Pies biega po łące i szczeka.", 6))
	}
	tokentest.Stories(t, dir, "polishstories", stories, 300)
	cfg := smallConfig(dir)
	r := &cfg.recipe
	r.Corpus, r.Vocab, r.Eval = "polishstories", 300, 100
	cfg.prompts, cfg.n = true, 5
	out := output(t, cfg)

	c, err := recipe.Load(dir, *r)
	if err != nil {
		t.Fatal(err)
	}
	prompts, err := recipe.Prompts(dir, c)
	if err != nil {
		t.Fatal(err)
	}
	x := recipe.New(*r, c)
	log := trainer.Run(x.Model, c.IDs, x.Train, x.Val, x.Opt, x.TC)
	var b strings.Builder
	if err := x.PrintPrompts(cli.NewPrinter(&b), c, log[len(log)-1], prompts, recipe.ContinueIDs); err != nil {
		t.Fatal(err)
	}
	want := b.String()
	if !strings.HasSuffix(out, "\n"+want) || !strings.Contains(want, "\ncontinuations of 20 prompts") {
		t.Errorf("the report ends\n%s\nwant\n%s", out, want)
	}

	for k := range stories {
		stories[k] = fmt.Sprintf("Ola %d ma psa.", k)
	}
	tokentest.Stories(t, dir, "polishstories", stories, 300)
	b.Reset()
	if err := run(&b, cfg); err == nil || !strings.HasPrefix(err.Error(), "-prompts: polishstories has 0 val stories of more than 25 words, want 20") || b.Len() != 0 {
		t.Errorf("stories too short for the prompts: %v, and printed %q", err, b.String())
	}
}

// TestRunClock: with a clock the lines of the log end with the time and the speed,
// which recipe's TestReportClock checks to the digit; without one, as in the other
// tests, they do not.
func TestRunClock(t *testing.T) {
	cfg := smallConfig(testutil.CorpusDir(t, abText))
	now := time.Unix(0, 0)
	cfg.clock = func() time.Time { now = now.Add(time.Second); return now }
	if out := output(t, cfg); !strings.Contains(out, "s  32 characters/s\n") {
		t.Errorf("no speed of 32 characters a second in\n%s", out)
	}
	cfg.clock = nil
	if out := output(t, cfg); strings.Contains(out, "characters/s") {
		t.Errorf("a speed without a clock in\n%s", out)
	}
}

// TestStudioCommand is done-when 6 of tasks/07-gpt.md, end to end: a run of the
// studio, built from the form's recipe, and the command line its page shows give
// the same log to the byte, for a small GPT on characters and on tokens.
func TestStudioCommand(t *testing.T) {
	for _, v := range []int{0, tokensV} {
		t.Run(fmt.Sprintf("vocab %d", v), func(t *testing.T) {
			dir := testutil.CorpusDir(t, abText)
			r := smallConfig(dir).recipe
			if r.Vocab = v; v > 0 {
				tokentest.Files(t, dir, abText, v)
			}
			s := studio.NewSession(dir, t.TempDir())
			defer s.Close()
			changed, cancel := s.Subscribe()
			defer cancel()
			if err := s.Build(r); err != nil {
				t.Fatal(err)
			}
			if err := s.Train(studio.CPU); err != nil {
				t.Fatal(err)
			}
			for s.Status().State != studio.Done {
				<-changed
			}
			var page bytes.Buffer
			if err := s.WriteCSV(&page); err != nil {
				t.Fatal(err)
			}
			command, ok := strings.CutPrefix(s.Status().Command, "go run ./cmd/train")
			if !ok {
				t.Fatalf("the page shows %q, want cmd/train's command", s.Status().Command)
			}
			path := filepath.Join(t.TempDir(), "loss.csv")
			cfg, err := parse(append(strings.Fields(command), "-data", dir, "-csv", path, "-n", "0"))
			if err != nil {
				t.Fatal(err)
			}
			if err := run(io.Discard, cfg); err != nil {
				t.Fatal(err)
			}
			if got, err := os.ReadFile(path); err != nil || !bytes.Equal(got, page.Bytes()) {
				t.Errorf("%q wrote\n%s (%v)\nwant the studio's log:\n%s", command, got, err, page.Bytes())
			}
		})
	}
}

// TestStudioCheckpoint is step 12 of tasks/08-tinystories.md, end to end: a run
// of the studio, stopped and saved from its page, and resumed by -resume, writes
// the log to the byte that the studio writes when it resumes the run itself. So
// a checkpoint of the studio goes on in cmd/train, with dropout on.
func TestStudioCheckpoint(t *testing.T) {
	dir, ckpt := testutil.CorpusDir(t, abText), t.TempDir()
	r := smallConfig(dir).recipe
	r.Steps, r.Every = 200, 50 // long enough to stop from outside, even under -race
	s := studio.NewSession(dir, ckpt)
	defer s.Close()
	changed, cancel := s.Subscribe()
	defer cancel()
	if err := s.Build(r); err != nil {
		t.Fatal(err)
	}
	if err := s.Train(studio.CPU); err != nil {
		t.Fatal(err)
	}
	for s.Status().Step == 0 {
		<-changed
	}
	s.Stop()
	for s.Status().State != studio.Done {
		<-changed
	}
	if st := s.Status(); !st.Resumable {
		t.Fatalf("the run ended at step %d of %d before Stop, or cannot be resumed", st.Step, r.Steps)
	}
	if err := s.Save("run"); err != nil {
		t.Fatal(err)
	}
	if err := s.Resume(studio.CPU); err != nil {
		t.Fatal(err)
	}
	for s.Status().State != studio.Done {
		<-changed
	}
	var page bytes.Buffer
	if err := s.WriteCSV(&page); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "loss.csv")
	if err := run(io.Discard, config{data: dir, resume: filepath.Join(ckpt, "run.ckpt"), csv: path}); err != nil {
		t.Fatal(err)
	}
	if got, err := os.ReadFile(path); err != nil || !bytes.Equal(got, page.Bytes()) {
		t.Errorf("-resume wrote\n%s (%v)\nwant the studio's log after it resumed:\n%s", got, err, page.Bytes())
	}
}

// TestRunErrors: what run refuses, before training: a recipe that fails Check, a
// negative -n, a corpus that does not load, with its hint, and a prompt outside the
// characters; and on tokens no prompt is outside the vocabulary.
func TestRunErrors(t *testing.T) {
	dir := testutil.CorpusDir(t, abText)
	for _, tt := range []struct {
		name   string
		change func(cfg *config)
		want   string
	}{
		{"heads", func(cfg *config) { cfg.recipe.Heads = 3 }, "heads = 3, want a divisor of emb = 8"},
		{"cut on tokens", func(cfg *config) { cfg.recipe.Vocab, cfg.recipe.Cut = 1024, 5 }, "cut = 5 with vocab = 1024"},
		{"n", func(cfg *config) { cfg.n = -1 }, "n = -1, want ≥ 0"},
		{"corpus", func(cfg *config) { cfg.data = filepath.Join(dir, "missing") }, "(run go run ./cmd/fetch)"},
		{"tokens", func(cfg *config) { cfg.recipe.Vocab = 1024 }, "(run go run ./cmd/tokenize -corpus shakespeare -vocab 1024 -out data/tokens)"},
		{"window", func(cfg *config) { cfg.recipe.Context = 12000 }, "context = 12000: no window"},
		{"prompt", func(cfg *config) { cfg.prompt = "x" }, `prompt "x"`},
		{"prompts", func(cfg *config) { cfg.prompts = true }, "-prompts: shakespeare has no evaluation prompts"},
		{"cpuprofile", func(cfg *config) { cfg.cpuprofile = filepath.Join(dir, "missing", "cpu.prof") }, "cpu.prof"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			cfg := smallConfig(dir)
			tt.change(&cfg)
			var b strings.Builder
			err := run(&b, cfg)
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("run = %v, want an error containing %q", err, tt.want)
			}
			if b.Len() != 0 {
				t.Errorf("a run that is refused printed %q", b.String())
			}
		})
	}
	tokens := t.TempDir()
	tokentest.Files(t, tokens, abText, tokensV)
	cfg := smallConfig(tokens)
	cfg.recipe.Vocab = tokensV
	cfg.prompt = "😀"
	if out := output(t, cfg); !strings.Contains(out, `after "😀"`) {
		t.Errorf("a prompt of bytes on tokens:\n%s", out)
	}
}

// TestRunDiverges: a model that diverged gets no val at S = 1, whose T passes over val
// would give NaN, no test, even with -test, and no sample; the log is still written.
func TestRunDiverges(t *testing.T) {
	cfg := smallConfig(testutil.CorpusDir(t, abText))
	cfg.recipe.LR = 1e30
	cfg.csv = filepath.Join(t.TempDir(), "loss.csv")
	cfg.test = true
	out := output(t, cfg)
	if !strings.Contains(out, "training stopped at step") || strings.Contains(out, "(S = 1)") || strings.Contains(out, "test  loss") ||
		!strings.HasSuffix(out, "\nno sample from a model that diverged\n") {
		t.Errorf("the report of a run that diverged:\n%s", out)
	}
	if _, err := os.Stat(cfg.csv); err != nil {
		t.Errorf("a run that diverged wrote no log: %v", err)
	}
}

// TestRunWriteErrors: the first failed write of the report, or of a file, is run's
// error, and a report that failed writes no file.
func TestRunWriteErrors(t *testing.T) {
	dir := testutil.CorpusDir(t, abText)
	path := filepath.Join(t.TempDir(), "loss.csv")
	cfg := smallConfig(dir)
	cfg.csv = path
	if err := run(&testutil.FailAfter{N: 3}, cfg); !errors.Is(err, testutil.ErrWrite) {
		t.Errorf("a failing writer: run = %v", err)
	}
	if _, err := os.Stat(path); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("a report that failed wrote a file: %v", err)
	}
	cfg.csv = filepath.Join(path, "missing")
	if err := run(io.Discard, cfg); err == nil {
		t.Error("a CSV in a missing directory: no error")
	}
	cfg.csv, cfg.memprofile = "", filepath.Join(path, "missing")
	if err := run(io.Discard, cfg); err == nil {
		t.Error("a profile of allocations in a missing directory: no error")
	}
}
