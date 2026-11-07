package recipe

import (
	"fmt"
	"io"
	"math"
	"strings"

	"llm/internal/cli"
	"llm/internal/dataset"
	"llm/internal/plot"
	"llm/internal/tensor"
	"llm/internal/trainer"
)

// Part is a line of the losses that end a report: the mean loss Nats of the
// positions Pos, in the part of the text called Name, with Note after it.
type Part struct {
	Name string
	Nats float64
	Pos  []int
	Note string
}

// PrintPart writes p to out, in nats, in bits per id and in bits per byte of
// UTF-8, the latter over the bytes of the positions p scored (D16 of
// tasks/06-bpe.md).
func (c *Corpus) PrintPart(out *cli.Printer, p Part) {
	out.Printf("%-5s loss %.4f nats = %.3f bits per %s = %.3f bits per byte%s\n",
		p.Name, p.Nats, p.Nats/math.Ln2, c.Unit, p.Nats*c.BitsPerNat(p.Pos), p.Note)
}

// named returns the optimizer's name as a line and a chart's title join it: with
// a comma before it, and "" for SGD without momentum.
func (x *Run) named() string {
	if x.Name == "" {
		return ""
	}
	return ", " + x.Name
}

// TrainAndReport trains x on c, writes to out what cmd/mlp and cmd/train say of a
// run as it goes, and returns the log; a report's lines come during the training,
// so the two are one call. It says what the text is and how it is split,
// the counted bigram's baseline, the model, the training, a line for each point
// of the log, whether training stopped, and the train and val loss of the last
// point. A GPT's batches are windows, of which it counts those that lie in train,
// and an epoch reads as many ids as the train positions hold.
func (x *Run) TrainAndReport(out *cli.Printer, c *Corpus) []trainer.Point {
	r, s, v := x.Recipe, c.Split, c.Tok.Size()
	out.Printf("%s: %d %ss in %d bytes, V = %d distinct (ln V = %.4f nats)\n",
		c.Name, len(c.IDs), c.Unit, c.Bytes, v, math.Log(float64(v)))
	out.Printf("split by chunks of %d from position %d: train %d, val %d, test %d positions\n",
		dataset.Chunk, FirstTarget, s.Train.Len(), s.Val.Len(), s.Test.Len())
	if r.TrainFrac < 1 {
		out.Printf("train-frac %v: %d of the %d train positions, in whole chunks\n", r.TrainFrac, c.Train.Len(), s.Train.Len())
	}
	baseline, alpha := c.Baseline()
	out.Printf("baseline: the counted bigram, alpha = %v: val %.4f\n", alpha, baseline)
	out.Printf("model: %s: %d parameters\n", r.Shape(), x.Model.NumParams())
	batch, ids := fmt.Sprintf("%d positions", r.Batch), r.Batch
	valNote := ""
	if r.Model == GPT {
		batch, ids = fmt.Sprintf("%d windows of %d, from %d", r.Batch, r.Context, x.Train.Len()), r.Batch*r.Context
		valNote = fmt.Sprintf(" (S = %d)", r.gptConfig(v).LogStride())
	}
	clip := ""
	if r.Clip > 0 {
		clip = fmt.Sprintf(", clip at norm %v", r.Clip)
	}
	out.Printf("training: %d steps of %s (%.2f epochs), lr %v%s%s, %s%s, seed %d\n", r.Steps, batch,
		float64(r.Steps)*float64(ids)/float64(c.Train.Len()), r.LR, x.When, x.named(), x.Decay, clip, r.Seed)

	digits := len(fmt.Sprint(r.Steps))
	tc := x.TC
	tc.Report = func(p trainer.Point) {
		line := fmt.Sprintf("step %*d  batch %6.4f  train %.4f  val %.4f", digits, p.Step, p.Batch, p.Train, p.Val)
		if r.Clip > 0 {
			line += fmt.Sprintf("  norm %6.3f  max %6.3f  clipped %d", p.Norm, p.MaxNorm, p.Clipped)
		}
		out.Printf("%s\n", line)
	}
	val := s.Val.List()
	log := trainer.Run(x.Model, c.IDs, x.Train, val, x.Opt, tc)
	last := log[len(log)-1]
	if last.Stopped() {
		out.Printf("training stopped at step %d: the minibatch loss is not finite\n", last.Step)
	}
	sample := tc.Sample(x.Train, val)
	note := fmt.Sprintf(" (a sample of %d positions)", len(sample))
	if len(sample) == c.Train.Len() { // the sample is all of train (D7 of tasks/04-mlp.md)
		note = fmt.Sprintf(" (all %d positions)", c.Train.Len())
	}
	c.PrintPart(out, Part{"train", last.Train, sample, note})
	c.PrintPart(out, Part{"val", last.Val, val, valNote})
	return log
}

// PrintSample writes to out n ids sampled from the model of a run whose last
// point is last, with the seed r.Seed + 2, after the ids start, which are the
// text prompt padded (D9 of tasks/04-mlp.md); or says that a model that diverged
// gives none. A token can be half a character (D5 of tasks/06-bpe.md), so what is
// not UTF-8 shows as U+FFFD, as tokenizer's Decode leaves to whoever displays it.
// It returns an error if the sample does not decode.
func (x *Run) PrintSample(out *cli.Printer, c *Corpus, last trainer.Point, start []uint16, prompt string, n int) error {
	if last.Diverged() {
		out.Printf("\nno sample from a model that diverged\n")
		return nil
	}
	seed := x.Recipe.Seed + 2
	sample, err := c.Tok.Decode(dataset.Ints(x.Model.Sample(tensor.NewRNG(seed), start, n)))
	if err != nil {
		return err
	}
	out.Printf("\nsample of %d %ss after %q, seed %d:\n%s\n", n, c.Unit, prompt, seed, strings.ToValidUTF8(sample, "\uFFFD"))
	return nil
}

// WriteFiles writes log to the file csv with trainer.WriteCSV, and draws its three
// losses against the step into the file svg with plot.Lines, each if not "",
// creating or truncating it. It returns the first error of writing or of closing
// a file.
func (x *Run) WriteFiles(csv, svg string, c *Corpus, log []trainer.Point) error {
	if csv != "" {
		if err := cli.WriteFile(csv, func(w io.Writer) error { return trainer.WriteCSV(w, log) }); err != nil {
			return err
		}
	}
	if svg == "" {
		return nil
	}
	steps := make([]float64, len(log))
	batch, train, val := make([]float64, len(log)), make([]float64, len(log)), make([]float64, len(log))
	for k, p := range log {
		steps[k], batch[k], train[k], val[k] = float64(p.Step), p.Batch, p.Train, p.Val
	}
	series := []plot.Series{{Name: "batch", Y: batch}, {Name: "train", Y: train}, {Name: "val", Y: val}}
	title := fmt.Sprintf("%s on %s: %s%s, lr %v", strings.ToUpper(x.Recipe.Model), c.Name, x.Recipe.Shape(), x.named(), x.Recipe.LR)
	return cli.WriteFile(svg, func(w io.Writer) error { return plot.Lines(w, title, "step", "loss (nats)", steps, series) })
}
