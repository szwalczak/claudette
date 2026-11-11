package recipe

import (
	"fmt"
	"io"
	"math"
	"slices"
	"strings"
	"time"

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
// the counted bigram's baseline, the model, the training, what the log's columns
// score at Eval > 0, the step that a resumed run goes on from, a line for each
// point of the log that the run logs, whether training stopped, and the train
// and val loss of the last point. A GPT's batches are windows, of which it counts
// those that lie in train, and an epoch reads as many ids as the train positions
// hold. At Eval > 0 the last val is a sample's, and the report ends with all of
// val, once (D13 of tasks/08-tinystories.md), for a model trained to its last
// step that did not diverge: not after a Save that failed or a Done. It trains
// with a copy of x.TC whose Report it sets, and with x.Clock its Tick, in place
// of any the caller set there; x.TC.From resumes the run, and x.TC.Save is
// called, as trainer.Run says (D12 there).
//
// With x.Clock each line of the log also says the time since training began and
// the ids per second of the steps so far, which leaves out the time of the
// points, from the end of a step to its point: the speed of training itself
// (D16 of tasks/08-tinystories.md). A run's lines then differ from run to run,
// so a program that must write the same report twice leaves Clock nil. A
// resumed run's time and steps count from where it resumed.
func (x *Run) TrainAndReport(out *cli.Printer, c *Corpus) []trainer.Point {
	r, s, v := x.Recipe, c.Split, c.Tok.Size()
	out.Printf("%s: %d %ss in %d bytes, V = %d distinct (ln V = %.4f nats)\n",
		c.Name, len(c.IDs), c.Unit, c.Bytes, v, math.Log(float64(v)))
	segments, whole := fmt.Sprintf("chunks of %d", dataset.Chunk), "chunks" // what the split deals
	if c.Stories {
		segments, whole = "stories", "stories"
	}
	out.Printf("split by %s from position %d: train %d, val %d, test %d positions\n",
		segments, FirstTarget, s.Train.Len(), s.Val.Len(), s.Test.Len())
	if r.TrainFrac < 1 {
		out.Printf("train-frac %v: %d of the %d train positions, in whole %s\n", r.TrainFrac, c.Train.Len(), s.Train.Len(), whole)
	}
	baseline, alpha := c.Baseline()
	out.Printf("baseline: the counted bigram, alpha = %v: val %.4f\n", alpha, baseline)
	out.Printf("model: %s: %d parameters\n", r.Shape(), x.Model.NumParams())
	micro := ""
	if r.Accum > 1 {
		micro = fmt.Sprintf(" in %d micro-batches", r.Accum)
	}
	batch, ids := fmt.Sprintf("%d positions%s", r.Batch, micro), r.Batch
	stride := "" // of a GPT's evaluation
	if r.Model == GPT {
		batch, ids = fmt.Sprintf("%d windows of %d%s, from %d", r.Batch, r.Context, micro, x.Train.Len()), r.Batch*r.Context
		stride = fmt.Sprintf("S = %d", r.gptConfig(v).LogStride())
	}
	clip := ""
	if r.Clip > 0 {
		clip = fmt.Sprintf(", clip at norm %v", r.Clip)
	}
	out.Printf("training: %d steps of %s (%.2f epochs), lr %v%s%s, %s%s, seed %d\n", r.Steps, batch,
		float64(r.Steps)*float64(ids)/float64(c.Train.Len()), r.LR, x.When, x.named(), x.Decay, clip, r.Seed)
	sample := x.TC.Sample(x.Train, x.Val)
	if r.Eval > 0 {
		out.Printf("log: samples of whole %s, at least %d positions each: val %d of %d, seed %d; train %d, seed %d\n",
			whole, r.Eval, len(x.Val), s.Val.Len(), r.Seed+3, len(sample), r.Seed+4)
	}
	first := 0 // the step training starts from
	if x.TC.From != nil {
		first = x.TC.From.Step
		out.Printf("resumed at step %d\n", first)
	}

	digits := len(fmt.Sprint(r.Steps))
	tc := x.TC
	timed := x.timer(&tc, first, ids, c.Unit)
	tc.Report = func(p trainer.Point) {
		line := fmt.Sprintf("step %*d  batch %6.4f  train %.4f  val %.4f", digits, p.Step, p.Batch, p.Train, p.Val)
		if r.Clip > 0 {
			line += fmt.Sprintf("  norm %6.3f  max %6.3f  clipped %d", p.Norm, p.MaxNorm, p.Clipped)
		}
		out.Printf("%s%s\n", line, timed(p.Step))
	}
	log := trainer.Run(x.Model, c.IDs, x.Train, x.Val, x.Opt, tc)
	last := log[len(log)-1]
	if last.Stopped() {
		out.Printf("training stopped at step %d: the minibatch loss is not finite\n", last.Step)
	}
	note := fmt.Sprintf(" (a sample of %d positions)", len(sample))
	if len(sample) == c.Train.Len() { // the sample is all of train (D7 of tasks/04-mlp.md)
		note = fmt.Sprintf(" (all %d positions)", c.Train.Len())
	}
	c.PrintPart(out, Part{"train", last.Train, sample, note})
	if r.Eval == 0 {
		c.PrintPart(out, Part{"val", last.Val, x.Val, aside(stride)})
		return log
	}
	c.PrintPart(out, Part{"val", last.Val, x.Val, aside(fmt.Sprintf("a sample of %d positions", len(x.Val)), stride)})
	if !last.Diverged() && last.Step == r.Steps {
		all := s.Val.List()
		c.PrintPart(out, Part{"val", x.Model.Loss(c.IDs, all), all, aside(fmt.Sprintf("all %d positions", len(all)), stride)})
	}
	return log
}

// aside returns the notes that are not "", joined by ", " in parentheses after
// a space, " (all 5 positions, S = 4)", or "" if there are none.
func aside(notes ...string) string {
	notes = slices.DeleteFunc(notes, func(n string) bool { return n == "" })
	if len(notes) == 0 {
		return ""
	}
	return " (" + strings.Join(notes, ", ") + ")"
}

// timer returns what TrainAndReport's line of the point after step steps ends
// with: "" without x.Clock. With it, it sets tc.Tick to count the time of the
// steps, from the end of a point or of the step before to the end of each, and
// the line ends with the time since the first call of x.Clock, here, rounded to
// the second, and past the step first, where training starts, with the ids of
// the steps since, ids·(step − first), over their time, in units per second:
// "  1m40s  5210 tokens/s". The time of a point ends where its line is made,
// which is where the time of the next step starts, so a checkpoint that Save
// writes after the line counts in the next step's time: tens of milliseconds in
// a stretch of minutes (step 9 of tasks/08-tinystories.md).
func (x *Run) timer(tc *trainer.Config, first, ids int, unit string) func(step int) string {
	if x.Clock == nil {
		return func(int) string { return "" }
	}
	start := x.Clock()
	mark, training := start, time.Duration(0) // the end of the last step or point, and the time of the steps so far
	tc.Tick = func(trainer.Tick) {
		now := x.Clock()
		training, mark = training+now.Sub(mark), now
	}
	return func(step int) string {
		mark = x.Clock()
		line := "  " + mark.Sub(start).Round(time.Second).String()
		if step > first {
			line += fmt.Sprintf("  %.0f %ss/s", float64(ids)*float64(step-first)/training.Seconds(), unit)
		}
		return line
	}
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
	sample, err := c.Tok.Decode(dataset.Ints(x.Model.Sample(tensor.NewRNG(seed), start, n, nil)))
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
