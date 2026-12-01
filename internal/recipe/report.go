package recipe

import (
	"fmt"
	"io"
	"math"
	"slices"
	"strings"
	"time"

	"tolk/internal/bigram"
	"tolk/internal/cli"
	"tolk/internal/dataset"
	"tolk/internal/gpt"
	"tolk/internal/plot"
	"tolk/internal/tensor"
	"tolk/internal/trainer"
)

// Part is a line of the losses that end a report: the mean loss Nats of the
// positions Pos, in the part of the text called Name, with Note after it. The
// line of test also gives its Perplexity (D9 of tasks/09-inference.md).
type Part struct {
	Name       string
	Nats       float64
	Pos        []int
	Note       string
	Perplexity bool
}

// PrintPart writes p to out, in nats, in bits per id and in bits per byte of
// UTF-8, the latter over the bytes of the positions p scored (D16 of
// tasks/06-bpe.md). With p.Perplexity it also gives the perplexity per id,
// e^nats, and per byte, 2^(bits per byte): the number of equally likely
// choices that would leave the model as unsure (derivation 9 of
// tasks/09-inference.md). Only the second compares across tokenizers.
func (c *Corpus) PrintPart(out *cli.Printer, p Part) {
	bpb, ppl := p.Nats*c.BitsPerNat(p.Pos), ""
	if p.Perplexity {
		ppl = fmt.Sprintf(", perplexity %.3f per %s = %.3f per byte", math.Exp(p.Nats), c.Unit, math.Exp2(bpb))
	}
	out.Printf("%-5s loss %.4f nats = %.3f bits per %s = %.3f bits per byte%s%s\n",
		p.Name, p.Nats, p.Nats/math.Ln2, c.Unit, bpb, ppl, p.Note)
}

// PrintTest writes to out the lines that -test adds to a report, which read
// c's test split once, for a model chosen without it (D9 and D10 of
// tasks/09-inference.md):
//   - the model's loss on all of test, as PrintPart gives val's, with its
//     perplexity and note after it;
//   - the counted bigram of the report's baseline, at its α, on test, as the
//     line of the baseline gives val's;
//   - test − val of the model and of the bigram, each with its standard error
//     by segments, chunks or stories, √(SE_val² + SE_test²) since the two
//     splits share none (derivation 10), how many standard errors it is, and
//     the standard error of test alone.
//
// losses scores the positions of a part, as the report's last line of val
// scored them: an MLP's Losses, a GPT's LossesAt at that line's stride. It is
// called on all of val, whose spread the line's mean does not keep, and then
// on all of test. A model that diverged gives NaN or +Inf, and so does a
// standard error over one segment (MeanError).
func (c *Corpus) PrintTest(out *cli.Printer, losses func(pos []int) []float64, note string) {
	val, test := c.Split.Val.List(), c.Split.Test.List()
	_, alpha := c.Baseline()
	p := bigram.CountRanges(c.IDs, c.Train, c.Tok.Size()).Probs(alpha)
	model := c.gapOf(val, test, losses)
	counted := c.gapOf(val, test, func(pos []int) []float64 { return bigram.Losses(p, c.IDs, pos) })
	c.PrintPart(out, Part{Name: "test", Nats: model.test, Pos: test, Note: note, Perplexity: true})
	out.Printf("baseline: the counted bigram, alpha = %v: test %.4f\n", alpha, counted.test)
	for _, g := range []struct {
		name string
		gap
	}{{"model:", model}, {"bigram:", counted}} {
		out.Printf("test - val of the %-7s %+.4f nats, standard error %.4f by %s (%+.1f SE), of test alone %.4f\n",
			g.name, g.diff, g.se, c.segments(), g.diff/g.se, g.seTest)
	}
}

// gap is what PrintTest says of one model: its mean loss on test and that
// mean's standard error, test − val, and the standard error of that difference.
type gap struct{ test, seTest, diff, se float64 }

// gapOf returns the gap of the model whose losses scores the positions val and
// test of c, each split's error by c's segments (MeanError).
func (c *Corpus) gapOf(val, test []int, losses func(pos []int) []float64) gap {
	mv, sv := c.MeanError(val, losses(val))
	mt, st := c.MeanError(test, losses(test))
	return gap{mt, st, mt - mv, math.Hypot(sv, st)}
}

// MeanError returns the mean of losses, the losses of the positions pos of c's
// ids, and its standard error when the positions of a segment, one of c's
// chunks or stories that c.Starts begins, move together (derivation 10 of
// tasks/09-inference.md, as derivation 7 of tasks/04-mlp.md computed it on
// chunks): what PrintTest says of a part, and of a model that no report
// scores, such as GPT-2 on our corpora (D11 of tasks/10-gpt2.md). With Sₛ the
// sum of the nₛ losses in segment s, N = Σ nₛ, μ = Σ Sₛ / N and K the
// segments that pos touches,
//
//	SE² = K/(K−1) · Σₛ (Sₛ − nₛ·μ)² / N²
//
// the variance of a mean of K independent segments, each weighed by its
// positions, read from how far their sums stray from their share of the mean.
// Independent positions give about s/√N, and positions of a segment that move
// together give more.
//
// Contract:
//   - the mean is the sum of losses, in order, over N
//   - one segment gives an SE of NaN: it says nothing of how segments spread
//   - a loss that is not finite gives a NaN or infinite mean and a NaN SE
//
// Panics unless there are as many losses as positions, at least one, and the
// positions ascend, as a split's List gives them.
func (c *Corpus) MeanError(pos []int, losses []float64) (mean, se float64) {
	if len(pos) == 0 || len(losses) != len(pos) {
		panic(fmt.Sprintf("recipe: MeanError: %d losses of %d positions, want as many, at least one", len(losses), len(pos)))
	}
	for _, l := range losses {
		mean += l
	}
	n := float64(len(pos))
	mean /= n
	k, seg := 1, segmentOf(c.Starts, pos[0])
	var sum, dev float64 // Σ (Sₛ − nₛ·μ)² of the segments before seg, and Sₛ − nₛ·μ of seg so far
	for i, p := range pos {
		if i > 0 && p <= pos[i-1] {
			panic(fmt.Sprintf("recipe: MeanError: position %d after %d, want ascending positions", p, pos[i-1]))
		}
		if s := segmentOf(c.Starts, p); s != seg {
			sum, dev, seg, k = sum+dev*dev, 0, s, k+1
		}
		dev += losses[i] - mean
	}
	if k == 1 {
		return mean, math.NaN()
	}
	return mean, math.Sqrt(float64(k)/float64(k-1)*(sum+dev*dev)) / n
}

// segmentOf returns the number of the segment that holds position p: the last
// of starts, ascending, that is at most p, or −1 if none is.
func segmentOf(starts []int, p int) int {
	s, _ := slices.BinarySearch(starts, p+1)
	return s - 1
}

// segments names, in the plural, the segments that c's split deals: "stories"
// on a corpus of stories, "chunks" on the others.
func (c *Corpus) segments() string {
	if c.Stories {
		return "stories"
	}
	return "chunks"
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
// the counted bigram's baseline, the model, the device of x.Passes if it is
// set, the training, what the log's columns score at Eval > 0, the step that
// a resumed run goes on from, a line for each point of the log that the run
// logs, whether training stopped, and the train and val loss of the last
// point. A GPT's batches are windows, of which it counts those that lie in
// train, and an epoch reads as many ids as the train positions hold. At
// Eval > 0 the last val is a sample's, and the report ends with all of val,
// once (D13 of tasks/08-tinystories.md), for a model trained to its last
// step that did not diverge: not after a Save that failed or a Done. It trains
// with a copy of x.TC whose Report writes a point's line and then calls the
// caller's x.TC.Report, if any, such as an experiment's hook (step 10 of
// tasks/11-modern.md), and with x.Clock its Tick, in place of any the caller
// set there; x.TC.From resumes the run, and x.TC.Save is called, as
// trainer.Run says (D12 there). The passes of training and of the log, and
// that last val, are x.Passes' if it is set, and the model's own otherwise
// (step 8 of tasks/10b-gpu.md).
//
// On a chat corpus (D10 of tasks/12-finetune.md) the lines of the corpus are
// describeChat's, with no baseline; a step is a batch, of which the report
// counts train's, and an epoch is train's batches; and the last lines are the
// loss on the replies of the train sample's batches and of all of val's, in
// bits per byte of their text (chatBits).
//
// With x.Clock each line of the log also says the time since training began and
// the ids per second of the steps so far, which leaves out the time of the
// points, from the end of a step to its point: the speed of training itself
// (D16 of tasks/08-tinystories.md). On a chat corpus the ids of a step are
// the padded ids of train's mean batch. A run's lines then differ from run to run,
// so a program that must write the same report twice leaves Clock nil. A
// resumed run's time and steps count from where it resumed.
func (x *Run) TrainAndReport(out *cli.Printer, c *Corpus) []trainer.Point {
	r, s, v := x.Recipe, c.Split, c.Tok.Size()
	if c.Chat != nil {
		c.describeChat(out, r)
	} else {
		out.Printf("%s: %d %ss in %d bytes, V = %d distinct (ln V = %.4f nats)\n",
			c.Name, len(c.IDs), c.Unit, c.Bytes, v, math.Log(float64(v)))
		split := c.segments() // what the split deals
		if !c.Stories {
			split = fmt.Sprintf("chunks of %d", dataset.Chunk)
		}
		out.Printf("split by %s from position %d: train %d, val %d, test %d positions\n",
			split, FirstTarget, s.Train.Len(), s.Val.Len(), s.Test.Len())
		if r.TrainFrac < 1 {
			out.Printf("train-frac %v: %d of the %d train positions, in whole %s\n", r.TrainFrac, c.Train.Len(), s.Train.Len(), c.segments())
		}
		baseline, alpha := c.Baseline()
		out.Printf("baseline: the counted bigram, alpha = %v: val %.4f\n", alpha, baseline)
	}
	from := ""
	if r.Base != "" {
		from = ", from " + r.Base
	}
	out.Printf("model: %s%s: %d parameters\n", r.Shape(), from, x.Model.NumParams())
	if r.LoRA > 0 {
		x.describeLoRA(out)
	}
	if x.Passes != nil {
		out.Printf("passes on %s, the optimizer and the samples on the CPU\n", x.Passes.Device())
	}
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
	epochs := float64(r.Steps) * float64(ids) / float64(c.Train.Len())
	if c.Chat != nil { // a step is a batch of conversations, and the speed counts their padded ids
		padded, _ := c.Chat.padded(x.Train.List())
		batch, ids, epochs = fmt.Sprintf("one batch, from %d", x.Train.Len()), padded/x.Train.Len(), float64(r.Steps)/float64(x.Train.Len())
		stride = ""
	}
	clip := ""
	if r.Clip > 0 {
		clip = fmt.Sprintf(", clip at norm %v", r.Clip)
	}
	out.Printf("training: %d steps of %s (%.2f epochs), lr %v%s%s, %s%s, seed %d\n", r.Steps, batch,
		epochs, r.LR, x.When, x.named(), x.Decay, clip, r.Seed)
	sample := x.TC.Sample(x.Train, x.Val)
	if r.Eval > 0 {
		out.Printf("log: samples of whole %s, at least %d positions each: val %d of %d, seed %d; train %d, seed %d\n",
			c.segments(), r.Eval, len(x.Val), s.Val.Len(), r.Seed+3, len(sample), r.Seed+4)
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
		if x.TC.Report != nil {
			x.TC.Report(p)
		}
	}
	log := trainer.Run(x.passes(), c.IDs, x.Train, x.Val, x.Opt, tc)
	last := log[len(log)-1]
	if last.Stopped() {
		out.Printf("training stopped at step %d: the minibatch loss is not finite\n", last.Step)
	}
	if c.Chat != nil { // the losses of the replies of the train sample's batches and of val's
		train, val := c.Targets(sample), c.Targets(x.Val)
		c.PrintPart(out, Part{Name: "train", Nats: last.Train, Pos: train, Note: fmt.Sprintf(" (the replies of %d batches, %d targets)", len(sample), len(train))})
		c.PrintPart(out, Part{Name: "val", Nats: last.Val, Pos: val, Note: fmt.Sprintf(" (the replies of all %d batches, %d targets)", len(x.Val), len(val))})
		return log
	}
	note := fmt.Sprintf(" (a sample of %d positions)", len(sample))
	if len(sample) == c.Train.Len() { // the sample is all of train (D7 of tasks/04-mlp.md)
		note = fmt.Sprintf(" (all %d positions)", c.Train.Len())
	}
	c.PrintPart(out, Part{Name: "train", Nats: last.Train, Pos: sample, Note: note})
	if r.Eval == 0 {
		c.PrintPart(out, Part{Name: "val", Nats: last.Val, Pos: x.Val, Note: aside(stride)})
		return log
	}
	c.PrintPart(out, Part{Name: "val", Nats: last.Val, Pos: x.Val, Note: aside(fmt.Sprintf("a sample of %d positions", len(x.Val)), stride)})
	if !last.Diverged() && last.Step == r.Steps {
		all := s.Val.List()
		c.PrintPart(out, Part{Name: "val", Nats: x.passes().Loss(c.IDs, all), Pos: all, Note: aside(fmt.Sprintf("all %d positions", len(all)), stride)})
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

// describeLoRA prints what a fine-tune by LoRA trains (D14 and derivation 7
// of tasks/12-finetune.md): the adapters' rank, scale and numbers, and the
// chat tokens' rows of C, whose sum is what the optimizer moves.
func (x *Run) describeLoRA(out *cli.Printer) {
	m := x.Model.(*gpt.Model)
	adapters := 0
	for _, p := range m.Adapters() {
		adapters += len(p.W.Data)
	}
	rows := len(x.rows) * m.Config.D
	out.Printf("LoRA: rank %d, s = %v, beside Proj and Out of every block: %d numbers; with the %d rows of C of the chat tokens, %d, the optimizer trains %d\n",
		m.Config.LoRA, m.Blocks[0].Attn.Proj.LoRA.Scale, adapters, len(x.rows), rows, adapters+rows)
}
