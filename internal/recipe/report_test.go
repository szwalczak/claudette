package recipe

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"
	"unicode/utf8"

	"tolk/internal/bigram"
	"tolk/internal/cli"
	"tolk/internal/dataset"
	"tolk/internal/gpt"
	"tolk/internal/plot"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
	"tolk/internal/tokenizer/tokentest"
	"tolk/internal/trainer"
)

// reported returns what TrainAndReport writes of r on c, and the log.
func reported(t *testing.T, r Recipe, c *Corpus) (string, []trainer.Point) {
	t.Helper()
	var b strings.Builder
	out := cli.NewPrinter(&b)
	log := New(r, c).TrainAndReport(out, c)
	if err := out.Err(); err != nil {
		t.Fatal(err)
	}
	return b.String(), log
}

// TestReportGPT: the report of a GPT says windows and how many of them there are, its
// epochs count the T ids of each, and the val line has its stride; every line of the
// log is the log's. cmd/mlp's tests check the report of an MLP to the digit; on tokens
// a position is a token.
func TestReportGPT(t *testing.T) {
	dir := testutil.CorpusDir(t, abText)
	tokentest.Files(t, dir, abText, tokensV)
	for _, tt := range []struct {
		name string
		base func() Recipe
		unit string
	}{{"characters", smallGPT, "character"}, {"tokens", smallTokens, "token"}} {
		t.Run(tt.name, func(t *testing.T) {
			r := tt.base()
			c, err := Load(dir, r)
			if err != nil {
				t.Fatal(err)
			}
			got, log := reported(t, r, c)
			x := New(r, c)
			val, alpha := c.Baseline()
			want := []string{
				fmt.Sprintf("shakespeare: %d %ss in 16000 bytes, V = %d distinct (ln V = %.4f nats)\n", len(c.IDs), tt.unit, c.Tok.Size(), math.Log(float64(c.Tok.Size()))),
				fmt.Sprintf("split by chunks of 1000 from position 16: train %d, val %d, test %d positions\n", c.Split.Train.Len(), c.Split.Val.Len(), c.Split.Test.Len()),
				fmt.Sprintf("baseline: the counted bigram, alpha = %v: val %.4f\n", alpha, val),
				fmt.Sprintf("model: %s: %d parameters\n", r.Shape(), x.Model.NumParams()),
				fmt.Sprintf("training: 6 steps of 4 windows of 8, from %d (%.2f epochs), lr 0.003, warmup 2 steps, cosine to lr/10 at step 6, AdamW, β₂ 0.999, weight decay 0.01, clip at norm 2, seed 1\n",
					x.Train.Len(), 6*32/float64(c.Train.Len())),
			}
			for _, p := range log {
				want = append(want, fmt.Sprintf("step %d  batch %6.4f  train %.4f  val %.4f  norm %6.3f  max %6.3f  clipped %d\n", p.Step, p.Batch, p.Train, p.Val, p.Norm, p.MaxNorm, p.Clipped))
			}
			last := log[len(log)-1]
			sample := x.TC.Sample(x.Train, c.Split.Val.List())
			want = append(want,
				fmt.Sprintf("train loss %.4f nats = %.3f bits per %s = %.3f bits per byte (a sample of %d positions)\n", last.Train, last.Train/math.Ln2, tt.unit, last.Train*c.BitsPerNat(sample), len(sample)),
				fmt.Sprintf("val   loss %.4f nats = %.3f bits per %s = %.3f bits per byte (S = 4)\n", last.Val, last.Val/math.Ln2, tt.unit, last.Val*c.BitsPerNat(c.Split.Val.List())))
			if joined := strings.Join(want, ""); got != joined {
				t.Errorf("the report is\n%s\nwant\n%s", got, joined)
			}
		})
	}
}

// TestReportEpochs: an epoch of a GPT counts the ids that its batches read against the
// train positions, not the window ends, which are far fewer where a window is about as
// long as a chunk.
func TestReportEpochs(t *testing.T) {
	dir := testutil.CorpusDir(t, abText)
	r := smallGPT()
	r.Context, r.TrainFrac, r.Steps, r.Warmup, r.Every = 900, 0.1, 1, 0, 1
	c, err := Load(dir, r)
	if err != nil {
		t.Fatal(err)
	}
	got, _ := reported(t, r, c)
	if want := fmt.Sprintf("(%.2f epochs)", float64(4*900)/float64(c.Train.Len())); !strings.Contains(got, want) {
		t.Errorf("no %q in\n%s", want, got)
	}
}

// TestReportNotes: the train line says all of train where the sample is all of it,
// and a batch of positions is an MLP's; a train fraction has its own line.
func TestReportNotes(t *testing.T) {
	dir := testutil.CorpusDir(t, abText)
	r := small()
	r.TrainFrac = 0.1
	r.Steps, r.Every, r.Clip = 2, 2, 0
	c, err := Load(dir, r)
	if err != nil {
		t.Fatal(err)
	}
	got, _ := reported(t, r, c)
	for _, want := range []string{
		fmt.Sprintf("train-frac 0.1: %d of the %d train positions, in whole chunks\n", c.Train.Len(), c.Split.Train.Len()),
		"training: 2 steps of 8 positions (0.02 epochs), lr 0.3, l2 0, seed 1\n",
		fmt.Sprintf("(all %d positions)\n", c.Train.Len()),
	} {
		if !strings.Contains(got, want) {
			t.Errorf("no %q in\n%s", want, got)
		}
	}
	if strings.Contains(got, "clip") || strings.Contains(got, "(S = ") {
		t.Errorf("an MLP without clipping: %s", got)
	}
}

// TestReportHook (step 10 of tasks/11-modern.md): a Report that the caller
// sets in x.TC is called at every point of the log, with the log's points in
// order, each after the point's line is written.
func TestReportHook(t *testing.T) {
	c, err := Load(testutil.CorpusDir(t, abText), smallGPT())
	if err != nil {
		t.Fatal(err)
	}
	x := New(smallGPT(), c)
	var b strings.Builder
	var hooked []int
	x.TC.Report = func(p trainer.Point) {
		if lines := strings.Count("\n"+b.String(), "\nstep "); lines != len(hooked)+1 {
			t.Errorf("the hook at step %d follows %d lines of the log, want %d", p.Step, lines, len(hooked)+1)
		}
		hooked = append(hooked, p.Step)
	}
	log := x.TrainAndReport(cli.NewPrinter(&b), c)
	var steps []int
	for _, p := range log {
		steps = append(steps, p.Step)
	}
	if !slices.Equal(hooked, steps) {
		t.Errorf("the hook saw the steps %v, want the log's %v", hooked, steps)
	}
}

// TestReportDiverges: a run that diverges says where it stopped, and gives no sample.
func TestReportDiverges(t *testing.T) {
	dir := testutil.CorpusDir(t, abText)
	r := small()
	r.LR = 1e30
	c, err := Load(dir, r)
	if err != nil {
		t.Fatal(err)
	}
	x := New(r, c)
	var b strings.Builder
	out := cli.NewPrinter(&b)
	log := x.TrainAndReport(out, c)
	last := log[len(log)-1]
	if err := x.PrintSample(out, c, last, []uint16{0, 0}, "", 5); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(b.String(), fmt.Sprintf("training stopped at step %d: the minibatch loss is not finite\n", last.Step)) ||
		!strings.HasSuffix(b.String(), "\nno sample from a model that diverged\n") {
		t.Errorf("the report of a run that diverged:\n%s", b.String())
	}
}

// TestReportEval (D11 and D13 of tasks/08-tinystories.md): on a corpus of
// stories the split and the train fraction say stories, the training line
// counts the micro-batches, a line says what the two samples hold and their
// seeds, and the report ends with the last point's val on its sample and then
// with all of val, of the model as trained, at the log's stride for a GPT. An
// MLP on characters says chunks, and has no stride. A run that diverges gets no
// line of all of val.
func TestReportEval(t *testing.T) {
	dir := t.TempDir()
	tokentest.Stories(t, dir, "polishstories", storyTexts(400), storiesV)
	stories := smallStories("polishstories")
	stories.TrainFrac, stories.Eval, stories.Accum = 0.5, 100, 2
	mlp := small()
	mlp.TrainFrac, mlp.Eval, mlp.Accum, mlp.Steps, mlp.Every = 0.5, 1500, 4, 4, 2
	for _, tt := range []struct {
		name, dir   string
		r           Recipe
		whole, note string // what a sample is made of, and the val lines' note after the positions
		batch       string // the batch, as the training line has it
	}{
		{"stories", dir, stories, "stories", ", S = 4", "4 windows of 8 in 2 micro-batches, from "},
		{"chunks", testutil.CorpusDir(t, abText), mlp, "chunks", "", "8 positions in 4 micro-batches ("},
	} {
		t.Run(tt.name, func(t *testing.T) {
			c, err := Load(tt.dir, tt.r)
			if err != nil {
				t.Fatal(err)
			}
			got, log := reported(t, tt.r, c)
			x := New(tt.r, c)
			trainer.Run(x.Model, c.IDs, x.Train, x.Val, x.Opt, x.TC)
			last, s, all := log[len(log)-1], c.Split, c.Split.Val.List()
			loss := x.Model.Loss(c.IDs, all)
			for _, want := range []string{
				fmt.Sprintf("\nsplit by %s from position 16: train %d, val %d, test %d positions\n",
					map[string]string{"stories": "stories", "chunks": "chunks of 1000"}[tt.whole], s.Train.Len(), s.Val.Len(), s.Test.Len()),
				fmt.Sprintf("train-frac 0.5: %d of the %d train positions, in whole %s\n", c.Train.Len(), s.Train.Len(), tt.whole),
				tt.batch,
				fmt.Sprintf("\nlog: samples of whole %s, at least %d positions each: val %d of %d, seed 4; train %d, seed 5\nstep ",
					tt.whole, tt.r.Eval, len(x.Val), s.Val.Len(), len(x.TC.TrainSample)),
				fmt.Sprintf("\nval   loss %.4f nats = %.3f bits per %s = %.3f bits per byte (a sample of %d positions%s)\n",
					last.Val, last.Val/math.Ln2, c.Unit, last.Val*c.BitsPerNat(x.Val), len(x.Val), tt.note),
				fmt.Sprintf("\nval   loss %.4f nats = %.3f bits per %s = %.3f bits per byte (all %d positions%s)\n",
					loss, loss/math.Ln2, c.Unit, loss*c.BitsPerNat(all), len(all), tt.note),
			} {
				if !strings.Contains(got, want) {
					t.Errorf("no %q in\n%s", want, got)
				}
			}
			if !strings.HasSuffix(got, fmt.Sprintf("(all %d positions%s)\n", len(all), tt.note)) {
				t.Errorf("the report ends\n%s\nwant all of val last", got)
			}
		})
	}
	mlp.LR = 1e30
	c, err := Load(testutil.CorpusDir(t, abText), mlp)
	if err != nil {
		t.Fatal(err)
	}
	if got, _ := reported(t, mlp, c); !strings.Contains(got, "training stopped") || strings.Contains(got, "(all ") {
		t.Errorf("a run that diverged reports\n%s\nwant no line of all of val", got)
	}
}

// counted is a GPT's passes that a test puts in the place of its own, as the
// GPU's model is put (step 8 of tasks/10b-gpu.md): the gpt.Model's own
// passes, each call counted, on "a test's device".
type counted struct {
	*gpt.Model
	lossGrads, losses, scores int
}

func (p *counted) LossGrad(ids []uint16, ends []int) float64 {
	p.lossGrads++
	return p.Model.LossGrad(ids, ends)
}

func (p *counted) Loss(ids []uint16, pos []int) float64 {
	p.losses++
	return p.Model.Loss(ids, pos)
}

func (p *counted) LossAt(ids []uint16, pos []int, s int) float64 {
	p.scores++
	return p.Model.LossAt(ids, pos, s)
}

func (p *counted) LossesAt(ids []uint16, pos []int, s int) []float64 {
	p.scores++
	return p.Model.LossesAt(ids, pos, s)
}

func (p *counted) Device() string { return "a test's device" }

// TestReportPasses (step 8 of tasks/10b-gpu.md): a run with Passes trains and
// scores through them. On stories at Eval > 0, in 2 micro-batches of 6
// steps, LossGrad runs 12 times and Loss twice at each of the 3 points and
// once for all of val; the model's own passes run none. The report is the
// one without Passes, to the byte, but for the line of the device after the
// model's, since these passes are the model's. Scorer is the Passes, and
// without them the gpt.Model.
func TestReportPasses(t *testing.T) {
	dir := t.TempDir()
	tokentest.Stories(t, dir, "polishstories", storyTexts(400), storiesV)
	r := smallStories("polishstories")
	r.Eval, r.Accum = 100, 2
	c, err := Load(dir, r)
	if err != nil {
		t.Fatal(err)
	}
	plain, _ := reported(t, r, c)
	x := New(r, c)
	if s := x.Scorer(); s != Scorer(x.Model.(*gpt.Model)) {
		t.Errorf("Scorer without Passes is %T, want the gpt.Model", s)
	}
	p := &counted{Model: x.Model.(*gpt.Model)}
	x.Passes, x.Model = p, &counted{Model: p.Model} // the model's own passes, counted apart
	var b strings.Builder
	x.TrainAndReport(cli.NewPrinter(&b), c)
	model := fmt.Sprintf("model: %s: %d parameters\n", r.Shape(), p.NumParams())
	if want := strings.Replace(plain, model, model+"passes on a test's device, the optimizer and the samples on the CPU\n", 1); b.String() != want {
		t.Errorf("the report with Passes is\n%s\nwant\n%s", b.String(), want)
	}
	if own := x.Model.(*counted); p.lossGrads != 12 || p.losses != 7 || own.lossGrads+own.losses != 0 {
		t.Errorf("LossGrad and Loss ran %d and %d times through Passes, and %d and %d through the model; want 12, 7, 0 and 0",
			p.lossGrads, p.losses, own.lossGrads, own.losses)
	}
	if s := x.Scorer(); s != Scorer(p) {
		t.Errorf("Scorer with Passes is %T, want the Passes", s)
	}
}

// TestReportClock (D16 of tasks/08-tinystories.md): with a clock each line of the
// log ends with the time since training began and the ids per second of the steps
// alone, without the time of the points; the first line has no speed. The clock
// here reads n² seconds at its n-th call, so every interval differs: the start
// reads 0, the point of step 0 1, the steps 4, 9 and 16, the point of step 3 25,
// and the steps 36, 49 and 64, the point of step 6 81. The steps of the first
// three take 3 + 5 + 7 = 15 s and of the next three 11 + 13 + 15 = 39 s, so at 32
// characters a step the speeds are 96/15 and 192/54. Every call after the start
// reads 0.4 s more, which leaves the intervals of the steps as they are and the
// times since the start 1.4, 25.4 and 81.4 s, which the lines round to the
// second. Without a clock the lines are as they were.
func TestReportClock(t *testing.T) {
	c, err := Load(testutil.CorpusDir(t, abText), smallGPT())
	if err != nil {
		t.Fatal(err)
	}
	x := New(smallGPT(), c)
	calls := 0
	x.Clock = func() time.Time {
		defer func() { calls++ }()
		return time.Unix(0, 0).Add(time.Duration(calls*calls)*time.Second + time.Duration(min(calls, 1))*400*time.Millisecond)
	}
	var b strings.Builder
	log := x.TrainAndReport(cli.NewPrinter(&b), c)
	var lines []string
	for _, line := range strings.Split(b.String(), "\n") {
		if strings.HasPrefix(line, "step ") {
			lines = append(lines, line)
		}
	}
	plain, _ := reported(t, smallGPT(), c)
	for k, suffix := range []string{"  1s", "  25s  6 characters/s", "  1m21s  4 characters/s"} {
		p := log[k]
		want := fmt.Sprintf("step %d  batch %6.4f  train %.4f  val %.4f  norm %6.3f  max %6.3f  clipped %d",
			p.Step, p.Batch, p.Train, p.Val, p.Norm, p.MaxNorm, p.Clipped)
		if k >= len(lines) || lines[k] != want+suffix || !strings.Contains(plain, "\n"+want+"\n") {
			t.Errorf("line %d with a clock %q, want %q, and without one the same line bare", k, lines[min(k, len(lines)-1)], want+suffix)
		}
	}
	if calls != 10 {
		t.Errorf("the clock was read %d times, want 10: the start, 3 points and 6 steps", calls)
	}
}

// TestPrintSample: a sample is the model's, drawn with the seed + 2, decoded, and
// counted in the corpus's unit; a prompt shows quoted. An untrained model on tokens
// emits half of a character, which shows as U+FFFD, so what a report prints is UTF-8.
func TestPrintSample(t *testing.T) {
	dir := testutil.CorpusDir(t, abText)
	tokentest.Files(t, dir, abText, tokensV)
	for _, tt := range []struct {
		name  string
		base  func() Recipe
		unit  string
		valid bool // whether the decoded sample is UTF-8 already
	}{{"characters", smallGPT, "character", true}, {"tokens", smallTokens, "token", false}} {
		t.Run(tt.name, func(t *testing.T) {
			r := tt.base()
			r.Steps, r.Warmup = 0, 0
			c, err := Load(dir, r)
			if err != nil {
				t.Fatal(err)
			}
			x := New(r, c)
			var b strings.Builder
			out := cli.NewPrinter(&b)
			start := []uint16{0}
			if err := x.PrintSample(out, c, trainer.Point{}, start, "\n", 40); err != nil {
				t.Fatal(err)
			}
			text, err := c.Tok.Decode(dataset.Ints(x.Model.Sample(tensor.NewRNG(3), start, 40, nil)))
			if err != nil {
				t.Fatal(err)
			}
			if utf8.ValidString(text) != tt.valid {
				t.Fatalf("the decoded sample %q: UTF-8 %v, want %v", text, !tt.valid, tt.valid)
			}
			want := fmt.Sprintf("\nsample of 40 %ss after %q, seed 3:\n%s\n", tt.unit, "\n", strings.ToValidUTF8(text, "\uFFFD"))
			if got := b.String(); got != want || !utf8.ValidString(got) {
				t.Errorf("the sample is %q, want %q", got, want)
			}
		})
	}
}

// TestWriteFiles: the CSV is trainer.WriteCSV of the log and the chart plot.Lines of
// its three losses, each only if named, and a failure to write is returned.
func TestWriteFiles(t *testing.T) {
	dir := testutil.CorpusDir(t, abText)
	r := smallGPT()
	c, err := Load(dir, r)
	if err != nil {
		t.Fatal(err)
	}
	x := New(r, c)
	log := trainer.Run(x.Model, c.IDs, x.Train, c.Split.Val.List(), x.Opt, x.TC)
	out := t.TempDir()
	csv, svg := filepath.Join(out, "loss.csv"), filepath.Join(out, "loss.svg")
	if err := x.WriteFiles("", "", c, log); err != nil {
		t.Fatal(err)
	}
	if err := x.WriteFiles(csv, svg, c, log); err != nil {
		t.Fatal(err)
	}
	var want strings.Builder
	if err := trainer.WriteCSV(&want, log); err != nil {
		t.Fatal(err)
	}
	if got, err := os.ReadFile(csv); err != nil || string(got) != want.String() {
		t.Errorf("the CSV is\n%s (%v)\nwant\n%s", got, err, want.String())
	}
	var steps, batch, train, val []float64
	for _, p := range log {
		steps, batch, train, val = append(steps, float64(p.Step)), append(batch, p.Batch), append(train, p.Train), append(val, p.Val)
	}
	want.Reset()
	const title = "GPT on shakespeare: T = 8, d = 8, h = 2, L = 2, AdamW, β₂ 0.999, lr 0.003"
	series := []plot.Series{{Name: "batch", Y: batch}, {Name: "train", Y: train}, {Name: "val", Y: val}}
	if err := plot.Lines(&want, title, "step", "loss (nats)", steps, series); err != nil {
		t.Fatal(err)
	}
	if got, err := os.ReadFile(svg); err != nil || string(got) != want.String() {
		t.Errorf("the chart is not plot.Lines of the log's three losses (%v)", err)
	}
	bad := filepath.Join(out, "missing", "file")
	if err := x.WriteFiles(bad, "", c, log); err == nil {
		t.Error("a CSV in a missing directory: no error")
	}
	if err := x.WriteFiles("", bad, c, log); err == nil {
		t.Error("a chart in a missing directory: no error")
	}
}

// TestPrintPartPerplexity (derivation 9 of tasks/09-inference.md): a loss of
// ln 4 nats is 2 bits per character, as uncertain as a fair choice among 4, and
// over letters of two bytes it is 1 bit per byte, a choice among 2 per byte. A
// line without Perplexity says none.
func TestPrintPartPerplexity(t *testing.T) {
	c, err := Load(testutil.CorpusDir(t, abText), small())
	if err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct {
		pos  []int
		ppl  bool
		want string
	}{
		{[]int{1, 2}, true, "test  loss 1.3863 nats = 2.000 bits per character = 2.000 bits per byte, perplexity 4.000 per character = 4.000 per byte (note)\n"},
		{[]int{0, 3}, true, "test  loss 1.3863 nats = 2.000 bits per character = 1.000 bits per byte, perplexity 4.000 per character = 2.000 per byte (note)\n"},
		{[]int{1, 2}, false, "test  loss 1.3863 nats = 2.000 bits per character = 2.000 bits per byte (note)\n"},
	} {
		var b strings.Builder
		c.PrintPart(cli.NewPrinter(&b), Part{Name: "test", Nats: math.Log(4), Pos: tt.pos, Note: " (note)", Perplexity: tt.ppl})
		if b.String() != tt.want {
			t.Errorf("positions %v, perplexity %v:\n%q\nwant\n%q", tt.pos, tt.ppl, b.String(), tt.want)
		}
	}
}

// TestMeanError (derivation 10 of tasks/09-inference.md), by hand: the losses 1,
// 1, 3, 3 have μ = 2 and s = 1. In two segments of two the error is that of two
// positions, √(2/1 · (2² + 2²)/4²) = 1; in four segments of one it is √(4/3 ·
// 4/16); two segments of the same mean have none. Segments are told by starts,
// of any length, and a position on a start is in the segment it starts. One
// segment gives NaN, and a loss of +Inf an infinite mean.
func TestMeanError(t *testing.T) {
	for _, tt := range []struct {
		name         string
		starts, pos  []int
		losses       []float64
		mean, wantSE float64
	}{
		{"two segments, each of one loss", []int{0, 10}, []int{0, 1, 10, 11}, []float64{1, 1, 3, 3}, 2, 1},
		{"two segments of the same mean", []int{0, 10}, []int{0, 1, 10, 11}, []float64{1, 3, 1, 3}, 2, 0},
		{"four segments", []int{0, 5, 10, 15}, []int{0, 6, 10, 16}, []float64{1, 1, 3, 3}, 2, math.Sqrt(1.0 / 3)},
		// Segments 0, 0, 1, 2: −2, 1, 1, so 3/2 · 6/16.
		{"three segments of different sizes", []int{0, 3, 6}, []int{0, 1, 3, 7}, []float64{1, 1, 3, 3}, 2, 0.75},
		// Positions 3 and 4 open segments 1 and 2, and 8 is in 2: S − nμ = 2 and −2, so 2/1 · 8/9.
		{"positions on the starts", []int{0, 3, 4, 9}, []int{3, 4, 8}, []float64{4, 1, 1}, 2, 4.0 / 3},
		// The segments that pos touches, 0 and 2, not the 3 of starts: −½ and ½, so 2/1 · ½/2².
		{"a segment with no position", []int{0, 2, 4}, []int{0, 4}, []float64{1, 2}, 1.5, 0.5},
		// Their deviations add up to 5.6e-17 in float64, not 0, so K/(K−1) = 1/0 alone would give +Inf.
		{"one segment", []int{0, 10}, []int{1, 2, 3}, []float64{0.1, 0.2, 0.7}, 1.0 / 3, math.NaN()},
		{"a loss of +Inf", []int{0, 10}, []int{1, 11}, []float64{1, math.Inf(1)}, math.Inf(1), math.NaN()},
	} {
		mean, se := (&Corpus{Starts: tt.starts}).MeanError(tt.pos, tt.losses)
		if !testutil.Same(mean, tt.mean) || !(math.Abs(se-tt.wantSE) <= 1e-15) && !(math.IsNaN(se) && math.IsNaN(tt.wantSE)) {
			t.Errorf("%s: MeanError = %v, %v, want %v, %v", tt.name, mean, se, tt.mean, tt.wantSE)
		}
	}
	for _, tt := range []struct {
		name   string
		pos    []int
		losses []float64
		want   string
	}{
		{"no position", nil, nil, "recipe: MeanError: 0 losses of 0 positions"},
		{"a loss short", []int{1, 2}, []float64{1}, "recipe: MeanError: 1 losses of 2 positions"},
		{"a position twice", []int{1, 2, 2}, []float64{1, 1, 1}, "recipe: MeanError: position 2 after 2"},
		{"descending", []int{2, 1}, []float64{1, 1}, "recipe: MeanError: position 1 after 2"},
	} {
		testutil.MustPanicWith(t, tt.name, tt.want, func() { (&Corpus{Starts: []int{0}}).MeanError(tt.pos, tt.losses) })
	}
}

// TestPrintTest (D9, D10 and derivation 10 of tasks/09-inference.md): on a random
// text of 30 chunks, 3 in val, 3 in test and half of the rest kept for train, the
// lines of test are the model's loss on all of test, the mean of what losses gives
// there, in bits per byte over test's bytes (ą takes two), with its perplexity and
// the note; the counted bigram of the baseline, counted on the kept chunks at its
// α, on test; and test − val of both, with the standard error of each split by
// chunks of 1000 characters, as chunkSE of tasks/04-mlp.md computed it, and that
// of test alone. losses is called on val, then on test. On a corpus of stories the
// error is by stories.
func TestPrintTest(t *testing.T) {
	var text strings.Builder
	for _, id := range testutil.RandomText(tensor.NewRNG(1), 30000, 3) {
		text.WriteString([]string{"\n", "b", "ą"}[id]) // the ids of tokenizer.NewChar
	}
	r := small()
	r.TrainFrac = 0.5 // the bigram is counted on the train chunks that the run keeps, as the baseline's line has it
	c, err := Load(testutil.CorpusDir(t, text.String()), r)
	if err != nil {
		t.Fatal(err)
	}
	val, test := c.Split.Val.List(), c.Split.Test.List()
	scores := func(pos []int) []float64 { // a model whose loss changes from chunk to chunk and within one
		l := make([]float64, len(pos))
		for k, p := range pos {
			l[k] = float64(c.IDs[p]) + float64(p%1000)/1000
		}
		return l
	}
	_, alpha := c.Baseline()
	p := bigram.CountAt(dataset.Ints(c.IDs), c.Train.List(), 3).Probs(alpha)
	counted := func(pos []int) []float64 {
		l := make([]float64, len(pos))
		for k, t := range pos {
			l[k] = -math.Log(float64(p.Data[int(c.IDs[t-1])*3+int(c.IDs[t])]))
		}
		return l
	}
	byChunks := func(pos []int, losses func([]int) []float64) (mean, se float64) {
		l, dev := losses(pos), map[int]float64{}
		for _, x := range l {
			mean += x
		}
		mean /= float64(len(l))
		for k, p := range pos {
			dev[p/1000] += l[k] - mean
		}
		var sum float64
		for _, d := range dev {
			sum += d * d
		}
		n, k := float64(len(l)), float64(len(dev))
		return mean, math.Sqrt(k/(k-1)*sum) / n
	}
	bytes := len(test)
	for _, p := range test {
		if c.IDs[p] == 2 {
			bytes++
		}
	}
	mv, sv := byChunks(val, scores)
	mt, st := byChunks(test, scores)
	bv, bsv := byChunks(val, counted)
	bt, bst := byChunks(test, counted)
	if !(math.Abs(mt-mv) >= 1e-4 && math.Abs(bt-bv) >= 1e-4) { // printed to 4 decimals, so a swap shows
		t.Fatalf("test − val %v and %v: the lines cannot tell val from test", mt-mv, bt-bv)
	}
	bpb := mt / math.Ln2 * float64(len(test)) / float64(bytes)
	gm, gb := math.Hypot(sv, st), math.Hypot(bsv, bst)
	want := fmt.Sprintf("test  loss %.4f nats = %.3f bits per character = %.3f bits per byte, perplexity %.3f per character = %.3f per byte (S = 3)\n",
		mt, mt/math.Ln2, bpb, math.Exp(mt), math.Exp2(bpb)) +
		fmt.Sprintf("baseline: the counted bigram, alpha = %v: test %.4f\n", alpha, bt) +
		fmt.Sprintf("test - val of the model:  %+.4f nats, standard error %.4f by chunks (%+.1f SE), of test alone %.4f\n", mt-mv, gm, (mt-mv)/gm, st) +
		fmt.Sprintf("test - val of the bigram: %+.4f nats, standard error %.4f by chunks (%+.1f SE), of test alone %.4f\n", bt-bv, gb, (bt-bv)/gb, bst)
	var calls [][]int
	var b strings.Builder
	c.PrintTest(cli.NewPrinter(&b), func(pos []int) []float64 { calls = append(calls, pos); return scores(pos) }, " (S = 3)")
	if b.String() != want {
		t.Errorf("PrintTest:\n%s\nwant\n%s", b.String(), want)
	}
	if len(calls) != 2 || !slices.Equal(calls[0], val) || !slices.Equal(calls[1], test) {
		t.Errorf("losses was called on %d parts, want val and then test", len(calls))
	}

	dir := t.TempDir()
	tokentest.Stories(t, dir, "polishstories", storyTexts(400), storiesV)
	if c, err = Load(dir, smallStories("polishstories")); err != nil {
		t.Fatal(err)
	}
	b.Reset()
	c.PrintTest(cli.NewPrinter(&b), func(pos []int) []float64 { return make([]float64, len(pos)) }, "")
	if got := b.String(); strings.Count(got, " by stories (") != 2 {
		t.Errorf("on stories:\n%s\nwant both errors by stories", got)
	}
}
