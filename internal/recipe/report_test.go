package recipe

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
	"unicode/utf8"

	"llm/internal/cli"
	"llm/internal/dataset"
	"llm/internal/plot"
	"llm/internal/tensor"
	"llm/internal/testutil"
	"llm/internal/tokenizer/tokentest"
	"llm/internal/trainer"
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
