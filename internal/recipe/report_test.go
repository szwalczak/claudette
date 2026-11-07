package recipe

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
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
			text, err := c.Tok.Decode(dataset.Ints(x.Model.Sample(tensor.NewRNG(3), start, 40)))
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
