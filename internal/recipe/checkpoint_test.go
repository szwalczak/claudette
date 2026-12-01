package recipe

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"tolk/internal/cli"
	"tolk/internal/gpt"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
	"tolk/internal/trainer"
)

// ckptRecipes are the recipes of the tests of checkpoints (done-when 4 of
// tasks/08-tinystories.md): a GPT with dropout, in 2 micro-batches, under AdamW,
// whose log scores samples, and an MLP of two layers with BatchNorm under SGD
// with momentum and L2, whose log scores all of val and a random train sample;
// 40 steps each, with a point every 10.
func ckptRecipes() []Recipe {
	g := smallGPT()
	g.Dropout, g.Accum, g.Steps, g.Warmup, g.Every, g.Eval = 0.1, 2, 40, 5, 10, 2000
	m := small()
	m.Layers, m.Norm, m.Act, m.LR, m.Momentum, m.L2, m.Steps, m.Every = 2, "batch", "gelu", 0.05, 0.9, 1e-3, 40, 10
	return []Recipe{g, m}
}

// bf16Weights is ckptRecipes' GPT without dropout, its weights stored in bf16
// and rounded stochastically (D12 of tasks/11-modern.md): the precision whose
// rounding draws bits, from the steps of its AdamW.
func bf16Weights() Recipe {
	r := ckptRecipes()[0]
	r.Dropout, r.Precision = 0, "bf16-weights-sr"
	return r
}

// trained trains x on c by trainer.Run with x.TC, writing its checkpoint at every
// point into path, and closing Done after the point at step stop (−1: never). It
// returns the log as CSV.
func trained(t *testing.T, x *Run, c *Corpus, path string, stop int) []byte {
	t.Helper()
	done := make(chan struct{})
	x.TC.Done = done
	x.TC.Report = func(p trainer.Point) {
		if p.Step == stop {
			close(done)
		}
	}
	x.TC.Save = func(st trainer.State) error { return x.WriteCheckpoint(path, st) }
	var b bytes.Buffer
	if err := trainer.WriteCSV(&b, trainer.Run(x.Model, c.IDs, x.Train, x.Val, x.Opt, x.TC)); err != nil {
		t.Fatal(err)
	}
	return b.Bytes()
}

// TestResume (done-when 4 and derivation 7 of tasks/08-tinystories.md): a run
// stopped after its point at step 0, 10, 20, 30 or 40, and resumed from the
// checkpoint written there, writes the CSV of the run straight through, to the
// byte, and the checkpoint it writes at the end is that run's, to the byte: the
// same weights, moments, generators and log. It holds for a GPT with dropout in
// 2 micro-batches under AdamW, for an MLP with BatchNorm under SGD with
// momentum, and for a GPT whose weights are stored in bf16 and rounded
// stochastically, by bits of AdamW's step count (step 10 of
// tasks/11-modern.md). The header says the recipe, the step and the log so far
// as CSV. A run resumed from its last point takes no step and writes no
// checkpoint.
func TestResume(t *testing.T) {
	dir := testutil.CorpusDir(t, abText)
	for _, r := range append(ckptRecipes(), bf16Weights()) {
		t.Run(r.Model+r.Precision, func(t *testing.T) {
			c, err := Load(dir, r)
			if err != nil {
				t.Fatal(err)
			}
			tmp := t.TempDir()
			straight := filepath.Join(tmp, "straight.ckpt")
			want := trained(t, New(r, c), c, straight, -1)
			wantFile, err := os.ReadFile(straight)
			if err != nil {
				t.Fatal(err)
			}
			for _, stop := range []int{0, 10, 20, 30, 40} {
				path := filepath.Join(tmp, fmt.Sprintf("stopped-%d.ckpt", stop))
				short := trained(t, New(r, c), c, path, stop)
				b, err := os.ReadFile(path)
				if err != nil {
					t.Fatal(err)
				}
				if h, _, err := readHeader(b); err != nil || h.Recipe != r || h.Step != stop || h.Log != string(short) || !bytes.HasPrefix(want, short) {
					t.Errorf("stopped at step %d: the header has the recipe %+v at step %d with the log\n%s(%v)\nwant %+v and the log of the run so far\n%s",
						stop, h.Recipe, h.Step, h.Log, err, r, short)
				}
				x, again, err := Resume(path, dir)
				if err != nil {
					t.Fatal(err)
				}
				resumed := filepath.Join(tmp, fmt.Sprintf("resumed-%d.ckpt", stop))
				if got := trained(t, x, again, resumed, -1); !bytes.Equal(got, want) {
					t.Errorf("resumed at step %d, the log\n%s\nwant the run's straight through\n%s", stop, got, want)
				}
				end, err := os.ReadFile(resumed)
				if stop == r.Steps {
					if !errors.Is(err, fs.ErrNotExist) {
						t.Errorf("resumed at the last step, the run wrote a checkpoint: %v", err)
					}
				} else if !bytes.Equal(end, wantFile) {
					t.Errorf("resumed at step %d, the last checkpoint differs from the run's straight through (%v)", stop, err)
				}
			}
		})
	}
}

// TestResumeGrown (step 4 of tasks/12-finetune.md): a run whose model is a
// GPT of V − 3 ids grown by 3 rows at the mean (gpt.Model.Grow), as a
// fine-tune's is, writes checkpoints that Resume reads into New's model of V
// ids, with no trace of the model it grew from. At step 0 the model read back
// is the grown one, to the bit (gpt's TestGrow checks its new rows at the
// mean); a run stopped after its point at step 0 or 20 and resumed writes the
// log of the run straight through, and its last checkpoint, to the byte.
// ckptRecipes' GPT, with dropout in 2 micro-batches, on a text of 8
// characters, V = 8 grown from 5.
func TestResumeGrown(t *testing.T) {
	dir, tmp := testutil.CorpusDir(t, strings.Repeat("abcdefg\n", 1500)), t.TempDir()
	r := ckptRecipes()[0]
	c, err := Load(dir, r)
	if err != nil {
		t.Fatal(err)
	}
	grown := func() *Run {
		x := New(r, c)
		m := gpt.New(r.gptConfig(c.Tok.Size()-3), tensor.NewRNG(r.Seed))
		m.Grow(3)
		x.Model = m
		x.Opt, x.Name, x.Decay = r.optimizer(m.Params())
		return x
	}
	x := grown()
	var start [][]float32
	for _, p := range x.Model.Params() {
		start = append(start, slices.Clone(p.W.Data))
	}
	straight := filepath.Join(tmp, "straight.ckpt")
	want := trained(t, x, c, straight, -1)
	wantFile, err := os.ReadFile(straight)
	if err != nil {
		t.Fatal(err)
	}
	for _, stop := range []int{0, 20} {
		path := filepath.Join(tmp, fmt.Sprintf("stopped-%d.ckpt", stop))
		trained(t, grown(), c, path, stop)
		y, again, err := Resume(path, dir)
		if err != nil {
			t.Fatal(err)
		}
		if stop == 0 {
			for i, p := range y.Model.Params() {
				if !testutil.SameBits(p.W.Data, start[i]) {
					t.Errorf("read back at step 0, parameter %d is not the grown model's", i)
				}
			}
		}
		resumed := filepath.Join(tmp, fmt.Sprintf("resumed-%d.ckpt", stop))
		if got := trained(t, y, again, resumed, -1); !bytes.Equal(got, want) {
			t.Errorf("resumed at step %d, the log\n%s\nwant the run's straight through\n%s", stop, got, want)
		}
		if end, err := os.ReadFile(resumed); err != nil || !bytes.Equal(end, wantFile) {
			t.Errorf("resumed at step %d, the last checkpoint differs from the run's straight through (%v)", stop, err)
		}
	}
}

// TestResumeKilled: a run killed while it writes a checkpoint leaves path.part
// cut short and path as it was. Resume reads path, at its step, and the run
// resumed from it writes the log of the run straight through and its last
// checkpoint, over the .part file. A checkpoint that cannot be written is an
// error, and leaves the one before as it was; so is one whose recipe JSON cannot
// write, with a NaN.
func TestResumeKilled(t *testing.T) {
	dir, tmp := testutil.CorpusDir(t, abText), t.TempDir()
	r := ckptRecipes()[0]
	c, err := Load(dir, r)
	if err != nil {
		t.Fatal(err)
	}
	straight, path := filepath.Join(tmp, "straight.ckpt"), filepath.Join(tmp, "run.ckpt")
	want := trained(t, New(r, c), c, straight, -1)
	trained(t, New(r, c), c, path, 20)
	before, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path+".part", before[:len(before)/2], 0o644); err != nil {
		t.Fatal(err)
	}
	x, c, err := Resume(path, dir)
	if err != nil || x.TC.From.Step != 20 {
		t.Fatalf("Resume beside a .part file: %v, want the checkpoint at step 20", err)
	}

	if err := os.Remove(path + ".part"); err != nil {
		t.Fatal(err)
	}
	if err := os.Mkdir(path+".part", 0o755); err != nil { // which a file cannot be created over
		t.Fatal(err)
	}
	if err := x.WriteCheckpoint(path, *x.TC.From); err == nil {
		t.Error("WriteCheckpoint over a directory .part: no error")
	}
	if after, err := os.ReadFile(path); err != nil || !bytes.Equal(after, before) {
		t.Errorf("a checkpoint that failed changed the one before (%v)", err)
	}

	if err := os.WriteFile(path+".part", before[:len(before)/3], 0o644); err != nil {
		t.Fatal(err)
	}
	if got := trained(t, x, c, path, -1); !bytes.Equal(got, want) {
		t.Errorf("resumed beside a .part file, the log\n%s\nwant\n%s", got, want)
	}
	end, err := os.ReadFile(path)
	if wantEnd, _ := os.ReadFile(straight); err != nil || !bytes.Equal(end, wantEnd) {
		t.Errorf("the last checkpoint over a .part file differs from the run's straight through (%v)", err)
	}
	if _, err := os.Stat(path + ".part"); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("the .part file is left: %v", err)
	}
	if err := x.WriteCheckpoint(filepath.Join(tmp, "missing", "run.ckpt"), *x.TC.From); err == nil {
		t.Error("WriteCheckpoint in a missing directory: no error")
	}
	x.Recipe.LR = math.NaN()
	if err := x.WriteCheckpoint(path, *x.TC.From); err == nil || !strings.Contains(err.Error(), "unsupported value: NaN") {
		t.Errorf("WriteCheckpoint of a recipe with a NaN: %v, want JSON's error", err)
	}
}

// checkpoints returns the checkpoints of ckptRecipes' GPT and MLP, each at its
// point at step 10, as bytes, and the directory of their corpus.
func checkpoints(t *testing.T) (gptFile, mlpFile []byte, dir string) {
	t.Helper()
	dir, tmp := testutil.CorpusDir(t, abText), t.TempDir()
	var files [][]byte
	for k, r := range ckptRecipes() {
		c, err := Load(dir, r)
		if err != nil {
			t.Fatal(err)
		}
		path := filepath.Join(tmp, fmt.Sprint(k))
		trained(t, New(r, c), c, path, 10)
		b, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		files = append(files, b)
	}
	return files[0], files[1], dir
}

// rewritten returns the checkpoint b with its header changed by change.
func rewritten(t *testing.T, b []byte, change func(h *ckptHeader)) []byte {
	t.Helper()
	h, data, err := readHeader(b)
	if err != nil {
		t.Fatal(err)
	}
	change(&h)
	head, err := json.Marshal(h)
	if err != nil {
		t.Fatal(err)
	}
	return withHeader(head, data)
}

// withHeader returns a checkpoint of the header head and the data after it.
func withHeader(head, data []byte) []byte {
	b := binary.LittleEndian.AppendUint32([]byte(ckptMagic), uint32(len(head)))
	return append(append(b, head...), data...)
}

// offsets returns where the data of the checkpoint b starts and where its
// weights end, by the shapes of its header.
func offsets(t *testing.T, b []byte) (data, weights int) {
	t.Helper()
	h, rest, err := readHeader(b)
	if err != nil {
		t.Fatal(err)
	}
	data = len(b) - len(rest)
	weights = data
	for _, shape := range h.Shapes {
		n := 4 // bytes of a float32
		for _, d := range shape {
			n *= d
		}
		weights += n
	}
	return data, weights
}

// TestResumeErrors: Resume refuses a file that is not a checkpoint, is cut short
// anywhere or is longer than its parts, a header that is not its JSON, a recipe
// that fails Check, shapes of parameters or lengths of running averages that are
// not those of the recipe's model, a generator of masks where the model draws
// none and none where it does, a generator, an optimizer's state or a log that
// does not read, and a state at a step that its log does not end at. Each error
// names the file and says what is wrong; a missing file and a missing corpus are
// the errors of reading them.
func TestResumeErrors(t *testing.T) {
	g, m, dir := checkpoints(t)
	head, weights := offsets(t, g)
	_, mWeights := offsets(t, m)
	tmp := t.TempDir()
	for _, tt := range []struct {
		name string
		b    []byte
		want string
	}{
		{"empty", nil, `not a checkpoint: it does not start with "LLMCKPT1\n"`},
		{"another magic", append([]byte("LLMCKPT2\n"), g[len(ckptMagic):]...), "not a checkpoint"},
		{"the magic alone", g[:len(ckptMagic)], "the checkpoint's header is cut short"},
		{"half the header", g[:head/2], "the checkpoint's header is cut short"},
		{"a length a byte short of the header", withHeader(g[len(ckptMagic)+4:head-1], g[head-1:]), "the checkpoint's header: unexpected end of JSON input"},
		{"a header that is not JSON", withHeader([]byte("[1]"), g[head:]), "the checkpoint's header: json: cannot unmarshal array"},
		{"a recipe that fails Check", rewritten(t, g, func(h *ckptHeader) { h.Recipe.Batch = 0 }), "the checkpoint's recipe: batch = 0, want ≥ 1"},
		{"another model", rewritten(t, g, func(h *ckptHeader) { h.Recipe.Emb = 16 }), "the checkpoint's parameters have the shapes [[3 8] [8 8]"},
		{"a parameter less", rewritten(t, g, func(h *ckptHeader) { h.Shapes = h.Shapes[1:] }), "the checkpoint's parameters have the shapes [[8 8]"},
		{"a running average less", rewritten(t, m, func(h *ckptHeader) { h.Running = h.Running[1:] }),
			"the checkpoint has running averages of the lengths [4 4 4], and the recipe's model [4 4 4 4]"},
		{"no masks for a GPT that draws them", rewritten(t, g, func(h *ckptHeader) { h.Masks = nil }),
			"the checkpoint has a generator of masks: false, and the recipe's model draws masks: true"},
		{"masks for an MLP", rewritten(t, m, func(h *ckptHeader) { h.Masks = h.Batches }), "generator of masks: true, and the recipe's model draws masks: false"},
		{"masks that do not read", rewritten(t, g, func(h *ckptHeader) { h.Masks = []byte("pcg:") }), "the checkpoint's masks: tensor: RNG: 4 bytes of state"},
		{"weights cut short", g[:(head+weights)/2], "the checkpoint's weights are cut short: unexpected EOF"},
		{"no weights", g[:head], "the checkpoint's weights are cut short: EOF"},
		{"running averages cut short", m[:mWeights+12], "the checkpoint's running averages are cut short"},
		{"no optimizer", g[:weights], `the checkpoint's optimizer: optim: Adam: the state does not start with "adam:"`},
		{"the optimizer cut short", g[:len(g)-1], "the checkpoint's optimizer: optim: Adam: "},
		{"a byte more", append(append([]byte(nil), m...), 0), "the checkpoint's optimizer: optim: SGD: "},
		{"a log that does not read", rewritten(t, g, func(h *ckptHeader) { h.Log = "step\n0\n" }), "the checkpoint's log: trainer: the log's CSV does not start with"},
		{"batches that do not read", rewritten(t, g, func(h *ckptHeader) { h.Batches = nil }), "the checkpoint's loop: tensor: RNG: 0 bytes of state"},
		{"a step past its log", rewritten(t, g, func(h *ckptHeader) { h.Step = 20 }), "the checkpoint's loop: the log of the state ends at step 10"},
	} {
		path := filepath.Join(tmp, strings.ReplaceAll(tt.name, " ", "-"))
		if err := os.WriteFile(path, tt.b, 0o644); err != nil {
			t.Fatal(err)
		}
		x, c, err := Resume(path, dir)
		if err == nil || !strings.Contains(err.Error(), tt.want) || !strings.HasPrefix(err.Error(), path+": ") || x != nil || c != nil {
			t.Errorf("%s: Resume = %v, want an error of %s containing %q", tt.name, err, path, tt.want)
		}
	}
	path := filepath.Join(tmp, "good")
	if err := os.WriteFile(path, g, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, _, err := Resume(path, tmp); err == nil || !strings.Contains(err.Error(), "(run go run ./cmd/fetch)") {
		t.Errorf("Resume without the corpus: %v, want Load's error", err)
	}
	if _, _, err := Resume(filepath.Join(tmp, "missing"), dir); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("Resume of a missing file: %v", err)
	}
}

// TestReportResume: the report of a resumed run is the report of the run
// straight through with its lines up to the checkpoint's replaced by the step it
// resumes at. With a clock, its speed counts the steps since: the clock reads
// one second more at every call, so the three steps after step 3 take 3 s, and
// the line of step 6 says 4 s and 32 characters a second, 3 windows of 32. A
// Save that fails ends the report without all of val, which a model of the last
// step alone gets.
func TestReportResume(t *testing.T) {
	dir := testutil.CorpusDir(t, abText)
	r := smallGPT()
	c, err := Load(dir, r)
	if err != nil {
		t.Fatal(err)
	}
	straight, log := reported(t, r, c)
	path := filepath.Join(t.TempDir(), "run.ckpt")
	trained(t, New(r, c), c, path, 3)
	x, c, err := Resume(path, dir)
	if err != nil {
		t.Fatal(err)
	}
	var b strings.Builder
	x.TrainAndReport(cli.NewPrinter(&b), c)
	cut := strings.Index(straight, "\nstep 0 ") + 1
	lines := straight[cut : strings.Index(straight, "\nstep 6 ")+1]
	if want := strings.Replace(straight, lines, "resumed at step 3\n", 1); b.String() != want {
		t.Errorf("the report of a resumed run\n%s\nwant\n%s", b.String(), want)
	}

	x, c, err = Resume(path, dir)
	if err != nil {
		t.Fatal(err)
	}
	calls := 0
	x.Clock = func() time.Time {
		defer func() { calls++ }()
		return time.Unix(int64(calls), 0)
	}
	b.Reset()
	x.TrainAndReport(cli.NewPrinter(&b), c)
	p := log[2]
	if want := fmt.Sprintf("step %d  batch %6.4f  train %.4f  val %.4f  norm %6.3f  max %6.3f  clipped %d  4s  32 characters/s\n",
		p.Step, p.Batch, p.Train, p.Val, p.Norm, p.MaxNorm, p.Clipped); !strings.Contains(b.String(), "\nresumed at step 3\n"+want) {
		t.Errorf("the report of a resumed run with a clock\n%s\nwant the line\n%s", b.String(), want)
	}

	m := small()
	m.Eval, m.Steps, m.Every = 1500, 4, 2
	c, err = Load(dir, m)
	if err != nil {
		t.Fatal(err)
	}
	x = New(m, c)
	x.TC.Save = func(st trainer.State) error {
		if st.Step == 2 {
			return errors.New("disk full")
		}
		return nil
	}
	b.Reset()
	x.TrainAndReport(cli.NewPrinter(&b), c)
	if got := b.String(); !strings.Contains(got, "\nstep 2 ") || strings.Contains(got, "\nstep 4 ") || strings.Contains(got, "(all ") {
		t.Errorf("a Save that fails at step 2 of 4 reports\n%s\nwant the lines to step 2 and no line of all of val", got)
	}
}
