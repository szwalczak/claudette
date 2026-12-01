package gpt_test

import (
	"errors"
	"fmt"
	"io"
	"io/fs"
	"math"
	"slices"
	"testing"
	"time"

	"tolk/internal/dataset"
	"tolk/internal/diag"
	"tolk/internal/gpt"
	"tolk/internal/nn"
	"tolk/internal/optim"
	"tolk/internal/plot"
	"tolk/internal/recipe"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
	"tolk/internal/trainer"
)

// The experiments of step 6 of tasks/07-gpt.md: the first training of a GPT, on
// the characters of Tiny Shakespeare, on phase 4's split. Every one trains for
// minutes, so each is a long experiment, and they run by name (D16):
//
//	LLM_LONG=1 LLM_CHARTS=tasks/07-gpt go test -v -timeout 0 -run TestRateSweep ./internal/gpt
//
// They sit outside the package, as D16 has it: from step 8 on recipe imports gpt.

// D12's recipe. The rate of a run is its own: chosenRate is what TestRateSweep
// found. A run's seed draws the model, and the next one its train column and its
// batches, as recipe.New has them, so a second seed is 2 away from the first.
const (
	batchSize   = 32
	logEvery    = 500 // steps between two points of a log
	weightDecay = 0.01
	clipNorm    = 2
	firstSeed   = 1
	secondSeed  = firstSeed + 2
	chosenRate  = 3e-3
)

// gpt2Std is the σ every table and matrix had until step 7 changed D6, and has in
// these experiments, so that their numbers stay what Results has.
const gpt2Std = 0.02

// row is a row of D12's table: the shape of a model, V left out, the windows of a
// step and the length of its run.
type row struct {
	shape                gpt.Config
	batch, steps, warmup int
}

var (
	sweepRow = row{gpt.Config{T: 64, D: 64, Heads: 4, L: 4, Std: gpt2Std}, batchSize, 3000, 300}
	mainRow  = row{gpt.Config{T: 64, D: 128, Heads: 4, L: 4, Std: gpt2Std}, batchSize, 4000, 400}
)

// load returns the corpus name as characters, on phase 4's split, as every model
// reads it, or skips t if it has not been fetched.
func load(t *testing.T, name string) *recipe.Corpus {
	t.Helper()
	return loadRecipe(t, recipe.Recipe{Corpus: name, TrainFrac: 1})
}

// loadRecipe returns the corpus of r, or skips t, with the command that writes what
// is missing: cmd/fetch for a text, cmd/tokenize for its tokens.
func loadRecipe(t *testing.T, r recipe.Recipe) *recipe.Corpus {
	t.Helper()
	c, err := recipe.Load(testutil.DataDir, r)
	if errors.Is(err, fs.ErrNotExist) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatal(err)
	}
	return c
}

// start returns the model of r on c, drawn from seed, the ends of its training
// windows, and the trainer.Config of D12 at the peak rate lr: a warmup and a cosine
// to lr/10, clipping at 2, and a train column from gpt.Runs, whose cost is val's
// (D9), drawn with the batches' seed as recipe.New draws it. Every point goes to
// t.Logf, so a long run shows its progress.
func (r row) start(t *testing.T, c *recipe.Corpus, lr float32, seed uint64) (*gpt.Model, dataset.Ranges, trainer.Config) {
	shape := r.shape
	shape.V = c.Tok.Size()
	ends := gpt.Windows(c.Train, shape.T)
	return gpt.New(shape, tensor.NewRNG(seed)), ends, trainer.Config{
		Batch: r.batch, Steps: r.steps, Every: logEvery,
		LR:          optim.WarmupCosine(lr, lr/10, r.warmup, r.steps),
		Clip:        clipNorm,
		Seed:        seed + 1,
		TrainSample: gpt.Runs(ends, shape.T/2, c.Split.Val.Len(), seed+1),
		Report: func(p trainer.Point) {
			t.Logf("step %4d: batch %.4f, train %.4f, val %.4f, norm %.3f, largest %.3f, clipped %d",
				p.Step, p.Batch, p.Train, p.Val, p.Norm, p.MaxNorm, p.Clipped)
		},
	}
}

// adamW returns the optimizer of D12 for m.
func adamW(m *gpt.Model) optim.Optimizer {
	return optim.NewAdamW(m.Params(), optim.AdamBeta1, optim.AdamBeta2, weightDecay)
}

// lastPoint returns the last point of a log.
func lastPoint(log []trainer.Point) trainer.Point { return log[len(log)-1] }

// clippedSteps returns how many steps of a log were clipped.
func clippedSteps(log []trainer.Point) int {
	var n int
	for _, p := range log {
		n += p.Clipped
	}
	return n
}

// chart draws an experiment's curves with plot.Lines into $LLM_CHARTS/name.svg
// (testutil.DrawChart).
func chart(t *testing.T, name, title, xLabel, yLabel string, x []float64, series []plot.Series) {
	t.Helper()
	testutil.DrawChart(t, name, func(w io.Writer) error { return plot.Lines(w, title, xLabel, yLabel, x, series) })
}

// series returns the steps of log and its train and val at them, for a chart, from
// the first point after step 0, whose loss of about ln V would flatten the rest.
func series(log []trainer.Point) (x, train, val []float64) {
	for _, p := range log[1:] {
		x, train, val = append(x, float64(p.Step)), append(train, p.Train), append(val, p.Val)
	}
	return x, train, val
}

// The simulation's val at the rates it tried (Reference values, round 1), and how
// far a run may lie from it: another RNG order moves a number by about 0.02. Below
// noiseLine two runs do not differ.
var simSweep = map[float32]float64{3e-4: 1.9080, 1e-3: 1.5912, 3e-3: 1.4837}

const simTol, noiseLine = 0.03, 0.01

// TestRateSweep is the first experiment of step 6: the sweep model of D12 at the
// plan's four peak rates and at 10⁻², which the first run of the four asked for: the
// highest was the best, with nothing above it. The three highest run on a second
// seed, since what they are compared by is about the noise line. The chart leaves out
// 3·10⁻⁴, for the palette's 8 colors.
func TestRateSweep(t *testing.T) {
	testutil.LongExperiment(t)
	c := load(t, "shakespeare")
	rates := []float32{3e-4, 1e-3, 3e-3, 6e-3, 1e-2}
	type setting struct {
		lr   float32
		seed uint64
	}
	var settings []setting
	for _, lr := range rates {
		settings = append(settings, setting{lr, firstSeed})
	}
	for _, lr := range rates[2:] {
		settings = append(settings, setting{lr, secondSeed})
	}
	logs := make([][]trainer.Point, len(settings))
	t.Run("runs", func(t *testing.T) {
		for i, st := range settings {
			t.Run(fmt.Sprintf("lr=%v/seed=%d", st.lr, st.seed), func(t *testing.T) {
				t.Parallel()
				m, ends, tc := sweepRow.start(t, c, st.lr, st.seed)
				logs[i] = trainer.Run(m, c.IDs, ends, c.Split.Val.List(), adamW(m), tc)
			})
		}
	})

	var x []float64
	var lines []plot.Series
	vals := map[float32][]float64{}
	for i, st := range settings {
		end := lastPoint(logs[i])
		t.Logf("η = %v, seed %d: train %.4f, val %.4f, norm %.3f, largest %.3f, %d steps clipped", st.lr, st.seed, end.Train, end.Val, end.Norm, end.MaxNorm, clippedSteps(logs[i]))
		vals[st.lr] = append(vals[st.lr], end.Val)
		if sim, ok := simSweep[st.lr]; ok && st.seed == firstSeed {
			t.Logf("  the simulation: val %.4f", sim)
			if !(math.Abs(end.Val-sim) <= simTol) {
				t.Errorf("η = %v: val %.4f, the simulation %.4f", st.lr, end.Val, sim)
			}
		}
		if st.seed == firstSeed && st.lr != rates[0] {
			xs, train, val := series(logs[i])
			x = xs
			lines = append(lines, plot.Series{Name: fmt.Sprintf("train, η = %v", st.lr), Y: train}, plot.Series{Name: fmt.Sprintf("val, η = %v", st.lr), Y: val})
		}
	}
	mean := func(lr float32) float64 {
		var sum float64
		for _, v := range vals[lr] {
			sum += v
		}
		return sum / float64(len(vals[lr]))
	}
	best := rates[0]
	for _, lr := range rates {
		t.Logf("η = %v: the mean val of %d runs %.4f", lr, len(vals[lr]), mean(lr))
		if mean(lr) < mean(best) {
			best = lr
		}
	}
	t.Logf("the best rate: %v, the chosen %v", best, float32(chosenRate))
	if !(mean(chosenRate)-mean(best) <= noiseLine) {
		t.Errorf("the chosen rate %v gives %.4f, %v gives %.4f, past the noise line", float32(chosenRate), mean(chosenRate), best, mean(best))
	}
	chart(t, "sweep", "The rate sweep: the sweep model of D12 on Tiny Shakespeare", "step", "loss (nats)", x, lines)
}

// layer is a named part of a model, its matrix or vector of weights first.
type layer struct {
	name   string
	params []*nn.Param
}

// layers returns every layer of a tied model, in the order of its Params: C, P, the
// six of each block, numbered from 1, and LN_f.
func layers(m *gpt.Model) []layer {
	ls := []layer{{"C", []*nn.Param{m.Tok.Table}}, {"P", []*nn.Param{m.Pos.Table}}}
	for i, b := range m.Blocks {
		for _, l := range []layer{
			{"LN₁", b.LN1.Params()},
			{"Proj", []*nn.Param{b.Attn.Proj.W, b.Attn.Proj.B}},
			{"Out", []*nn.Param{b.Attn.Out.W, b.Attn.Out.B}},
			{"LN₂", b.LN2.Params()},
			{"Fc₁", []*nn.Param{b.Fc1.W, b.Fc1.B}},
			{"Fc₂", []*nn.Param{b.Fc2.W, b.Fc2.B}},
		} {
			l.name = fmt.Sprintf("%d %s", i+1, l.name)
			ls = append(ls, l)
		}
	}
	return append(ls, layer{"LN_f", m.Norm.Params()})
}

// matrices returns the weight matrices of m, what optim.Decayed picks (C, P and
// each block's four), and their names, the matrices of diag.Updates.
func matrices(m *gpt.Model) (names []string, ws []*nn.Param) {
	for _, l := range layers(m) {
		if w := l.params[0]; optim.Decayed(w) {
			names, ws = append(names, l.name), append(ws, w)
		}
	}
	return names, ws
}

// TestLayers: layers holds every parameter of a tied model once, so that the
// norms of a table add up to the global one.
func TestLayers(t *testing.T) {
	m := gpt.New(gpt.Config{V: 7, T: 5, D: 12, Heads: 3, L: 2}, tensor.NewRNG(1))
	var all []*nn.Param
	for _, l := range layers(m) {
		all = append(all, l.params...)
	}
	if !slices.Equal(all, m.Params()) {
		t.Errorf("layers holds %d parameters, not the %d of Params in their order", len(all), len(m.Params()))
	}
}

// TestMatrices: the matrices of a model of 2 blocks are C, P and each block's four,
// the model's own.
func TestMatrices(t *testing.T) {
	m := gpt.New(gpt.Config{V: 7, T: 5, D: 12, Heads: 3, L: 2}, tensor.NewRNG(1))
	names, ws := matrices(m)
	want := []string{"C", "P", "1 Proj", "1 Out", "1 Fc₁", "1 Fc₂", "2 Proj", "2 Out", "2 Fc₁", "2 Fc₂"}
	if !slices.Equal(names, want) {
		t.Errorf("names %v, want %v", names, want)
	}
	if ws[2] != m.Blocks[0].Attn.Proj.W || ws[9] != m.Blocks[1].Fc2.W {
		t.Error("the matrices are not the model's own")
	}
}

// spread returns n ends spaced evenly over ends: the fixed batch of an inspection,
// the same for every model of a split (D4 of tasks/05-deep.md).
func spread(ends dataset.Ranges, n int) []int {
	batch := make([]int, n)
	for k := range batch {
		batch[k] = ends.At(k * ends.Len() / n)
	}
	return batch
}

// TestLogHelpers: spread takes evenly spaced ends from the first on, series leaves
// out step 0, and clippedSteps adds up every point.
func TestLogHelpers(t *testing.T) {
	if got, want := spread(testutil.SpanRanges(10, 20), 4), []int{10, 12, 15, 17}; !slices.Equal(got, want) {
		t.Errorf("spread = %v, want %v", got, want)
	}
	x, train, val := series([]trainer.Point{{Step: 0, Train: 4, Val: 4}, {Step: 5, Train: 3, Val: 2}})
	if !slices.Equal(x, []float64{5}) || !slices.Equal(train, []float64{3}) || !slices.Equal(val, []float64{2}) {
		t.Errorf("series = %v, %v, %v", x, train, val)
	}
	if got := clippedSteps([]trainer.Point{{Clipped: 3}, {Clipped: 0}, {Clipped: 4}}); got != 7 {
		t.Errorf("clippedSteps = %d, want 7", got)
	}
}

// inside logs what Inspect sees on the batch, under the heading what: the stream
// and its gradient by block, and the gradient of each layer, which Inspect leaves
// in Grad. It returns the traces.
func inside(t *testing.T, what string, m *gpt.Model, ids []uint16, batch []int) []gpt.Trace {
	t.Helper()
	loss, traces := m.Inspect(ids, batch)
	t.Logf("%s: the loss of the batch %.4f, the gradient norm %.3f", what, loss, optim.GradNorm(m.Params()))
	t.Logf("  block  X_ℓ: mean       std       min       max    spread  dX_ℓ: std")
	for l, tr := range traces {
		x := diag.Summarize(tr.Stream.Data)
		t.Logf("  %5d  %9.4f %9.4f %9.3f %9.3f %9.4f %10.3e", l+1, x.Mean, x.Std, x.Min, x.Max, diag.Spread(tr.Stream), diag.Summarize(tr.Grad.Data).Std)
	}
	t.Logf("  layer    ‖∂L/∂θ‖  log₁₀ std(∂L/∂W)/std(W)    std(W)")
	for _, l := range layers(m) {
		w := l.params[0]
		t.Logf("  %-8s %7.4f  %23.2f %9.4f", l.name, optim.GradNorm(l.params), math.Log10(diag.Ratio(w.Grad.Data, w.W.Data)), diag.Summarize(w.W.Data).Std)
	}
	return traces
}

// histogramChart draws the densities of the tensors xs, one line each, named by
// names, over bins bins of [lo, hi] (diag.Histogram, whose end bins hold what lies
// beyond them), as mlp's experiments draw theirs.
func histogramChart(t *testing.T, name, title, xLabel string, lo, hi float64, bins int, names []string, xs []*tensor.Tensor) {
	t.Helper()
	var centres []float64
	lines := make([]plot.Series, len(xs))
	for k, x := range xs {
		c, density, nan := diag.Histogram(x.Data, lo, hi, bins)
		if nan > 0 {
			t.Logf("%s, %s: %d NaN left out of the histogram", name, names[k], nan)
		}
		centres, lines[k] = c, plot.Series{Name: names[k], Y: density}
	}
	chart(t, name, title, xLabel, "density", centres, lines)
}

// TestInside is the second experiment of step 6, what is inside: the sweep model at
// the chosen rate, seen as phase 5 saw the deep MLP. Inspect at step 0 and after the
// run gives the stream, its gradient and the gradient of each layer, on a fixed
// batch, and diag.Updates the update ratio by matrix. The optimizer's wrapper and
// Inspect change no number of the run, so its log is TestRateSweep's at this rate.
func TestInside(t *testing.T) {
	testutil.LongExperiment(t)
	c := load(t, "shakespeare")
	m, ends, tc := sweepRow.start(t, c, chosenRate, firstSeed)
	batch := spread(ends, batchSize)
	inside(t, "at step 0", m, c.IDs, batch)

	names, ws := matrices(m)
	opt := diag.NewUpdates(adamW(m), names, ws, 10)
	var norms []float64
	clipped := make([]float64, sweepRow.steps/100) // by hundreds of steps
	tc.Tick = func(k trainer.Tick) {
		norms = append(norms, k.Norm)
		if k.Clipped {
			clipped[(k.Step-1)/100]++
		}
	}
	log := trainer.Run(m, c.IDs, ends, c.Split.Val.List(), opt, tc)
	end := lastPoint(log)
	t.Logf("train %.4f, val %.4f", end.Train, end.Val)
	t.Logf("steps clipped, by hundreds of steps:%s", testutil.FormatRow(" %.0f", clipped))
	t.Logf("the largest norm after the warmup: %.3f", slices.Max(norms[sweepRow.warmup:]))

	traces := inside(t, "after the run", m, c.IDs, batch)
	var blocks []string
	var streams, grads []*tensor.Tensor
	for l, tr := range traces {
		blocks = append(blocks, fmt.Sprintf("block %d", l+1))
		streams, grads = append(streams, tr.Stream), append(grads, tr.Grad)
	}
	histogramChart(t, "inside-stream", "The stream after each block, after the run", "X_ℓ", -6, 6, 61, blocks, streams)
	histogramChart(t, "inside-grad", "The gradient at each block, after the run", "dX_ℓ", -1e-3, 1e-3, 61, blocks, grads)

	t.Logf("log₁₀ std(ΔW)/std(W), the mean over each tenth of %d steps:", sweepRow.steps)
	for k, means := range opt.Tenths(sweepRow.steps) {
		t.Logf("  %-7s%s", names[k], testutil.FormatRow(" %6.2f", means))
	}
	x := make([]float64, len(opt.Steps))
	for i, s := range opt.Steps {
		x[i] = float64(s)
	}
	var lines []plot.Series
	for k, name := range names[:6] { // C, P and the first block: the palette has 8 colors
		lines = append(lines, plot.Series{Name: name, Y: opt.Ratios[k]})
	}
	chart(t, "inside-updates", "The update ratios of the sweep model", "step", "log₁₀ std(ΔW)/std(W)", x, lines)
	steps := make([]float64, len(norms))
	for i := range steps {
		steps[i] = float64(i + 1)
	}
	chart(t, "inside-norm", "The gradient norm of each step, before clipping at 2", "step", "‖g‖", steps, []plot.Series{{Name: "norm", Y: norms}})
}

// inputs returns the ids of the windows of t that end at ends, one after the other,
// as Forward takes them.
func inputs(ids []uint16, ends []int, t int) []uint16 {
	x := make([]uint16, 0, len(ends)*t)
	for _, e := range ends {
		x = append(x, ids[e-t:e]...)
	}
	return x
}

// lossByContext returns, at index c − 1, the mean loss of the rows that read c ids,
// over every stride-th window whose T targets are all in pos, and how many windows
// that is (derivation 9). Every context is scored on as many positions.
func lossByContext(m *gpt.Model, ids []uint16, pos dataset.Ranges, stride int) (losses []float64, windows int) {
	t, v := m.Config.T, m.Config.V
	all := gpt.Windows(pos, t)
	var ends []int
	for k := 0; k < all.Len(); k += stride {
		ends = append(ends, all.At(k))
	}
	losses = make([]float64, t)
	for batch := range slices.Chunk(ends, batchSize) {
		z := m.Forward(inputs(ids, batch, t), t) // a new tensor, so z.Data holds it row after row
		for b, e := range batch {
			for c := 1; c <= t; c++ {
				r := b*t + c - 1
				row := tensor.FromSlice(z.Data[r*v:(r+1)*v], 1, v)
				losses[c-1] += nn.SoftmaxCrossEntropy(row, []int{int(ids[e-t+c])}, nil, nil)
			}
		}
	}
	for c := range losses {
		losses[c] /= float64(len(ends))
	}
	return losses, len(ends)
}

// TestLossByContext: on a small model the rows of context T are the losses of
// Losses at the window ends, and the rows of a context c are a window of c ids alone,
// by causality. Every third of the windows of a stretch is what the count says.
func TestLossByContext(t *testing.T) {
	cfg := gpt.Config{V: 7, T: 5, D: 12, Heads: 3, L: 2}
	m := gpt.New(cfg, tensor.NewRNG(1))
	ids := testutil.RandomText(tensor.NewRNG(2), 50, cfg.V)
	pos := testutil.SpanRanges(3, 40)
	const stride = 3
	losses, windows := lossByContext(m, ids, pos, stride)

	var ends []int
	all := gpt.Windows(pos, cfg.T).List()
	for k := 0; k < len(all); k += stride {
		ends = append(ends, all[k])
	}
	if windows != len(ends) {
		t.Errorf("%d windows, want %d", windows, len(ends))
	}
	var want float64
	for _, l := range m.Losses(ids, ends) {
		want += l
	}
	if got := losses[cfg.T-1]; !(math.Abs(got-want/float64(len(ends))) <= 1e-9) {
		t.Errorf("context T: %v, want the mean of Losses, %v", got, want/float64(len(ends)))
	}
	for c := 1; c < cfg.T; c++ {
		var sum float64
		for _, e := range ends {
			start := e - cfg.T
			z := m.Forward(ids[start:start+c], c)
			row := tensor.FromSlice(z.Data[(c-1)*cfg.V:c*cfg.V], 1, cfg.V)
			sum += nn.SoftmaxCrossEntropy(row, []int{int(ids[start+c])}, nil, nil)
		}
		if want := sum / float64(len(ends)); !(math.Abs(losses[c-1]-want) <= 1e-5) {
			t.Errorf("context %d: %v, want %v from windows of %d ids", c, losses[c-1], want, c)
		}
	}
}

// pointNoise returns the noise of one point of a curve that is flat over ys: the
// difference of two neighbours has √2 times it.
func pointNoise(ys []float64) float64 {
	var sum float64
	for i, y := range ys[1:] {
		sum += (y - ys[i]) * (y - ys[i])
	}
	return math.Sqrt(sum / float64(len(ys)-1) / 2)
}

// TestPointNoise: of 10,000 draws from N(5, 0.3²), a flat curve, pointNoise is 0.3
// within 2%. By hand: 0 of a level curve, and √½ of steps of 1.
func TestPointNoise(t *testing.T) {
	ys := make([]float64, 10000)
	for i, x := range tensor.Randn(tensor.NewRNG(1), len(ys)).Scale(0.3).Data {
		ys[i] = 5 + float64(x)
	}
	if got := pointNoise(ys); !(math.Abs(got-0.3) <= 0.006) {
		t.Errorf("pointNoise = %v, want 0.3", got)
	}
	if got := pointNoise([]float64{2, 2, 2}); got != 0 {
		t.Errorf("pointNoise of a level curve = %v, want 0", got)
	}
	if got, want := pointNoise([]float64{0, 1, 0}), math.Sqrt(0.5); got != want {
		t.Errorf("pointNoise of steps of 1 = %v, want %v", got, want)
	}
}

// contextStride is the stride of the loss by context: at 8 a context is scored on
// about 13,000 of val's positions, against the 1,730 of derivation 9's table.
const contextStride = 8

// The numbers of the main model in the simulation (Reference values, round 2): val
// at S = T/2, T/4 and 1, and the tokens per second of one process on 8 cores.
const (
	simHalf, simQuarter, simFull = 1.3602, 1.3615, 1.3661
	simTokens                    = 7300
	deepMLP                      = 1.4900 // the line to beat (done-when 4)
)

// TestMainModel is the third experiment of step 6: the main model of D12 on
// characters at the chosen rate. It reports val at each stride of derivation 9, the
// loss by context and the tokens per second of training, without the log's
// evaluations, so it should run alone. A sample closes it, the first of a GPT.
func TestMainModel(t *testing.T) {
	testutil.LongExperiment(t)
	c := load(t, "shakespeare")
	m, ends, tc := mainRow.start(t, c, chosenRate, firstSeed)
	report := tc.Report
	var trained time.Duration
	mark := time.Now()
	tc.Report = func(p trainer.Point) {
		report(p)
		mark = time.Now()
	}
	tc.Tick = func(trainer.Tick) {
		now := time.Now()
		trained += now.Sub(mark)
		mark = now
	}
	log := trainer.Run(m, c.IDs, ends, c.Split.Val.List(), adamW(m), tc)
	end := lastPoint(log)
	tokens := float64(mainRow.steps * mainRow.batch * m.Config.T)
	t.Logf("%d parameters; train %.4f; %d steps clipped", m.NumParams(), end.Train, clippedSteps(log))
	t.Logf("%.0f ms a step, %.0f tokens/s (the simulation: %d)", 1e3*trained.Seconds()/float64(mainRow.steps), tokens/trained.Seconds(), simTokens)

	best := end.Val
	for _, p := range log {
		best = min(best, p.Val)
	}
	t.Logf("the best val of the log: %.4f", best)
	t.Logf("    S | val    | time")
	at := map[int]float64{}
	for _, s := range []int{m.Config.T, m.Config.T / 2, m.Config.T / 4, 1} {
		start := time.Now()
		at[s] = m.LossAt(c.IDs, c.Split.Val.List(), s)
		t.Logf("   %2d | %.4f | %v", s, at[s], time.Since(start).Round(time.Second))
	}
	if at[m.Config.T/2] != end.Val {
		t.Errorf("val at S = T/2 is %v, the log's last point %v", at[m.Config.T/2], end.Val)
	}
	for _, sim := range []struct {
		name      string
		got, want float64
	}{{"S = T/2", at[m.Config.T/2], simHalf}, {"S = T/4", at[m.Config.T/4], simQuarter}, {"S = 1", at[1], simFull}} {
		if !(math.Abs(sim.got-sim.want) <= simTol) {
			t.Errorf("%s: val %.4f, the simulation %.4f", sim.name, sim.got, sim.want)
		}
	}
	if !(at[1] < deepMLP) {
		t.Errorf("val %.4f at S = 1 does not beat the deep MLP's %.4f", at[1], deepMLP)
	}

	losses, windows := lossByContext(m, c.IDs, c.Split.Val, contextStride)
	t.Logf("the loss by context, on %d windows:", windows)
	for _, context := range []int{1, 2, 3, 4, 6, 8, 16, 32, 48, 64} {
		t.Logf("  %2d: %.4f", context, losses[context-1])
	}
	t.Logf("the noise of a point, over the flat contexts from %d on: %.4f", m.Config.T/2+1, pointNoise(losses[m.Config.T/2:]))
	x := make([]float64, len(losses))
	for k := range x {
		x[k] = float64(k + 1)
	}
	chart(t, "context", "The loss by context: the main model on Shakespeare's val", "context (characters)", "loss (nats)", x, []plot.Series{{Name: "val", Y: losses}})
	xs, train, val := series(log)
	chart(t, "main", "The main model of D12 on Tiny Shakespeare", "step", "loss (nats)", xs, []plot.Series{{Name: "train", Y: train}, {Name: "val", Y: val}})

	prompt, err := c.Tok.Encode("\n")
	if err != nil {
		t.Fatal(err)
	}
	sample, err := c.Tok.Decode(dataset.Ints(m.Sample(tensor.NewRNG(firstSeed), dataset.Uint16s(prompt), 500, nil)))
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("a sample:\n%s", sample)
}
