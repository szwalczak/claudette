package mlp

import (
	"bytes"
	"cmp"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"llm/internal/bigram"
	"llm/internal/dataset"
	"llm/internal/nn"
	"llm/internal/optim"
	"llm/internal/plot"
	"llm/internal/tensor"
	"llm/internal/testutil"
)

// The experiments of step 8 of tasks/04-mlp.md: training the main model of
// Shakespeare (n = 8, d = 16, H = 256, tanh, B = 64) by minibatch SGD.

// shakespeare returns Tiny Shakespeare as ids, its V and the split of D1 from
// MaxContext on, or skips t if the corpus has not been fetched.
func shakespeare(t *testing.T) (ids []int, v int, s dataset.Positions) {
	t.Helper()
	c := loadCorpus(t, "shakespeare", 0)
	return c.ids, c.tok.Size(), c.split
}

// chart draws an experiment's curves with plot.Lines into $LLM_CHARTS/name.svg
// (drawChart).
func chart(t *testing.T, name, title, xLabel, yLabel string, x []float64, series []plot.Series) {
	t.Helper()
	drawChart(t, name, func(w io.Writer) error { return plot.Lines(w, title, xLabel, yLabel, x, series) })
}

// drawChart writes the chart that draw draws into $LLM_CHARTS/name.svg when
// the environment variable LLM_CHARTS names a directory, relative to the root
// of the repository unless it is absolute (the charts of the phase are kept
// in tasks/04-mlp/, D10), and does nothing otherwise.
func drawChart(t *testing.T, name string, draw func(io.Writer) error) {
	t.Helper()
	dir := os.Getenv("LLM_CHARTS")
	if dir == "" {
		return
	}
	if !filepath.IsAbs(dir) {
		dir = filepath.Join("..", "..", dir) // a test runs in its package's directory
	}
	var b bytes.Buffer
	if err := draw(&b); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, name+".svg")
	if err := os.WriteFile(path, b.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Logf("drew %s", path)
}

// clone returns a model of m's shape with a copy of its parameters. A
// BatchNorm's running averages are not parameters, and are New's: the clones
// of models with BatchNorm (TestInspect, TestBatchNormCoupling) run in
// training mode only, which does not read them.
func clone(m *Model) *Model {
	c := New(m.Config, tensor.NewRNG(0))
	for i, p := range c.Params() {
		copy(p.W.Data, m.Params()[i].W.Data)
	}
	return c
}

// below returns ys with every value above top replaced by NaN, which a chart
// leaves out: a divergence would otherwise stretch the axis over the rest.
func below(ys []float64, top float64) []float64 {
	out := slices.Clone(ys)
	for i, y := range out {
		if y > top {
			out[i] = math.NaN()
		}
	}
	return out
}

// valAt returns the val loss of log at each step of x, and NaN where log has
// no point, which a chart leaves out: runs logged at other steps, or stopped
// early, on one x axis.
func valAt(log []Point, x []float64) []float64 {
	val := map[int]float64{}
	for _, p := range log {
		val[p.Step] = p.Val
	}
	y := make([]float64, len(x))
	for k, step := range x {
		y[k] = math.NaN()
		if v, ok := val[int(step)]; ok {
			y[k] = v
		}
	}
	return y
}

// TestValAt: a log at steps 0, 100, 200, 250 read at 0, 100, 150, 250, 300.
func TestValAt(t *testing.T) {
	log := []Point{{Step: 0, Val: 4}, {Step: 100, Val: 3}, {Step: 200, Val: 2}, {Step: 250, Val: 1}}
	got := valAt(log, []float64{0, 100, 150, 250, 300})
	want := []float64{4, 3, math.NaN(), 1, math.NaN()}
	if !slices.EqualFunc(got, want, testutil.Same) {
		t.Errorf("valAt = %v, want %v", got, want)
	}
}

// TestLearningRateRange is experiment (a) of step 8, derivation 9's range
// test: the main model from D5's start, one step per rate, the rate growing
// exponentially from 10⁻³ to 10 over 2,000 steps, η_t = 10⁻³·10^(4t/1999),
// with the minibatch loss of every step, smoothed by a moving average with a
// time constant of 50 steps (β = 0.98, corrected for its start at 0 as Adam
// corrects its moments). Derivation 9: the loss falls slowly while η is small,
// fastest near a good η, and shoots up past the edge of stability; the sweep
// of TestLearningRateSweep found 0.3 best in the planning simulation, and 3
// diverging.
func TestLearningRateRange(t *testing.T) {
	testutil.Experiment(t)
	const steps, lo, hi, beta = 2000, 1e-3, 10.0, 0.98
	ids, v, s := shakespeare(t)
	m := New(mainModel(v, "tanh"), tensor.NewRNG(1))
	opt := optim.NewSGD(m.Params(), 0, 0)
	rng := tensor.NewRNG(2)
	batch := make([]int, 64)
	var logRate, raw, smooth []float64
	var avg float64
	for step := range steps {
		lr := lo * math.Pow(hi/lo, float64(step)/(steps-1))
		draw(rng, s.Train, batch)
		m.ZeroGrad()
		loss := m.LossGrad(ids, batch)
		if !finite(loss) {
			t.Logf("the loss is %v at step %d, η = %.3g: stopped", loss, step, lr)
			break
		}
		avg = beta*avg + (1-beta)*loss
		logRate, raw = append(logRate, math.Log10(lr)), append(raw, loss)
		smooth = append(smooth, avg/(1-math.Pow(beta, float64(step+1))))
		opt.Step(float32(lr))
	}

	best := slices.Index(smooth, slices.Min(smooth))
	at := func(k int) float64 { return math.Pow(10, logRate[k]) }
	// The fall per step of the smoothed loss, over the 50 steps before step k,
	// steepest before the lowest loss.
	slope := func(k int) float64 { return (smooth[k] - smooth[k-50]) / 50 }
	steepest := 50
	for k := 50; k <= best; k++ {
		if slope(k) < slope(steepest) {
			steepest = k
		}
	}
	edge := len(smooth) // the first step after the minimum 0.5 nats above it
	for k := best; k < len(smooth); k++ {
		if smooth[k] > smooth[best]+0.5 {
			edge = k
			break
		}
	}
	for _, r := range []float64{1e-3, 1e-2, 3e-2, 0.1, 0.3, 1, 3, 10} {
		k := min(len(smooth)-1, int(math.Round(math.Log10(r/lo)/4*(steps-1))))
		t.Logf("η %-6.3g (step %4d): smoothed minibatch loss %.4f", at(k), k, smooth[k])
	}
	t.Logf("the steepest fall, %.4f nats per step, at η = %.3g; the lowest loss %.4f at η = %.3g", -slope(steepest), at(steepest), smooth[best], at(best))
	if edge < len(smooth) {
		t.Logf("0.5 nats above the lowest at η = %.3g", at(edge))
	} else {
		t.Logf("never 0.5 nats above the lowest, up to η = %.3g", at(len(smooth)-1))
	}
	chart(t, "lr-range", "Learning-rate range test: the main model, B = 64 (losses above 5 nats left out)",
		"log₁₀ η", "minibatch loss (nats)", logRate,
		[]plot.Series{{Name: "each step", Y: below(raw, 5)}, {Name: "smoothed", Y: below(smooth, 5)}})

	if r := at(best); !(r >= 0.1 && r <= 3) {
		t.Errorf("the lowest smoothed loss is at η = %.3g, want 0.1 to 3", r)
	}
	if !(edge < len(smooth) || len(smooth) < steps) {
		t.Error("the loss never shoots up, want an edge of stability below η = 10")
	}
}

// TestLearningRateSweep is experiment (b) of step 8 (derivation 9): fixed
// rates 0.01 … 3 for 5,000 steps each, at a constant rate, from the same
// start and with the same batches. The planning simulation: val 2.5476,
// 2.3350, 2.1059, 2.0605, 2.2161 for 0.01, 0.03, 0.1, 0.3, 1, and 3 diverging.
func TestLearningRateSweep(t *testing.T) {
	testutil.LongExperiment(t)
	const steps, every = 5000, 250
	ids, v, s := shakespeare(t)
	rates := []float32{0.01, 0.03, 0.1, 0.3, 1, 3}
	logs := make([][]Point, len(rates))
	t.Run("rates", func(t *testing.T) {
		for i, lr := range rates {
			t.Run(fmt.Sprint(lr), func(t *testing.T) {
				t.Parallel()
				m := New(mainModel(v, "tanh"), tensor.NewRNG(1))
				logs[i] = m.Train(ids, s.Train, s.Val, optim.NewSGD(m.Params(), 0, 0),
					TrainConfig{Batch: 64, Steps: steps, Every: every, LR: optim.Constant(lr), Seed: 2})
			})
		}
	})

	x := make([]float64, steps/every+1)
	for k := range x {
		x[k] = float64(every * k)
	}
	var series []plot.Series
	final := make([]float64, len(rates))
	for i, lr := range rates {
		last := logs[i][len(logs[i])-1]
		final[i] = last.Val
		t.Logf("η = %-4v: step %d, train %.4f  val %.4f", lr, last.Step, last.Train, last.Val)
		if !(last.Val < math.Log(float64(v))) {
			continue // diverged: left out of the chart, whose axis it would stretch
		}
		series = append(series, plot.Series{Name: fmt.Sprintf("η = %v", lr), Y: valAt(logs[i], x)})
	}
	chart(t, "lr-sweep", "Fixed learning rates: val loss of the main model, B = 64 (η = 3 diverged)",
		"step", "val loss (nats)", x, series)

	best := slices.Index(final, slices.Min(final))
	if rates[best] != 0.3 {
		t.Errorf("the best rate is %v, want 0.3 (the planning simulation's, and D7's default)", rates[best])
	}
	for i := range best {
		if !(final[i] > final[i+1]) {
			t.Errorf("below the best rate, val does not fall with η: %v", final)
		}
	}
	if last := len(rates) - 1; finite(final[last]) && !(final[last] > final[best]+1) {
		t.Errorf("η = %v ends at %v, want a divergence", rates[last], final[last])
	}
}

// TestNoiseFloor is experiment (c) of step 8 (derivation 6). Derivation 6
// puts constant-rate SGD above the minimum by about η·tr(Σ)/(4B), and dividing
// η by 10 removes about 90% of that. So for each B of 16, 32, 64, 128 and 256,
// the main model trains from D5's start for 10,000 steps at η = 0.3, then
// 2,500 steps more twice, with the same batches, once at η and once at η/10:
// the fall, the val loss at η minus the val loss at η/10, should be
// proportional to 1/B, so fall·B the same for every B. At one η and one
// number of steps, every B follows the same gradient flow (η·t), and only its
// noise differs. Then n = 1, which can express any bigram table
// (derivation 1): at η above the counted bigram, after the drop close to it
// (the planning simulation: 0.038 and 0.009 nats above, after 50,000 steps).
func TestNoiseFloor(t *testing.T) {
	testutil.LongExperiment(t)
	const lr, steps, more = 0.3, 10000, 2500
	ids, v, s := shakespeare(t)
	baseline, _ := bigram.Baseline(ids, s.Train, s.Val, v)

	// run trains cfg on batches of b for steps at lr, then more steps from
	// there at lr and, on a copy, at lr/10, with the same batches; it returns
	// the three val losses.
	run := func(cfg Config, b int) (r [3]float64) {
		tc := TrainConfig{Batch: b, Steps: steps, Every: steps, LR: optim.Constant(lr), Seed: 2}
		m := New(cfg, tensor.NewRNG(1))
		r[0] = last(m.Train(ids, s.Train, s.Val, optim.NewSGD(m.Params(), 0, 0), tc)).Val
		tc.Steps, tc.Every, tc.Seed = more, more, 3
		d := clone(m)
		r[1] = last(m.Train(ids, s.Train, s.Val, optim.NewSGD(m.Params(), 0, 0), tc)).Val
		tc.LR = optim.Constant(lr / 10)
		r[2] = last(d.Train(ids, s.Train, s.Val, optim.NewSGD(d.Params(), 0, 0), tc)).Val
		return r
	}

	batches := []int{16, 32, 64, 128, 256}
	results := make([][3]float64, len(batches)+1) // the last for n = 1
	t.Run("runs", func(t *testing.T) {
		for i, b := range batches {
			t.Run(fmt.Sprint("B=", b), func(t *testing.T) {
				t.Parallel()
				results[i] = run(mainModel(v, "tanh"), b)
			})
		}
		t.Run("n=1", func(t *testing.T) {
			t.Parallel()
			cfg := mainModel(v, "tanh")
			cfg.Context = 1
			results[len(batches)] = run(cfg, 64)
		})
	})
	falls := make([]float64, len(batches))
	for i, b := range batches {
		r := results[i]
		falls[i] = r[1] - r[2]
		t.Logf("B = %3d, η/B = %.4f: val %.4f after %d steps; %d more at η: %.4f, at η/10: %.4f; the fall %.4f, × B = %.1f",
			b, lr/float64(b), r[0], steps, more, r[1], r[2], falls[i], falls[i]*float64(b))
	}
	n1 := results[len(batches)]
	t.Logf("n = 1: val %.4f after %d steps; %d more at η: %.4f (%+.4f against the bigram %.4f), at η/10: %.4f (%+.4f)",
		n1[0], steps, more, n1[1], n1[1]-baseline, baseline, n1[2], n1[2]-baseline)

	if !slices.IsSortedFunc(falls, func(a, b float64) int { return cmp.Compare(b, a) }) {
		t.Errorf("the falls %v do not shrink as B grows", falls)
	}
	// Where the noise is small, B ≥ 64, fall·B is about the same.
	var products []float64
	for i, b := range batches {
		if b >= 64 {
			products = append(products, falls[i]*float64(b))
		}
	}
	if lo, hi := slices.Min(products), slices.Max(products); !(hi <= 1.5*lo) {
		t.Errorf("for B ≥ 64, fall·B spreads from %.1f to %.1f, want within a factor of 1.5", lo, hi)
	}
	if !(n1[2]-baseline < (n1[1]-baseline)/2) || !(math.Abs(n1[2]-baseline) <= 0.03) {
		t.Errorf("n = 1 ends %.4f above the bigram at η/10 and %.4f at η, want within 0.03 and less than half",
			n1[2]-baseline, n1[1]-baseline)
	}
}

// last returns the last point of a log.
func last(log []Point) Point { return log[len(log)-1] }

// TestStepTime is experiment (d) of step 8 (derivation 2): the time of a
// training step of the main model at B = 64 against its 6·N·B FLOPs, N =
// 49,408 the weights of the two matrix products; the share of each layer,
// timed one call at a time; and the share of D4's transposed copies, Xᵀ and
// Wᵀ in the Backward of both linear layers, timed apart. Above 10% of a step,
// D4 wants dedicated A·Bᵀ and Aᵀ·B kernels (step 3's Results). The median of
// 5 rounds of 300 steps.
func TestStepTime(t *testing.T) {
	testutil.Experiment(t)
	const rounds, steps, b = 5, 300, 64
	ids, v, s := shakespeare(t)
	m := New(mainModel(v, "tanh"), tensor.NewRNG(1))
	opt := optim.NewSGD(m.Params(), 0, 0)
	rng := tensor.NewRNG(2)
	batch := make([]int, b)
	parts := []string{"embedding", "hidden", "tanh", "output", "softmax + CE",
		"output back", "tanh back", "hidden back", "embedding back", "zero grad + step", "copies (Xᵀ, Wᵀ)"}
	whole := make([]float64, rounds)       // seconds per step
	split := make([][]float64, len(parts)) // seconds per step, by part and round
	for i := range split {
		split[i] = make([]float64, rounds)
	}
	for r := range rounds {
		start := time.Now()
		for range steps {
			draw(rng, s.Train, batch)
			m.ZeroGrad()
			m.LossGrad(ids, batch)
			opt.Step(0.3)
		}
		whole[r] = time.Since(start).Seconds() / steps

		spent := make([]time.Duration, len(parts))
		for range steps {
			draw(rng, s.Train, batch)
			var t0 time.Time
			lap := func(i int) {
				now := time.Now()
				if i >= 0 {
					spent[i] += now.Sub(t0)
				}
				t0 = now
			}
			lap(-1)
			e := m.Emb.Forward(m.contexts(ids, batch), m.Config.Context)
			lap(0)
			a := m.Hidden[0].Forward(e)
			lap(1)
			h := m.acts[0].Forward(a)
			lap(2)
			z := m.Out.Forward(h)
			lap(3)
			dz := tensor.New(z.Shape...)
			nn.SoftmaxCrossEntropy(z, targets(ids, batch), nil, dz)
			lap(4)
			dh := m.Out.Backward(dz)
			lap(5)
			da := m.acts[0].Backward(dh)
			lap(6)
			de := m.Hidden[0].Backward(da)
			lap(7)
			m.Emb.Backward(de)
			lap(8)
			m.ZeroGrad()
			opt.Step(0.3)
			lap(9)
			e.Transpose(0, 1).Contiguous()
			m.Hidden[0].W.W.Transpose(0, 1).Contiguous()
			h.Transpose(0, 1).Contiguous()
			m.Out.W.W.Transpose(0, 1).Contiguous()
			lap(10)
		}
		for i := range parts {
			split[i][r] = spent[i].Seconds() / steps
		}
	}
	step := median(whole)
	weights := m.Config.Context*m.Config.Emb*m.Config.Hidden + m.Config.Hidden*v
	flops := 6 * float64(weights) * b
	t.Logf("a step: %.3f ms, %.1f MFLOP by 6·N·B (N = %d), %.1f GFLOPS", 1e3*step, flops/1e6, weights, flops/step/1e9)
	var sum float64
	for i, name := range parts {
		x := median(split[i])
		if i < len(parts)-1 {
			sum += x
		}
		t.Logf("  %-17s %7.1f µs  %5.1f%% of a step", name, 1e6*x, 100*x/step)
	}
	t.Logf("  the parts sum to %.3f ms, %.0f%% of a step", 1e3*sum, 100*sum/step)

	if !(step > 0.1e-3 && step < 10e-3) {
		t.Errorf("a step takes %.3f ms, want 0.1 to 10", 1e3*step)
	}
}

// perCharacter returns, for every position t of pos, the loss −ln p(ids[t]),
// what Loss averages, and the entropy −Σᵢ pᵢ ln pᵢ of the predicted
// distribution p, in batches of lossBatch. With the logits z and
// LSE = ln Σᵢ e^zᵢ, the loss is LSE − z_{ids[t]} and the entropy LSE − Σᵢ pᵢzᵢ.
// The loss says how wrong the model is, the entropy how unsure: if p were
// the true distribution of the next character, their means would agree.
func perCharacter(m *Model, ids, pos []int) (loss, entropy []float64) {
	for batch := range slices.Chunk(pos, lossBatch) {
		z := m.Forward(ids, batch)
		v := m.Config.V
		for k, t := range batch {
			row := z.Data[k*v : (k+1)*v]
			top := float64(slices.Max(row))
			var sum float64
			for _, x := range row {
				sum += math.Exp(float64(x) - top)
			}
			lse := top + math.Log(sum)
			var pz float64 // Σᵢ pᵢzᵢ
			for _, x := range row {
				pz += math.Exp(float64(x)-lse) * float64(x)
			}
			loss, entropy = append(loss, lse-float64(row[ids[t]])), append(entropy, lse-pz)
		}
	}
	return loss, entropy
}

// meanSD returns the mean of xs and their standard deviation about it,
// √(Σ (x − mean)²/len(xs)).
func meanSD(xs []float64) (mean, sd float64) {
	for _, x := range xs {
		mean += x
	}
	mean /= float64(len(xs))
	for _, x := range xs {
		sd += (x - mean) * (x - mean)
	}
	return mean, math.Sqrt(sd / float64(len(xs)))
}

// median returns the middle of xs sorted, the upper of the two middles of an
// even number, and leaves xs as it is: the time of a step from a few rounds
// of a timing, one of which a busy machine may slow.
func median(xs []float64) float64 {
	ys := slices.Clone(xs)
	slices.Sort(ys)
	return ys[len(ys)/2]
}

// TestPerCharacter: logits b₂ = (0, ln 2, ln 3) for every context (W₂ = 0 at
// D5's start) are p = (1/6, 2/6, 3/6), so the loss of the targets 2, 1, 0 is
// ln 2, ln 3, ln 6, and the entropy of each (1/6)·ln 6 + (1/3)·ln 3 + (1/2)·ln 2.
// At D5's start, b₂ = 0, both are ln V.
func TestPerCharacter(t *testing.T) {
	m := New(Config{V: 3, Context: 1, Emb: 1, Hidden: 1, Layers: 1, Act: "tanh", Norm: "none"}, tensor.NewRNG(1))
	ids, pos := []int{0, 2, 1, 0}, []int{1, 2, 3}
	check := func(name string, wantLoss []float64, wantEntropy float64) {
		loss, entropy := perCharacter(m, ids, pos)
		for k := range pos {
			if !(math.Abs(loss[k]-wantLoss[k]) <= 1e-7) || !(math.Abs(entropy[k]-wantEntropy) <= 1e-7) {
				t.Errorf("%s: loss %v and entropy %v, want %v and %v each", name, loss, entropy, wantLoss, wantEntropy)
				return
			}
		}
	}
	ln3 := math.Log(3)
	check("uniform", []float64{ln3, ln3, ln3}, ln3)
	copy(m.Out.B.W.Data, []float32{0, float32(math.Ln2), float32(ln3)})
	check("biased", []float64{math.Ln2, ln3, math.Log(6)}, math.Log(6)/6+ln3/3+math.Ln2/2)
}

// TestMeanSD: 1, 2, 3, 4 have the mean 2.5 and the deviations ±1.5, ±0.5.
func TestMeanSD(t *testing.T) {
	if m, sd := meanSD([]float64{1, 2, 3, 4}); m != 2.5 || !(math.Abs(sd-math.Sqrt(1.25)) <= 1e-15) {
		t.Errorf("meanSD = %v, %v; want 2.5, √1.25", m, sd)
	}
}

// TestMedian: the median of 3, 1, 2 is 2, and of 4, 1, 3, 2 the upper middle,
// 3; xs keeps its order.
func TestMedian(t *testing.T) {
	odd, even := []float64{3, 1, 2}, []float64{4, 1, 3, 2}
	if m, n := median(odd), median(even); m != 2 || n != 3 {
		t.Errorf("median = %v and %v, want 2 and 3", m, n)
	}
	if !slices.Equal(odd, []float64{3, 1, 2}) || !slices.Equal(even, []float64{4, 1, 3, 2}) {
		t.Errorf("median reordered its arguments: %v, %v", odd, even)
	}
}

// TestTrainedModel is experiment (e) of step 8: the main model trained as
// cmd/mlp trains it by default (50,000 steps of B = 64 at η = 0.3, η/10 for
// the last fifth, seeds 1 and 2; the planning simulation: train 1.5577, val
// 1.6409). Then derivation 7's precision of the val loss, the standard
// deviation s of the per-character loss and the standard error s/√N (the
// prediction: s of 1.5–2 nats); and the share of saturated tanh units,
// |h| > 0.99, against 1.23% at initialization (step 6; the prediction: 10–30%).
func TestTrainedModel(t *testing.T) {
	testutil.LongExperiment(t)
	ids, v, s := shakespeare(t)
	m := New(mainModel(v, "tanh"), tensor.NewRNG(1))
	log := m.Train(ids, s.Train, s.Val, optim.NewSGD(m.Params(), 0, 0),
		TrainConfig{Batch: 64, Steps: 50000, Every: 2500, LR: optim.Drop(0.3, 40000), Seed: 2})
	for _, p := range log {
		t.Logf("step %5d  batch %6.4f  train %.4f  val %.4f", p.Step, p.Batch, p.Train, p.Val)
	}

	losses, _ := perCharacter(m, ids, s.Val)
	mean, sd := meanSD(losses)
	t.Logf("val: %d characters, mean loss %.4f, standard deviation %.3f, standard error %.4f",
		len(losses), mean, sd, sd/math.Sqrt(float64(len(losses))))

	var saturated, units int
	var slope float64
	for batch := range slices.Chunk(s.Val, lossBatch) {
		h := m.acts[0].Forward(m.Hidden[0].Forward(m.Emb.Forward(m.contexts(ids, batch), m.Config.Context)))
		for _, y := range h.Data {
			slope += 1 - float64(y)*float64(y)
			if math.Abs(float64(y)) > 0.99 {
				saturated++
			}
		}
		units += len(h.Data)
	}
	share := float64(saturated) / float64(units)
	t.Logf("tanh units: %.2f%% saturated (|h| > 0.99), mean tanh′ %.3f; at initialization 1.23%% and 0.588", 100*share, slope/float64(units))

	if final := last(log).Val; !(math.Abs(mean-final) <= 1e-9) {
		t.Errorf("the per-character losses average %v, Loss gives %v", mean, final)
	}
	if !(sd >= 1 && sd <= 2.5) {
		t.Errorf("standard deviation %v, want about 1.5–2", sd)
	}
	if !(share > 0.0123) {
		t.Errorf("saturated share %v after training, want above the 1.23%% at initialization", share)
	}
}
