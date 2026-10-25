package mlp

import (
	"bytes"
	"errors"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"

	"llm/internal/optim"
	"llm/internal/plot"
	"llm/internal/tensor"
)

// trainByHand is Train's contract written out step by step, for
// TestTrainIsTheLoop: from one RNG the train sample and then the batches;
// ZeroGrad, LossGrad and opt.Step at the rate LR(s); a point at step 0, every
// Every steps and after the last, with the mean of the minibatch losses since
// the last point; and a stop, logged, at the first loss that is not finite.
func trainByHand(m *Model, ids, train, val []int, opt optim.Optimizer, tc TrainConfig) []Point {
	rng := tensor.NewRNG(tc.Seed)
	sample := trainSample(rng, train, len(val))
	point := func(step int, losses []float64) Point {
		batch := math.NaN()
		if len(losses) > 0 {
			var sum float64
			for _, l := range losses {
				sum += l
			}
			batch = sum / float64(len(losses))
		}
		return Point{step, batch, m.Loss(ids, sample), m.Loss(ids, val)}
	}
	log := []Point{point(0, nil)}
	var losses []float64
	for s := 0; s < tc.Steps; s++ {
		pos := make([]int, tc.Batch)
		draw(rng, train, pos)
		m.ZeroGrad()
		loss := m.LossGrad(ids, pos)
		losses = append(losses, loss)
		if !finite(loss) {
			return append(log, point(s+1, losses))
		}
		opt.Step(tc.LR(s))
		if (s+1)%tc.Every == 0 || s+1 == tc.Steps {
			log = append(log, point(s+1, losses))
			losses = nil
		}
	}
	return log
}

// sameLog reports whether two logs are equal to the bit, NaN included.
func sameLog(a, b []Point) bool {
	bits := func(x float64) uint64 { return math.Float64bits(x) }
	return slices.EqualFunc(a, b, func(p, q Point) bool {
		return p.Step == q.Step && bits(p.Batch) == bits(q.Batch) && bits(p.Train) == bits(q.Train) && bits(p.Val) == bits(q.Val)
	})
}

// sameParams reports whether two models have the same parameters, to the bit.
func sameParams(a, b *Model) bool {
	bits := func(x float32) uint32 { return math.Float32bits(x) }
	for i, p := range a.Params() {
		if !slices.EqualFunc(p.W.Data, b.Params()[i].W.Data, func(x, y float32) bool { return bits(x) == bits(y) }) {
			return false
		}
	}
	return true
}

// TestTrainIsTheLoop: Train gives the log of trainByHand to the bit, and the
// same parameters, for a plain run, a drop of the rate, L2, a number of steps
// that Every does not divide, no steps, a val split larger than train (the
// sample is then all of train), and a rate so large that the loss stops being
// finite. Report sees every point of the log, in order.
func TestTrainIsTheLoop(t *testing.T) {
	plain := TrainConfig{Batch: 4, Steps: 12, Every: 3, LR: optim.Constant(0.3), Seed: 9}
	tests := []struct {
		name   string
		change func(tc *TrainConfig)
		l2     float32
		short  bool // val larger than train
		stops  bool // the loss stops being finite
	}{
		{"plain", func(tc *TrainConfig) {}, 0, false, false},
		{"drop", func(tc *TrainConfig) { tc.LR = optim.Drop(0.3, 5) }, 0, false, false},
		{"l2", func(tc *TrainConfig) {}, 0.1, false, false},
		{"steps not a multiple of every", func(tc *TrainConfig) { tc.Steps = 13 }, 0, false, false},
		{"no steps", func(tc *TrainConfig) { tc.Steps = 0 }, 0, false, false},
		{"val larger than train", func(tc *TrainConfig) {}, 0, true, false},
		{"diverging", func(tc *TrainConfig) { tc.LR, tc.Steps = optim.Constant(1e30), 50 }, 0, false, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tc := plain
			tt.change(&tc)
			rng := tensor.NewRNG(8)
			m := New(small("tanh"), rng)
			ids := randomText(rng, 200, m.Config.V)
			train, val := span(3, 150), span(150, 200)
			if tt.short {
				train, val = span(3, 20), span(20, 200)
			}
			byHand := New(m.Config, tensor.NewRNG(8))
			want := trainByHand(byHand, ids, train, val, optim.NewSGD(byHand.Params(), 0, tt.l2), tc)

			var reported []Point
			tc.Report = func(p Point) { reported = append(reported, p) }
			got := m.Train(ids, train, val, optim.NewSGD(m.Params(), 0, tt.l2), tc)
			if !sameLog(got, want) {
				t.Errorf("log %v, want %v", got, want)
			}
			if !sameLog(reported, got) {
				t.Errorf("Report saw %v, the log is %v", reported, got)
			}
			if !sameParams(m, byHand) {
				t.Error("Train and the loop by hand end with different parameters")
			}

			last := got[len(got)-1]
			if last.Stopped() != tt.stops {
				t.Errorf("the last point %+v: Stopped = %v, want %v", last, last.Stopped(), tt.stops)
			}
			if tt.stops && !(last.Step < tc.Steps) {
				t.Errorf("a diverging run logged %d steps of %d, want a stop", last.Step, tc.Steps)
			}
			if !tt.stops && last.Step != tc.Steps {
				t.Errorf("the last point is at step %d, want %d", last.Step, tc.Steps)
			}
			t.Logf("%d points, the last %+v", len(got), last)
		})
	}
}

// recorder is an Optimizer that updates nothing and records the rate of
// every Step.
type recorder struct{ rates []float32 }

func (r *recorder) Step(lr float32) { r.rates = append(r.rates, lr) }

// TestTrainRates (D11 of tasks/05-deep.md): Train calls the optimizer once
// per step, with the rate LR(s) of step s counted from 0, and nothing else
// of it; a schedule with a different rate at every step shows an off-by-one.
func TestTrainRates(t *testing.T) {
	rng := tensor.NewRNG(8)
	m := New(small("tanh"), rng)
	ids := randomText(rng, 200, m.Config.V)
	lr := func(s int) float32 { return float32(s+1) / 64 }
	var opt recorder
	m.Train(ids, span(3, 150), span(150, 200), &opt, TrainConfig{Batch: 4, Steps: 7, Every: 3, LR: lr, Seed: 9})
	var want []float32
	for s := range 7 {
		want = append(want, lr(s))
	}
	if !slices.Equal(opt.rates, want) {
		t.Errorf("the optimizer was called with %v, want LR(0) … LR(6) = %v", opt.rates, want)
	}
}

// TestTrainStopsAtInf: a minibatch loss of +Inf stops training as NaN does,
// before the update of its step. A bias of −Inf gives character 0 the
// probability 0, so the first batch with a target 0 has the loss +Inf, while
// every gradient stays finite (D7: the stop is at the first loss that is not
// finite, whatever the gradients). The recorder updates nothing, so the bias
// stays −Inf, and the steps before the stop are the ones it saw.
func TestTrainStopsAtInf(t *testing.T) {
	rng := tensor.NewRNG(8)
	m := New(small("tanh"), rng)
	ids := randomText(rng, 200, m.Config.V)
	m.Out.B.W.Data[0] = float32(math.Inf(-1))
	var opt recorder
	log := m.Train(ids, span(3, 150), span(150, 200), &opt, TrainConfig{Batch: 4, Steps: 50, Every: 10, LR: optim.Constant(0.3), Seed: 9})
	if last := log[len(log)-1]; !last.Stopped() || !math.IsInf(last.Batch, 1) || !(last.Step < 50) {
		t.Errorf("the last point %+v, want a stop before step 50 with Batch +Inf", last)
	} else if len(opt.rates) != last.Step-1 {
		t.Errorf("stopped at step %d after %d updates, want %d: none for the step that stopped",
			last.Step, len(opt.rates), last.Step-1)
	} else {
		t.Logf("stopped at step %d", last.Step)
	}
}

// TestPointDiverged: a stop, or a val loss that is not finite, whatever the
// step; the NaN Batch of step 0 is neither.
func TestPointDiverged(t *testing.T) {
	nan, inf := math.NaN(), math.Inf(1)
	tests := []struct {
		p    Point
		want bool
	}{
		{Point{Step: 0, Batch: nan, Train: 1, Val: 1}, false},
		{Point{Step: 5, Batch: 2, Train: 1, Val: 1}, false},
		{Point{Step: 5, Batch: nan, Train: nan, Val: nan}, true},
		{Point{Step: 5, Batch: inf, Train: 1, Val: 1}, true},
		{Point{Step: 5, Batch: 2, Train: 1, Val: nan}, true},
		{Point{Step: 5, Batch: 2, Train: 1, Val: inf}, true},
		{Point{Step: 0, Batch: nan, Train: 1, Val: inf}, true},
	}
	for _, tt := range tests {
		if got := tt.p.Diverged(); got != tt.want {
			t.Errorf("%+v: Diverged = %v, want %v", tt.p, got, tt.want)
		}
	}
}

// TestTrainLog: the points are at steps 0, Every, 2·Every, … and the last
// step; the first is the model of D5, before any batch, whose losses are ln V
// on both splits, up to the float64 rounding of a mean of 50 equal terms; and
// two runs with one seed give the same log to the bit, while another seed
// gives another.
func TestTrainLog(t *testing.T) {
	run := func(seed uint64) []Point {
		rng := tensor.NewRNG(1)
		m := New(small("gelu"), rng)
		ids := randomText(rng, 300, m.Config.V)
		return m.Train(ids, span(3, 250), span(250, 300), optim.NewSGD(m.Params(), 0, 0),
			TrainConfig{Batch: 8, Steps: 25, Every: 10, LR: optim.Constant(0.3), Seed: seed})
	}
	log := run(1)
	var steps []int
	for _, p := range log {
		steps = append(steps, p.Step)
	}
	if want := []int{0, 10, 20, 25}; !slices.Equal(steps, want) {
		t.Errorf("points at steps %v, want %v", steps, want)
	}
	lnV := math.Log(7)
	if p := log[0]; !math.IsNaN(p.Batch) || !(math.Abs(p.Train-lnV) <= 1e-14) || !(math.Abs(p.Val-lnV) <= 1e-14) {
		t.Errorf("the first point %+v, want batch NaN and both losses ln 7 = %v", p, lnV)
	}
	if again := run(1); !sameLog(again, log) {
		t.Errorf("one seed gave two logs:\n%v\n%v", log, again)
	}
	if other := run(2); sameLog(other, log) {
		t.Errorf("seeds 1 and 2 gave the same log %v", log)
	}
}

// TestTrainSample (D7): the train sample is len(val) distinct positions of
// train, ascending, all of train without a draw if that is not more; each
// position is in it with probability n/N, checked over 10,000 draws of 3 of
// 10 positions to within 5 standard errors.
func TestTrainSample(t *testing.T) {
	train := span(100, 110)
	for _, n := range []int{10, 50} {
		rng := tensor.NewRNG(1)
		if got := trainSample(rng, train, n); !slices.Equal(got, train) {
			t.Errorf("a sample of %d of 10 positions is %v, want train", n, got)
		}
		if rng.Float64() != tensor.NewRNG(1).Float64() {
			t.Errorf("a sample of %d of 10 positions drew from the RNG, want no draw", n)
		}
	}

	const draws, n = 10000, 3
	rng := tensor.NewRNG(2)
	counts := map[int]int{}
	for range draws {
		s := trainSample(rng, train, n)
		if len(s) != n || !slices.IsSorted(s) || len(slices.Compact(slices.Clone(s))) != n {
			t.Fatalf("sample %v, want %d distinct positions, ascending", s, n)
		}
		for _, x := range s {
			if !slices.Contains(train, x) {
				t.Fatalf("sample %v holds %d, which is not in train", s, x)
			}
			counts[x]++
		}
	}
	p := float64(n) / float64(len(train))
	se := math.Sqrt(draws * p * (1 - p))
	for _, x := range train {
		if z := (float64(counts[x]) - draws*p) / se; !(math.Abs(z) <= 5) {
			t.Errorf("position %d is in %d of %d samples, want about %.0f (%.1f standard errors off)", x, counts[x], draws, draws*p, z)
		}
	}
}

// TestBatchGradientIsUnbiased (derivation 6): the mean of the gradients of
// many batches drawn as Train draws them approaches the gradient of the mean
// loss over train, within 5 standard errors in every entry (plus 10⁻⁶ for the
// float32 rounding, where an entry hardly varies). The check has the power to
// see a bias: batches that never draw the last of the 12 positions fail it.
func TestBatchGradientIsUnbiased(t *testing.T) {
	const batches, b = 10000, 4
	m, ids, _ := newSmall(3, small("tanh"))
	train := span(m.Config.Context, 15)
	m.LossGrad(ids, train)
	full := gradients(m)

	// worst returns the largest |mean − full|/SE over the entries, for batches
	// drawn from from.
	worst := func(from []int) float64 {
		rng := tensor.NewRNG(4)
		sum, sumSq := make([][]float64, len(full)), make([][]float64, len(full))
		for i := range full {
			sum[i], sumSq[i] = make([]float64, len(full[i])), make([]float64, len(full[i]))
		}
		batch := make([]int, b)
		for range batches {
			draw(rng, from, batch)
			m.ZeroGrad()
			m.LossGrad(ids, batch)
			for i, p := range m.Params() {
				for j, g := range p.Grad.Data {
					sum[i][j] += float64(g)
					sumSq[i][j] += float64(g) * float64(g)
				}
			}
		}
		var worst float64
		for i := range full {
			for j, want := range full[i] {
				mean := sum[i][j] / batches
				se := math.Sqrt(max(0, sumSq[i][j]/batches-mean*mean) / batches)
				worst = max(worst, math.Abs(mean-float64(want))/(se+1e-6/5))
			}
		}
		return worst
	}
	if z := worst(train); !(z <= 5) {
		t.Errorf("the mean batch gradient is %.1f standard errors from the full gradient, want ≤ 5", z)
	} else {
		t.Logf("the mean of %d batch gradients is within %.2f standard errors of the full gradient", batches, z)
	}
	if z := worst(train[:len(train)-1]); !(z > 5) {
		t.Errorf("batches without the last position are %.1f standard errors off, want > 5", z)
	} else {
		t.Logf("without the last position: %.1f standard errors", z)
	}
}

// TestTrainPanics: a bad TrainConfig, a missing optimizer, a schedule that
// gives some step a rate that is not positive and finite, or an empty split
// panics in Train's own check, before anything changes: not later, in
// LossGrad, in an index out of range or at the step with the bad rate.
func TestTrainPanics(t *testing.T) {
	good := TrainConfig{Batch: 4, Steps: 5, Every: 1, LR: optim.Constant(0.3)}
	rate := func(lr float32) optim.Schedule { return func(int) float32 { return lr } }
	bad := []struct {
		name   string
		change func(tc *TrainConfig)
	}{
		{"Batch 0", func(tc *TrainConfig) { tc.Batch = 0 }},
		{"Steps −1", func(tc *TrainConfig) { tc.Steps = -1 }},
		{"Every 0", func(tc *TrainConfig) { tc.Every = 0 }},
		{"no schedule", func(tc *TrainConfig) { tc.LR = nil }},
		{"LR 0", func(tc *TrainConfig) { tc.LR = rate(0) }},
		{"LR −0.3", func(tc *TrainConfig) { tc.LR = rate(-0.3) }},
		{"LR NaN", func(tc *TrainConfig) { tc.LR = rate(float32(math.NaN())) }},
		{"LR +Inf", func(tc *TrainConfig) { tc.LR = rate(float32(math.Inf(1))) }},
		{"LR NaN at the last step", func(tc *TrainConfig) {
			tc.LR = func(s int) float32 {
				if s == good.Steps-1 {
					return float32(math.NaN())
				}
				return 0.3
			}
		}},
	}
	rng := tensor.NewRNG(1)
	m := New(small("tanh"), rng)
	ids := randomText(rng, 50, m.Config.V)
	train, val := span(3, 40), span(40, 50)
	start := New(m.Config, tensor.NewRNG(1))
	opt := optim.NewSGD(m.Params(), 0, 0)
	mustPanic := func(what string, opt optim.Optimizer, tc TrainConfig, train, val []int) {
		t.Helper()
		defer func() {
			if r := recover(); !strings.HasPrefix(fmt.Sprint(r), "mlp: Train: ") {
				t.Errorf("Train %s: panic %v, want Train's own", what, r)
			}
		}()
		m.Train(ids, train, val, opt, tc)
	}
	for _, tt := range bad {
		tc := good
		tt.change(&tc)
		mustPanic("with "+tt.name, opt, tc, train, val)
	}
	mustPanic("without an optimizer", nil, good, train, val)
	mustPanic("without train positions", opt, good, nil, val)
	mustPanic("without val positions", opt, good, train, nil)
	if !sameParams(m, start) {
		t.Error("a Train that panicked changed the model")
	}
}

// TestWriteCSV: the header step,batch,train,val, then the points, which
// plot.ReadCSV (and so cmd/plot) reads back to the bit, NaN and ±Inf
// included. A failed write is the error.
func TestWriteCSV(t *testing.T) {
	log := []Point{
		{0, math.NaN(), 4.174387269895637, 4.174387269895637},
		{2500, 2.0123456789012345, 1.9876543210987654, 2.000000000000001},
		{2501, math.Inf(1), math.NaN(), math.Inf(-1)},
	}
	var b strings.Builder
	if err := WriteCSV(&b, log); err != nil {
		t.Fatal(err)
	}
	header, cols, err := plot.ReadCSV(strings.NewReader(b.String()))
	if err != nil {
		t.Fatal(err)
	}
	if want := []string{"step", "batch", "train", "val"}; !slices.Equal(header, want) {
		t.Errorf("header %v, want %v", header, want)
	}
	if got := points(cols); !sameLog(got, log) {
		t.Errorf("read back %v, want %v:\n%s", got, log, b.String())
	}
	if err := WriteCSV(failingWriter{}, log); !errors.Is(err, errBoom) {
		t.Errorf("WriteCSV = %v, want the write error", err)
	}
}

var errBoom = errors.New("boom")

type failingWriter struct{}

func (failingWriter) Write([]byte) (int, error) { return 0, errBoom }

var update = flag.Bool("update", false, "rewrite the training logs in testdata")

// TestPhase4Logs: two seeded runs of phase 4's main model (n = 8, d = 16,
// H = 256, tanh, seeds 1 and 2), 500 steps at η = 0.3 with a point every 250,
// give the logs in testdata to the bit: one with the drop to η/10 at step 400,
// one with phase 4's best L2, λ = 3·10⁻³. They were recorded before step 1 of
// tasks/05-deep.md moved the update into internal/optim, so they check that
// the move changed no number (D11 there). Go may fuse x·y + z into one
// rounding, and does on arm64, where they were recorded; on another
// architecture the test skips. To record them again, run
// go test ./internal/mlp -run TestPhase4Logs -update.
func TestPhase4Logs(t *testing.T) {
	if runtime.GOARCH != "arm64" {
		t.Skipf("the logs were recorded on arm64, and %s rounds x·y + z differently", runtime.GOARCH)
	}
	ids, v, s := shakespeare(t)
	runs := []struct {
		file string
		lr   optim.Schedule
		l2   float32
	}{
		{"phase4-drop.csv", optim.Drop(0.3, 400), 0},
		{"phase4-l2.csv", optim.Constant(0.3), 3e-3},
	}
	for _, r := range runs {
		t.Run(r.file, func(t *testing.T) {
			t.Parallel()
			m := New(mainModel(v, "tanh"), tensor.NewRNG(1))
			got := m.Train(ids, s.Train, s.Val, optim.NewSGD(m.Params(), 0, r.l2),
				TrainConfig{Batch: 64, Steps: 500, Every: 250, LR: r.lr, Seed: 2})
			path := filepath.Join("testdata", r.file)
			if *update {
				var b bytes.Buffer
				if err := WriteCSV(&b, got); err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile(path, b.Bytes(), 0o644); err != nil {
					t.Fatal(err)
				}
				return
			}
			text, err := os.ReadFile(path)
			if err != nil {
				t.Fatal(err)
			}
			_, cols, err := plot.ReadCSV(bytes.NewReader(text))
			if err != nil {
				t.Fatal(err)
			}
			if want := points(cols); !sameLog(got, want) {
				t.Errorf("log %v, want %v", got, want)
			}
			t.Logf("%d points, the last %+v", len(got), got[len(got)-1])
		})
	}
}

// points returns the log whose columns step, batch, train and val
// plot.ReadCSV read from a file of WriteCSV.
func points(cols [][]float64) []Point {
	var log []Point
	for k := range cols[0] {
		log = append(log, Point{int(cols[0][k]), cols[1][k], cols[2][k], cols[3][k]})
	}
	return log
}

// BenchmarkTrainStep: one step of Train's loop, ZeroGrad, LossGrad on a batch
// of 64 positions and the optimizer's step, of the main deep network (D13 of
// tasks/05-deep.md: L = 8, H = 128, here residual with LayerNorm) over V = 65,
// on a random text; with SGD and with AdamW, whose difference is the
// optimizer's share (BenchmarkStep of internal/optim times the steps alone).
func BenchmarkTrainStep(b *testing.B) {
	rng := tensor.NewRNG(1)
	ids := randomText(rng, 10000, 65)
	batch := make([]int, 64)
	for k := range batch {
		batch[k] = MaxContext + rng.IntN(len(ids)-MaxContext)
	}
	for _, bb := range []struct {
		name string
		opt  newOptimizer
	}{
		{"SGD", newSGD},
		{"AdamW", adamW(0.01)},
	} {
		b.Run(bb.name, func(b *testing.B) {
			m := New(withResidual(withNorm(deepModel(65, "tanh"), "layer")), tensor.NewRNG(1))
			opt := bb.opt(m.Params())
			for b.Loop() {
				m.ZeroGrad()
				m.LossGrad(ids, batch)
				opt.Step(1e-3)
			}
		})
	}
}
