package mlp

import (
	"encoding/csv"
	"fmt"
	"io"
	"math"
	"slices"
	"strconv"

	"llm/internal/optim"
	"llm/internal/tensor"
)

// TrainConfig is how Train trains (D11 of tasks/05-deep.md): Steps steps on
// minibatches of Batch positions, step s at the rate LR(s), with the gradient
// clipped at the global norm Clip (0: never; D10 there), and a point of the
// log every Every steps. Phase 4's training (its D7) is LR = optim.Drop(η, at)
// with the optimizer optim.NewSGD(m.Params(), 0, λ). Seed seeds the draws of
// the train sample and of the batches. Report, if not nil, is called with
// every point as it is logged, so that a long run can show its progress.
//
// Tick and Done are for a program that watches a run and may stop it (D6 of
// tasks/05b-studio.md). Tick, if not nil, is called after every step with
// what the step measured. Done, if not nil, is checked before every step, and
// once it is closed Train returns, with a point at the steps done unless one
// was just logged there; ctx.Done() is such a channel. Their zero values
// change nothing: a nil Tick is never called, and a nil channel never closes.
type TrainConfig struct {
	Batch, Steps, Every int
	LR                  optim.Schedule
	Clip                float64
	Seed                uint64
	Report              func(Point)
	Tick                func(Tick)
	Done                <-chan struct{}
}

// Tick is what one step of Train measured (D6 of tasks/05b-studio.md): Step,
// the steps done with it (1 … Steps); Loss, its minibatch loss ℓₛ; Norm, its
// global gradient norm nₛ before clipping; LR, its rate LR(s); and whether its
// gradient was clipped. A point of the log is the mean of the ticks of its
// steps: Batch of their losses and Norm of their norms, MaxNorm their largest
// norm, and Clipped the number clipped. It is the live signal of a run
// (design note 1 there): a point costs two evaluations, a tick nothing.
//
// Tick is called in Train's goroutine, after the step's update and before
// its point if it has one: m is then consistent, and may be evaluated or
// sampled (Loss, Sample), which changes no number of the run (design note 2
// there), but not changed.
type Tick struct {
	Step    int
	Loss    float64
	Norm    float64
	LR      float32
	Clipped bool
}

// Point is one row of a training log (D7), after Step steps: Batch is the
// mean minibatch loss of the steps since the last point (NaN at step 0, before
// any), Train the loss on the train sample and Val the loss on the whole val
// split, of the model as it is then. Norm and MaxNorm are the mean and the
// largest global gradient norm of the same steps, before clipping, and
// Clipped is how many of them were clipped (D10 of tasks/05-deep.md): NaN,
// NaN and 0 at step 0.
type Point struct {
	Step              int
	Batch, Train, Val float64
	Norm, MaxNorm     float64
	Clipped           int
}

// Stopped reports whether p is the point at which Train stopped, a minibatch
// loss not being finite: a step was taken and Batch is NaN or ±Inf.
func (p Point) Stopped() bool { return p.Step > 0 && !finite(p.Batch) }

// Diverged reports whether the model at p has diverged: training stopped at p,
// or its val loss is not finite, which the last step can leave with no later
// minibatch loss to stop on. Its logits may then be NaN, on which Sample
// panics.
func (p Point) Diverged() bool { return p.Stopped() || !finite(p.Val) }

// Train trains m on minibatches (D7, derivation 6) of the train positions of
// the text ids with the optimizer opt, built from m.Params() (D11 of
// tasks/05-deep.md), and returns the log. Step s = 0, 1, …, Steps−1 is
//
//	draw Batch positions of train, uniformly and with replacement (draw)
//	ZeroGrad;  ℓₛ = LossGrad(ids, batch)
//	nₛ = ‖g‖, the global norm of the gradient (optim.GradNorm), and if
//	    Clip > 0 and nₛ > Clip, g ← g·Clip/nₛ (optim.ClipGradNorm; D10 there)
//	opt.Step(LR(s))
//	Tick{s + 1, ℓₛ, nₛ, LR(s), Clip > 0 and nₛ > Clip}, if Tick is not nil
//
// A point is logged at step 0, after every Every steps, and when training
// ends with steps that no point has counted yet: after the last step, at a
// stop (below) or at Done. Its losses are on all of val and on the train
// sample: a fixed random len(val) positions of train (all of train if that
// is not more), so that its noise is val's (D7).
//
// The first ℓₛ that is not finite stops training before its update, and is
// ticked and logged: the last point then counts step s as done, its Batch is
// not finite (Stopped), its losses are those of the model that gave ℓₛ, and
// its norms count nₛ, measured and clipped as at any step.
//
// Done is checked before every step, so a Done closed in the tick of step s
// stops the run after s steps, with the log and the model of a run of s
// steps under the same schedule (D6 of tasks/05b-studio.md). A schedule that
// depends on the planned length is not the same schedule: stopping is not
// shortening (design note 3 there).
//
// Contract:
//   - the draws come from tensor.NewRNG(Seed), the train sample first and then
//     the batches, and every sum runs in a fixed order: one seed gives the
//     same log to the bit
//   - the gradient of a batch is an unbiased estimate of the gradient of the
//     mean loss over train, with covariance Σ/Batch (derivation 6); not with
//     BatchNorm, whose loss of an example depends on its batch (D6 of
//     tasks/05-deep.md)
//   - evaluation runs after the update, never between LossGrad and Step (D3)
//
// Panics unless Batch ≥ 1, Steps ≥ 0, Every ≥ 1, Clip is finite and ≥ 0,
// opt and LR are not nil and the rate LR(s) of every step s < Steps is
// positive and finite, if train or val is empty, or as LossGrad does. All but
// LossGrad's are checked before the first step, so a Train that panics on
// them leaves m as it was.
func (m *Model) Train(ids, train, val []int, opt optim.Optimizer, tc TrainConfig) []Point {
	if tc.Batch < 1 || tc.Steps < 0 || tc.Every < 1 {
		panic(fmt.Sprintf("mlp: Train: Batch = %d, Steps = %d, Every = %d; want Batch, Every ≥ 1 and Steps ≥ 0",
			tc.Batch, tc.Steps, tc.Every))
	}
	if !(tc.Clip >= 0 && tc.Clip <= math.MaxFloat64) {
		panic(fmt.Sprintf("mlp: Train: Clip = %v, want a finite norm ≥ 0 (0: never)", tc.Clip))
	}
	if opt == nil || tc.LR == nil {
		panic(fmt.Sprintf("mlp: Train: optimizer %v, schedule nil: %v; want both", opt, tc.LR == nil))
	}
	for s := range tc.Steps {
		if lr := tc.LR(s); !optim.ValidRate(lr) {
			panic(fmt.Sprintf("mlp: Train: the schedule gives step %d the rate %v, want a positive finite number", s, lr))
		}
	}
	if len(train) == 0 || len(val) == 0 {
		panic(fmt.Sprintf("mlp: Train: %d train and %d val positions, want both non-empty", len(train), len(val)))
	}
	rng := tensor.NewRNG(tc.Seed)
	sample := trainSample(rng, train, len(val))
	var log []Point
	var since stretch // the steps since the last point
	logPoint := func(step int) {
		p := since.point(step)
		p.Train, p.Val = m.Loss(ids, sample), m.Loss(ids, val)
		log = append(log, p)
		if tc.Report != nil {
			tc.Report(p)
		}
		since = stretch{}
	}

	logPoint(0)
	params := m.Params()
	batch := make([]int, tc.Batch)
	step := 0 // the steps done, and so the index s of the next
	for step < tc.Steps && !closed(tc.Done) {
		draw(rng, train, batch)
		m.ZeroGrad()
		loss := m.LossGrad(ids, batch)
		var norm float64
		if tc.Clip > 0 {
			norm = optim.ClipGradNorm(params, tc.Clip)
		} else {
			norm = optim.GradNorm(params)
		}
		clipped := tc.Clip > 0 && norm > tc.Clip
		since.add(loss, norm, clipped)
		lr, stop := tc.LR(step), !finite(loss) // a loss that is not finite stops training, before its update
		if !stop {
			opt.Step(lr)
		}
		step++
		if tc.Tick != nil {
			tc.Tick(Tick{Step: step, Loss: loss, Norm: norm, LR: lr, Clipped: clipped})
		}
		if stop {
			break
		}
		if step%tc.Every == 0 {
			logPoint(step)
		}
	}
	if since.steps > 0 { // the last step, a stop or Done, unless a point has just counted it
		logPoint(step)
	}
	return log
}

// closed reports whether done is closed, without waiting; a nil channel
// never is.
func closed(done <-chan struct{}) bool {
	select {
	case <-done:
		return true
	default:
		return false
	}
}

// stretch sums up the steps of a training run since the last point of its
// log: their minibatch losses and gradient norms, the largest norm, and the
// number of steps and of clipped ones.
type stretch struct {
	loss, norm, maxNorm float64
	steps, clipped      int
}

// add counts one step, of the minibatch loss and the norm n, clipped or not.
// The largest norm is NaN once a norm is (Go's max).
func (st *stretch) add(loss, n float64, clipped bool) {
	st.loss, st.norm, st.maxNorm = st.loss+loss, st.norm+n, max(st.maxNorm, n)
	st.steps++
	if clipped {
		st.clipped++
	}
}

// point returns the point of the log after step steps without its losses:
// the means of the minibatch losses and of the norms, the largest norm and
// the clipped steps of the stretch; NaN, NaN, NaN and 0 for a stretch of no
// steps, the one before step 0.
func (st stretch) point(step int) Point {
	if st.steps == 0 {
		return Point{Step: step, Batch: math.NaN(), Norm: math.NaN(), MaxNorm: math.NaN()}
	}
	n := float64(st.steps)
	return Point{Step: step, Batch: st.loss / n, Norm: st.norm / n, MaxNorm: st.maxNorm, Clipped: st.clipped}
}

// finite reports whether x is neither ±Inf nor NaN.
func finite(x float64) bool { return !math.IsInf(x, 0) && !math.IsNaN(x) }

// draw fills batch with positions of train drawn uniformly and with
// replacement (D7): train[rng.IntN(len(train))] each, train[⌊u·len(train)⌋].
func draw(rng *tensor.RNG, train, batch []int) {
	for k := range batch {
		batch[k] = train[rng.IntN(len(train))]
	}
}

// trainSample returns n positions of train drawn without replacement with
// rng, in ascending order: the first n of a partial Fisher–Yates shuffle of a
// copy, j = i + rng.IntN(len(train)−i) for i = 0 … n−1. If n ≥ len(train) it
// returns train itself and draws nothing.
func trainSample(rng *tensor.RNG, train []int, n int) []int {
	if n >= len(train) {
		return train
	}
	s := slices.Clone(train)
	for i := range n {
		j := i + rng.IntN(len(s)-i)
		s[i], s[j] = s[j], s[i]
	}
	s = s[:n]
	slices.Sort(s)
	return s
}

// Sample returns the train sample of a Train with tc over train and val: the
// positions on which it computes the Train of every Point (D7), for a report
// that has to say what they hold (D16 of tasks/06-bpe.md). It makes the first
// draws of Train, from a generator of its own, so calling it changes no run.
// Like trainSample it returns train itself if val is not smaller, so the
// result is not to be changed.
func (tc TrainConfig) Sample(train, val []int) []int {
	return trainSample(tensor.NewRNG(tc.Seed), train, len(val))
}

// WriteCSV writes a training log as CSV: the header
// step,batch,train,val,norm,max_norm,clipped (D10 of tasks/05-deep.md), then
// one row per point, the losses and norms in the shortest form that reads
// back as the same float64 (NaN as NaN). It returns the first error of w.
func WriteCSV(w io.Writer, log []Point) error {
	format := func(x float64) string { return strconv.FormatFloat(x, 'g', -1, 64) }
	records := [][]string{{"step", "batch", "train", "val", "norm", "max_norm", "clipped"}}
	for _, p := range log {
		records = append(records, []string{strconv.Itoa(p.Step), format(p.Batch), format(p.Train), format(p.Val),
			format(p.Norm), format(p.MaxNorm), strconv.Itoa(p.Clipped)})
	}
	return csv.NewWriter(w).WriteAll(records)
}
