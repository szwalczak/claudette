// Package trainer is the training loop: minibatches of a text's positions, the
// clipped gradient, the optimizer's step and the log of a run, for any model
// with the four methods of Model. It began in internal/mlp (D7 and derivation
// 6 of tasks/04-mlp.md); phase 5 gave it the schedules of the rate and the
// clipping (D10 and D11 of tasks/05-deep.md), phase 5b the hooks by which a
// program watches a run and stops it (Tick and Done, tasks/05b-studio.md), and
// phase 6 Config.Sample, which tells a report what a train loss scored
// (tasks/06-bpe.md). It moved here so that phase 7's GPT trains by the same
// loop, which added Config.TrainSample (D9 of tasks/07-gpt.md). Phase 8 added
// gradient accumulation, Config.Accum, and the State of a run at a point of its
// log, which Config.Save writes and Config.From resumes (D11 and D12 of
// tasks/08-tinystories.md). Phase 11 exported a step's micro-batches,
// Accumulate, which gpu's benchmark of a run's step calls, so that it times
// the trainer's own step (step 1 of tasks/11-modern.md). Phase 12 added
// batches drawn by epochs, a permutation of train each, which a fine-tune of
// a few epochs needs (Config.Epochs, D8 of tasks/12-finetune.md).
package trainer

import (
	"encoding/csv"
	"errors"
	"fmt"
	"io"
	"math"
	"slices"
	"strconv"
	"strings"

	"tolk/internal/dataset"
	"tolk/internal/nn"
	"tolk/internal/optim"
	"tolk/internal/tensor"
)

// Model is what Run asks of a model (D9 of tasks/07-gpt.md). A text is a
// []uint16 of token ids (D5 of tasks/08-tinystories.md) and a position an index
// of it, whose meaning is the model's: a target for an MLP, the last target of a
// window for a GPT (D7 of tasks/07-gpt.md).
//
//   - Params lists the parameters, which Run's norm and clipping read and
//     change; opt is built from the same list.
//   - ZeroGrad clears their gradients.
//   - LossGrad adds to them the gradient of the mean loss of its batch of
//     positions, in nats, and returns that loss.
//   - Loss returns the mean loss of the positions, in nats, in evaluation mode.
//     It leaves every Grad as it is, and Run never calls it between LossGrad
//     and the optimizer's Step.
type Model interface {
	Params() []*nn.Param
	ZeroGrad()
	LossGrad(ids []uint16, pos []int) float64
	Loss(ids []uint16, pos []int) float64
}

// Config is how Run trains (D11 of tasks/05-deep.md): Steps steps on
// minibatches of Batch positions, step s at the rate LR(s), with the gradient
// clipped at the global norm Clip (0: never; D10 there), and a point of the
// log every Every steps. Phase 4's training (D7 of tasks/04-mlp.md) is
// LR = optim.Drop(η, at) with the optimizer optim.NewSGD(m.Params(), 0, λ).
// Seed seeds the draws of the train sample and of the batches. Report, if not
// nil, is called with every point as it is logged, so that a long run can show
// its progress.
//
// Tick and Done are for a program that watches a run and may stop it (D6 of
// tasks/05b-studio.md). Tick, if not nil, is called after every step with
// what the step measured. Done, if not nil, is checked before every step, and
// once it is closed Run returns, with a point at the steps done unless one
// was just logged there; ctx.Done() is such a channel. Their zero values
// change nothing: a nil Tick is never called, and a nil channel never closes.
//
// TrainSample, if not nil, is the positions of the train column of the log,
// for a model that scores scattered positions slowly, as a GPT does, by whole
// windows (D9 of tasks/07-gpt.md), or for a train too large to list (D13 of
// tasks/08-tinystories.md). nil is a random sample (D7 of tasks/04-mlp.md).
// The list is scored as it is: Run neither draws it nor checks it against
// train.
//
// Accum is k, the micro-batches of gradient accumulation (D11 and derivation 4
// of tasks/08-tinystories.md): a step's Batch positions go to LossGrad in k
// consecutive parts of Batch/k, so that a batch larger than memory holds is
// one step. 0 and 1 are the batch whole, so a Config without it is the loop of
// phases 4 to 7.
//
// From and Save are a checkpoint's (D12 of tasks/08-tinystories.md). Save, if
// not nil, is called with the State of the run at every point that Run logs, but
// one at a stop. From, if not nil, is such a State of an earlier Run with the
// same model, data, optimizer and Config but its hooks, whose model and optimizer
// m and opt now hold as they were at that point: Run then continues that run. A
// nil From is a run from step 0, and a nil Save is never called.
//
// Epochs draws the batches by epochs (D8 and derivation 5 of
// tasks/12-finetune.md): every epoch sees every train position once, where
// draws with replacement leave e^(−E) of them unseen after E epochs. Position j
// of step s is the q-th of the run, q = s·Batch + j, and it is element q mod n
// of epoch ⌊q/n⌋'s permutation of train's n positions; a step may span two
// epochs. Epoch e's permutation is drawn from a generator of its own, seeded
// by Seed and e (epochSeed), so it is a function of the step, and a State
// resumes it with nothing new. It keeps a permutation of n ints, so it is for
// a train of batches, as a fine-tune's are (D9 there), or of some million
// positions, not for TinyStories' 550 million. false is the draws of phases 4
// to 11.
type Config struct {
	Batch, Steps, Every int
	Accum               int
	Epochs              bool
	LR                  optim.Schedule
	Clip                float64
	Seed                uint64
	Report              func(Point)
	Tick                func(Tick)
	Done                <-chan struct{}
	TrainSample         []int
	From                *State
	Save                func(State) error
}

// State is what the loop of a run holds at a point of its log beyond the model
// and the optimizer (D12 and derivation 7 of tasks/08-tinystories.md): Step, the
// steps done; RNG, the batches' generator as tensor.RNG's MarshalBinary writes
// it; and Log, the log through the point at Step. The stretch of steps since the
// last point is empty at a point, and the train sample is drawn again from the
// seed, so a State, the model and the optimizer at a point are the whole run.
type State struct {
	Step int
	RNG  []byte
	Log  []Point
}

// Check returns an error unless s can resume a run of steps steps: 0 ≤ Step ≤
// steps, a Log whose last point is at Step and did not stop (Save is never
// called there), and an RNG that tensor.RNG's UnmarshalBinary reads.
func (s State) Check(steps int) error {
	if s.Step < 0 || s.Step > steps {
		return fmt.Errorf("the state is at step %d, want 0 to %d", s.Step, steps)
	}
	if len(s.Log) == 0 {
		return errors.New("the state has no log")
	}
	if last := s.Log[len(s.Log)-1]; last.Step != s.Step || last.Stopped() {
		return fmt.Errorf("the log of the state ends at step %d (stopped: %v), want a point at step %d where training goes on",
			last.Step, last.Stopped(), s.Step)
	}
	return new(tensor.RNG).UnmarshalBinary(s.RNG)
}

// Tick is what one step of Run measured (D6 of tasks/05b-studio.md): Step,
// the steps done with it (1 … Steps); Loss, its minibatch loss ℓₛ; Norm, its
// global gradient norm nₛ before clipping; LR, its rate LR(s); and whether its
// gradient was clipped. A point of the log is the mean of the ticks of its
// steps: Batch of their losses and Norm of their norms, MaxNorm their largest
// norm, and Clipped the number clipped. It is the live signal of a run
// (design note 1 there): a point costs two evaluations, a tick nothing.
//
// Tick is called in Run's goroutine, after the step's update and before its
// point if it has one: m is then consistent, and may be evaluated or sampled,
// which changes no number of the run (design note 2 there), but not changed.
type Tick struct {
	Step    int
	Loss    float64
	Norm    float64
	LR      float32
	Clipped bool
}

// Point is one row of a training log (D7 of tasks/04-mlp.md), after Step
// steps: Batch is the mean minibatch loss of the steps since the last point
// (NaN at step 0, before any), Train the loss on the train sample and Val the
// loss on the whole val split, of the model as it is then. Norm and MaxNorm are
// the mean and the largest global gradient norm of the same steps, before
// clipping, and Clipped is how many of them were clipped (D10 of
// tasks/05-deep.md): NaN, NaN and 0 at step 0.
type Point struct {
	Step              int
	Batch, Train, Val float64
	Norm, MaxNorm     float64
	Clipped           int
}

// Stopped reports whether p is the point at which Run stopped, a minibatch
// loss not being finite: a step was taken and Batch is NaN or ±Inf.
func (p Point) Stopped() bool { return p.Step > 0 && !finite(p.Batch) }

// Diverged reports whether the model at p has diverged: training stopped at p,
// or its val loss is not finite, which the last step can leave with no later
// minibatch loss to stop on. Its logits may then be NaN, on which a model's
// sampling panics.
func (p Point) Diverged() bool { return p.Stopped() || !finite(p.Val) }

// Run trains m on minibatches (D7 and derivation 6 of tasks/04-mlp.md) of the
// train positions of the text ids with the optimizer opt, built from
// m.Params() (D11 of tasks/05-deep.md), and returns the log. train is the runs
// of those positions (D6 of tasks/08-tinystories.md), which Run never lists but
// for the random train sample below. Step s = 0, 1, …, Steps−1 is
//
//	draw Batch positions of train, uniformly and with replacement (draw),
//	    or with Epochs the next Batch of the epochs' permutations (epochs)
//	ZeroGrad;  ℓₛ = LossGrad(ids, batch)            at Accum = k ≤ 1, or
//	ZeroGrad;  ℓⱼ = LossGrad(ids, batch[j·B/k : (j+1)·B/k]) for j = 0 … k−1,
//	    ℓₛ = (1/k) Σⱼ ℓⱼ and g ← g/k (Accumulate)    at k > 1
//	nₛ = ‖g‖, the global norm of the gradient (optim.GradNorm), and if
//	    Clip > 0 and nₛ > Clip, g ← g·Clip/nₛ (optim.ClipGradNorm; D10 there)
//	opt.Step(LR(s))
//	Tick{s + 1, ℓₛ, nₛ, LR(s), Clip > 0 and nₛ > Clip}, if Tick is not nil
//
// Each ℓⱼ is the mean loss of its B/k positions, and LossGrad adds its
// gradient ∇ℓⱼ, so ℓₛ and g are the loss and the gradient of the whole batch
// (derivation 4 of tasks/08-tinystories.md): the same step but for the
// rounding of float32 sums taken in parts. At dropout p > 0 the k parts draw
// their masks in turn, other masks of the same distribution. A BatchNorm
// normalizes each part by its own statistics and moves its running averages k
// times a step, so its step is that of k batches of B/k: its loss is not a mean
// over independent positions. The norm and the clipping come after the 1/k, so
// they see the whole batch's gradient.
//
// A point is logged at step 0, after every Every steps, and when training
// ends with steps that no point has counted yet: after the last step, at a
// stop (below) or at Done. Its losses are on all of val and on the train
// sample (Sample): c.TrainSample, or a fixed random len(val) positions of train
// (all of train if that is not more), so that its noise is val's (D7 of
// tasks/04-mlp.md).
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
// Save is called after the Report of each point but a stop's, whose model
// diverged: a run resumed from the point before repeats the stop. Its State's
// Log is Run's own, to which Run only appends, and its RNG a copy. An error of
// Save stops the run after that point, as a closed Done would, and Run returns
// the log through it, leaving the error to Save's caller (D12 of
// tasks/08-tinystories.md).
//
// With From, Run draws its train sample as a run from step 0 does, from a
// generator seeded with Seed, then sets that generator to From.RNG, and logs no
// point at From.Step, which From.Log holds. It takes steps From.Step + 1 …
// Steps, and returns From.Log followed by the points it logs. So a run stopped
// at a point and resumed from it makes the calls of the run straight through,
// and returns its log to the bit (derivation 7 there).
//
// Contract:
//   - the draws come from tensor.NewRNG(Seed), the train sample first, unless
//     it is c.TrainSample, and then the batches, and every sum runs in a fixed
//     order: one seed gives the same log to the bit. With Epochs the batches
//     come from the epochs' own generators, and the train sample is drawn as
//     without them
//   - with Epochs, positions e·n … (e+1)·n − 1 of the run are a permutation
//     of train for every epoch e: each position once
//   - the gradient of a batch is an unbiased estimate of the gradient of the
//     mean loss over train, with covariance Σ/Batch (derivation 6 of
//     tasks/04-mlp.md); not with BatchNorm, whose loss of an example depends on
//     its batch (D6 of tasks/05-deep.md)
//   - evaluation runs after the update, never between LossGrad and Step (D3 of
//     tasks/04-mlp.md)
//
// Panics unless Batch ≥ 1, Steps ≥ 0, Every ≥ 1, Accum is 0 or a k ≥ 1 that
// divides Batch, Clip is finite and ≥ 0, opt and LR are not nil and the rate
// LR(s) of every step s < Steps is positive and finite, if train, val or a
// TrainSample that is not nil is empty, if From is not nil and fails its Check,
// or as LossGrad does. All but LossGrad's are checked before the first step, so a
// Run that panics on them leaves m as it was.
func Run(m Model, ids []uint16, train dataset.Ranges, val []int, opt optim.Optimizer, c Config) []Point {
	if c.Batch < 1 || c.Steps < 0 || c.Every < 1 {
		panic(fmt.Sprintf("trainer: Run: Batch = %d, Steps = %d, Every = %d; want Batch, Every ≥ 1 and Steps ≥ 0",
			c.Batch, c.Steps, c.Every))
	}
	if c.Accum < 0 || c.Accum > 0 && c.Batch%c.Accum != 0 {
		panic(fmt.Sprintf("trainer: Run: Accum = %d with Batch = %d, want 0, or a k ≥ 1 that divides Batch", c.Accum, c.Batch))
	}
	if !(c.Clip >= 0 && c.Clip <= math.MaxFloat64) {
		panic(fmt.Sprintf("trainer: Run: Clip = %v, want a finite norm ≥ 0 (0: never)", c.Clip))
	}
	if opt == nil || c.LR == nil {
		panic(fmt.Sprintf("trainer: Run: optimizer %v, schedule nil: %v; want both", opt, c.LR == nil))
	}
	for s := range c.Steps {
		if lr := c.LR(s); !optim.ValidRate(lr) {
			panic(fmt.Sprintf("trainer: Run: the schedule gives step %d the rate %v, want a positive finite number", s, lr))
		}
	}
	if train.Len() == 0 || len(val) == 0 || c.TrainSample != nil && len(c.TrainSample) == 0 {
		panic(fmt.Sprintf("trainer: Run: %d train, %d val and %d sample positions, want train and val non-empty, and TrainSample too unless it is nil",
			train.Len(), len(val), len(c.TrainSample)))
	}
	if c.From != nil {
		if err := c.From.Check(c.Steps); err != nil {
			panic("trainer: Run: From: " + err.Error())
		}
	}
	rng := tensor.NewRNG(c.Seed)
	sample := c.sampleFrom(rng, train, val)
	var log []Point
	var since stretch // the steps since the last point
	// logPoint logs the point after step steps, reports it and saves the state
	// there, but at a stop; it returns Save's error.
	logPoint := func(step int) error {
		p := since.point(step)
		p.Train, p.Val = m.Loss(ids, sample), m.Loss(ids, val)
		log = append(log, p)
		if c.Report != nil {
			c.Report(p)
		}
		since = stretch{}
		if c.Save == nil || p.Stopped() {
			return nil
		}
		state, _ := rng.MarshalBinary() // which never fails
		return c.Save(State{Step: step, RNG: state, Log: log})
	}

	step := 0 // the steps done, and so the index s of the next
	if c.From != nil {
		rng.UnmarshalBinary(c.From.RNG) // which Check has read
		step, log = c.From.Step, slices.Clone(c.From.Log)
	} else if logPoint(0) != nil {
		return log
	}
	params := m.Params()
	batch := make([]int, c.Batch)
	var by *epochs // with Epochs, the permutation of the epoch at hand
	if c.Epochs {
		by = &epochs{train: train, seed: c.Seed, epoch: -1}
	}
	for step < c.Steps && !closed(c.Done) {
		if by != nil {
			by.fill(step, batch)
		} else {
			draw(rng, train, batch)
		}
		m.ZeroGrad()
		loss := Accumulate(m, ids, batch, c.Accum, params)
		var norm float64
		if c.Clip > 0 {
			norm = optim.ClipGradNorm(params, c.Clip)
		} else {
			norm = optim.GradNorm(params)
		}
		clipped := c.Clip > 0 && norm > c.Clip
		since.add(loss, norm, clipped)
		lr, stop := c.LR(step), !finite(loss) // a loss that is not finite stops training, before its update
		if !stop {
			opt.Step(lr)
		}
		step++
		if c.Tick != nil {
			c.Tick(Tick{Step: step, Loss: loss, Norm: norm, LR: lr, Clipped: clipped})
		}
		if stop {
			break
		}
		if step%c.Every == 0 && logPoint(step) != nil {
			return log
		}
	}
	if since.steps > 0 { // the last step, a stop or Done, unless a point has just counted it
		logPoint(step) // the run ends here whatever Save returns
	}
	return log
}

// Accumulate leaves in the gradients of params, those of m, which the caller has
// zeroed, the gradient of the mean loss of batch, and returns that loss, as one
// LossGrad of batch would (D11 and derivation 4 of tasks/08-tinystories.md). At
// k ≤ 1 it is that LossGrad. At k > 1, a divisor of len(batch), it calls
// LossGrad on the k consecutive parts of len(batch)/k in order, divides the
// summed gradient by k entry by entry in float32, a correctly rounded quotient,
// and returns the mean of the k losses: L = (1/k) Σⱼ Lⱼ and ∇L = (1/k) Σⱼ ∇Lⱼ.
// It is Run's step at Accum = k, which gpu's BenchmarkRunStep times (phase 11).
// Panics if k > 1 does not divide len(batch), before any LossGrad, or as
// LossGrad does.
func Accumulate(m Model, ids []uint16, batch []int, k int, params []*nn.Param) float64 {
	if k <= 1 {
		return m.LossGrad(ids, batch)
	}
	if len(batch)%k != 0 {
		panic(fmt.Sprintf("trainer: Accumulate: %d positions in %d parts, want a k that divides them", len(batch), k))
	}
	var loss float64
	for part := range slices.Chunk(batch, len(batch)/k) {
		loss += m.LossGrad(ids, part)
	}
	for _, p := range params {
		for i := range p.Grad.Data {
			p.Grad.Data[i] /= float32(k)
		}
	}
	return loss / float64(k)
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
// replacement (D7 of tasks/04-mlp.md): train.At(rng.IntN(train.Len())) each,
// the ⌊u·Len⌋-th position, which is what train[rng.IntN(len(train))] drew from
// a list (D6 of tasks/08-tinystories.md).
func draw(rng *tensor.RNG, train dataset.Ranges, batch []int) {
	for k := range batch {
		batch[k] = train.At(rng.IntN(train.Len()))
	}
}

// epochs draws a run's batches by epochs (Config.Epochs, D8 of
// tasks/12-finetune.md): the permutation of the epoch at hand, epoch, of
// train's n positions, as indices of train, drawn with the batches' seed.
type epochs struct {
	train dataset.Ranges
	seed  uint64
	epoch int   // the epoch of order; −1 before the first
	order []int // its permutation of 0 … n−1
}

// fill sets batch to the positions of step: q = step·len(batch) + j at j, which
// is train.At(order[q mod n]) of epoch ⌊q/n⌋. It draws an epoch's permutation
// when its first position comes, so a resumed run draws that of the epoch it
// resumes in, as the run straight through did.
func (e *epochs) fill(step int, batch []int) {
	n := e.train.Len()
	for j := range batch {
		q := step*len(batch) + j
		if k := q / n; k != e.epoch {
			e.epoch, e.order = k, permutation(tensor.NewRNG(epochSeed(e.seed, k)), n, e.order)
		}
		batch[j] = e.train.At(e.order[q%n])
	}
}

// permutation returns a uniform permutation of 0 … n−1 drawn with rng, in the
// memory of dst: shuffle's first n − 1 swaps, the last of which would draw
// nothing.
func permutation(rng *tensor.RNG, n int, dst []int) []int {
	dst = dst[:0]
	for i := range n {
		dst = append(dst, i)
	}
	shuffle(rng, dst, n-1)
	return dst
}

// shuffle draws the first k of s's places in a Fisher–Yates shuffle from the
// front, with rng: j = i + rng.IntN(len(s)−i), and s[i] and s[j] swapped, for
// i = 0 … k−1. The rest of s is left in some order.
func shuffle(rng *tensor.RNG, s []int, k int) {
	for i := range k {
		j := i + rng.IntN(len(s)-i)
		s[i], s[j] = s[j], s[i]
	}
}

// epochSeed returns the seed of epoch e's permutation in a run whose batches'
// seed is seed (derivation 5 of tasks/12-finetune.md): splitmix(splitmix(seed)
// + e), splitmix being SplitMix64's step, a bijection of uint64. Seed + e would
// give seed s's epoch 1 to seed s + 1 as its epoch 0, so the seeds of an
// experiment would share their orders an epoch apart (D11 there); two pairs
// here share a seed only if splitmix(s) − splitmix(s′) = e′ − e, a chance of
// about 2⁻⁶⁴ a pair. Nor is it the seed of the run's own generator, whose
// first draws are the train sample, which would otherwise be the first
// epoch's first batch.
func epochSeed(seed uint64, e int) uint64 {
	return splitmix(splitmix(seed) + uint64(e))
}

// splitmix is SplitMix64's step (Steele, Lea and Flood 2014): z + γ, γ =
// ⌊2⁶⁴/φ⌋ made odd, then its finalizer, two rounds of xor-shift and multiply
// by an odd constant. Each part is a bijection of uint64, and the finalizer
// spreads every bit of z over all 64; γ keeps the finalizer's fixed point 0
// from making epoch 0 of seed 0 the seed 0 itself.
func splitmix(z uint64) uint64 {
	z += 0x9e3779b97f4a7c15
	z = (z ^ z>>30) * 0xbf58476d1ce4e5b9
	z = (z ^ z>>27) * 0x94d049bb133111eb
	return z ^ z>>31
}

// trainSample returns n positions of train drawn without replacement with
// rng, in ascending order: the first n of a partial Fisher–Yates shuffle of
// train's list, j = i + rng.IntN(Len−i) for i = 0 … n−1. If n ≥ Len it returns
// all of train and draws nothing. Either way it lists train, so it is for the
// corpora of phases 4 to 7, whose train holds some hundred thousand positions
// (D6 of tasks/08-tinystories.md).
func trainSample(rng *tensor.RNG, train dataset.Ranges, n int) []int {
	s := train.List()
	if n >= len(s) {
		return s
	}
	shuffle(rng, s, n)
	s = s[:n]
	slices.Sort(s)
	return s
}

// Sample returns the train sample of a Run with c over train and val: the
// positions on which it computes the Train of every Point (D7 of
// tasks/04-mlp.md), for a report that has to say what they hold (D16 of
// tasks/06-bpe.md). That is TrainSample itself, not to be changed, if it is not
// nil. Otherwise Sample makes the first draws of Run, from a generator of its
// own, so calling it changes no run, and like trainSample it returns all of
// train if val is not smaller.
func (c Config) Sample(train dataset.Ranges, val []int) []int {
	return c.sampleFrom(tensor.NewRNG(c.Seed), train, val)
}

// sampleFrom is Sample with the generator given, which it draws from only if
// TrainSample is nil.
func (c Config) sampleFrom(rng *tensor.RNG, train dataset.Ranges, val []int) []int {
	if c.TrainSample != nil {
		return c.TrainSample
	}
	return trainSample(rng, train, len(val))
}

// csvHeader is the first row of a log's CSV.
var csvHeader = []string{"step", "batch", "train", "val", "norm", "max_norm", "clipped"}

// WriteCSV writes a training log as CSV: the header
// step,batch,train,val,norm,max_norm,clipped (D10 of tasks/05-deep.md), then
// one row per point, the losses and norms in the shortest form that reads
// back as the same float64 (NaN as NaN). It returns the first error of w.
func WriteCSV(w io.Writer, log []Point) error {
	format := func(x float64) string { return strconv.FormatFloat(x, 'g', -1, 64) }
	records := [][]string{csvHeader}
	for _, p := range log {
		records = append(records, []string{strconv.Itoa(p.Step), format(p.Batch), format(p.Train), format(p.Val),
			format(p.Norm), format(p.MaxNorm), strconv.Itoa(p.Clipped)})
	}
	return csv.NewWriter(w).WriteAll(records)
}

// ReadCSV reads a log that WriteCSV wrote: its header, then one point per row.
// Every number reads back to the bit, NaN and ±Inf included, so WriteCSV of
// what it returns writes the same bytes, which is how a checkpoint keeps its log
// (D12 of tasks/08-tinystories.md). It returns an error for another header, a
// row of another length (encoding/csv's), and a field that does not parse,
// naming its line and column.
func ReadCSV(r io.Reader) ([]Point, error) {
	records, err := csv.NewReader(r).ReadAll()
	if err != nil {
		return nil, err
	}
	if len(records) == 0 || !slices.Equal(records[0], csvHeader) {
		return nil, fmt.Errorf("trainer: the log's CSV does not start with %s", strings.Join(csvHeader, ","))
	}
	log := make([]Point, len(records)-1)
	for i, rec := range records[1:] { // of 7 fields each, as the header has
		p := &log[i]
		losses := []*float64{&p.Batch, &p.Train, &p.Val, &p.Norm, &p.MaxNorm}
		for j, field := range rec {
			var err error
			switch j {
			case 0:
				p.Step, err = strconv.Atoi(field)
			case 6:
				p.Clipped, err = strconv.Atoi(field)
			default:
				*losses[j-1], err = strconv.ParseFloat(field, 64)
			}
			if err != nil {
				return nil, fmt.Errorf("trainer: the log's CSV, line %d, column %s: %w", i+2, csvHeader[j], err)
			}
		}
	}
	return log, nil
}
