package mlp

import (
	"encoding/csv"
	"fmt"
	"io"
	"math"
	"slices"
	"strconv"

	"llm/internal/nn"
	"llm/internal/tensor"
)

// Step updates every parameter by one step of SGD with L2 regularization
// (D7, derivation 8), element by element in float32:
//
//	w ← w − lr·(∂L/∂w + l2·w)   for C, W₁ and W₂
//	b ← b − lr·∂L/∂b            for b₁ and b₂: biases are not decayed
//
// with ∂L/∂θ the Grad that LossGrad added up. With a zero gradient, a weight
// shrinks by the factor 1 − lr·l2 per step: weight decay. Grad is left as it
// is, so the next step calls ZeroGrad first.
func (m *Model) Step(lr, l2 float32) {
	for _, p := range m.weights() {
		for i, g := range p.Grad.Data {
			p.W.Data[i] -= lr * (g + l2*p.W.Data[i])
		}
	}
	for _, p := range []*nn.Param{m.Hidden.B, m.Out.B} {
		for i, g := range p.Grad.Data {
			p.W.Data[i] -= lr * g
		}
	}
}

// weights returns the parameters that L2 decays (derivation 8): C, W₁ and
// W₂, and not the biases.
func (m *Model) weights() []*nn.Param { return []*nn.Param{m.Emb.Table, m.Hidden.W, m.Out.W} }

// TrainConfig is how Train trains (D7): Steps steps on minibatches of Batch
// positions, at the rate LR before step DropAt and LR/10 from it on (DropAt
// = 0: never), with the L2 regularization L2, and a point of the log every
// Every steps. Seed seeds the draws of the train sample and of the batches.
// Report, if not nil, is called with every point as it is logged, so that a
// long run can show its progress.
type TrainConfig struct {
	Batch, Steps, Every, DropAt int
	LR, L2                      float32
	Seed                        uint64
	Report                      func(Point)
}

// rate returns the learning rate of step s, counted from 0 (D7): LR before
// DropAt, LR/10 from it on, and LR throughout if DropAt = 0.
func (tc TrainConfig) rate(s int) float32 {
	if tc.DropAt > 0 && s >= tc.DropAt {
		return tc.LR / 10
	}
	return tc.LR
}

// Point is one row of a training log (D7), after Step steps: Batch is the
// mean minibatch loss of the steps since the last point (NaN at step 0, before
// any), Train the loss on the train sample and Val the loss on the whole val
// split, of the model as it is then.
type Point struct {
	Step              int
	Batch, Train, Val float64
}

// Stopped reports whether p is the point at which Train stopped, a minibatch
// loss not being finite: a step was taken and Batch is NaN or ±Inf.
func (p Point) Stopped() bool { return p.Step > 0 && !finite(p.Batch) }

// Diverged reports whether the model at p has diverged: training stopped at p,
// or its val loss is not finite, which the last step can leave with no later
// minibatch loss to stop on. Its logits may then be NaN, on which Sample
// panics.
func (p Point) Diverged() bool { return p.Stopped() || !finite(p.Val) }

// Train trains m by minibatch SGD (D7, derivation 6) on the train positions of
// the text ids, and returns the log. Step s = 0, 1, …, Steps−1 is
//
//	draw Batch positions of train, uniformly and with replacement (draw)
//	ZeroGrad;  ℓₛ = LossGrad(ids, batch)
//	Step(rate(s), L2)
//
// A point is logged at step 0, after every Every steps, and after the last
// step. Its losses are on all of val and on the train sample: a fixed random
// len(val) positions of train (all of train if that is not more), so that
// its noise is val's (D7).
//
// The first ℓₛ that is not finite stops training before its update, and is
// logged: the last point then counts step s as done, its Batch is not
// finite (Stopped), and its losses are those of the model that gave ℓₛ.
//
// Contract:
//   - the draws come from tensor.NewRNG(Seed), the train sample first and then
//     the batches, and every sum runs in a fixed order: one seed gives the
//     same log to the bit
//   - the gradient of a batch is an unbiased estimate of the gradient of the
//     mean loss over train, with covariance Σ/Batch (derivation 6)
//   - evaluation runs after the update, never between LossGrad and Step (D3)
//
// Panics unless Batch ≥ 1, Steps ≥ 0, Every ≥ 1, DropAt ≥ 0, LR is positive
// and finite and L2 is finite and ≥ 0, if train or val is empty, or as
// LossGrad does.
func (m *Model) Train(ids, train, val []int, tc TrainConfig) []Point {
	if tc.Batch < 1 || tc.Steps < 0 || tc.Every < 1 || tc.DropAt < 0 ||
		!(tc.LR > 0 && finite(float64(tc.LR))) || !(tc.L2 >= 0 && finite(float64(tc.L2))) {
		panic(fmt.Sprintf("mlp: Train: Batch = %d, Steps = %d, Every = %d, DropAt = %d, LR = %v, L2 = %v; "+
			"want Batch, Every ≥ 1, Steps, DropAt ≥ 0, LR > 0 and L2 ≥ 0, both finite",
			tc.Batch, tc.Steps, tc.Every, tc.DropAt, tc.LR, tc.L2))
	}
	if len(train) == 0 || len(val) == 0 {
		panic(fmt.Sprintf("mlp: Train: %d train and %d val positions, want both non-empty", len(train), len(val)))
	}
	rng := tensor.NewRNG(tc.Seed)
	sample := trainSample(rng, train, len(val))
	var log []Point
	logPoint := func(step int, batch float64) {
		p := Point{step, batch, m.Loss(ids, sample), m.Loss(ids, val)}
		log = append(log, p)
		if tc.Report != nil {
			tc.Report(p)
		}
	}

	logPoint(0, math.NaN())
	batch := make([]int, tc.Batch)
	var sum float64 // of the minibatch losses since the last point
	var count int
	for s := range tc.Steps {
		draw(rng, train, batch)
		m.ZeroGrad()
		loss := m.LossGrad(ids, batch)
		sum, count = sum+loss, count+1
		if !finite(loss) {
			logPoint(s+1, sum/float64(count))
			return log
		}
		m.Step(tc.rate(s), tc.L2)
		if done := s + 1; done%tc.Every == 0 || done == tc.Steps {
			logPoint(done, sum/float64(count))
			sum, count = 0, 0
		}
	}
	return log
}

// finite reports whether x is neither ±Inf nor NaN.
func finite(x float64) bool { return !math.IsInf(x, 0) && !math.IsNaN(x) }

// draw fills batch with positions of train drawn uniformly and with
// replacement (D7): train[⌊u·len(train)⌋] for the next u of rng each.
func draw(rng *tensor.RNG, train, batch []int) {
	for k := range batch {
		batch[k] = train[int(rng.Float64()*float64(len(train)))]
	}
}

// trainSample returns n positions of train drawn without replacement with
// rng, in ascending order: the first n of a partial Fisher–Yates shuffle of a
// copy, j = i + ⌊u·(len(train)−i)⌋ for i = 0 … n−1. If n ≥ len(train) it
// returns train itself and draws nothing.
func trainSample(rng *tensor.RNG, train []int, n int) []int {
	if n >= len(train) {
		return train
	}
	s := slices.Clone(train)
	for i := range n {
		j := i + int(rng.Float64()*float64(len(s)-i))
		s[i], s[j] = s[j], s[i]
	}
	s = s[:n]
	slices.Sort(s)
	return s
}

// WriteCSV writes a training log as CSV: the header step,batch,train,val,
// then one row per point, the losses in the shortest form that reads back as
// the same float64 (NaN as NaN). It returns the first error of w.
func WriteCSV(w io.Writer, log []Point) error {
	format := func(x float64) string { return strconv.FormatFloat(x, 'g', -1, 64) }
	records := [][]string{{"step", "batch", "train", "val"}}
	for _, p := range log {
		records = append(records, []string{strconv.Itoa(p.Step), format(p.Batch), format(p.Train), format(p.Val)})
	}
	return csv.NewWriter(w).WriteAll(records)
}
