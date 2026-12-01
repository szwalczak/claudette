package studio

import (
	"fmt"
	"io"
	"math"
	"slices"

	"tolk/internal/plot"
	"tolk/internal/trainer"
)

// maxBuckets is the most points that a series of a run's steps has on a
// chart (design note 5): plot's area is 624 pixels wide, so more draw
// nothing more.
const maxBuckets = 500

// bucket is k consecutive steps of a run summed up for a chart (design note
// 5): their mean step, and the mean and the largest of a value of each.
type bucket struct {
	step, mean, max float64
}

// bucketSize is the k of buckets for n steps: ⌈n/maxBuckets⌉, and 1 for none.
func bucketSize(n int) int { return max(1, (n+maxBuckets-1)/maxBuckets) }

// buckets cuts n steps of a run, the i-th of which (i = 0 … n−1) is step
// from + i + 1 as Tick.Step counts, into buckets of k = bucketSize(n)
// consecutive steps, at most maxBuckets of them; the last one has the
// n − (⌈n/k⌉ − 1)·k steps left. Each has the mean of its steps, and the mean and
// the largest of value(i) over them, summed in the order of i. The mean of k
// minibatch losses has the noise σ_B/√k (design note 5). A NaN or ±Inf value
// makes its bucket's mean NaN or ±Inf, which breaks the chart's line there, and
// a NaN its largest (Go's max). from is 0 but for the ticks of a model loaded
// from a checkpoint, which start after its step (model.base).
func buckets(from, n int, value func(i int) float64) []bucket {
	k := bucketSize(n)
	var bs []bucket
	for lo := 0; lo < n; lo += k {
		hi := min(lo+k, n)
		sum, largest := 0.0, math.Inf(-1)
		for i := lo; i < hi; i++ {
			v := value(i)
			sum, largest = sum+v, max(largest, v)
		}
		// The steps from + lo + 1 … from + hi, whose mean is halfway between the two.
		bs = append(bs, bucket{step: float64(2*from+lo+1+hi) / 2, mean: sum / float64(hi-lo), max: largest})
	}
	return bs
}

// columns returns the steps, the means and the largest values of bs, as the
// X and Y of a series.
func columns(bs []bucket) (steps, means, largest []float64) {
	for _, b := range bs {
		steps, means, largest = append(steps, b.step), append(means, b.mean), append(largest, b.max)
	}
	return steps, means, largest
}

// charts are the charts that Chart draws (D9), each from a snapshot of the
// session's model.
var charts = map[string]func(w io.Writer, m model) error{
	"loss": lossChart,
	"norm": normChart,
	"rate": rateChart,
}

// Chart writes the chart name of the session's model to w as SVG (D9):
// "loss", "norm" or "rate". It draws what the run has published so far, and
// can be called while it trains. It returns an error wrapping ErrNoChart for
// another name, one wrapping ErrState before the first Build, or the error
// of plot.Lines.
func (s *Session) Chart(w io.Writer, name string) error {
	draw, ok := charts[name]
	if !ok {
		return fmt.Errorf("%w: %q, want loss, norm or rate", ErrNoChart, name)
	}
	m, err := s.snapshot(chart)
	if err != nil {
		return err
	}
	return draw(w, m)
}

// points returns the steps, the train losses and the val losses of the
// points of log, as the X and Ys of the series that draw them.
func points(log []trainer.Point) (steps, train, val []float64) {
	for _, p := range log {
		steps, train, val = append(steps, float64(p.Step)), append(train, p.Train), append(val, p.Val)
	}
	return steps, train, val
}

// ends is the x of a constant line across a run of steps steps: a series of
// two points (D9).
func ends(steps int) []float64 { return []float64{0, float64(steps)} }

// lossChart draws the loss (D9): the mean minibatch loss of each bucket of
// steps, the train and val losses of every point of the log, and the counted
// bigram's val loss as the line to beat, across the planned steps, if there
// is one: a fine-tune has none (newModel).
func lossChart(w io.Writer, m model) error {
	x, means, _ := columns(buckets(m.base, len(m.ticks), func(i int) float64 { return m.ticks[i].Loss }))
	steps, train, val := points(m.log)
	series := []plot.Series{
		{Name: fmt.Sprintf("minibatch (k = %d)", bucketSize(len(m.ticks))), X: x, Y: means},
		{Name: "train", X: steps, Y: train},
		{Name: "val", X: steps, Y: val},
	}
	if !math.IsNaN(m.baseline) {
		series = append(series, plot.Series{Name: "counted bigram, val", X: ends(m.recipe.Steps), Y: []float64{m.baseline, m.baseline}})
	}
	return plot.Lines(w, "Loss", "step", "loss (nats)", nil, series)
}

// normChart draws the global norm of the gradient before clipping (D9, D10
// of tasks/05-deep.md): its mean and its largest value in each bucket of
// steps, since a spike that a mean hides is what the plain deep networks of
// phase 5 showed before they died, and the clipping norm if there is one.
func normChart(w io.Writer, m model) error {
	n := len(m.ticks)
	x, means, largest := columns(buckets(m.base, n, func(i int) float64 { return m.ticks[i].Norm }))
	series := []plot.Series{
		{Name: fmt.Sprintf("mean (k = %d)", bucketSize(n)), X: x, Y: means},
		{Name: "largest", X: x, Y: largest},
	}
	if c := m.recipe.Clip; c > 0 {
		series = append(series, plot.Series{Name: "clip", X: ends(m.recipe.Steps), Y: []float64{c, c}})
	}
	return plot.Lines(w, "Gradient norm, before clipping", "step", "global norm", nil, series)
}

// rateChart draws the rate (D9): the whole schedule, from the moment the
// model is built, so that its warmup and its decay show before the first
// step, and over it the rates of the steps done so far.
func rateChart(w io.Writer, m model) error {
	lr := m.run.TC.LR
	plan, planned, _ := columns(buckets(0, m.recipe.Steps, func(i int) float64 { return float64(lr(i)) }))
	done, rates, _ := columns(buckets(m.base, len(m.ticks), func(i int) float64 { return float64(m.ticks[i].LR) }))
	return plot.Lines(w, "Learning rate", "step", "η", nil, []plot.Series{
		{Name: "schedule", X: plan, Y: planned},
		{Name: "steps done", X: done, Y: rates},
	})
}

// maxCompare is the most runs that the compare chart draws (D15): one color
// each, of plot's palette.
const maxCompare = 8

// Compare writes the compare chart to w as SVG (D15): the val loss of every
// point of the log of each run numbered in runs (RunSummary.N), one line
// each, in the order given, drawn up to the step the run ended at, in bits per
// byte, since a nat of a token is not a nat of a character, nor one of another
// V (D16 of tasks/06-bpe.md). A val loss that is not finite breaks its line.
// The title names no line of noise, since none fits every model: phase 5 took
// a difference below 0.01 nats as noise for its MLP, 0.014 bits per byte on
// Shakespeare's characters, and three seeds of phase 7's GPT end within 0.0044
// on its tokens. The Runs' help gives both (step 4 of tasks/07b-studio-ux.md).
// Compare reads only the runs that have ended, so it draws in any state. It
// returns an error for no runs, more than maxCompare, a number that no run has
// or one given twice; an error wrapping ErrState once the session is closed; or
// the error of plot.Lines.
func (s *Session) Compare(w io.Writer, runs []int) error {
	if len(runs) == 0 || len(runs) > maxCompare {
		return fmt.Errorf("studio: compare %d runs, want 1 to %d", len(runs), maxCompare)
	}
	s.mu.Lock()
	err, past := s.allows(compare), s.runs // what runs holds never changes (ended)
	s.mu.Unlock()
	if err != nil {
		return err
	}
	series := make([]plot.Series, len(runs))
	for i, n := range runs {
		switch {
		case n < 1 || n > len(past):
			return fmt.Errorf("studio: compare run %d, want a run that has ended; the session has %d", n, len(past))
		case slices.Contains(runs[:i], n):
			return fmt.Errorf("studio: compare run %d twice", n)
		}
		steps, _, val := points(past[n-1].log)
		for k := range val {
			val[k] *= past[n-1].summary.ValBits
		}
		series[i] = plot.Series{Name: fmt.Sprintf("run %d", n), X: steps, Y: val}
	}
	return plot.Lines(w, "Val loss", "step", "val loss (bits per byte)", nil, series)
}
