package recipe

import (
	"errors"
	"fmt"
	"io/fs"
	"math"
	"slices"
	"testing"
	"time"

	"llm/internal/dataset"
	"llm/internal/gpt"
	"llm/internal/testutil"
	"llm/internal/trainer"
)

// storyLoss is one story of val as an evaluation of all of val scores it: the
// sum L of the losses of its n positions.
type storyLoss struct {
	l float64
	n int
}

// storyLosses returns the losses of the stories of c's val, scored by m as a
// log scores all of val (LossesAt at T/2), by story number, and the losses of
// all its positions in order.
func storyLosses(m *gpt.Model, c *Corpus) (map[int]storyLoss, []float64) {
	val := c.Split.Val.List()
	losses := m.LossesAt(c.IDs, val, m.Config.LogStride())
	stories := map[int]storyLoss{}
	for k, p := range val {
		s := storyOf(c.Starts, p)
		st := stories[s]
		st.l, st.n = st.l+losses[k], st.n+1
		stories[s] = st
	}
	return stories, losses
}

// storyOf returns the number of the segment of starts that holds position p.
func storyOf(starts []int, p int) int {
	s, _ := slices.BinarySearch(starts, p+1)
	return s - 1
}

// sampleLoss returns the mean loss of the positions of sample, a sample of
// whole stories of val, from the losses of its stories, and how many stories it
// holds.
func sampleLoss(stories map[int]storyLoss, starts []int, sample dataset.Ranges) (mean float64, m int) {
	var l float64
	var n int
	for _, run := range sample.Runs() {
		for s := storyOf(starts, run.Lo); s <= storyOf(starts, run.Hi-1); s++ {
			l, n, m = l+stories[s].l, n+stories[s].n, m+1
		}
	}
	return l / float64(n), m
}

// TestEvalError is the experiment of step 8 of tasks/08-tinystories.md: the
// standard error of a log point's val when it scores a sample of Eval positions
// in whole stories (D13), at Eval = 2¹⁷, 2¹⁸ and 2¹⁹, against derivation 6. S of
// D14 scores all of TinyStories' val once at its init and once after 2000 steps of
// 32 windows in 4 micro-batches, story by story. From those losses:
//
//   - naive: s/√n, the error if the n positions were independent, s the
//     standard deviation of a position's loss;
//   - by stories: the error of the ratio Σ Lᵢ / Σ nᵢ over m stories drawn
//     without replacement from the M of val, √((1 − m/M) · Σ eᵢ² / (M − 1) / m) / n̄,
//     with eᵢ = Lᵢ − R·nᵢ, R the mean loss of all of val and n̄ = N/M its mean
//     story (Cochran's ratio estimator);
//   - drawn: the standard deviation of the mean of 400 samples that
//     dataset.SampleSegments draws with seeds 1 … 400, from the same losses.
//
// It also scores the sample of each size that a run of Seed 1 logs, as the log
// does, with its time, and the difference from the same stories' mean in the
// pass over all of val, which their windows' other starts make. Skipped without
// the token file of cmd/tokenize -corpus tinystories -vocab 4096; about 45 minutes.
func TestEvalError(t *testing.T) {
	testutil.LongExperiment(t)
	evalError(t, "tinystories", 2000)
}

// evalError is TestEvalError on the corpus of stories name, trained for steps
// steps between the two measurements.
func evalError(t *testing.T, name string, steps int) {
	r := Phase7()
	r.Corpus, r.Vocab, r.Context, r.Emb, r.Heads, r.Layers, r.Dropout = name, 4096, 256, 128, 4, 4, 0
	r.Beta2, r.WD, r.Warmup = 0.95, 0.1, steps/10
	r.Batch, r.Accum, r.Steps, r.Every, r.Eval = 32, 4, steps, steps/2, 1<<18
	c, err := Load(testutil.DataDir, r)
	if errors.Is(err, fs.ErrNotExist) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatal(err)
	}
	x := New(r, c)
	m := x.Model.(*gpt.Model)
	t.Logf("S on %s: %s, %d parameters; val %d positions", name, r.Shape(), m.NumParams(), c.Split.Val.Len())

	measure := func(when string) {
		start := time.Now()
		stories, losses := storyLosses(m, c)
		pass := time.Since(start)
		var all float64
		for _, l := range losses {
			all += l
		}
		n := len(losses)
		mean := all / float64(n)
		var ss, means, mean2 float64 // Σ (ℓ − R)², and the story means' sum and sum of squares
		for _, l := range losses {
			ss += (l - mean) * (l - mean)
		}
		var ee float64 // Σ eᵢ²
		for _, st := range stories {
			e := st.l - mean*float64(st.n)
			ee += e * e
			means, mean2 = means+st.l/float64(st.n), mean2+(st.l/float64(st.n))*(st.l/float64(st.n))
		}
		bigM := len(stories)
		sPos := math.Sqrt(ss / float64(n-1))
		sStory := math.Sqrt((mean2 - means*means/float64(bigM)) / float64(bigM-1))
		nBar := float64(n) / float64(bigM)
		t.Logf("%s: all of val %.4f nats in %v (%.0f positions a second); a position's s = %.4f, a story's mean's s = %.4f, n̄ = %.1f, M = %d",
			when, mean, pass.Round(time.Second), float64(n)/pass.Seconds(), sPos, sStory, nBar, bigM)
		t.Logf("%s: | Eval | stories m | naive | by stories | drawn | by stories / naive | the run's sample | its stories in the pass | time |", when)
		for _, eval := range []int{1 << 17, 1 << 18, 1 << 19} {
			var sum, sum2 float64
			var ms int
			const draws = 400
			for seed := uint64(1); seed <= draws; seed++ {
				v, k := sampleLoss(stories, c.Starts, dataset.SampleSegments(c.Split.Val, c.Starts, eval, seed))
				sum, sum2, ms = sum+v, sum2+v*v, ms+k
			}
			drawn := math.Sqrt((sum2 - sum*sum/draws) / (draws - 1))
			mBar := float64(ms) / draws
			byStories := math.Sqrt((1-mBar/float64(bigM))*ee/float64(bigM-1)/mBar) / nBar
			naive := sPos / math.Sqrt(float64(eval))

			sample := dataset.SampleSegments(c.Split.Val, c.Starts, eval, r.Seed+3)
			start := time.Now()
			logged := m.Loss(c.IDs, sample.List())
			took := time.Since(start)
			inPass, _ := sampleLoss(stories, c.Starts, sample)
			t.Logf("%s: | 2^%d | %.0f | %.5f | %.5f | %.5f | %.2f | %.4f | %+.5f | %v |", when, int(math.Log2(float64(eval))), mBar,
				naive, byStories, drawn, byStories/naive, logged, inPass-logged, took.Round(time.Second))
		}
	}

	measure("at init")
	tc := x.TC
	var training time.Duration // the time of the steps, without the points
	start := time.Now()
	mark := start
	tc.Tick = func(trainer.Tick) { training, mark = training+time.Since(mark), time.Now() }
	tc.Report = func(p trainer.Point) {
		t.Logf("step %d: batch %.4f, train %.4f, val %.4f (samples of 2^18), norm %.3f, clipped %d, %v",
			p.Step, p.Batch, p.Train, p.Val, p.Norm, p.Clipped, time.Since(start).Round(time.Second))
		mark = time.Now()
	}
	trainer.Run(x.Model, c.IDs, x.Train, x.Val, x.Opt, tc)
	t.Logf("%d steps of 32 windows of 256 in 4 micro-batches: %v in all, %v in steps, %.0f tokens a second, %.0f ms a step",
		steps, time.Since(start).Round(time.Second), training.Round(time.Second), float64(r.Steps*r.Batch*r.Context)/training.Seconds(),
		float64(training.Milliseconds())/float64(r.Steps))
	measure(fmt.Sprintf("after %d steps", steps))
}
