package trainer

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

	"tolk/internal/dataset"
	"tolk/internal/mlp"
	"tolk/internal/nn"
	"tolk/internal/optim"
	"tolk/internal/plot"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
	"tolk/internal/tokenizer"
)

// small returns the model of most tests, the configuration of the gradient
// check of tasks/04-mlp.md: V = 7, n = 3, d = 4, H = 6, with one hidden layer.
func small(act string) mlp.Config {
	return mlp.Config{V: 7, Context: 3, Emb: 4, Hidden: 6, Layers: 1, Act: act, Norm: "none"}
}

// smallDeep is small with the given number of hidden layers.
func smallDeep(act string, layers int) mlp.Config {
	c := small(act)
	c.Layers = layers
	return c
}

// adamW returns the optimizer of phase 5's recipe over the parameters of m,
// with its weight decay λ = 0.01 (D8 of tasks/05-deep.md).
func adamW(m Model) optim.Optimizer {
	return optim.NewAdamW(m.Params(), optim.AdamBeta1, optim.AdamBeta2, 0.01)
}

// runByHand is Run's contract written out step by step, for
// TestRunIsTheLoop, without its hooks: from one RNG the train sample and
// then the batches; ZeroGrad, LossGrad on each of the k = max(Accum, 1)
// consecutive parts of the batch, the mean of their losses and the gradient
// divided by k (at k = 1 a division by 1, which changes no number), the norm
// of the gradient, which is then clipped if it is above Clip > 0, and
// opt.Step at the rate LR(s); the tick of every step; a point at step 0,
// every Every steps and after the last, of the ticks since the last point:
// the means of their losses and of their norms, the largest norm and the
// number clipped; and a stop, ticked and logged, at the first loss that is
// not finite. It returns the log and the ticks.
func runByHand(m Model, ids []uint16, train dataset.Ranges, val []int, opt optim.Optimizer, tc Config) ([]Point, []Tick) {
	rng := tensor.NewRNG(tc.Seed)
	sample := trainSample(rng, train, len(val))
	point := func(step int, ticks []Tick) Point {
		p := Point{Step: step, Batch: math.NaN(), Train: m.Loss(ids, sample), Val: m.Loss(ids, val), Norm: math.NaN(), MaxNorm: math.NaN()}
		if len(ticks) > 0 {
			var loss, norm float64
			p.MaxNorm = math.Inf(-1)
			for _, k := range ticks {
				loss, norm, p.MaxNorm = loss+k.Loss, norm+k.Norm, max(p.MaxNorm, k.Norm)
				if k.Clipped {
					p.Clipped++
				}
			}
			p.Batch, p.Norm = loss/float64(len(ticks)), norm/float64(len(ticks))
		}
		return p
	}
	log := []Point{point(0, nil)}
	var ticks, since []Tick // all of them, and those since the last point
	for s := 0; s < tc.Steps; s++ {
		pos := make([]int, tc.Batch)
		draw(rng, train, pos)
		m.ZeroGrad()
		parts, loss := max(tc.Accum, 1), 0.0
		for j := range parts {
			loss += m.LossGrad(ids, pos[j*tc.Batch/parts:(j+1)*tc.Batch/parts])
		}
		loss /= float64(parts)
		for _, p := range m.Params() {
			for i := range p.Grad.Data {
				p.Grad.Data[i] /= float32(parts)
			}
		}
		norm := optim.GradNorm(m.Params())
		if tc.Clip > 0 {
			optim.ClipGradNorm(m.Params(), tc.Clip)
		}
		k := Tick{Step: s + 1, Loss: loss, Norm: norm, LR: tc.LR(s), Clipped: tc.Clip > 0 && norm > tc.Clip}
		ticks, since = append(ticks, k), append(since, k)
		if !finite(loss) {
			return append(log, point(s+1, since)), ticks
		}
		opt.Step(k.LR)
		if (s+1)%tc.Every == 0 || s+1 == tc.Steps {
			log = append(log, point(s+1, since))
			since = nil
		}
	}
	return log, ticks
}

// sameTicks reports whether two runs ticked the same, to the bit, NaN
// included.
func sameTicks(a, b []Tick) bool {
	bits := func(x float64) uint64 { return math.Float64bits(x) }
	return slices.EqualFunc(a, b, func(j, k Tick) bool {
		return j.Step == k.Step && bits(j.Loss) == bits(k.Loss) && bits(j.Norm) == bits(k.Norm) &&
			math.Float32bits(j.LR) == math.Float32bits(k.LR) && j.Clipped == k.Clipped
	})
}

// sameLosses reports whether two logs have the same steps and losses, to the
// bit, NaN included: the columns of phase 4's logs.
func sameLosses(a, b []Point) bool {
	bits := func(x float64) uint64 { return math.Float64bits(x) }
	return slices.EqualFunc(a, b, func(p, q Point) bool {
		return p.Step == q.Step && bits(p.Batch) == bits(q.Batch) && bits(p.Train) == bits(q.Train) && bits(p.Val) == bits(q.Val)
	})
}

// sameLog reports whether two logs are equal in every field, to the bit, NaN
// included: their losses (sameLosses), norms and clipped steps.
func sameLog(a, b []Point) bool {
	bits := func(x float64) uint64 { return math.Float64bits(x) }
	return sameLosses(a, b) && slices.EqualFunc(a, b, func(p, q Point) bool {
		return bits(p.Norm) == bits(q.Norm) && bits(p.MaxNorm) == bits(q.MaxNorm) && p.Clipped == q.Clipped
	})
}

// sameParams reports whether two models have the same parameters, to the bit.
func sameParams(a, b Model) bool {
	bits := func(x float32) uint32 { return math.Float32bits(x) }
	for i, p := range a.Params() {
		if !slices.EqualFunc(p.W.Data, b.Params()[i].W.Data, func(x, y float32) bool { return bits(x) == bits(y) }) {
			return false
		}
	}
	return true
}

// TestRunIsTheLoop: Run gives the log of runByHand to the bit, and the
// same parameters, for a plain run, a drop of the rate, L2, a number of steps
// that Every does not divide, no steps, a val split larger than train (the
// sample is then all of train), a rate so large that the loss stops being
// finite, and clipping at a norm that some steps are above and some below,
// with a cosine schedule. Report sees every point of the log, in order. Tick
// sees runByHand's ticks, one per step done, the stop's included, so every
// point is the mean of the ticks of its steps, to the bit (D6 of
// tasks/05b-studio.md); and each point comes after the ticks of its steps and
// before the next one. Accumulation (D11 of tasks/08-tinystories.md) at k = 1
// is the plain run to the bit, and at k = 2 and 4 it is the loop by hand, in
// parts of 2 and 1, clipped and diverging too; at k = 3 of B = 6 too, where the
// gradient's division by 3 is not a product by a rounded 1/3.
func TestRunIsTheLoop(t *testing.T) {
	plain := Config{Batch: 4, Steps: 12, Every: 3, LR: optim.Constant(0.3), Seed: 9}
	tests := []struct {
		name   string
		change func(tc *Config)
		l2     float32
		short  bool // val larger than train
		stops  bool // the loss stops being finite
	}{
		{"plain", func(tc *Config) {}, 0, false, false},
		{"drop", func(tc *Config) { tc.LR = optim.Drop(0.3, 5) }, 0, false, false},
		{"l2", func(tc *Config) {}, 0.1, false, false},
		{"steps not a multiple of every", func(tc *Config) { tc.Steps = 13 }, 0, false, false},
		{"no steps", func(tc *Config) { tc.Steps = 0 }, 0, false, false},
		{"val larger than train", func(tc *Config) {}, 0, true, false},
		{"diverging", func(tc *Config) { tc.LR, tc.Steps = optim.Constant(1e30), 50 }, 0, false, true},
		{"clip, cosine", func(tc *Config) { tc.Clip, tc.LR = 0.9, optim.WarmupCosine(0.3, 0.03, 3, 12) }, 0, false, false},
		{"accum 1", func(tc *Config) { tc.Accum = 1 }, 0, false, false},
		{"accum 2", func(tc *Config) { tc.Accum = 2 }, 0.1, false, false},
		{"accum 3 of 6, a quotient that a product by 1/3 misses", func(tc *Config) { tc.Batch, tc.Accum = 6, 3 }, 0, false, false},
		{"accum 4, clip, cosine", func(tc *Config) {
			tc.Accum, tc.Clip, tc.LR = 4, 0.9, optim.WarmupCosine(0.3, 0.03, 3, 12)
		}, 0, false, false},
		{"accum 2, diverging", func(tc *Config) { tc.Accum, tc.LR, tc.Steps = 2, optim.Constant(1e30), 50 }, 0, false, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tc := plain
			tt.change(&tc)
			rng := tensor.NewRNG(8)
			m := mlp.New(small("tanh"), rng)
			ids := testutil.RandomText(rng, 200, m.Config.V)
			train, val := testutil.SpanRanges(3, 150), testutil.Span(150, 200)
			if tt.short {
				train, val = testutil.SpanRanges(3, 20), testutil.Span(20, 200)
			}
			byHand := mlp.New(m.Config, tensor.NewRNG(8))
			want, wantTicks := runByHand(byHand, ids, train, val, optim.NewSGD(byHand.Params(), 0, tt.l2), tc)

			var reported []Point
			var ticks []Tick
			tc.Report = func(p Point) {
				if len(ticks) != p.Step {
					t.Errorf("the point of step %d came after %d ticks, want %d", p.Step, len(ticks), p.Step)
				}
				reported = append(reported, p)
			}
			tc.Tick = func(k Tick) { ticks = append(ticks, k) }
			got := Run(m, ids, train, val, optim.NewSGD(m.Params(), 0, tt.l2), tc)
			if !sameLog(got, want) {
				t.Errorf("log %v, want %v", got, want)
			}
			if !sameLog(reported, got) {
				t.Errorf("Report saw %v, the log is %v", reported, got)
			}
			if !sameTicks(ticks, wantTicks) {
				t.Errorf("ticks %v, want %v", ticks, wantTicks)
			}
			if !sameParams(m, byHand) {
				t.Error("Run and the loop by hand end with different parameters")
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
			clipped := 0
			for _, p := range got {
				clipped += p.Clipped
			}
			if tc.Clip > 0 && !(clipped > 0 && clipped < tc.Steps) {
				t.Errorf("clipping at %v clipped %d of %d steps, want some but not all", tc.Clip, clipped, tc.Steps)
			}
			t.Logf("%d points, the last %+v", len(got), last)
		})
	}
}

// fake is a Model and its Optimizer in one, for what needs no MLP (D9 of
// tasks/07-gpt.md). ZeroGrad clears its one parameter's gradient and each
// LossGrad adds 1 to it, as a model adds its gradient; its Step updates
// nothing, and it records every call in order, with the positions of each Loss
// and LossGrad. The loss of a list is the mean of its positions, so that a
// column of the log says which list it scored.
type fake struct {
	w       *nn.Param
	calls   []string
	scored  [][]int // the positions of every Loss
	batches [][]int // the positions of every LossGrad
}

func newFake() *fake { return &fake{w: nn.NewParam(tensor.New(1))} }

func (f *fake) Params() []*nn.Param { return []*nn.Param{f.w} }
func (f *fake) ZeroGrad()           { f.calls, f.w.Grad.Data[0] = append(f.calls, "zero"), 0 }

func (f *fake) LossGrad(_ []uint16, pos []int) float64 {
	f.calls, f.batches = append(f.calls, "grad"), append(f.batches, slices.Clone(pos))
	f.w.Grad.Data[0]++
	return mean(pos)
}

func (f *fake) Loss(_ []uint16, pos []int) float64 {
	f.calls, f.scored = append(f.calls, "loss"), append(f.scored, pos)
	return mean(pos)
}

func (f *fake) Step(float32) { f.calls = append(f.calls, "step") }

// mean returns the mean of the positions pos.
func mean(pos []int) float64 {
	var sum int
	for _, p := range pos {
		sum += p
	}
	return float64(sum) / float64(len(pos))
}

// TestRunAsksTheModel (D9 of tasks/07-gpt.md): the four methods of Model are all
// Run needs, with no MLP behind them, called in the order of its contract. A
// point scores the train sample and then val, after the update (D3 of
// tasks/04-mlp.md) and never between LossGrad and Step; a step is ZeroGrad,
// LossGrad on Batch positions of train, and Step.
func TestRunAsksTheModel(t *testing.T) {
	f := newFake()
	train, val := testutil.SpanRanges(100, 110), testutil.Span(200, 204)
	log := Run(f, nil, train, val, f, Config{Batch: 3, Steps: 3, Every: 2, LR: optim.Constant(0.1), Seed: 9})

	point := []string{"loss", "loss"}
	step := []string{"zero", "grad", "step"}
	want := slices.Concat(point, step, step, point, step, point)
	if !slices.Equal(f.calls, want) {
		t.Errorf("calls %v, want %v", f.calls, want)
	}
	for k, pos := range f.batches {
		if len(pos) != 3 || slices.ContainsFunc(pos, func(p int) bool { return !train.Contains(p) }) {
			t.Errorf("batch %d is %v, want 3 positions of train", k, pos)
		}
	}
	for k, p := range log {
		if p.Val != mean(val) || p.Train != mean(f.scored[2*k]) {
			t.Errorf("point %d %+v, want val %v and train %v", k, p, mean(val), mean(f.scored[2*k]))
		}
	}
	if p := log[len(log)-1]; p.Step != 3 || p.Norm != 1 || p.MaxNorm != 1 {
		t.Errorf("the last point %+v, want step 3 and the norms of a gradient of 1", p)
	}
}

// TestRunAccumulates (D11 of tasks/08-tinystories.md): at Accum = k a step is
// ZeroGrad, k LossGrads and Step, and its k batches are the consecutive parts of
// the Batch positions that Accum 0 draws, in order. The k gradients of 1 add up
// to k, which the division brings back to 1, and a step's loss is the mean of the
// parts' losses, the mean of all its positions.
func TestRunAccumulates(t *testing.T) {
	train, val := testutil.SpanRanges(100, 1000), testutil.Span(2000, 2004)
	c := Config{Batch: 12, Steps: 3, Every: 3, LR: optim.Constant(0.1), Seed: 9}
	whole := newFake()
	Run(whole, nil, train, val, whole, c)
	for _, k := range []int{2, 3, 12} {
		t.Run(fmt.Sprint(k), func(t *testing.T) {
			f := newFake()
			c := c
			c.Accum = k
			var ticks []Tick
			c.Tick = func(tk Tick) { ticks = append(ticks, tk) }
			log := Run(f, nil, train, val, f, c)

			point := []string{"loss", "loss"}
			step := slices.Concat([]string{"zero"}, slices.Repeat([]string{"grad"}, k), []string{"step"})
			if want := slices.Concat(point, step, step, step, point); !slices.Equal(f.calls, want) {
				t.Errorf("calls %v, want %v", f.calls, want)
			}
			var parts [][]int
			for _, b := range whole.batches {
				parts = append(parts, slices.Collect(slices.Chunk(b, 12/k))...)
			}
			if !slices.EqualFunc(f.batches, parts, slices.Equal[[]int]) {
				t.Errorf("batches %v, want the parts of %v", f.batches, whole.batches)
			}
			for s, tk := range ticks {
				if want := mean(whole.batches[s]); !(math.Abs(tk.Loss-want) <= 1e-12*want) || tk.Norm != 1 {
					t.Errorf("step %d: loss %v and norm %v, want the batch's mean %v and 1", s+1, tk.Loss, tk.Norm, want)
				}
			}
			if p := log[len(log)-1]; p.Norm != 1 || p.MaxNorm != 1 {
				t.Errorf("the last point %+v, want the norms of a gradient of 1", p)
			}
		})
	}
}

// TestRunTrainSample (D9 of tasks/07-gpt.md): with no TrainSample the train
// column scores the random sample of D7 of tasks/04-mlp.md, as ever, and the
// batches follow its draws. A list is scored as it is, in its order, at every
// point, whatever train and val are, even outside train and of another length
// than val, and draws nothing, so the batches are the first draws of Seed. Sample
// returns what Run scored, the list itself if there is one.
func TestRunTrainSample(t *testing.T) {
	train, val := testutil.SpanRanges(100, 150), testutil.Span(200, 210)
	short, list := testutil.SpanRanges(100, 110), []int{7, 3, 120}
	tests := []struct {
		name  string
		list  []int
		train dataset.Ranges
		val   []int
	}{
		{"nil", nil, train, val},
		{"nil, val as large as train", nil, short, val},
		{"a list", list, train, val},
		{"a list, val as large as train", list, short, val},
		{"a list longer than val", testutil.Span(100, 120), train, val},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c := Config{Batch: 4, Steps: 4, Every: 2, LR: optim.Constant(0.1), Seed: 9, TrainSample: tt.list}
			rng := tensor.NewRNG(c.Seed)
			want := tt.list
			if want == nil {
				want = trainSample(rng, tt.train, len(tt.val))
			}
			batches := make([][]int, c.Steps)
			for s := range batches {
				batches[s] = make([]int, c.Batch)
				draw(rng, tt.train, batches[s])
			}

			f := newFake()
			log := Run(f, nil, tt.train, tt.val, f, c)
			got := c.Sample(tt.train, tt.val)
			if !slices.Equal(got, want) {
				t.Errorf("Sample gave %v, want %v", got, want)
			}
			if tt.list != nil && &got[0] != &tt.list[0] {
				t.Error("Sample gave a copy of the list, want the list")
			}
			for k, p := range log {
				if pos := f.scored[2*k]; !slices.Equal(pos, want) || p.Train != mean(want) {
					t.Errorf("point %d scored %v, Train = %v, want %v, Train = %v", k, pos, p.Train, want, mean(want))
				}
				if pos := f.scored[2*k+1]; !slices.Equal(pos, tt.val) {
					t.Errorf("point %d scored %v as val, want %v", k, pos, tt.val)
				}
			}
			if !slices.EqualFunc(f.batches, batches, slices.Equal[[]int]) {
				t.Errorf("batches %v, want %v", f.batches, batches)
			}
		})
	}
}

// recorder is an Optimizer that updates nothing and records the rate of
// every Step.
type recorder struct{ rates []float32 }

func (r *recorder) Step(lr float32) { r.rates = append(r.rates, lr) }

// gradNorms is an Optimizer that updates nothing and records the global norm
// of the gradients of params at every Step: the gradients it is given.
type gradNorms struct {
	params []*nn.Param
	norms  []float64
}

func (g *gradNorms) Step(float32) { g.norms = append(g.norms, optim.GradNorm(g.params)) }

// TestRunClips (D10 of tasks/05-deep.md): with an optimizer that updates
// nothing, every step has the same batch and the same gradient with and
// without clipping. Without it the optimizer is given the norms nₛ, and every
// point has Clipped 0; with Clip = c, the sixth smallest of the 12 nₛ, it is
// given min(nₛ, c) within 10⁻⁶ relative, and each point counts the nₛ above c
// of its steps (a norm at c itself is not clipped), while its losses, Norm,
// the mean of its nₛ, and MaxNorm, the largest, are those without clipping,
// to the bit. The point of step 0 has Norm and MaxNorm NaN.
func TestRunClips(t *testing.T) {
	rng := tensor.NewRNG(8)
	m := mlp.New(small("tanh"), rng)
	ids := testutil.RandomText(rng, 200, m.Config.V)
	train, val := testutil.SpanRanges(3, 150), testutil.Span(150, 200)
	tc := Config{Batch: 4, Steps: 12, Every: 5, LR: optim.Constant(0.3), Seed: 9}
	free := &gradNorms{params: m.Params()}
	unclipped := Run(m, ids, train, val, free, tc)
	tc.Clip = slices.Sorted(slices.Values(free.norms))[5]
	given := &gradNorms{params: m.Params()}
	clipped := Run(m, ids, train, val, given, tc)

	for s, n := range free.norms {
		if want := min(n, tc.Clip); !(math.Abs(given.norms[s]-want) <= 1e-6*want) {
			t.Errorf("step %d: the norm %v clipped at %v gave the optimizer %v, want %v", s, n, tc.Clip, given.norms[s], want)
		}
	}
	if !sameLosses(clipped, unclipped) {
		t.Errorf("clipping changed the losses of a model that does not learn:\n%v\n%v", clipped, unclipped)
	}
	if p := clipped[0]; !math.IsNaN(p.Norm) || !math.IsNaN(p.MaxNorm) || p.Clipped != 0 {
		t.Errorf("the point of step 0 %+v, want Norm and MaxNorm NaN and Clipped 0", p)
	}
	total := 0
	for k := 1; k < len(clipped); k++ {
		norms := free.norms[clipped[k-1].Step:clipped[k].Step]
		var sum float64
		above := 0
		for _, n := range norms {
			sum += n
			if n > tc.Clip {
				above++
			}
		}
		p, q := clipped[k], unclipped[k]
		if p.Clipped != above || q.Clipped != 0 {
			t.Errorf("point %d: Clipped %d with clipping and %d without, want %d and 0", p.Step, p.Clipped, q.Clipped, above)
		}
		if p.Norm != sum/float64(len(norms)) || p.MaxNorm != slices.Max(norms) || p.Norm != q.Norm || p.MaxNorm != q.MaxNorm {
			t.Errorf("point %d: Norm %v and MaxNorm %v (%v and %v without clipping), want the mean %v and the largest %v of %v",
				p.Step, p.Norm, p.MaxNorm, q.Norm, q.MaxNorm, sum/float64(len(norms)), slices.Max(norms), norms)
		}
		total += above
	}
	if total != 6 {
		t.Errorf("%d of 12 steps clipped at the sixth smallest norm, want 6", total)
	}
}

// TestRunRates (D11 of tasks/05-deep.md): Run calls the optimizer once
// per step, with the rate LR(s) of step s counted from 0, and nothing else
// of it; a schedule with a different rate at every step shows an off-by-one.
// The tick of step s comes after its update, and carries its rate (D6 of
// tasks/05b-studio.md).
func TestRunRates(t *testing.T) {
	rng := tensor.NewRNG(8)
	m := mlp.New(small("tanh"), rng)
	ids := testutil.RandomText(rng, 200, m.Config.V)
	lr := func(s int) float32 { return float32(s+1) / 64 }
	var opt recorder
	ticks := 0
	tick := func(k Tick) {
		if ticks++; k.Step != ticks || len(opt.rates) != k.Step || opt.rates[k.Step-1] != k.LR {
			t.Errorf("tick %d %+v after the updates %v, want step %d after its update at the rate it gives", ticks, k, opt.rates, ticks)
		}
	}
	Run(m, ids, testutil.SpanRanges(3, 150), testutil.Span(150, 200), &opt, Config{Batch: 4, Steps: 7, Every: 3, LR: lr, Seed: 9, Tick: tick})
	var want []float32
	for s := range 7 {
		want = append(want, lr(s))
	}
	if !slices.Equal(opt.rates, want) || ticks != 7 {
		t.Errorf("the optimizer was called with %v and %d ticks, want LR(0) … LR(6) = %v and 7", opt.rates, ticks, want)
	}
}

// TestRunStopsAtInf: a minibatch loss of +Inf stops training as NaN does,
// before the update of its step. A bias of −Inf gives character 0 the
// probability 0, so the first batch with a target 0 has the loss +Inf, while
// every gradient stays finite (D7 of tasks/04-mlp.md: the stop is at the first
// loss that is not finite, whatever the gradients). The recorder updates nothing, so the bias
// stays −Inf, and the steps before the stop are the ones it saw. The step
// that stops ticks too, with the loss +Inf and no update before its tick
// (D6 of tasks/05b-studio.md).
func TestRunStopsAtInf(t *testing.T) {
	rng := tensor.NewRNG(8)
	m := mlp.New(small("tanh"), rng)
	ids := testutil.RandomText(rng, 200, m.Config.V)
	m.Out.B.W.Data[0] = float32(math.Inf(-1))
	var opt recorder
	var final Tick          // the last tick
	ticks, updates := 0, -1 // the ticks, and the updates done at the last
	tick := func(k Tick) { ticks, final, updates = ticks+1, k, len(opt.rates) }
	log := Run(m, ids, testutil.SpanRanges(3, 150), testutil.Span(150, 200), &opt, Config{Batch: 4, Steps: 50, Every: 10, LR: optim.Constant(0.3), Seed: 9, Tick: tick})
	if last := log[len(log)-1]; !last.Stopped() || !math.IsInf(last.Batch, 1) || !(last.Step < 50) {
		t.Errorf("the last point %+v, want a stop before step 50 with Batch +Inf", last)
	} else if len(opt.rates) != last.Step-1 {
		t.Errorf("stopped at step %d after %d updates, want %d: none for the step that stopped",
			last.Step, len(opt.rates), last.Step-1)
	} else if ticks != last.Step || final.Step != last.Step || !math.IsInf(final.Loss, 1) || updates != last.Step-1 {
		t.Errorf("%d ticks, the last %+v after %d updates; want %d, the last the stop's, with the loss +Inf after %d updates",
			ticks, final, updates, last.Step, last.Step-1)
	} else {
		t.Logf("stopped at step %d", last.Step)
	}
}

// TestRunDone (D6 of tasks/05b-studio.md): a run of 12 steps whose Done is
// closed in the tick of step s gives the log and the parameters of a run of
// s steps with the same schedule, to the bit: the points of the full run
// before step s, then one point at s, of the model after s steps. When s is
// a step of the log (6) or the last step (12) the point there is the full
// run's, and comes once. A Done closed before Run (s = 0) logs only step 0,
// takes no step and never ticks. The cosine is the full run's in every run,
// so stopping at s is a run of s steps here; a cosine built for s steps would
// not be (design note 3 there).
func TestRunDone(t *testing.T) {
	cfg := small("tanh")
	ids := testutil.RandomText(tensor.NewRNG(7), 200, cfg.V)
	train, val := testutil.SpanRanges(3, 150), testutil.Span(150, 200)
	full := Config{Batch: 4, Steps: 12, Every: 3, LR: optim.WarmupCosine(0.3, 0.03, 3, 12), Clip: 0.9, Seed: 9}
	run := func(tc Config) (*mlp.Model, []Point) {
		m := mlp.New(cfg, tensor.NewRNG(8))
		return m, Run(m, ids, train, val, optim.NewSGD(m.Params(), 0, 0), tc)
	}
	_, fullLog := run(full)
	for _, s := range []int{0, 1, 5, 6, 11, 12} {
		t.Run(fmt.Sprintf("s=%d", s), func(t *testing.T) {
			done := make(chan struct{})
			if s == 0 {
				close(done)
			}
			stopped, ticks := full, 0
			stopped.Done, stopped.Tick = done, func(k Tick) {
				if ticks++; k.Step == s {
					close(done)
				}
			}
			m, got := run(stopped)
			short := full
			short.Steps = s
			want, wantLog := run(short)
			if !sameLog(got, wantLog) || !sameParams(m, want) {
				t.Errorf("stopped at step %d: log %v, want the log of a run of %d steps %v, and its parameters", s, got, s, wantLog)
			}
			before := slices.IndexFunc(fullLog, func(p Point) bool { return p.Step >= s })
			if n := len(got) - 1; n != before || !sameLog(got[:n], fullLog[:before]) || got[n].Step != s {
				t.Errorf("stopped at step %d: log %v, want the full run's %v before step %d, then one point at %d", s, got, fullLog[:before], s, s)
			}
			if s%full.Every == 0 && !sameLog(got[len(got)-1:], fullLog[before:before+1]) {
				t.Errorf("stopped at step %d of the log: its point %+v, want the full run's %+v", s, got[len(got)-1], fullLog[before])
			}
			if ticks != s {
				t.Errorf("stopped at step %d after %d ticks, want %d", s, ticks, s)
			}
		})
	}
}

// TestRunSampling (design note 2 of tasks/05b-studio.md): a sample drawn in
// every tenth tick, from its own RNG, as the studio draws one between two
// steps, changes no number of the run. With each norm, AdamW and clipping,
// the log and the parameters are those of the run without it, to the bit.
// BatchNorm's running statistics, which a sample reads and must not move,
// are in the log's val losses. The samples fall both between two points and
// on one (steps 30 and 40), before its evaluation.
func TestRunSampling(t *testing.T) {
	ids := testutil.RandomText(tensor.NewRNG(7), 300, 7)
	train, val := testutil.SpanRanges(3, 250), testutil.Span(250, 300)
	for _, norm := range []string{"none", "layer", "batch"} {
		t.Run(norm, func(t *testing.T) {
			cfg := smallDeep("gelu", 3)
			cfg.Norm, cfg.Residual = norm, true
			tc := Config{Batch: 8, Steps: 40, Every: 15, LR: optim.Constant(0.01), Clip: 1, Seed: 9}
			plain := mlp.New(cfg, tensor.NewRNG(8))
			want := Run(plain, ids, train, val, adamW(plain), tc)

			m := mlp.New(cfg, tensor.NewRNG(8))
			samples := 0
			tc.Tick = func(k Tick) {
				if k.Step%10 == 0 {
					m.Sample(tensor.NewRNG(uint64(k.Step)), ids[:cfg.Context], 20, nil)
					samples++
				}
			}
			got := Run(m, ids, train, val, adamW(m), tc)
			if !sameLog(got, want) || !sameParams(m, plain) {
				t.Errorf("sampling in the ticks gave the log %v, want %v, and the same parameters", got, want)
			}
			if samples != 4 {
				t.Errorf("%d samples in 40 steps, want 4", samples)
			}
		})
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

// TestRunLog: the points are at steps 0, Every, 2·Every, … and the last
// step; the first is the model of D5 of tasks/04-mlp.md, before any batch,
// whose losses are ln V on both splits, up to the float64 rounding of a mean of
// 50 equal terms, and whose norms, of no steps, are NaN; and two runs with one
// seed give the same log to the bit, while another seed gives another.
func TestRunLog(t *testing.T) {
	run := func(seed uint64) []Point {
		rng := tensor.NewRNG(1)
		m := mlp.New(small("gelu"), rng)
		ids := testutil.RandomText(rng, 300, m.Config.V)
		return Run(m, ids, testutil.SpanRanges(3, 250), testutil.Span(250, 300), optim.NewSGD(m.Params(), 0, 0),
			Config{Batch: 8, Steps: 25, Every: 10, LR: optim.Constant(0.3), Seed: seed})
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
	if p := log[0]; !math.IsNaN(p.Batch) || !(math.Abs(p.Train-lnV) <= 1e-14) || !(math.Abs(p.Val-lnV) <= 1e-14) ||
		!math.IsNaN(p.Norm) || !math.IsNaN(p.MaxNorm) || p.Clipped != 0 {
		t.Errorf("the first point %+v, want batch NaN, both losses ln 7 = %v, the norms NaN and none clipped", p, lnV)
	}
	if again := run(1); !sameLog(again, log) {
		t.Errorf("one seed gave two logs:\n%v\n%v", log, again)
	}
	if other := run(2); sameLog(other, log) {
		t.Errorf("seeds 1 and 2 gave the same log %v", log)
	}
}

// TestTrainSample (D7 of tasks/04-mlp.md): the train sample is len(val)
// distinct positions of train, ascending, all of train without a draw if that
// is not more; each position is in it with probability n/N, checked over
// 10,000 draws of 3 of 10 positions to within 5 standard errors.
func TestTrainSample(t *testing.T) {
	train := testutil.SpanRanges(100, 110)
	for _, n := range []int{10, 50} {
		rng := tensor.NewRNG(1)
		if got := trainSample(rng, train, n); !slices.Equal(got, train.List()) {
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
			if !train.Contains(x) {
				t.Fatalf("sample %v holds %d, which is not in train", s, x)
			}
			counts[x]++
		}
	}
	p := float64(n) / float64(train.Len())
	se := math.Sqrt(draws * p * (1 - p))
	for _, x := range train.List() {
		if z := (float64(counts[x]) - draws*p) / se; !(math.Abs(z) <= 5) {
			t.Errorf("position %d is in %d of %d samples, want about %.0f (%.1f standard errors off)", x, counts[x], draws, draws*p, z)
		}
	}
}

// TestConfigSample: Sample gives the positions of Run's own sample, in
// both of its cases. Its train loss after a few steps is the loss on them, to
// the bit, and not the loss on the sample of the next seed; at step 0 it could
// not tell, since every position then has the loss ln V (D5 of
// tasks/04-mlp.md). With val as large as train it is all of train, as Run
// scores it.
func TestConfigSample(t *testing.T) {
	ids := testutil.RandomText(tensor.NewRNG(7), 300, 7)
	tests := []struct {
		name  string
		train dataset.Ranges
		val   []int
		seed  uint64
		whole bool // whether the sample is all of train
	}{
		{"a sample", testutil.SpanRanges(3, 250), testutil.Span(250, 300), 1, false},
		{"another seed", testutil.SpanRanges(3, 250), testutil.Span(250, 300), 2, false},
		{"val as large as train", testutil.SpanRanges(3, 50), testutil.Span(50, 97), 1, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			m := mlp.New(smallDeep("gelu", 2), tensor.NewRNG(8))
			tc := Config{Batch: 8, Steps: 5, Every: 5, LR: optim.Constant(0.01), Seed: tt.seed}
			log := Run(m, ids, tt.train, tt.val, optim.NewSGD(m.Params(), 0, 0), tc)
			got := log[len(log)-1].Train

			sample := tc.Sample(tt.train, tt.val)
			if want := m.Loss(ids, sample); got != want {
				t.Errorf("Run's train loss is %v, the loss on Sample %v", got, want)
			}
			if slices.Equal(sample, tt.train.List()) != tt.whole || !tt.whole && len(sample) != len(tt.val) {
				t.Errorf("a sample of %d of %d positions, want all of them: %v", len(sample), tt.train.Len(), tt.whole)
			}
			next := Config{Seed: tt.seed + 1}.Sample(tt.train, tt.val)
			if !tt.whole && m.Loss(ids, next) == got {
				t.Errorf("the sample of seed %d has the train loss of seed %d: the test cannot tell them apart", tt.seed+1, tt.seed)
			}
		})
	}
}

// TestBatchGradientIsUnbiased (derivation 6 of tasks/04-mlp.md): the mean of the
// gradients of many batches drawn as Run draws them approaches the gradient of
// the mean loss over train, within 5 standard errors in every entry (plus 10⁻⁶
// for the float32 rounding, where an entry hardly varies). The check has the
// power to see a bias: batches that never draw the last of the 12 positions
// fail it.
func TestBatchGradientIsUnbiased(t *testing.T) {
	const batches, b = 10000, 4
	rng := tensor.NewRNG(3)
	m := mlp.New(small("tanh"), rng)
	h, v := m.Config.Hidden, m.Config.V
	// At the initialization of D5 of tasks/04-mlp.md W_out = 0, so only W_out and
	// b_out would have a gradient.
	copy(m.Out.W.W.Data, tensor.Randn(rng, h, v).Scale(0.5).Data)
	for _, layer := range m.Hidden {
		copy(layer.B.W.Data, tensor.Randn(rng, h).Scale(0.3).Data)
	}
	copy(m.Out.B.W.Data, tensor.Randn(rng, v).Scale(0.3).Data)
	ids := testutil.RandomText(rng, 20, v)
	train := testutil.Span(m.Config.Context, 15)
	m.LossGrad(ids, train)
	var full [][]float32
	for _, p := range m.Params() {
		full = append(full, slices.Clone(p.Grad.Data))
	}

	// worst returns the largest |mean − full|/SE over the entries, for batches
	// drawn from from.
	worst := func(from dataset.Ranges) float64 {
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
	if z := worst(dataset.RangesOf(train)); !(z <= 5) {
		t.Errorf("the mean batch gradient is %.1f standard errors from the full gradient, want ≤ 5", z)
	} else {
		t.Logf("the mean of %d batch gradients is within %.2f standard errors of the full gradient", batches, z)
	}
	if z := worst(dataset.RangesOf(train[:len(train)-1])); !(z > 5) {
		t.Errorf("batches without the last position are %.1f standard errors off, want > 5", z)
	} else {
		t.Logf("without the last position: %.1f standard errors", z)
	}
}

// TestRunPanics: a bad Config (a clip that is not a finite norm
// among them), a missing optimizer, a schedule that
// gives some step a rate that is not positive and finite, or an empty split
// panics in Run's own check, before anything changes: not later, in
// LossGrad, in an index out of range or at the step with the bad rate.
func TestRunPanics(t *testing.T) {
	good := Config{Batch: 4, Steps: 5, Every: 1, LR: optim.Constant(0.3)}
	rate := func(lr float32) optim.Schedule { return func(int) float32 { return lr } }
	bad := []struct {
		name   string
		change func(tc *Config)
	}{
		{"Batch 0", func(tc *Config) { tc.Batch = 0 }},
		{"Accum −1", func(tc *Config) { tc.Accum = -1 }},
		{"Accum 3, which does not divide Batch", func(tc *Config) { tc.Accum = 3 }},
		{"Accum 8, above Batch", func(tc *Config) { tc.Accum = 8 }},
		{"an empty TrainSample", func(tc *Config) { tc.TrainSample = []int{} }},
		{"Steps −1", func(tc *Config) { tc.Steps = -1 }},
		{"Every 0", func(tc *Config) { tc.Every = 0 }},
		{"no schedule", func(tc *Config) { tc.LR = nil }},
		{"Clip −1", func(tc *Config) { tc.Clip = -1 }},
		{"Clip NaN", func(tc *Config) { tc.Clip = math.NaN() }},
		{"Clip +Inf", func(tc *Config) { tc.Clip = math.Inf(1) }},
		{"LR 0", func(tc *Config) { tc.LR = rate(0) }},
		{"LR −0.3", func(tc *Config) { tc.LR = rate(-0.3) }},
		{"LR NaN", func(tc *Config) { tc.LR = rate(float32(math.NaN())) }},
		{"LR +Inf", func(tc *Config) { tc.LR = rate(float32(math.Inf(1))) }},
		{"LR NaN at the last step", func(tc *Config) {
			tc.LR = func(s int) float32 {
				if s == good.Steps-1 {
					return float32(math.NaN())
				}
				return 0.3
			}
		}},
	}
	rng := tensor.NewRNG(1)
	m := mlp.New(small("tanh"), rng)
	ids := testutil.RandomText(rng, 50, m.Config.V)
	train, val := testutil.SpanRanges(3, 40), testutil.Span(40, 50)
	start := mlp.New(m.Config, tensor.NewRNG(1))
	opt := optim.NewSGD(m.Params(), 0, 0)
	mustPanic := func(what string, opt optim.Optimizer, tc Config, train dataset.Ranges, val []int) {
		t.Helper()
		defer func() {
			if r := recover(); !strings.HasPrefix(fmt.Sprint(r), "trainer: Run: ") {
				t.Errorf("Run %s: panic %v, want Run's own", what, r)
			}
		}()
		Run(m, ids, train, val, opt, tc)
	}
	for _, tt := range bad {
		tc := good
		tt.change(&tc)
		mustPanic("with "+tt.name, opt, tc, train, val)
	}
	mustPanic("without an optimizer", nil, good, train, val)
	mustPanic("without train positions", opt, good, dataset.Ranges{}, val)
	mustPanic("without val positions", opt, good, train, nil)
	if !sameParams(m, start) {
		t.Error("a Run that panicked changed the model")
	}
}

// TestWriteCSV: the header step,batch,train,val,norm,max_norm,clipped, then
// the points, which plot.ReadCSV (and so cmd/plot) reads back to the bit, NaN
// and ±Inf included. A failed write is the error.
func TestWriteCSV(t *testing.T) {
	nan, inf := math.NaN(), math.Inf(1)
	log := []Point{
		{0, nan, 4.174387269895637, 4.174387269895637, nan, nan, 0},
		{2500, 2.0123456789012345, 1.9876543210987654, 2.000000000000001, 1.0987654321098765, 3.75, 2500},
		{2501, inf, nan, -inf, nan, inf, 1},
	}
	var b strings.Builder
	if err := WriteCSV(&b, log); err != nil {
		t.Fatal(err)
	}
	header, cols, err := plot.ReadCSV(strings.NewReader(b.String()))
	if err != nil {
		t.Fatal(err)
	}
	if want := []string{"step", "batch", "train", "val", "norm", "max_norm", "clipped"}; !slices.Equal(header, want) {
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
// the move changed no number (D11 there), as they do for the move of the loop
// to this package (D9 of tasks/07-gpt.md), and they have phase 4's columns: the
// norms of step 9 are not compared. Go may fuse x·y + z into one rounding, and
// does on arm64, where they were recorded; on another architecture the test
// skips. To record them again, run
// go test ./internal/trainer -run TestPhase4Logs -update.
func TestPhase4Logs(t *testing.T) {
	if runtime.GOARCH != "arm64" {
		t.Skipf("the logs were recorded on arm64, and %s rounds x·y + z differently", runtime.GOARCH)
	}
	text := testutil.Corpus(t, "shakespeare")
	tok := tokenizer.NewChar(text)
	ids, err := tok.Encode(text)
	if err != nil {
		t.Fatal(err)
	}
	s := dataset.ChunkSplit(len(ids), 1000, 0.1, 0.1, 1).From(mlp.MaxContext)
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
			m := mlp.New(mlp.Config{V: tok.Size(), Context: 8, Emb: 16, Hidden: 256, Layers: 1, Act: "tanh", Norm: "none"}, tensor.NewRNG(1))
			got := Run(m, dataset.Uint16s(ids), s.Train, s.Val.List(), optim.NewSGD(m.Params(), 0, r.l2),
				Config{Batch: 64, Steps: 500, Every: 250, LR: r.lr, Seed: 2})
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
			if want := points(cols); !sameLosses(got, want) {
				t.Errorf("log %v, want %v", got, want)
			}
			t.Logf("%d points, the last %+v", len(got), got[len(got)-1])
		})
	}
}

// points returns the log whose columns plot.ReadCSV read from a file of
// WriteCSV: step, batch, train, val, and norm, max_norm and clipped if there
// are seven (phase 4's files have the first four).
func points(cols [][]float64) []Point {
	var log []Point
	for k := range cols[0] {
		p := Point{Step: int(cols[0][k]), Batch: cols[1][k], Train: cols[2][k], Val: cols[3][k]}
		if len(cols) == 7 {
			p.Norm, p.MaxNorm, p.Clipped = cols[4][k], cols[5][k], int(cols[6][k])
		}
		log = append(log, p)
	}
	return log
}

// BenchmarkRunHooks (D6 of tasks/05b-studio.md): Run's steps of phase 5's
// final network under the recipe (L = 8, GELU, AdamW clipped at 2; finals) on
// a random text over V = 65, without hooks and with what the studio adds: a
// Tick that does nothing and a Done that never closes. An op is a run of 50
// steps whose two points evaluate one position each, and ns/step is the time
// of a step. Both train one model, so that neither gets a better place in
// memory. -count repeats each one before the next, so to alternate them, run
// the test binary (go test -c) once per variant and round.
func BenchmarkRunHooks(b *testing.B) {
	const steps = 50
	ids := testutil.RandomText(tensor.NewRNG(1), 10000, 65)
	train, val := testutil.SpanRanges(mlp.MaxContext, len(ids)), testutil.Span(mlp.MaxContext, mlp.MaxContext+1)
	m := mlp.New(mlp.Config{V: 65, Context: 8, Emb: 16, Hidden: 128, Layers: 8, Act: "gelu", Norm: "layer", Residual: true}, tensor.NewRNG(1))
	opt := adamW(m)
	for _, bb := range []struct {
		name string
		tick func(Tick)
		done <-chan struct{}
	}{
		{"hooks=none", nil, nil},
		{"hooks=tick,done", func(Tick) {}, make(chan struct{})},
	} {
		b.Run(bb.name, func(b *testing.B) {
			tc := Config{Batch: 64, Steps: steps, Every: steps, LR: optim.Constant(3e-3), Clip: 2, Seed: 2, Tick: bb.tick, Done: bb.done}
			for b.Loop() {
				Run(m, ids, train, val, opt, tc)
			}
			b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N*steps), "ns/step")
		})
	}
}

// BenchmarkHooks: what Run adds to each step when both hooks are set, timed
// alone: the check of a Done that is open and the call of a Tick that does
// nothing, Run's two lines copied. BenchmarkRunHooks cannot resolve them
// against a step of milliseconds.
func BenchmarkHooks(b *testing.B) {
	tc := Config{Tick: func(Tick) {}, Done: make(chan struct{})}
	for b.Loop() {
		if !closed(tc.Done) && tc.Tick != nil {
			tc.Tick(Tick{Step: 1, Loss: 2, Norm: 1, LR: 3e-3})
		}
	}
}
