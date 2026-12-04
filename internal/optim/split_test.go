package optim

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"tolk/internal/nn"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// The split of Adam's step into Moments and Apply (D5 of
// tasks/12c-symmetry.md), which phase 12c's optimizers call to read or change
// the direction before the weights move.

// stepBefore is Step as phases 5 to 12 ran it, its loop written out before
// the split (adam.go at bd4a748), so that TestSplitSameBits can hold Step to
// those bits: every checkpoint of those phases resumes by it.
func stepBefore(o *Adam, lr float32) {
	o.t++
	c1 := 1 - math.Pow(o.beta1, float64(o.t))
	c2 := 1 - math.Pow(o.beta2, float64(o.t))
	eta := float64(lr)
	for k, p := range o.params {
		var l2, decay float64
		if Decayed(p) {
			if o.decoupled {
				decay = o.lambda
			} else {
				l2 = o.lambda
			}
		}
		m, v := o.m[k], o.v[k]
		for i := range p.Grad.Data {
			w := float64(p.W.Data[i])
			g := float64(p.Grad.Data[i]) + l2*w
			mi := o.beta1*float64(m[i]) + (1-o.beta1)*g
			vi := o.beta2*float64(v[i]) + (1-o.beta2)*g*g
			m[i], v[i] = float32(mi), float32(vi)
			p.W.Data[i] = float32(w - eta*(mi/c1/(math.Sqrt(vi/c2)+AdamEps)+decay*w))
		}
	}
}

// directions returns a direction of every parameter's size, as Moments
// takes them.
func directions(params []*nn.Param) [][]float64 {
	dir := make([][]float64, len(params))
	for k, p := range params {
		dir[k] = make([]float64, len(p.W.Data))
	}
	return dir
}

// TestSplitSameBits (D5 of tasks/12c-symmetry.md): Moments, then Apply of
// every parameter with its direction, takes Step's step to the bit, and Step
// takes stepBefore's: the weights, m, v and t after each of five steps, each
// with gradients of its own and a rate of its own, for Adam, Adam with L2 and
// AdamW (λ = 0.1). The parameters are every kind that a step treats apart: a
// matrix of three chunks and a short one, which runs on every core
// (tensor.ForChunks), a vector, never decayed, and a matrix of one row. At
// 1 and 8 workers, the same bits (testutil.SameAtWorkers).
func TestSplitSameBits(t *testing.T) {
	for _, tt := range []struct {
		name   string
		new    func(params []*nn.Param, beta1, beta2, lambda float64) *Adam
		lambda float64
	}{
		{"Adam", NewAdam, 0},
		{"Adam, l2 0.1", NewAdam, 0.1},
		{"AdamW, decay 0.1", NewAdamW, 0.1},
	} {
		t.Run(tt.name, func(t *testing.T) {
			testutil.SameAtWorkers(t, func() []float64 {
				rng := tensor.NewRNG(1)
				params := []*nn.Param{param(rng, 3, tensor.Chunk+5), param(rng, 7), param(rng, 1, 4)}
				split, before := clones(params), clones(params)
				opts := []*Adam{tt.new(params, AdamBeta1, 0.95, tt.lambda), tt.new(split, AdamBeta1, 0.95, tt.lambda), tt.new(before, AdamBeta1, 0.95, tt.lambda)}
				dir := directions(split)
				for step, lr := range []float32{1e-2, 3e-3, 5e-2, 1e-3, 2e-2} {
					for k := range params {
						copy(split[k].Grad.Data, params[k].Grad.Data)
						copy(before[k].Grad.Data, params[k].Grad.Data)
					}
					opts[0].Step(lr)
					opts[1].Moments(dir)
					for k := range split {
						opts[1].Apply(k, lr, dir[k])
					}
					stepBefore(opts[2], lr)
					for i, o := range opts[1:] {
						what := []string{"Moments and Apply", "the loop before the split"}[i]
						if o.t != opts[0].t {
							t.Fatalf("step %d: %s at t = %d, Step at %d", step+1, what, o.t, opts[0].t)
						}
						for k := range params {
							same := slices.Equal(o.params[k].W.Data, params[k].W.Data) && slices.Equal(o.m[k], opts[0].m[k]) && slices.Equal(o.v[k], opts[0].v[k])
							if !same {
								t.Fatalf("step %d: %s and Step differ on parameter %d (shape %v)", step+1, what, k, params[k].W.Shape)
							}
						}
					}
					redraw(rng, params)
				}
				var xs []float64
				for _, p := range params {
					xs = append(xs, testutil.Float64s(p.W)...)
				}
				return xs
			})
		})
	}
}

// TestApplyDirection: Apply moves a parameter by the direction it is given,
// not by Moments' own, so a direction of 0 leaves only the decay: AdamW's
// matrix shrinks to the float32 rounding of (1 − ηλ)·w and its vector stays;
// Adam's L2 is inside the moments, so Adam with L2 leaves both. WeightDecay is
// the λ of each, and a direction of 1 adds −η to the decay's move.
func TestApplyDirection(t *testing.T) {
	const lr, lambda = 0.1, 0.5
	for _, tt := range []struct {
		name  string
		new   func(params []*nn.Param, beta1, beta2, lambda float64) *Adam
		decay float64 // WeightDecay of the matrix
	}{
		{"Adam, l2 0.5", NewAdam, 0},
		{"AdamW, decay 0.5", NewAdamW, lambda},
	} {
		for _, u := range []float64{0, 1} {
			rng := tensor.NewRNG(2)
			params := []*nn.Param{param(rng, 2, 3), param(rng, 3)}
			before, _ := copies(params)
			o := tt.new(params, AdamBeta1, AdamBeta2, lambda)
			if !slices.Equal(o.Params(), params) {
				t.Errorf("%s: Params is not the slice it was built with", tt.name)
			}
			if got := o.WeightDecay(params[0]); got != tt.decay {
				t.Errorf("%s: WeightDecay of the matrix %v, want %v", tt.name, got, tt.decay)
			}
			if got := o.WeightDecay(params[1]); got != 0 {
				t.Errorf("%s: WeightDecay of the vector %v, want 0", tt.name, got)
			}
			for k, p := range params {
				o.Apply(k, lr, slices.Repeat([]float64{u}, len(p.W.Data)))
				decay := o.WeightDecay(p)
				for i, got := range p.W.Data {
					w := float64(before[k][i])
					if want := float32(w - float64(float32(lr))*(u+decay*w)); got != want {
						t.Errorf("%s, direction %v: parameter %d [%d] = %v, want %v", tt.name, u, k, i, got, want)
					}
				}
			}
			if o.t != 0 || slices.ContainsFunc(o.m[0], func(x float32) bool { return x != 0 }) {
				t.Errorf("%s: Apply took a step of the moments: t = %d", tt.name, o.t)
			}
		}
	}
}

// TestFirstMoment: FirstMoment is the Adam's own m of each parameter, the
// slice that its steps write: after Moments of a first step it holds the
// float32 rounding of (1 − β₁)·g, and after a second step Step's moments.
func TestFirstMoment(t *testing.T) {
	rng := tensor.NewRNG(4)
	params := []*nn.Param{param(rng, 2, 3), param(rng, 3)}
	o := NewAdamW(params, AdamBeta1, AdamBeta2, 0.1)
	o.Moments(directions(params))
	for k, p := range params {
		m := o.FirstMoment(k)
		for i, g := range p.Grad.Data {
			if want := float32((1 - AdamBeta1) * float64(g)); m[i] != want {
				t.Errorf("parameter %d [%d]: m = %v after one step, want %v", k, i, m[i], want)
			}
		}
	}
	redraw(rng, params)
	o.Step(1e-2)
	for k := range params {
		if m := o.FirstMoment(k); &m[0] != &o.m[k][0] || !slices.Equal(m, o.m[k]) {
			t.Errorf("parameter %d: FirstMoment is not the Adam's own m after Step", k)
		}
	}
}

// TestMomentsPanics: Moments refuses directions that are not one of every
// parameter's size, and Apply a parameter that o does not have or a
// direction of another size; neither changes the moments or the weights.
func TestMomentsPanics(t *testing.T) {
	rng := tensor.NewRNG(3)
	params := []*nn.Param{param(rng, 2, 3), param(rng, 3)}
	before, _ := copies(params)
	o := NewAdamW(params, AdamBeta1, AdamBeta2, 0.1)
	for _, tt := range []struct {
		name, prefix string
		call         func()
	}{
		{"Moments, one direction", "optim: Moments:", func() { o.Moments(directions(params)[:1]) }},
		{"Moments, three directions", "optim: Moments:", func() { o.Moments(append(directions(params), nil)) }},
		{"Moments, a short direction", "optim: Moments:", func() { d := directions(params); d[1] = d[1][:2]; o.Moments(d) }},
		{"Apply, parameter −1", "optim: Apply:", func() { o.Apply(-1, 0.1, make([]float64, 6)) }},
		{"Apply, parameter 2", "optim: Apply:", func() { o.Apply(2, 0.1, make([]float64, 3)) }},
		{"Apply, a long direction", "optim: Apply:", func() { o.Apply(1, 0.1, make([]float64, 4)) }},
		{"FirstMoment, parameter −1", "optim: FirstMoment:", func() { o.FirstMoment(-1) }},
		{"FirstMoment, parameter 2", "optim: FirstMoment:", func() { o.FirstMoment(2) }},
	} {
		testutil.MustPanicWith(t, tt.name, tt.prefix, tt.call)
	}
	if o.t != 0 || fmt.Sprint(o.m) != "[[0 0 0 0 0 0] [0 0 0]]" {
		t.Errorf("a refused call changed the state: t = %d, m = %v", o.t, o.m)
	}
	for k, p := range params {
		if !slices.Equal(p.W.Data, before[k]) {
			t.Errorf("a refused call moved parameter %d", k)
		}
	}
}
