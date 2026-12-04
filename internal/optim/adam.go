package optim

import (
	"encoding/binary"
	"fmt"
	"math"

	"tolk/internal/nn"
	"tolk/internal/tensor"
)

// The constants of Adam (D8; Kingma & Ba 2014): the decay rates of the two
// moments by default, and the ε that keeps the division of the step finite.
// GPT-2's β₂ = 0.95 is for phase 8's long runs.
const (
	AdamBeta1, AdamBeta2 = 0.9, 0.999
	AdamEps              = 1e-8
)

// Adam is the optimizer of Kingma & Ba (2014), with L2 regularization inside
// the moments (NewAdam) or with decoupled weight decay (NewAdamW, Loshchilov &
// Hutter 2017): D8, derivations 9 and 10. Step t = 1, 2, … at the rate η
// updates every element w of every parameter, with g = ∂L/∂w and its two
// moments m and v (0 before the first step), as
//
//	g ← g + λ·w                                  Adam, for a decayed parameter (Decayed)
//	m ← β₁·m + (1 − β₁)·g,    v ← β₂·v + (1 − β₂)·g²
//	m̂ = m/(1 − β₁ᵗ),          v̂ = v/(1 − β₂ᵗ)
//	w ← w − η·(m̂/(√v̂ + ε) + λ·w)                 AdamW, the λ·w for a decayed parameter only
//
// with ε = AdamEps; a vector (a bias, γ, β) is never decayed, and Adam without
// decay steps by η·m̂/(√v̂ + ε). The bias correction makes m̂ = g for a constant
// gradient at every t, so the first step moves w by η·g/(|g| + ε), about η
// whatever the size of g, and a gradient scaled by c > 0 leaves every step as
// it was, up to ε (derivation 9). A decayed weight whose data gradient is 0
// moves toward 0 by about η per step under Adam with L2, whose g is then λ·w,
// and shrinks by the factor 1 − ηλ under AdamW (derivation 10).
//
// The arithmetic of an element runs in float64, since m̂/√v̂ divides two small
// numbers, and m, v and w are stored in float32: the state is twice the size
// of the model. Every element is updated alone, so a parameter runs in chunks,
// through tensor.ForChunks: on every core for a large one (D9 of
// tasks/08-tinystories.md).
type Adam struct {
	params       []*nn.Param
	beta1, beta2 float64
	lambda       float64     // the L2 of Adam or the weight decay of AdamW
	decoupled    bool        // AdamW
	m, v         [][]float32 // the moments, one of each per parameter, of its size
	t            int         // the steps taken
}

// NewAdam returns Adam over params with the decay rates β₁ = beta1 and
// β₂ = beta2 of the moments and the L2 regularization λ = l2, added to the
// gradient of every decayed parameter before the moments. The params are kept,
// not copied, and it allocates the two moments of their size.
//
// Panics unless 0 ≤ beta1, beta2 < 1 and l2 is finite and ≥ 0.
func NewAdam(params []*nn.Param, beta1, beta2, l2 float64) *Adam {
	return newAdam("NewAdam", params, beta1, beta2, l2, false)
}

// NewAdamW returns AdamW over params, Adam with the decoupled weight decay
// λ = decay: every decayed parameter shrinks by the factor 1 − ηλ per step,
// whatever its gradients. Otherwise as NewAdam, and it panics as NewAdam does.
func NewAdamW(params []*nn.Param, beta1, beta2, decay float64) *Adam {
	return newAdam("NewAdamW", params, beta1, beta2, decay, true)
}

// newAdam is NewAdam and NewAdamW; what names the caller in a panic.
func newAdam(what string, params []*nn.Param, beta1, beta2, lambda float64, decoupled bool) *Adam {
	if !(beta1 >= 0 && beta1 < 1 && beta2 >= 0 && beta2 < 1) { // NaN is neither
		panic(fmt.Sprintf("optim: %s: beta1 %v, beta2 %v, want each 0 ≤ β < 1", what, beta1, beta2))
	}
	if !(lambda >= 0 && lambda <= math.MaxFloat64) {
		panic(fmt.Sprintf("optim: %s: λ %v, want a finite number ≥ 0", what, lambda))
	}
	return &Adam{params: params, beta1: beta1, beta2: beta2, lambda: lambda, decoupled: decoupled,
		m: zeros(params), v: zeros(params)}
}

// Step takes step t + 1: it updates every parameter from its Grad at the rate
// lr, and leaves Grad as it is.
func (o *Adam) Step(lr float32) {
	o.t++
	c1, c2 := o.corrections()
	eta := float64(lr)
	for k, p := range o.params {
		l2, decay := o.l2(p), o.WeightDecay(p) // λ inside the moments or outside them; 0 for a vector
		m, v := o.m[k], o.v[k]
		tensor.ForChunks(len(p.Grad.Data), func(lo, hi int) {
			for i := lo; i < hi; i++ {
				w := float64(p.W.Data[i])
				u := o.moment(float64(p.Grad.Data[i])+l2*w, &m[i], &v[i], c1, c2)
				p.W.Data[i] = float32(w - eta*(u+decay*w))
			}
		})
	}
}

// moment updates one element's moments m and v by its gradient g, the L2's
// λ·w added for Adam, rounding them to float32, and returns its direction
// m̂/(√v̂ + ε), computed from the moments in float64 before they round, with
// c1 = 1 − β₁ᵗ and c2 = 1 − β₂ᵗ. Step and Moments share it, so the direction
// is one expression in both (D5 of tasks/12c-symmetry.md).
func (o *Adam) moment(g float64, m, v *float32, c1, c2 float64) float64 {
	mi := o.beta1*float64(*m) + (1-o.beta1)*g
	vi := o.beta2*float64(*v) + (1-o.beta2)*g*g
	*m, *v = float32(mi), float32(vi)
	return mi / c1 / (math.Sqrt(vi/c2) + AdamEps)
}

// corrections returns the bias corrections of step t, c1 = 1 − β₁ᵗ and
// c2 = 1 − β₂ᵗ.
func (o *Adam) corrections() (c1, c2 float64) {
	return 1 - math.Pow(o.beta1, float64(o.t)), 1 - math.Pow(o.beta2, float64(o.t))
}

// Moments takes the moments of step t + 1: t += 1, then m and v of every
// element from its Grad (with Adam's L2, Grad + λ·w), and it writes the
// element's direction m̂/(√v̂ + ε) into dir, one slice per parameter of its
// size, which the caller owns. It changes no weight and leaves Grad as it is.
//
// It is the first half of Step, split for a caller that reads or changes the
// direction before the weights move (D5 of tasks/12c-symmetry.md): Moments,
// and then Apply of every parameter k with dir[k], take the step that Step
// takes, to the bit. The direction is written here rather than read later by
// a Direction of its own, since it comes from the moments in float64 before
// they round to float32, as Step computes it: a later Direction would need a
// float64 copy of both moments.
//
// Panics unless dir has a slice of every parameter's size.
func (o *Adam) Moments(dir [][]float64) {
	if len(dir) != len(o.params) {
		panic(fmt.Sprintf("optim: Moments: %d directions for %d parameters", len(dir), len(o.params)))
	}
	for k, p := range o.params {
		if len(dir[k]) != len(p.W.Data) {
			panic(fmt.Sprintf("optim: Moments: a direction of %d numbers for parameter %d of %d", len(dir[k]), k, len(p.W.Data)))
		}
	}
	o.t++
	c1, c2 := o.corrections()
	for k, p := range o.params {
		l2 := o.l2(p)
		m, v, d := o.m[k], o.v[k], dir[k]
		tensor.ForChunks(len(p.Grad.Data), func(lo, hi int) {
			for i := lo; i < hi; i++ {
				d[i] = o.moment(float64(p.Grad.Data[i])+l2*float64(p.W.Data[i]), &m[i], &v[i], c1, c2)
			}
		})
	}
}

// Apply moves parameter k along the direction u at the rate lr, with AdamW's
// decay of a decayed parameter (WeightDecay):
//
//	w ← w − η·(u + λ·w)
//
// in float64, rounded to float32 once, as Step moves it. u is Moments'
// direction, or one the caller made of it.
//
// Panics unless k is a parameter of o and u has its size.
func (o *Adam) Apply(k int, lr float32, u []float64) {
	if k < 0 || k >= len(o.params) || len(u) != len(o.params[k].W.Data) {
		panic(fmt.Sprintf("optim: Apply: parameter %d of %d, a direction of %d numbers", k, len(o.params), len(u)))
	}
	p, eta := o.params[k], float64(lr)
	decay := o.WeightDecay(p)
	tensor.ForChunks(len(u), func(lo, hi int) {
		for i := lo; i < hi; i++ {
			w := float64(p.W.Data[i])
			p.W.Data[i] = float32(w - eta*(u[i]+decay*w))
		}
	})
}

// WeightDecay returns the λ by which a step of o shrinks p outside the
// direction, w ← w − η·(u + λ·w): AdamW's decay for a decayed parameter, and 0
// for a vector and for Adam, whose L2 is inside the moments.
func (o *Adam) WeightDecay(p *nn.Param) float64 {
	if o.decoupled && Decayed(p) {
		return o.lambda
	}
	return 0
}

// l2 returns the λ that a step of o adds to p's gradient as λ·w, inside the
// moments: Adam's L2 for a decayed parameter, and 0 for a vector and for
// AdamW, whose decay is outside them (WeightDecay).
func (o *Adam) l2(p *nn.Param) float64 {
	if !o.decoupled && Decayed(p) {
		return o.lambda
	}
	return 0
}

// Params returns the parameters that o updates, the slice it was built with.
func (o *Adam) Params() []*nn.Param { return o.params }

// FirstMoment returns m of parameter k as the last step left it, Step's or
// Moments': o's own slice, which the caller must not change. Its direction
// m̂ = m/(1 − β₁ᵗ) is the step's before the division by √v̂ + ε, so it tells
// what the preconditioner turned (step 2 of tasks/12c-symmetry.md).
//
// Panics unless k is a parameter of o.
func (o *Adam) FirstMoment(k int) []float32 {
	if k < 0 || k >= len(o.params) {
		panic(fmt.Sprintf("optim: FirstMoment: parameter %d of %d", k, len(o.params)))
	}
	return o.m[k]
}

// Steps returns t, the steps taken: those of Step, and of the state that
// UnmarshalBinary set. BF16's stochastic bits read it (D12 of
// tasks/11-modern.md).
func (o *Adam) Steps() int { return o.t }

// adamPrefix starts the state of an Adam.
const adamPrefix = "adam:"

// MarshalBinary returns the state of o (D12 of tasks/08-tinystories.md):
// "adam:", the steps taken t as a uint64, then m of every parameter in order,
// then v of every parameter in order, as float32, all little-endian. Its
// settings, β₁, β₂, λ and whether the decay is decoupled, are not state but
// what o was built with, as are the parameters themselves. It never returns an
// error.
func (o *Adam) MarshalBinary() ([]byte, error) {
	b := binary.LittleEndian.AppendUint64([]byte(adamPrefix), uint64(o.t))
	for _, moment := range [][][]float32{o.m, o.v} {
		b = appendFloats(b, moment)
	}
	return b, nil
}

// UnmarshalBinary sets the state of o to b, which MarshalBinary wrote of an
// Adam over parameters of the same sizes, so that o steps from there as that
// one would have, to the bit, given o's parameters as they were. It returns an
// error, and leaves o as it was, unless b starts with "adam:", holds a t that
// an int holds, and is as long as two moments of o's parameters.
func (o *Adam) UnmarshalBinary(b []byte) error {
	data, err := stateData("Adam", adamPrefix, b, 8+8*count(o.params))
	if err != nil {
		return err
	}
	t := binary.LittleEndian.Uint64(data)
	if t > math.MaxInt {
		return fmt.Errorf("optim: Adam: %d steps taken, more than an int holds", t)
	}
	o.t = int(t)
	readFloats(readFloats(data[8:], o.m), o.v)
	return nil
}

// zeros returns a float32 slice of zeros of the size of every parameter: the
// state of an optimizer.
func zeros(params []*nn.Param) [][]float32 {
	s := make([][]float32, len(params))
	for k, p := range params {
		s[k] = make([]float32, len(p.W.Data))
	}
	return s
}
