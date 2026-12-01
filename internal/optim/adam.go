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
	c1 := 1 - math.Pow(o.beta1, float64(o.t))
	c2 := 1 - math.Pow(o.beta2, float64(o.t))
	eta := float64(lr)
	for k, p := range o.params {
		var l2, decay float64 // λ inside the moments or outside them; 0 for a vector
		if Decayed(p) {
			if o.decoupled {
				decay = o.lambda
			} else {
				l2 = o.lambda
			}
		}
		m, v := o.m[k], o.v[k]
		tensor.ForChunks(len(p.Grad.Data), func(lo, hi int) {
			for i := lo; i < hi; i++ {
				w := float64(p.W.Data[i])
				g := float64(p.Grad.Data[i]) + l2*w
				mi := o.beta1*float64(m[i]) + (1-o.beta1)*g
				vi := o.beta2*float64(v[i]) + (1-o.beta2)*g*g
				m[i], v[i] = float32(mi), float32(vi)
				p.W.Data[i] = float32(w - eta*(mi/c1/(math.Sqrt(vi/c2)+AdamEps)+decay*w))
			}
		})
	}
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
