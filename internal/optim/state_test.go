package optim

import (
	"encoding"
	"encoding/binary"
	"math"
	"slices"
	"strings"
	"testing"

	"tolk/internal/nn"
	"tolk/internal/tensor"
)

// stateful is an optimizer whose state a checkpoint saves (D12 of
// tasks/08-tinystories.md).
type stateful interface {
	Optimizer
	encoding.BinaryMarshaler
	encoding.BinaryUnmarshaler
}

// optimizers are the four kinds of optimizer state, each with the bytes of its
// state over params of n elements: SGD without momentum has none, with momentum a
// velocity, Adam and AdamW t and two moments.
var optimizers = []struct {
	name  string
	new   func(params []*nn.Param) stateful
	bytes func(n int) int
}{
	{"SGD", func(ps []*nn.Param) stateful { return NewSGD(ps, 0, 0.01) }, func(int) int { return 4 }},
	{"SGD, momentum 0.9", func(ps []*nn.Param) stateful { return NewSGD(ps, 0.9, 0.01) }, func(n int) int { return 4 + 4*n }},
	{"Adam, l2 0.01", func(ps []*nn.Param) stateful { return NewAdam(ps, 0.9, 0.95, 0.01) }, func(n int) int { return 5 + 8 + 8*n }},
	{"AdamW, decay 0.1", func(ps []*nn.Param) stateful { return NewAdamW(ps, 0.9, 0.95, 0.1) }, func(n int) int { return 5 + 8 + 8*n }},
}

// TestOptimizerState (D12 of tasks/08-tinystories.md): an optimizer that takes
// the state of another after 3 steps, over copies of that one's parameters, takes
// the next 3 steps as that one does, to the bit, and has the same state. The
// state is as long as its contract says.
func TestOptimizerState(t *testing.T) {
	for _, o := range optimizers {
		t.Run(o.name, func(t *testing.T) {
			rng := tensor.NewRNG(1)
			params := []*nn.Param{param(rng, 3, 4), param(rng, 4)}
			opt := o.new(params)
			for range 3 {
				redraw(rng, params)
				opt.Step(0.1)
			}
			b, err := opt.MarshalBinary()
			if err != nil {
				t.Fatal(err)
			}
			if want := o.bytes(16); len(b) != want {
				t.Errorf("the state is %d bytes, want %d", len(b), want)
			}
			resumed := clones(params)
			again := o.new(resumed)
			if err := again.UnmarshalBinary(b); err != nil {
				t.Fatal(err)
			}
			for step := range 3 {
				redraw(rng, params)
				for i, p := range resumed {
					copy(p.Grad.Data, params[i].Grad.Data)
				}
				opt.Step(0.1)
				again.Step(0.1)
				for i, p := range resumed {
					if !slices.Equal(p.W.Data, params[i].W.Data) {
						t.Fatalf("step %d after the state: param %d is %v, want %v", step+1, i, p.W.Data, params[i].W.Data)
					}
				}
			}
			b, _ = opt.MarshalBinary()
			if got, _ := again.MarshalBinary(); !slices.Equal(got, b) {
				t.Error("after 3 more steps the states differ")
			}
		})
	}
}

// TestOptimizerStateErrors: a state of another optimizer, of parameters of
// another size, with or without a velocity that the SGD lacks or has, and an
// Adam's t that an int does not hold are errors that name what is wrong, and the
// optimizer keeps the state it had.
func TestOptimizerStateErrors(t *testing.T) {
	rng := tensor.NewRNG(1)
	params := []*nn.Param{param(rng, 3, 4), param(rng, 4)}
	states := map[string][]byte{}
	for _, o := range optimizers {
		opt := o.new(clones(params))
		opt.Step(0.1)
		states[o.name], _ = opt.MarshalBinary()
	}
	adam := states["Adam, l2 0.01"]
	huge := slices.Clone(adam)
	binary.LittleEndian.PutUint64(huge[5:], math.MaxInt+1)
	for _, tt := range []struct {
		opt   int // of optimizers
		state []byte
		want  string
	}{
		{0, nil, `optim: SGD: the state does not start with "sgd:"`},
		{0, adam, `does not start with "sgd:"`},
		{0, states["SGD, momentum 0.9"], `optim: SGD: 64 bytes of state after "sgd:", want 0 for these parameters`},
		{1, states["SGD"], "0 bytes of state after \"sgd:\", want 64"},
		{1, states["SGD, momentum 0.9"][:67], "63 bytes of state"},
		{2, states["SGD, momentum 0.9"], `optim: Adam: the state does not start with "adam:"`},
		{2, []byte("adam"), `does not start with "adam:"`},
		{2, adam[:len(adam)-4], `optim: Adam: 132 bytes of state after "adam:", want 136`},
		{2, append(slices.Clone(adam), 0, 0, 0, 0), "140 bytes of state"},
		{3, huge, "optim: Adam: 9223372036854775808 steps taken, more than an int holds"},
	} {
		o := optimizers[tt.opt]
		opt, twin := o.new(clones(params)), o.new(clones(params))
		opt.Step(0.1)
		twin.Step(0.1)
		if err := opt.UnmarshalBinary(tt.state); err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("%s given %d bytes: %v, want an error containing %q", o.name, len(tt.state), err, tt.want)
		}
		got, _ := opt.MarshalBinary()
		if want, _ := twin.MarshalBinary(); !slices.Equal(got, want) {
			t.Errorf("%s: a state that failed changed the optimizer", o.name)
		}
	}
}
