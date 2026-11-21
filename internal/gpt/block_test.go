package gpt

import (
	"fmt"
	"slices"
	"testing"

	"llm/internal/nn"
	"llm/internal/tensor"
	"llm/internal/testutil"
)

// TestBlockShapes: Y has the shape of X, at T = 1 and at a t below the T of an
// earlier Forward, and dX has it too.
func TestBlockShapes(t *testing.T) {
	block := NewBlock(small(2), tensor.NewRNG(1))
	rng := tensor.NewRNG(2)
	for _, tt := range []struct{ b, n int }{{1, 1}, {3, 1}, {2, 5}, {2, 3}, {1, 8}} {
		x := tensor.Randn(rng, tt.b*tt.n, 12)
		y := block.Forward(x, tt.n, nil)
		if !slices.Equal(y.Shape, x.Shape) {
			t.Errorf("%d windows of %d: Y has shape %v, want %v", tt.b, tt.n, y.Shape, x.Shape)
		}
		if dx := block.Backward(y); !slices.Equal(dx.Shape, x.Shape) {
			t.Errorf("%d windows of %d: dX has shape %v, want %v", tt.b, tt.n, dx.Shape, x.Shape)
		}
	}
}

// TestBlockParams: the order of Params, with either norm, and that each is the
// layer's own.
func TestBlockParams(t *testing.T) {
	b := NewBlock(small(1), tensor.NewRNG(1))
	ln1, ln2 := b.LN1.(*nn.LayerNorm), b.LN2.(*nn.LayerNorm)
	want := []*nn.Param{ln1.Gain, ln1.Bias, b.Attn.Proj.W, b.Attn.Proj.B, b.Attn.Out.W, b.Attn.Out.B,
		ln2.Gain, ln2.Bias, b.Fc1.W, b.Fc1.B, b.Fc2.W, b.Fc2.B}
	if !slices.Equal(b.Params(), want) {
		t.Error("Params are not LN₁, Proj, Out, LN₂, Fc₁, Fc₂, each weights first")
	}
	r := NewBlock(rms(small(1)), tensor.NewRNG(1))
	rms1, rms2 := r.LN1.(*nn.RMSNorm), r.LN2.(*nn.RMSNorm)
	want = []*nn.Param{rms1.Gain, r.Attn.Proj.W, r.Attn.Proj.B, r.Attn.Out.W, r.Attn.Out.B,
		rms2.Gain, r.Fc1.W, r.Fc1.B, r.Fc2.W, r.Fc2.B}
	if !slices.Equal(r.Params(), want) {
		t.Error("with RMSNorm, Params are not γ₁, Proj, Out, γ₂, Fc₁, Fc₂, each weights first")
	}
}

// TestBlockBranches is derivation 6, a branch at a time, with the ends of the
// branches at 0 so that it adds nothing:
//   - with Out and Fc₂ both 0 a block is the identity, forward and backward, to
//     the bit: all that remains of it is the two skips;
//   - with Fc₂ alone at 0, Y − X is the attention branch, and it reads every
//     row before it, so Y's row 2 moves when X's row 0 does;
//   - with Out alone at 0, Y − X is the MLP branch, and it reads each row alone.
func TestBlockBranches(t *testing.T) {
	const b, n, d = 2, 4, 12
	build := func(attn, mlp bool) (*Block, *tensor.Tensor, *tensor.Tensor) {
		rng := tensor.NewRNG(3)
		block := NewBlock(small(1), rng)
		for _, zero := range []struct {
			on bool
			l  *nn.Linear
		}{{!attn, block.Attn.Out}, {!mlp, block.Fc2}} {
			if zero.on {
				clear(zero.l.W.W.Data)
				clear(zero.l.B.W.Data)
			}
		}
		return block, tensor.Randn(rng, b*n, d), tensor.Randn(rng, b*n, d)
	}

	block, x, r := build(false, false)
	y := block.Forward(x, n, nil)
	if !slices.Equal(y.Data, x.Data) {
		t.Error("without branches, Y differs from X")
	}
	if dx := block.Backward(r); !slices.Equal(dx.Data, r.Data) {
		t.Error("without branches, dX differs from dY")
	}

	// movesRow2 returns whether changing row 0 of X changes row 2 of Y.
	movesRow2 := func(block *Block, x *tensor.Tensor) bool {
		before := slices.Clone(block.Forward(x, n, nil).Data[2*d : 3*d]) // the block's own, until its next Forward
		moved := tensor.FromSlice(slices.Clone(x.Data), x.Shape...)
		copy(moved.Data[:d], x.Data[d:2*d]) // another row, as LN₁ removes a constant added to one
		return !slices.Equal(block.Forward(moved, n, nil).Data[2*d:3*d], before)
	}
	block, x, _ = build(true, false)
	if !movesRow2(block, x) {
		t.Error("attention alone: row 2 of Y does not read row 0 of X")
	}
	block, x, _ = build(false, true)
	if movesRow2(block, x) {
		t.Error("the MLP alone: row 2 of Y reads row 0 of X")
	}
}

// TestBlockLeavesItsInput: Forward and Backward change neither x nor dy, what
// the skips of tensor.Add give over mlp.addInto (D4), and what the gradient check
// of x needs.
func TestBlockLeavesItsInput(t *testing.T) {
	rng := tensor.NewRNG(4)
	block := NewBlock(small(2), rng)
	x, r := tensor.Randn(rng, 10, 12), tensor.Randn(rng, 10, 12)
	wantX, wantR := slices.Clone(x.Data), slices.Clone(r.Data)
	block.Forward(x, 5, nil)
	block.Backward(r)
	if !slices.Equal(x.Data, wantX) {
		t.Error("Forward or Backward changed x")
	}
	if !slices.Equal(r.Data, wantR) {
		t.Error("Backward changed dy")
	}
}

// TestBlockGradCheck: over x and over every parameter, at T = 1, at a t below T,
// with 1 head and with 3, on the scale of the model's stream and on a larger one
// (derivation 11), with LayerNorm and with RMSNorm.
func TestBlockGradCheck(t *testing.T) {
	names := map[string][]string{
		"":    {"γ₁", "β₁", "Proj's W", "Proj's b", "Out's W", "Out's b", "γ₂", "β₂", "Fc₁'s W", "Fc₁'s b", "Fc₂'s W", "Fc₂'s b"},
		"rms": {"γ₁", "Proj's W", "Proj's b", "Out's W", "Out's b", "γ₂", "Fc₁'s W", "Fc₁'s b", "Fc₂'s W", "Fc₂'s b"},
	}
	for _, tt := range []struct {
		name  string
		c     Config
		b, n  int
		scale float32
	}{
		{"one row", small(1), 2, 1, 0.03},
		{"one window", small(1), 1, 5, 0.03},
		{"one head", Config{V: 7, T: 5, D: 12, Heads: 1, L: 1}, 2, 5, 0.03},
		{"t below T", small(2), 2, 3, 0.03},
		{"L = 4", small(4), 3, 5, 0.03},
		{"x of unit scale", small(2), 2, 5, 1},
		{"dropout", dropped(small(2)), 2, 5, 0.03},
		{"dropout, one row", dropped(small(1)), 2, 1, 0.03},
		{"RMSNorm", rms(small(2)), 2, 5, 0.03},
		{"RMSNorm, one row", rms(small(1)), 2, 1, 0.03},
		{"RMSNorm, x of unit scale", rms(small(2)), 2, 5, 1},
	} {
		rng := tensor.NewRNG(5)
		block := NewBlock(tt.c, rng)
		x, r := tensor.Randn(rng, tt.b*tt.n, tt.c.D).Scale(tt.scale), tensor.Randn(rng, tt.b*tt.n, tt.c.D)
		pass := func() *tensor.Tensor { return block.Forward(x, tt.n, tensor.NewRNG(6)) } // one seed, one mask
		pass()
		dx := block.Backward(r)
		f := func() float64 { return testutil.Probe(r, pass()) }
		check := func(name string, xs, g []float32) {
			err := testutil.GradCheck(f, xs, g, testutil.GradStepDeep)
			t.Logf("%s, d%s: largest error %.1e", tt.name, name, err)
			if !(err <= testutil.GradTolDeep) {
				t.Errorf("%s, d%s: largest error %v, want ≤ %v", tt.name, name, err, testutil.GradTolDeep)
			}
			if testutil.IsZero(g) {
				t.Errorf("%s, d%s = 0", tt.name, name)
			}
		}
		check("x", x.Data, dx.Data)
		for i, p := range block.Params() {
			check(names[tt.c.Norm][i], p.W.Data, p.Grad.Data)
		}
	}
}

// TestBlockBadInputPanics: Forward and Backward panic as the layers they call,
// Backward before anything is added, and NewBlock on a bad Config before it
// draws.
func TestBlockBadInputPanics(t *testing.T) {
	const d = 12
	newBlock := func() *Block { return NewBlock(small(1), tensor.NewRNG(1)) }
	for _, tt := range []struct {
		name string
		x    *tensor.Tensor
		n    int
	}{
		{"rows not a multiple of t", tensor.New(7, d), 3},
		{"t = 0", tensor.New(6, d), 0},
		{"other columns", tensor.New(6, d+1), 3},
		{"x not a matrix", tensor.New(6), 3},
	} {
		testutil.MustPanic(t, tt.name, func() { newBlock().Forward(tt.x, tt.n, nil) })
	}
	testutil.MustPanic(t, "Backward before Forward", func() { newBlock().Backward(tensor.New(6, d)) })
	for _, shape := range [][]int{{5, d}, {6, d + 1}, {6}} {
		b := newBlock()
		b.Forward(tensor.Randn(tensor.NewRNG(2), 6, d), 3, nil)
		testutil.MustPanic(t, fmt.Sprintf("Backward of dY %v", shape), func() { b.Backward(tensor.New(shape...)) })
		for _, p := range b.Params() {
			if !testutil.IsZero(p.Grad.Data) {
				t.Errorf("Backward of dY %v added to a gradient before it panicked", shape)
			}
		}
	}
}

// TestBlockExtend is Block.Extend's contract (D6 of tasks/09-inference.md): a
// window of T = 5 rows run through Extend in chunks of any sizes, from an empty
// cache, gives Forward's rows of the window, to the bit, with +0 and −0 as one
// value, since every layer but attention works on each row alone: with
// LayerNorm and with RMSNorm, which also scales each row alone. A Backward
// after an Extend panics in attention, and a row past the cache's capacity
// panics as attention's Extend does, with the cache as it was.
func TestBlockExtend(t *testing.T) {
	for _, c := range []Config{small(2), rms(small(2))} {
		rng := tensor.NewRNG(5)
		block := NewBlock(c, rng)
		x := tensor.Randn(rng, c.T, c.D)
		want := slices.Clone(block.Forward(x, c.T, nil).Data)
		rows := func(lo, hi int) *tensor.Tensor { return tensor.FromSlice(x.Data[lo*c.D:hi*c.D], hi-lo, c.D) }
		for _, chunks := range [][]int{{5}, {1, 1, 1, 1, 1}, {2, 3}, {4, 1}} {
			kv := nn.NewKV(c.D, c.Heads, c.T)
			lo := 0
			for _, r := range chunks {
				if y := block.Extend(rows(lo, lo+r), kv); !slices.Equal(y.Data, want[lo*c.D:(lo+r)*c.D]) {
					t.Errorf("norm %q, chunks %v: rows %d … %d differ from Forward's", c.Norm, chunks, lo, lo+r-1)
				}
				lo += r
			}
			if kv.Len() != c.T {
				t.Errorf("norm %q, chunks %v: the cache holds %d rows, want %d", c.Norm, chunks, kv.Len(), c.T)
			}
		}
	}

	c := small(2)
	rng := tensor.NewRNG(5)
	block := NewBlock(c, rng)
	x := tensor.Randn(rng, c.T, c.D)
	rows := func(lo, hi int) *tensor.Tensor { return tensor.FromSlice(x.Data[lo*c.D:hi*c.D], hi-lo, c.D) }

	kv := nn.NewKV(c.D, c.Heads, c.T)
	block.Extend(x, kv)
	testutil.MustPanicWith(t, "Backward after Extend", "nn: Attention.Backward: no Forward before it, or an Extend since", func() {
		block.Backward(tensor.New(c.T, c.D))
	})
	testutil.MustPanicWith(t, "a row past the capacity", "nn: Attention.Extend: 1 rows after the 5 of a cache of capacity 5", func() {
		block.Extend(rows(0, 1), kv)
	})
	if kv.Len() != c.T {
		t.Errorf("a refused Extend left the cache at %d rows, want %d", kv.Len(), c.T)
	}
}
