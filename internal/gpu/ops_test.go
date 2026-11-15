package gpu

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"llm/internal/metal"
	"llm/internal/nn"
	"llm/internal/tensor"
	"llm/internal/testutil"
)

// shapes2 are the rows×cols of the tests of step 5's kernels (D13): none,
// one, a row of a SIMD group less one, one past a threadgroup of rows, and
// rows that span several threadgroups at widths that are no multiple of 32.
var shapes2 = [][2]int{{0, 3}, {1, 1}, {7, 31}, {9, 33}, {33, 257}}

// tensorOf is the float32s xs as a rows×cols tensor of the CPU, a copy.
func tensorOf(xs []float32, rows, cols int) *tensor.Tensor {
	return tensor.FromSlice(slices.Clone(xs), rows, cols)
}

// sameFloats fails t unless got and want are the same bits, entry by entry,
// naming what.
func sameFloats(t *testing.T, what string, got, want []float32) {
	t.Helper()
	for i := range want {
		if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
			t.Errorf("%s: entry %d of %d is %g (%#x), want the CPU's %g (%#x)",
				what, i, len(want), got[i], math.Float32bits(got[i]), want[i], math.Float32bits(want[i]))
			return
		}
	}
}

// gradCheck is testutil.GradCheck on the GPU: f(x) is the probe Σ r·out
// (testutil.Probe), in float64, of the output out that rec's kernels write
// from x, run in a batch of their own for each step. x is the input as the
// kernels read it, which GradCheck moves, and g the gradient that the
// backward kernel gave for dy = r. set, if not nil, puts the inputs in place
// before each run, for a kernel that works in place.
func gradCheck(t *testing.T, c *Context, rec func(b *metal.Batch), set func(), out, r, x, g []float32, h float64) float64 {
	t.Helper()
	f := func() float64 {
		if set != nil {
			set()
		}
		b := c.Device().Begin()
		rec(b)
		end(t, b)
		var s float64
		for i, ri := range r {
			s += float64(ri) * float64(out[i])
		}
		return s
	}
	return testutil.GradCheck(f, x, g, h)
}

// TestAdd: Add is tensor.AddInto, to the bit, into another matrix and in
// place, with the canaries, twice to the same bits.
func TestAdd(t *testing.T) {
	c := testContext(t)
	for _, s := range shapes2 {
		t.Run(fmt.Sprintf("%dx%d", s[0], s[1]), func(t *testing.T) {
			n, d := s[0], s[1]
			a := newArena(t, c, spec{n, d, false}, spec{n, d, false}, spec{n, d, true}, spec{n, d, true})
			x, y, z, inPlace := a.mats[0], a.mats[1], a.mats[2], a.mats[3]
			r := tensor.NewRNG(1)
			a.normal(0, r, 1)
			a.normal(1, r, 1)
			copy(a.f(3), a.f(0))
			want := tensor.AddInto(nil, tensorOf(a.f(0), n, d), tensorOf(a.f(1), n, d))
			a.run(t, c, func(b *metal.Batch) {
				c.Add(b, z, x, y)
				c.Add(b, inPlace, inPlace, y)
			})
			sameFloats(t, "z", a.f(2), want.Data)
			sameFloats(t, "x + y in x's place", a.f(3), want.Data)
		})
	}
}

// linearShapes are B×I×O of the tests of the GPU's Linear: ones, sizes that
// are no multiple of a tile, and one at the scale of a model.
var linearShapes = [][3]int{{1, 1, 1}, {7, 8, 33}, {33, 7, 1}, {9, 64, 96}, {128, 32, 257}}

// TestLinear: the GPU's Linear is nn.Linear to the bit, forward and
// backward. Y = MatMul(X, W), then AddBias; dW += MatMul(Xᵀ, dY) at β = 1;
// db += ColSums(dY); dX = MatMul(dY, Wᵀ). The products give tensor.MatMul's
// bits (step 4), AddBias and the β = 1 accumulation one float32 addition an
// entry, and ColSums the float64 sum of nn.Linear's Backward (derivation
// 10). The gradients start from values of their own, so that accumulation
// is tested too.
func TestLinear(t *testing.T) {
	c := testContext(t)
	for _, s := range linearShapes {
		t.Run(fmt.Sprintf("%dx%dx%d", s[0], s[1], s[2]), func(t *testing.T) {
			bs, in, out := s[0], s[1], s[2]
			a := newArena(t, c,
				spec{bs, in, false}, spec{in, out, false}, spec{1, out, false}, spec{bs, out, false}, // X, W, b, dY
				spec{bs, out, true}, spec{in, out, true}, spec{1, out, true}, spec{bs, in, true}) // Y, dW, db, dX
			x, w, bias, dy, y, dw, db, dx := a.mats[0], a.mats[1], a.mats[2], a.mats[3], a.mats[4], a.mats[5], a.mats[6], a.mats[7]
			r := tensor.NewRNG(2)
			for i := range 7 {
				if i != 4 { // Y is written whole
					a.normal(i, r, 1)
				}
			}
			l := nn.NewLinear(in, out, 0, nil)
			copy(l.W.W.Data, a.f(1))
			copy(l.B.W.Data, a.f(2))
			copy(l.W.Grad.Data, a.f(5))
			copy(l.B.Grad.Data, a.f(6))
			wantY := l.Forward(tensorOf(a.f(0), bs, in))
			wantDX := l.Backward(tensorOf(a.f(3), bs, out))
			a.run(t, c, func(b *metal.Batch) {
				c.MatMul(b, y, x, false, w, false, 1, 0)
				c.AddBias(b, y, bias)
				c.MatMul(b, dw, x, true, dy, false, 1, 1)
				c.ColSums(b, db, dy)
				c.MatMul(b, dx, dy, false, w, true, 1, 0)
			})
			sameFloats(t, "Y", a.f(4), wantY.Data)
			sameFloats(t, "W.Grad", a.f(5), l.W.Grad.Data)
			sameFloats(t, "B.Grad", a.f(6), l.B.Grad.Data)
			sameFloats(t, "dX", a.f(7), wantDX.Data)
		})
	}
}

// TestBiasGradCheck: ColSums is the gradient of AddBias in its bias,
// testutil.GradCheck on the GPU at h = 1, AddBias being linear in it.
func TestBiasGradCheck(t *testing.T) {
	c := testContext(t)
	const n, d = 9, 33
	a := newArena(t, c, spec{n, d, true}, spec{1, d, false}, spec{n, d, false}, spec{1, d, true}) // Y, b, r, db
	y, bias, rm, db := a.mats[0], a.mats[1], a.mats[2], a.mats[3]
	r := tensor.NewRNG(3)
	y0 := make([]float32, n*d)
	for i := range y0 {
		y0[i] = float32(r.Normal())
	}
	a.normal(1, r, 1)
	a.normal(2, r, 1)
	clear(a.f(3))
	b := c.Device().Begin()
	c.ColSums(b, db, rm)
	end(t, b)
	err := gradCheck(t, c, func(b *metal.Batch) { c.AddBias(b, y, bias) }, func() { copy(a.f(0), y0) },
		a.f(0), a.f(2), a.f(1), a.f(3), 1)
	t.Logf("the bias's gradient: error %.3g", err)
	if !(err <= testutil.GradTol32) {
		t.Errorf("ColSums against AddBias: error %g, want %g at most", err, testutil.GradTol32)
	}
}

// The constants of GELU's tanh form, exact: nn's geluS and geluK.
var geluS, geluK = math.Sqrt(2 / math.Pi), 0.044715

// geluE is g(x) by gelu's operations in ops.metal, with derivation 10's
// bound: u = s·fma(k, x·x·x, x), then (½·x)·(1 + tanh(u)).
func geluE(x float32) ev {
	v := in(x)
	t := konst(geluS).mul(fmaE(konst(geluK), v.mul(v).mul(v), v)).tanh()
	return konst(0.5).mul(v).mul(konst(1).add(t))
}

// geluBackwardE is dy·g′(x) by gelu_backward's operations, with derivation
// 10's bound: a = ½·(1 + t), b = ½·x·((1 − t)·(1 + t))·s·fma(3k, x·x, 1),
// dy·(a + b).
func geluBackwardE(dy, x float32) ev {
	v := in(x)
	t := konst(geluS).mul(fmaE(konst(geluK), v.mul(v).mul(v), v)).tanh()
	one := konst(1)
	a := konst(0.5).mul(one.add(t))
	b := konst(0.5).mul(v).mul(one.sub(t).mul(one.add(t))).mul(konst(geluS)).mul(fmaE(konst(3*geluK), v.mul(v), one))
	return in(dy).mul(a.add(b))
}

// TestGELU: GELU and GELUBackward against nn.GELU, each entry within
// derivation 10's bound of the CPU's, at inputs of N(0, 3²), which reach
// where tanh is ±1, and at 0, ±1 and ±10; in place too, to the same bits.
// It logs the largest ratio of an error to its bound.
func TestGELU(t *testing.T) {
	c := testContext(t)
	for _, s := range shapes2 {
		t.Run(fmt.Sprintf("%dx%d", s[0], s[1]), func(t *testing.T) {
			n, d := s[0], s[1]
			a := newArena(t, c, spec{n, d, false}, spec{n, d, false}, spec{n, d, true}, spec{n, d, true}, spec{n, d, true})
			x, dy, y, dx, inPlace := a.mats[0], a.mats[1], a.mats[2], a.mats[3], a.mats[4]
			r := tensor.NewRNG(4)
			a.normal(0, r, 3)
			a.normal(1, r, 1)
			copy(a.f(0), []float32{0, 1, -1, 10, -10})
			copy(a.f(4), a.f(1))
			var g nn.GELU
			wantY := g.Forward(tensorOf(a.f(0), n, d))
			wantDX := g.Backward(tensorOf(a.f(1), n, d))
			a.run(t, c, func(b *metal.Batch) {
				c.GELU(b, y, x)
				c.GELUBackward(b, dx, dy, x)
				c.GELUBackward(b, inPlace, inPlace, x)
			})
			var wy, wdx worst
			for i, xi := range a.f(0) {
				if !wy.within(a.f(2)[i], float64(wantY.Data[i]), geluE(xi)) {
					t.Errorf("g(%g) = %g, want %g within %g", xi, a.f(2)[i], wantY.Data[i], geluE(xi).e)
				}
				if e := geluBackwardE(a.f(1)[i], xi); !wdx.within(a.f(3)[i], float64(wantDX.Data[i]), e) {
					t.Errorf("dy·g′(%g) = %g, want %g within %g", xi, a.f(3)[i], wantDX.Data[i], e.e)
				}
			}
			sameFloats(t, "dx in dy's place", a.f(4), a.f(3))
			t.Logf("the largest error against its bound: %v forward, %v backward", wy, wdx)
		})
	}
}

// TestGELUGradCheck: GELUBackward is the gradient of GELU, by
// testutil.GradCheck on the GPU (GradStep32, GradTol32: GELU rounds to
// float32, as on the CPU).
func TestGELUGradCheck(t *testing.T) {
	c := testContext(t)
	const n, d = 3, 11
	a := newArena(t, c, spec{n, d, false}, spec{n, d, true}, spec{n, d, false}, spec{n, d, true}) // x, y, r, dx
	x, y, rm, dx := a.mats[0], a.mats[1], a.mats[2], a.mats[3]
	r := tensor.NewRNG(5)
	a.normal(0, r, 2)
	a.normal(2, r, 1)
	b := c.Device().Begin()
	c.GELUBackward(b, dx, rm, x)
	end(t, b)
	err := gradCheck(t, c, func(b *metal.Batch) { c.GELU(b, y, x) }, nil, a.f(1), a.f(2), a.f(0), a.f(3), testutil.GradStep32)
	t.Logf("GELU: error %.3g", err)
	if !(err <= testutil.GradTol32) {
		t.Errorf("GELUBackward against GELU: error %g, want %g at most", err, testutil.GradTol32)
	}
}

// embedShapes are the tests' embeddings: V, T, d, the windows' t and their
// count B, from one window of one id to several windows that repeat ids.
var embedShapes = []struct{ v, tt, d, t, b int }{
	{1, 1, 1, 1, 1}, {5, 4, 3, 4, 3}, {50, 16, 33, 9, 7}, {300, 64, 64, 64, 4},
}

// TestEmbed: Embed and the two scatters are gpt's embedding, nn.Embedding's
// Forward and Backward for C at the ids and for P at the positions, to the
// bit: E = C[x] + P by one addition an entry, and dC and dP added in the
// CPU's order (D12, derivation 8), into gradients that start from values of
// their own. The ids repeat, so a row of dC gets several rows of dE.
func TestEmbed(t *testing.T) {
	c := testContext(t)
	for _, s := range embedShapes {
		t.Run(fmt.Sprintf("V%d_T%d_d%d_t%d_B%d", s.v, s.tt, s.d, s.t, s.b), func(t *testing.T) {
			n := s.b * s.t
			a := newArena(t, c,
				spec{1, n, false}, spec{s.v, s.d, false}, spec{s.tt, s.d, false}, spec{n, s.d, false}, // ids, C, P, dE
				spec{1, 2 * n, false}, spec{1, 2 * n, false}, // the orders of the ids and of the positions
				spec{n, s.d, true}, spec{s.v, s.d, true}, spec{s.tt, s.d, true}) // E, dC, dP
			ids, tok, pos, de, byID, byPos, e, dc, dp := a.mats[0], a.mats[1], a.mats[2], a.mats[3], a.mats[4], a.mats[5], a.mats[6], a.mats[7], a.mats[8]
			r := tensor.NewRNG(6)
			keys, posKeys := make([]int, n), make([]int, n)
			for k := range n {
				keys[k], posKeys[k] = r.IntN(min(s.v, 1+n/2)), k%s.t // fewer distinct ids than rows
				a.u(0)[k] = uint32(keys[k])
			}
			for i := 1; i < 9; i++ {
				if i != 4 && i != 5 && i != 6 {
					a.normal(i, r, 1)
				}
			}
			SortRows(a.u(4), a.u(0), s.v)
			pk := make([]uint32, n)
			for k := range n {
				pk[k] = uint32(posKeys[k])
			}
			SortRows(a.u(5), pk, s.tt)
			cpuTok, cpuPos := nn.NewEmbedding(s.v, s.d, r), nn.NewEmbedding(s.tt, s.d, r)
			copy(cpuTok.Table.W.Data, a.f(1))
			copy(cpuPos.Table.W.Data, a.f(2))
			copy(cpuTok.Table.Grad.Data, a.f(7))
			copy(cpuPos.Table.Grad.Data, a.f(8))
			wantE := tensor.AddInto(nil, cpuTok.Forward(keys, 1), cpuPos.Forward(posKeys, 1))
			cpuTok.Backward(tensorOf(a.f(3), n, s.d))
			cpuPos.Backward(tensorOf(a.f(3), n, s.d))
			a.run(t, c, func(b *metal.Batch) {
				c.Embed(b, e, ids, tok, pos, s.t)
				c.ScatterAdd(b, dc, de, byID)
				c.ScatterAdd(b, dp, de, byPos)
			})
			sameFloats(t, "E", a.f(6), wantE.Data)
			sameFloats(t, "dC", a.f(7), cpuTok.Table.Grad.Data)
			sameFloats(t, "dP", a.f(8), cpuPos.Table.Grad.Data)
		})
	}
}

// TestEmbedGradCheck: ScatterAdd by the ids and by the positions is the
// gradient of Embed in C and in P, by testutil.GradCheck on the GPU at h = 1,
// Embed being linear in both.
func TestEmbedGradCheck(t *testing.T) {
	c := testContext(t)
	const v, tt, d, wt, nb = 6, 5, 4, 5, 2
	const n = wt * nb
	a := newArena(t, c, spec{1, n, false}, spec{v, d, false}, spec{tt, d, false}, spec{n, d, false}, // ids, C, P, r
		spec{1, 2 * n, false}, spec{1, 2 * n, false}, spec{n, d, true}, spec{v, d, true}, spec{tt, d, true}) // orders, E, dC, dP
	r := tensor.NewRNG(7)
	pk := make([]uint32, n)
	for k := range n {
		a.u(0)[k], pk[k] = uint32(r.IntN(v)), uint32(k%wt)
	}
	for _, i := range []int{1, 2, 3} {
		a.normal(i, r, 1)
	}
	SortRows(a.u(4), a.u(0), v)
	SortRows(a.u(5), pk, tt)
	clear(a.f(7))
	clear(a.f(8))
	m := a.mats
	b := c.Device().Begin()
	c.ScatterAdd(b, m[7], m[3], m[4])
	c.ScatterAdd(b, m[8], m[3], m[5])
	end(t, b)
	embed := func(b *metal.Batch) { c.Embed(b, m[6], m[0], m[1], m[2], wt) }
	for _, x := range []struct {
		name string
		in   int
		grad int
	}{{"C", 1, 7}, {"P", 2, 8}} {
		err := gradCheck(t, c, embed, nil, a.f(6), a.f(3), a.f(x.in), a.f(x.grad), 1)
		t.Logf("%s: error %.3g", x.name, err)
		if !(err <= testutil.GradTol32) {
			t.Errorf("ScatterAdd against Embed in %s: error %g, want %g at most", x.name, err, testutil.GradTol32)
		}
	}
}

// TestGather: Gather copies the chosen rows, in their order, repeated or
// not, to the bit, as gpt.Model's pick does: subnormals, −0 and the payload
// of a NaN among them.
func TestGather(t *testing.T) {
	c := testContext(t)
	for _, s := range [][3]int{{0, 3, 2}, {1, 1, 1}, {9, 33, 5}, {40, 257, 70}} { // rows of src, d, rows chosen
		t.Run(fmt.Sprintf("%dx%d_%d", s[0], s[1], s[2]), func(t *testing.T) {
			n, d, k := s[0], s[1], s[2]
			if n == 0 {
				k = 0
			}
			a := newArena(t, c, spec{n, d, false}, spec{1, k, false}, spec{k, d, true})
			r := tensor.NewRNG(8)
			a.normal(0, r, 1)
			copy(a.u(0), []uint32{1, 0x80000000, 0x7fc0ca12, 0x807fffff})
			want := make([]float32, 0, k*d)
			for i := range k {
				row := r.IntN(n)
				a.u(1)[i] = uint32(row)
				want = append(want, a.f(0)[row*d:(row+1)*d]...)
			}
			a.run(t, c, func(b *metal.Batch) { c.Gather(b, a.mats[2], a.mats[0], a.mats[1]) })
			sameFloats(t, "the rows", a.f(2), want)
		})
	}
}
