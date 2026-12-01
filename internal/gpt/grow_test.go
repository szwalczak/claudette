package gpt

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"tolk/internal/dataset"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// growModels are the models of Grow's tests (step 4 of tasks/12-finetune.md):
// tied and untied, grown by three rows, the template's, and by one, and one
// with phase 11's options, which Grow does not read.
var growModels = []struct {
	c Config
	k int
}{
	{Config{V: 37, T: 8, D: 16, Heads: 2, L: 2}, 3},
	{Config{V: 37, T: 8, D: 16, Heads: 2, L: 2, Untied: true}, 3},
	{Config{V: 37, T: 8, D: 16, Heads: 2, L: 2}, 1},
	{rms(swiglu(rope(Config{V: 37, T: 8, D: 16, Heads: 2, L: 2, Untied: true}))), 3},
}

// growName names a model of growModels for a subtest, with its options.
func growName(c Config, k int) string {
	name := fmt.Sprintf("V%d+%d_untied%v", c.V, k, c.Untied)
	for _, o := range []string{c.Norm, c.Act, c.Pos} {
		if o != "" {
			name += "_" + o
		}
	}
	return name
}

// lse is ln Σ e^{z_i} in float64, the largest z taken out of the sum.
func lse(z []float32) float64 {
	top := float64(slices.Max(z))
	var s float64
	for _, x := range z {
		s += math.Exp(float64(x) - top)
	}
	return top + math.Log(s)
}

// columnMean is the mean of the v rows of the v×d table w, summed by columns
// in float64 and rounded once: Grow's μ, in another order. At v = 37 rows of
// σ = 0.02 the sums are exact in float64, so the order does not matter.
func columnMean(w []float32, v, d int) []float32 {
	mu := make([]float32, d)
	for j := range d {
		var s float64
		for i := range v {
			s += float64(w[i*d+j])
		}
		mu[j] = float32(s / float64(v))
	}
	return mu
}

// TestGrow: D5 and derivation 2 of tasks/12-finetune.md, on each model of
// growModels after a LossGrad, so that every Grad holds numbers. Grow by k:
//   - sets Config.V to V + k and changes nothing else of the Config;
//   - gives C V + k rows: its first V the old ones, to the bit, and each new
//     row the mean of the old rows, by columnMean; an untied head the same,
//     by its own mean, and a tied head is still C;
//   - gives each table's Grad the new shape, its old rows as they were and 0
//     on the new, and changes no other parameter, nor its gradient;
//   - leaves Params as many, and NumParams k·d more, 2k·d untied, the sum of
//     Params' sizes.
//
// On windows of old ids, every row's first V logits are the old model's to
// the bit, its k new logits are equal, and they raise the loss of any old
// target of the row by ln(Z'/Z) ≤ ln(1 + k/V), the bound of Jensen. At the
// model's init the logits are nearly equal, of σ_z ≈ 0.02·√D = 0.08, so the
// bound is nearly tight: the largest rise is 0.998 of it, 1.2·10⁻⁴ nats
// under it at k = 3, five orders above what the rounding of h·μ moves a
// rise, about k/V·10⁻⁸. GPT-2's logits spread over tens of nats, where the
// slack is the bound's whole size (TestGPT2Grow). It logs the largest rise
// against the bound.
func TestGrow(t *testing.T) {
	for _, tt := range growModels {
		t.Run(growName(tt.c, tt.k), func(t *testing.T) {
			c, k, d := tt.c, tt.k, tt.c.D
			m := New(c, tensor.NewRNG(1))
			ids, ends := batch(2, c, 3)
			m.LossGrad(ids, ends)
			x := testutil.RandomText(tensor.NewRNG(3), 2*c.T, c.V)
			before := slices.Clone(m.Forward(x, c.T).Data)
			oldG := grads(m)
			var oldW [][]float32
			for _, p := range m.Params() {
				oldW = append(oldW, slices.Clone(p.W.Data))
			}
			n := m.NumParams()

			m.Grow(k)
			want := c
			want.V += k
			if m.Config != want {
				t.Fatalf("Config %+v, want %+v", m.Config, want)
			}
			if tied := m.Head == m.Tok.Table; tied == c.Untied {
				t.Errorf("the head is C: %v, with Untied %v", tied, c.Untied)
			}
			ps := m.Params()
			if len(ps) != len(oldW) {
				t.Fatalf("%d parameters, %d before", len(ps), len(oldW))
			}
			added := k * d
			if c.Untied {
				added *= 2
			}
			size := 0
			for _, p := range ps {
				size += len(p.W.Data)
			}
			if got := m.NumParams(); got != n+added || got != size {
				t.Errorf("NumParams %d, want %d + %d, and Params hold %d", got, n, added, size)
			}
			tables := []int{0}
			if c.Untied {
				tables = append(tables, len(ps)-1)
			}
			for i, p := range ps {
				if !slices.Contains(tables, i) {
					if !testutil.SameBits(p.W.Data, oldW[i]) || !testutil.SameBits(p.Grad.Data, oldG[i]) {
						t.Errorf("parameter %d, not a table, changed", i)
					}
					continue
				}
				if !slices.Equal(p.W.Shape, []int{c.V + k, d}) || !slices.Equal(p.Grad.Shape, p.W.Shape) {
					t.Fatalf("table %d has shape %v and its Grad %v, want %d×%d", i, p.W.Shape, p.Grad.Shape, c.V+k, d)
				}
				old := c.V * d
				if !testutil.SameBits(p.W.Data[:old], oldW[i]) || !testutil.SameBits(p.Grad.Data[:old], oldG[i]) {
					t.Errorf("table %d: an old row or its gradient changed", i)
				}
				if !testutil.IsZero(p.Grad.Data[old:]) {
					t.Errorf("table %d: a new row's gradient is not 0", i)
				}
				mu := columnMean(oldW[i], c.V, d)
				for r := c.V; r < c.V+k; r++ {
					if row := p.W.Data[r*d : (r+1)*d]; !testutil.SameBits(row, mu) {
						t.Errorf("table %d: row %d is %v, want the mean of the old rows %v", i, r, row, mu)
					}
				}
			}

			z, v := m.Forward(x, c.T), c.V+k
			bound := math.Log1p(float64(k) / float64(c.V))
			var worst float64
			for r := range 2 * c.T {
				row := z.Data[r*v : (r+1)*v]
				if !testutil.SameBits(row[:c.V], before[r*c.V:(r+1)*c.V]) {
					t.Fatalf("row %d: the old ids' logits changed", r)
				}
				if slices.ContainsFunc(row[c.V:], func(x float32) bool { return x != row[c.V] }) {
					t.Errorf("row %d: the new ids' logits %v are not equal", r, row[c.V:])
				}
				rise := lse(row) - lse(row[:c.V])
				worst = max(worst, rise)
				if !(rise >= 0 && rise <= bound) {
					t.Errorf("row %d: the loss of an old target rises by %g, want 0 to ln(1 + %d/%d) = %g", r, rise, k, c.V, bound)
				}
			}
			t.Logf("the largest rise %.6g nats, %.4f of the bound %.6g", worst, worst/bound, bound)
		})
	}
}

// TestGrowAsNew: a grown model is a model of V + k as any other. New's model
// of its Config, from another seed, with its weights copied in Params order,
// which is all a checkpoint holds of them (recipe.WriteCheckpoint), gives its
// LossGrad's loss and gradient to the bit, on windows of all V + k ids, so
// the new rows are read as inputs too. So does a model whose buffers last
// held a pass at V before it grew, against one grown before its first pass:
// Grow leaves nothing of the old shape behind. Every table's new rows get a
// gradient.
func TestGrowAsNew(t *testing.T) {
	for _, tt := range growModels {
		t.Run(growName(tt.c, tt.k), func(t *testing.T) {
			ran := New(tt.c, tensor.NewRNG(1))
			ran.LossGrad(batch(2, tt.c, 3))
			ran.ZeroGrad()
			ran.Grow(tt.k)
			fresh := New(tt.c, tensor.NewRNG(1))
			fresh.Grow(tt.k)
			copied := New(fresh.Config, tensor.NewRNG(7))
			for i, p := range fresh.Params() {
				copy(copied.Params()[i].W.Data, p.W.Data)
			}

			ids, ends := batch(4, fresh.Config, 3)
			want := fresh.LossGrad(ids, ends)
			for _, o := range []struct {
				name string
				m    *Model
			}{{"grown after a pass at V", ran}, {"New's model of the grown Config", copied}} {
				if got := o.m.LossGrad(ids, ends); got != want {
					t.Errorf("%s: loss %v, want %v", o.name, got, want)
				}
				if !slices.EqualFunc(grads(o.m), grads(fresh), slices.Equal) {
					t.Errorf("%s: the gradient differs", o.name)
				}
			}
			d, v := tt.c.D, tt.c.V
			if testutil.IsZero(fresh.Tok.Table.Grad.Data[v*d:]) || testutil.IsZero(fresh.Head.Grad.Data[v*d:]) {
				t.Error("a table's new rows have no gradient")
			}
		})
	}
}

// TestGrowPanics: Grow by fewer than one row, or past the vocabulary a text
// holds, panics with its own message and leaves the model as it was. A
// Backward after Grow, without a Forward since, panics: Grow ends the pass.
func TestGrowPanics(t *testing.T) {
	c := growModels[0].c
	m := New(c, tensor.NewRNG(1))
	for _, k := range []int{0, -1, dataset.MaxVocab - c.V + 1} {
		testutil.MustPanicWith(t, fmt.Sprintf("Grow(%d)", k), "gpt: Grow: ", func() { m.Grow(k) })
	}
	if m.Config != c || !slices.Equal(m.Tok.Table.W.Shape, []int{c.V, c.D}) {
		t.Errorf("after the panics, Config %+v and C %v, want %+v and %d×%d", m.Config, m.Tok.Table.W.Shape, c, c.V, c.D)
	}
	m.Forward(testutil.RandomText(tensor.NewRNG(2), c.T, c.V), c.T)
	m.Grow(dataset.MaxVocab - c.V) // the largest vocabulary a text holds
	z := tensor.New(c.T, m.Config.V)
	testutil.MustPanicWith(t, "Backward after Grow", "gpt: Backward: no Forward", func() { m.Backward(z) })
}
