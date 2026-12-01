package gpt

import (
	"math"
	"slices"
	"testing"

	"tolk/internal/dataset"
	"tolk/internal/nn"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// conversations returns a Padded of windows of the given lengths at T = t,
// each cut from a random text of c's ids drawn from seed and padded on the
// right with the id pad, and each window alone, a Padded of T = lens[b]
// without pads (derivation 3 of tasks/12-finetune.md). Window b is a
// conversation of lens[b] + 1 ids, its first lens[b] the inputs and its last
// lens[b] the targets. Row i of a window weighs 0 where i%3 = 1, as a user's
// id would, and 1 elsewhere, so that every window has a row of weight 1; a
// pad weighs 0.
func conversations(seed uint64, c Config, t int, pad uint16, lens []int) (batch Padded, alone []Padded) {
	rng := tensor.NewRNG(seed)
	batch.T = t
	for _, n := range lens {
		ids := testutil.RandomText(rng, n+1, c.V)
		w := make([]float32, n)
		for i := range w {
			if i%3 != 1 {
				w[i] = 1
			}
		}
		alone = append(alone, Padded{X: ids[:n], Y: ids[1:], T: n, W: w})
		batch.X = append(append(batch.X, ids[:n]...), slices.Repeat([]uint16{pad}, t-n)...)
		batch.Y = append(append(batch.Y, ids[1:]...), slices.Repeat([]uint16{pad}, t-n)...)
		batch.W = append(append(batch.W, w...), make([]float32, t-n)...)
	}
	return batch, alone
}

// only returns p with the weights of every window but window b at 0.
func only(p Padded, b int) Padded {
	w := make([]float32, len(p.W))
	copy(w[b*p.T:(b+1)*p.T], p.W[b*p.T:(b+1)*p.T])
	p.W = w
	return p
}

// paddedLossOf is LossGradPadded's loss without its gradient, with the masks
// of m's generator, for a gradient check, which must not add to the Grad it
// reads.
func paddedLossOf(m *Model, p Padded) float64 {
	return nn.SoftmaxCrossEntropy(m.forward(m.ints(p.X), p.T, m.drop, nil), dataset.Ints(p.Y), p.W, nil)
}

// hasGrad reports whether a parameter of m has a gradient other than 0.
func hasGrad(m *Model) bool {
	return slices.ContainsFunc(grads(m), func(g []float32) bool { return !testutil.IsZero(g) })
}

// TestLossGradPaddedByHand: LossGradPadded is Forward of X in windows of T,
// nn.SoftmaxCrossEntropy of Y weighed by W, and Backward of its dZ, to the
// bit: windows of 4, 2 and 3 rows padded to t = 4 < T = 5, with rows of
// weight 0.
func TestLossGradPaddedByHand(t *testing.T) {
	c := small(2)
	p, _ := conversations(2, c, 4, uint16(c.V-1), []int{4, 2, 3})
	m, byHand := New(c, tensor.NewRNG(1)), New(c, tensor.NewRNG(1))
	loss := m.LossGradPadded(p)

	z := byHand.Forward(p.X, p.T)
	dz := tensor.New(z.Shape...)
	want := nn.SoftmaxCrossEntropy(z, dataset.Ints(p.Y), p.W, dz)
	byHand.Backward(dz)
	if loss != want {
		t.Errorf("loss %v, by hand %v", loss, want)
	}
	if !slices.EqualFunc(grads(m), grads(byHand), slices.Equal) {
		t.Error("the gradient differs from the one by hand")
	}
	if slices.ContainsFunc(grads(m), testutil.IsZero) {
		t.Error("a parameter has no gradient")
	}
}

// TestPaddedIsLossGrad: step 5 of tasks/12-finetune.md. LossGrad's windows,
// given whole at T = Config.T with every weight 1, give LossGradPadded
// LossGrad's loss and gradient, to the bit, twice in a row: tied and untied,
// with dropout, whose masks both draw alike, with RoPE and with BF16.
func TestPaddedIsLossGrad(t *testing.T) {
	for _, c := range []Config{small(2), untied(small(2)), dropped(small(2)), rope(small(2)), bf16(small(2))} {
		ids, ends := batch(2, c, 3)
		p := Padded{T: c.T}
		for _, e := range ends {
			p.X = append(p.X, ids[e-c.T:e]...)
			p.Y = append(p.Y, ids[e-c.T+1:e+1]...)
		}
		p.W = slices.Repeat([]float32{1}, len(p.X))
		m, padded := New(c, tensor.NewRNG(1)), New(c, tensor.NewRNG(1))
		for step := range 2 {
			if a, b := m.LossGrad(ids, ends), padded.LossGradPadded(p); a != b {
				t.Errorf("%s, pass %d: LossGrad %v, LossGradPadded %v", options(c), step, a, b)
			}
			if !slices.EqualFunc(grads(m), grads(padded), slices.Equal) {
				t.Errorf("%s, pass %d: the gradients differ", options(c), step)
			}
		}
	}
}

// TestLossPadded: LossPadded gives LossGradPadded's loss at p = 0, to the bit,
// with only its rows of weight > 0 through the head, and W, the sum of the
// weights; it adds no gradient, and at p > 0 draws no mask: the
// LossGradPadded after it is a fresh model's. With BF16 too, whose head
// rounds the rows it reads, and with weights of 0.5 to 2, not only 1, each
// row's own in the mean.
func TestLossPadded(t *testing.T) {
	for _, c := range []Config{small(2), untied(small(2)), bf16(small(2)), {V: 50, T: 32, D: 32, Heads: 4, L: 2}} {
		p, _ := conversations(2, c, c.T-1, 0, []int{c.T - 1, 1, c.T / 2, 3})
		var want float64
		scored := 0
		for r := range p.W {
			p.W[r] *= 0.5 * float32(1+r%4)
			want += float64(p.W[r])
			if p.W[r] > 0 {
				scored++
			}
		}
		m := New(c, tensor.NewRNG(1))
		mean, weight := m.LossPadded(p)
		if weight != want {
			t.Errorf("%+v: weight %v, want %v", c, weight, want)
		}
		if rows := m.z.Shape[0]; rows != scored {
			t.Errorf("%+v: %d rows through the head, want the %d of weight > 0", c, rows, scored)
		}
		if hasGrad(m) {
			t.Errorf("%+v: LossPadded added a gradient", c)
		}
		if loss := m.LossGradPadded(p); mean != loss {
			t.Errorf("%+v: LossPadded %v, LossGradPadded %v", c, mean, loss)
		}
	}

	c := dropped(small(2))
	p, _ := conversations(2, c, 4, 0, []int{4, 2, 3})
	m, fresh := New(c, tensor.NewRNG(1)), New(c, tensor.NewRNG(1))
	m.LossPadded(p)
	if a, b := m.LossGradPadded(p), fresh.LossGradPadded(p); a != b {
		t.Errorf("at p > 0, after LossPadded: LossGradPadded %v, a fresh model's %v", a, b)
	}
}

// TestPaddedAlone: derivation 3 of tasks/12-finetune.md, done-when 3. Five
// windows of 27, 1, 14, 22 and 5 rows padded to t = 27 < T = 32, at a shape
// whose products cross the kernels' blocks of rows and columns:
//   - each window's loss in the batch, its weights alone kept, is its loss
//     alone, at its own length, to the bit, from LossPadded and from
//     LossGradPadded, with its weight;
//   - the batch's mean is Σ_b W_b·L_b / Σ_b W_b, within the float64 rounding
//     of sums of 140 rows, 10⁻¹² relative, and its weight Σ_b W_b exactly;
//   - its gradient is the weighted sum of theirs, Σ_b (W_b/W)·g_b, every
//     entry within 10·Δ, Δ the floor of that parameter's gradient
//     (derivation 6 of tasks/10b-gpu.md): two computations of one gradient
//     whose sums and dZ round otherwise.
func TestPaddedAlone(t *testing.T) {
	c := Config{V: 50, T: 32, D: 32, Heads: 4, L: 2}
	lens := []int{27, 1, 14, 22, 5}
	p, alone := conversations(3, c, 27, uint16(c.V-1), lens)
	m := New(c, tensor.NewRNG(1))

	var sum, total float64 // Σ_b W_b·L_b, Σ_b W_b
	gs, wb := make([][][]float32, len(alone)), make([]float64, len(alone))
	for b, a := range alone {
		mean, weight := m.LossPadded(a)
		wb[b] = weight
		if got, w := m.LossPadded(only(p, b)); got != mean || w != weight {
			t.Errorf("window %d of %d rows: in the batch %v of weight %v, alone %v of %v", b, lens[b], got, w, mean, weight)
		}
		if got := m.LossGradPadded(only(p, b)); got != mean {
			t.Errorf("window %d of %d rows: LossGradPadded in the batch %v, alone %v", b, lens[b], got, mean)
		}
		m.ZeroGrad()
		m.LossGradPadded(a)
		gs[b] = grads(m)
		m.ZeroGrad()
		sum, total = sum+weight*mean, total+weight
	}
	mean, weight := m.LossPadded(p)
	if want := sum / total; weight != total || !(math.Abs(mean-want) <= 1e-12*want) {
		t.Errorf("the batch's mean %.17g of weight %v, Σ W_b·L_b / Σ W_b = %.17g of %v", mean, weight, want, total)
	}

	var ratio float64
	for i, q := range m.Params() {
		got, delta := floorOf(m, func() []float32 {
			m.ZeroGrad()
			m.LossGradPadded(p)
			return q.Grad.Data
		})
		bound := testutil.FloorFactor * delta
		for j, x := range got {
			var want float64
			for b, g := range gs {
				want += wb[b] / total * float64(g[i][j])
			}
			err := math.Abs(float64(x) - want)
			if !(err <= bound) {
				t.Fatalf("parameter %d, entry %d: the batch's %g, the windows' %g, %.3g apart, past 10·Δ = %.3g", i, j, x, want, err, bound)
			}
			if bound > 0 {
				ratio = max(ratio, err/bound)
			}
		}
	}
	t.Logf("the gradients: the largest error is %.3g of 10·Δ", ratio)
}

// TestPaddedZeroWeights: derivations 1 and 3 of tasks/12-finetune.md. The
// targets of the rows of weight 0, and the inputs of the pads, change neither
// LossGradPadded's loss nor its gradient: a row of weight 0 sends back
// nothing, and a pad on the right reaches no row before it.
func TestPaddedZeroWeights(t *testing.T) {
	c := small(2)
	lens := []int{4, 2, 3}
	p, _ := conversations(2, c, 4, uint16(c.V-1), lens)
	q := Padded{X: slices.Clone(p.X), Y: slices.Clone(p.Y), T: p.T, W: p.W}
	targets, pads := 0, 0
	for r, w := range p.W {
		if w == 0 {
			q.Y[r] = (q.Y[r] + 1) % uint16(c.V)
			targets++
		}
		if r%p.T >= lens[r/p.T] {
			q.X[r] = (q.X[r] + 2) % uint16(c.V)
			pads++
		}
	}
	m, other := New(c, tensor.NewRNG(1)), New(c, tensor.NewRNG(1))
	if a, b := m.LossGradPadded(p), other.LossGradPadded(q); a != b {
		t.Errorf("loss %v, with other targets of weight 0 and other pads %v", a, b)
	}
	if !slices.EqualFunc(grads(m), grads(other), slices.Equal) {
		t.Error("the gradient differs with other targets of weight 0 and other pads")
	}
	if targets != 6 || pads != 3 {
		t.Errorf("%d targets of weight 0 and %d pads moved, want 6 and 3", targets, pads)
	}
}

// TestPaddedGradCheck: derivation 11 of tasks/07-gpt.md through
// LossGradPadded (D9 of tasks/12-finetune.md): windows of 4, 2 and 3 rows
// padded to t = 4 < T = 5, with rows of weight 0, at L = 1 and 2, tied and
// untied, with dropout, with RoPE, whose positions start again in every
// window, and grown by three rows (Grow), as a fine-tune's model is.
//
// Its errors are up to 9 times TestGradCheck's at the same shapes, up to
// 1.2·10⁻³ at L = 2: the loss is the mean of 6 rows of weight 1, not of 15, so
// each row's curvature weighs 2.5 times more, on another text. They fall 4
// times with each halving of h from 10⁻³ to 2.5·10⁻⁴, as truncation does and
// a wrong gradient does not, to 1.2·10⁻⁴ at 1.25·10⁻⁴, where rounding
// takes over (step 5 of tasks/12-finetune.md).
func TestPaddedGradCheck(t *testing.T) {
	grown := New(small(2), tensor.NewRNG(1))
	grown.Grow(3)
	for _, m := range []*Model{
		New(small(1), tensor.NewRNG(1)),
		New(small(2), tensor.NewRNG(1)),
		New(untied(small(2)), tensor.NewRNG(1)),
		New(dropped(small(2)), tensor.NewRNG(1)),
		New(rope(small(2)), tensor.NewRNG(1)),
		grown,
	} {
		p, _ := conversations(2, m.Config, 4, uint16(m.Config.V-1), []int{4, 2, 3})
		checkGradsOf(t, m, func() { m.LossGradPadded(p) }, func() float64 { return paddedLossOf(m, p) })
	}
}

// TestPaddedPanics: every input that does not fit the model panics in both
// methods before any pass: no gradient is added, and no pass is kept for a
// Backward.
func TestPaddedPanics(t *testing.T) {
	c := small(1)
	good, _ := conversations(2, c, 4, 0, []int{4, 2})
	with := func(f func(p *Padded)) Padded {
		p := Padded{X: slices.Clone(good.X), Y: slices.Clone(good.Y), T: good.T, W: slices.Clone(good.W)}
		f(&p)
		return p
	}
	for _, tt := range []struct {
		name, want string // want: the start of the panic's message
		p          Padded
	}{
		{"T = 0", "gpt: Padded: 8 inputs in windows of T = 0", with(func(p *Padded) { p.T = 0 })},
		{"T past Config.T", "gpt: Padded: 6 inputs in windows of T = 6", Padded{X: make([]uint16, 6), Y: make([]uint16, 6), T: 6, W: make([]float32, 6)}},
		{"no window", "gpt: Padded: 0 inputs", Padded{T: 4}},
		{"a window cut short", "gpt: Padded: 7 inputs", with(func(p *Padded) { p.X, p.Y, p.W = p.X[:7], p.Y[:7], p.W[:7] })},
		{"a target too few", "gpt: Padded: 8 inputs, 7 targets", with(func(p *Padded) { p.Y = p.Y[:7] })},
		{"a weight too many", "gpt: Padded: 8 inputs, 8 targets and 9 weights", with(func(p *Padded) { p.W = append(p.W, 1) })},
		{"an input of V", "gpt: Padded: row 3 has the input 7", with(func(p *Padded) { p.X[3] = uint16(c.V) })},
		{"a target of V", "gpt: Padded: row 6 has the input 0 and the target 7", with(func(p *Padded) { p.Y[6] = uint16(c.V) })},
		{"a weight of NaN", "gpt: Padded: row 2 has the weight NaN", with(func(p *Padded) { p.W[2] = float32(math.NaN()) })},
		{"a weight of −1", "gpt: Padded: row 0 has the weight -1", with(func(p *Padded) { p.W[0] = -1 })},
		{"a weight of +Inf", "gpt: Padded: row 5 has the weight +Inf", with(func(p *Padded) { p.W[5] = float32(math.Inf(1)) })},
		{"no weight", "gpt: Padded: the weights sum to 0", with(func(p *Padded) { clear(p.W) })},
	} {
		m := New(c, tensor.NewRNG(1))
		testutil.MustPanicWith(t, "LossGradPadded, "+tt.name, tt.want, func() { m.LossGradPadded(tt.p) })
		testutil.MustPanicWith(t, "LossPadded, "+tt.name, tt.want, func() { m.LossPadded(tt.p) })
		if hasGrad(m) || m.y != nil {
			t.Errorf("%s: a pass ran before the panic", tt.name)
		}
	}
	m := New(c, tensor.NewRNG(1)) // the batch that every case above breaks passes
	m.LossGradPadded(good)
	m.LossPadded(good)
}
