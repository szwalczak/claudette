package mlp

import (
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"

	"llm/internal/dataset"
	"llm/internal/nn"
	"llm/internal/tensor"
	"llm/internal/testutil"
)

// paramNames names the parameters in the order of Params.
var paramNames = []string{"C", "W₁", "b₁", "W₂", "b₂"}

// acts are the two activations of Config.
var acts = []string{"tanh", "gelu"}

// small returns the configuration of the gradient check (step 6 of the plan,
// and the planning simulation's): V = 7, n = 3, d = 4, H = 6.
func small(act string) Config {
	return Config{V: 7, Context: 3, Emb: 4, Hidden: 6, Act: act}
}

// mainModel returns the configuration of the main model (n = 8, d = 16, H = 256)
// over v ids.
func mainModel(v int, act string) Config {
	return Config{V: v, Context: 8, Emb: 16, Hidden: 256, Act: act}
}

// randomText returns l ids drawn uniformly from [0, v) with rng.
func randomText(rng *tensor.RNG, l, v int) []int {
	ids := make([]int, l)
	for i := range ids {
		ids[i] = int(rng.Float64() * float64(v))
	}
	return ids
}

// randomPositions returns b positions drawn uniformly from [lo, hi) with rng,
// with replacement, as a training batch is drawn (D7).
func randomPositions(rng *tensor.RNG, b, lo, hi int) []int {
	pos := make([]int, b)
	for k := range pos {
		pos[k] = lo + int(rng.Float64()*float64(hi-lo))
	}
	return pos
}

// randomize gives W₂ numbers from N(0, 0.5²) and both biases numbers from
// N(0, 0.3²), drawn with rng, as the planning simulation did: at D5's
// initialization W₂ = 0, so only W₂ and b₂ have a gradient, and a gradient
// check of the other three would compare zeros.
func randomize(m *Model, rng *tensor.RNG) {
	copy(m.Out.W.W.Data, tensor.Randn(rng, m.Config.Hidden, m.Config.V).Scale(0.5).Data)
	copy(m.Hidden.B.W.Data, tensor.Randn(rng, m.Config.Hidden).Scale(0.3).Data)
	copy(m.Out.B.W.Data, tensor.Randn(rng, m.Config.V).Scale(0.3).Data)
}

// span returns the positions lo, lo+1, …, hi−1.
func span(lo, hi int) []int {
	pos := make([]int, 0, hi-lo)
	for t := lo; t < hi; t++ {
		pos = append(pos, t)
	}
	return pos
}

// gradients returns a copy of the gradient of every parameter, in the order of
// Params.
func gradients(m *Model) [][]float32 {
	var g [][]float32
	for _, p := range m.Params() {
		g = append(g, slices.Clone(p.Grad.Data))
	}
	return g
}

// newSmall returns a small model through act, randomized, with a text of 20
// ids and a batch of B = 5 positions in it, all from seed.
func newSmall(seed uint64, act string) (m *Model, ids, pos []int) {
	rng := tensor.NewRNG(seed)
	m = New(small(act), rng)
	randomize(m, rng)
	ids = randomText(rng, 20, m.Config.V)
	return m, ids, randomPositions(rng, 5, m.Config.Context, len(ids))
}

// TestNumParams (derivation 1): NumParams is V·d + n·d·H + H + H·V + V, the
// sum of the sizes of the five parameters, whose shapes are C: V×d, W₁: nd×H,
// b₁: H, W₂: H×V and b₂: V. The counts are those of the plan: the main model
// of each corpus, n = 1 and n = MaxContext = 16, and the model of step 10.
func TestNumParams(t *testing.T) {
	tests := []struct {
		cfg  Config
		want int
	}{
		{small("tanh"), 155},
		{mainModel(65, "tanh"), 50769},
		{mainModel(87, "gelu"), 56775},
		{Config{V: 65, Context: 1, Emb: 16, Hidden: 256, Act: "tanh"}, 22097},
		{Config{V: 65, Context: MaxContext, Emb: 16, Hidden: 256, Act: "tanh"}, 83537},
		{Config{V: 65, Context: 8, Emb: 24, Hidden: 512, Act: "tanh"}, 133721},
	}
	for _, tt := range tests {
		c := tt.cfg
		m := New(c, tensor.NewRNG(1))
		if got := m.NumParams(); got != tt.want {
			t.Errorf("%+v: NumParams = %d, want %d", c, got, tt.want)
		}
		shapes := [][]int{{c.V, c.Emb}, {c.Context * c.Emb, c.Hidden}, {c.Hidden}, {c.Hidden, c.V}, {c.V}}
		var sum int
		for i, p := range m.Params() {
			if !slices.Equal(p.W.Shape, shapes[i]) {
				t.Errorf("%+v: %s has shape %v, want %v", c, paramNames[i], p.W.Shape, shapes[i])
			}
			sum += p.W.Size()
		}
		if sum != tt.want {
			t.Errorf("%+v: the parameters hold %d numbers, want %d", c, sum, tt.want)
		}
	}
}

// TestNewInitialization (D5): C is the first V·d numbers of tensor.Randn from
// the seed, W₁ the next n·d·H scaled by 1/√(n·d), bit for bit, and b₁, W₂ and
// b₂ are 0. Every Grad starts at 0.
func TestNewInitialization(t *testing.T) {
	for _, act := range acts {
		c := small(act)
		m := New(c, tensor.NewRNG(3))
		rng := tensor.NewRNG(3)
		emb := tensor.Randn(rng, c.V, c.Emb)
		w1 := tensor.Randn(rng, c.Context*c.Emb, c.Hidden).Scale(float32(1 / math.Sqrt(float64(c.Context*c.Emb))))
		if !slices.Equal(m.Emb.Table.W.Data, emb.Data) || !slices.Equal(m.Hidden.W.W.Data, w1.Data) {
			t.Errorf("%s: C and W₁ are not the first draws of the seed, C first, W₁ scaled by 1/√(nd)", act)
		}
		for i, p := range m.Params() {
			if i >= 2 && !testutil.IsZero(p.W.Data) {
				t.Errorf("%s: %s = %v, want 0", act, paramNames[i], p.W.Data)
			}
			if !testutil.IsZero(p.Grad.Data) {
				t.Errorf("%s: the gradient of %s starts at %v, want 0", act, paramNames[i], p.Grad.Data)
			}
		}
	}
}

// TestForwardIsDerivation1: the logits of Forward are derivation 1, computed
// here in float64 straight from the parameters: e is the rows of C of the ids
// ids[t−n : t] side by side, a = e·W₁ + b₁, h = tanh(a) or GELU's tanh form
// ½·a·(1 + tanh(√(2/π)·(a + 0.044715·a³))), and z = h·W₂ + b₂. They agree to the
// float32 rounding of the layers. The gradient check cannot see this: a
// Forward with the wrong activation or the wrong context has a Backward that
// matches it.
func TestForwardIsDerivation1(t *testing.T) {
	gelu := func(a float64) float64 {
		return 0.5 * a * (1 + math.Tanh(math.Sqrt(2/math.Pi)*(a+0.044715*a*a*a)))
	}
	for _, act := range []struct {
		name string
		f    func(float64) float64
	}{{"tanh", math.Tanh}, {"gelu", gelu}} {
		m, ids, pos := newSmall(3, act.name)
		c := m.Config
		w := func(p *nn.Param, i int) float64 { return float64(p.W.Data[i]) }
		z := m.Forward(ids, pos)
		var worst float64
		for k, t0 := range pos {
			var e []float64
			for _, id := range ids[t0-c.Context : t0] {
				for j := range c.Emb {
					e = append(e, w(m.Emb.Table, id*c.Emb+j))
				}
			}
			h := make([]float64, c.Hidden)
			for u := range h {
				a := w(m.Hidden.B, u)
				for i, x := range e {
					a += x * w(m.Hidden.W, i*c.Hidden+u)
				}
				h[u] = act.f(a)
			}
			for v := range c.V {
				want := w(m.Out.B, v)
				for u, x := range h {
					want += x * w(m.Out.W, u*c.V+v)
				}
				worst = max(worst, math.Abs(float64(z.At(k, v))-want))
			}
		}
		t.Logf("%s: largest difference %.1e", act.name, worst)
		if !(worst <= 1e-6) {
			t.Errorf("%s: the logits differ from derivation 1 by up to %v, want ≤ 10⁻⁶", act.name, worst)
		}
	}
}

// TestFirstStep (D5, derivation 5): at initialization every logit is 0, so the
// first loss is ln V, up to the float64 sum of B equal terms. dH = dZ·W₂ᵀ = 0,
// so only W₂ and b₂ get a gradient, and b₂'s is the column sum of
// dZ = (P − Y)/B: 1/V minus the share of the batch whose target is j, up to
// float32 rounding.
func TestFirstStep(t *testing.T) {
	for _, act := range acts {
		rng := tensor.NewRNG(4)
		m := New(small(act), rng)
		ids := randomText(rng, 30, m.Config.V)
		pos := randomPositions(rng, 8, m.Config.Context, len(ids))
		if got, want := m.LossGrad(ids, pos), math.Log(float64(m.Config.V)); !(math.Abs(got-want) <= 1e-15) {
			t.Errorf("%s: first loss %v, want ln %d = %v", act, got, m.Config.V, want)
		}
		for i, p := range m.Params() {
			if zero := testutil.IsZero(p.Grad.Data); zero != (i < 3) {
				t.Errorf("%s: the gradient of %s is zero: %v, want %v", act, paramNames[i], zero, i < 3)
			}
		}
		share := make([]float64, m.Config.V)
		for _, i := range pos {
			share[ids[i]] += 1 / float64(len(pos))
		}
		for j, g := range m.Out.B.Grad.Data {
			if want := 1/float64(m.Config.V) - share[j]; !(math.Abs(float64(g)-want) <= 0x1p-23) {
				t.Errorf("%s: the gradient of b₂[%d] is %v, want 1/V − %v = %v", act, j, g, share[j], want)
			}
		}
	}
}

// TestModelGradCheck (D8): every parameter of the small model (V = 7, n = 3,
// d = 4, H = 6) on a batch of B = 5 against the central difference of Loss,
// with step 5's step and tolerance (testutil.GradStep32, GradTol32). The model
// is randomized, so that no gradient is zero.
func TestModelGradCheck(t *testing.T) {
	for _, act := range acts {
		m, ids, pos := newSmall(1, act)
		m.LossGrad(ids, pos)
		f := func() float64 { return m.Loss(ids, pos) }
		for i, p := range m.Params() {
			if testutil.IsZero(p.Grad.Data) {
				t.Errorf("%s: the gradient of %s is zero, so the check proves nothing", act, paramNames[i])
			}
			err := testutil.GradCheck(f, p.W.Data, p.Grad.Data, testutil.GradStep32)
			t.Logf("%s, %s: largest error %.1e", act, paramNames[i], err)
			if !(err <= testutil.GradTol32) {
				t.Errorf("%s, %s: gradient check error %v, want ≤ %v", act, paramNames[i], err, testutil.GradTol32)
			}
		}
	}
}

// TestModelGradCheckCatchesBugs: wiring bugs of Backward fail the check by
// far more than its tolerance: the activation's Backward left out (dA = dH),
// and the scatter-add into C left out.
func TestModelGradCheckCatchesBugs(t *testing.T) {
	bugs := []struct {
		name     string
		backward func(m *Model, dz *tensor.Tensor)
	}{
		{"no activation backward", func(m *Model, dz *tensor.Tensor) {
			m.Emb.Backward(m.Hidden.Backward(m.Out.Backward(dz)))
		}},
		{"no embedding backward", func(m *Model, dz *tensor.Tensor) {
			m.Hidden.Backward(m.act.Backward(m.Out.Backward(dz)))
		}},
	}
	for _, act := range acts {
		for _, bug := range bugs {
			m, ids, pos := newSmall(1, act)
			z := m.Forward(ids, pos)
			dz := tensor.New(z.Shape...)
			nn.SoftmaxCrossEntropy(z, targets(ids, pos), nil, dz)
			bug.backward(m, dz)
			f := func() float64 { return m.Loss(ids, pos) }
			var err float64
			for _, p := range m.Params() {
				err = max(err, testutil.GradCheck(f, p.W.Data, p.Grad.Data, testutil.GradStep32))
			}
			t.Logf("%s, %s: largest error %.2f", act, bug.name, err)
			if !(err > 100*testutil.GradTol32) {
				t.Errorf("%s, %s: largest error %v, want above 100 × %v", act, bug.name, err, testutil.GradTol32)
			}
		}
	}
}

// TestBatchIsMeanOfExamples: the loss of a batch is the mean of the losses of
// its examples, and its gradient the mean of theirs. The gradients of the
// examples are added up by LossGrad itself, one example at a time without
// ZeroGrad (D3), and divided by B; they agree up to float32 rounding.
func TestBatchIsMeanOfExamples(t *testing.T) {
	for _, act := range acts {
		m, ids, pos := newSmall(2, act)
		batch := m.LossGrad(ids, pos)
		want := gradients(m)

		m.ZeroGrad()
		var mean float64
		for k := range pos {
			mean += m.LossGrad(ids, pos[k:k+1]) / float64(len(pos))
		}
		if !(math.Abs(batch-mean) <= 1e-14) {
			t.Errorf("%s: batch loss %v, mean of the examples' %v", act, batch, mean)
		}
		for i, p := range m.Params() {
			for j, g := range p.Grad.Data {
				if got := float64(g) / float64(len(pos)); !(math.Abs(got-float64(want[i][j])) <= 1e-6) {
					t.Errorf("%s: %s[%d]: the examples' gradients sum to %v·B, the batch's is %v", act, paramNames[i], j, got, want[i][j])
				}
			}
		}
	}
}

// TestLossInBatches: Loss runs 9,997 positions in three batches (4,096, 4,096
// and 1,805) and gives the loss of one batch of all of them, up to the
// float64 rounding of the combination: a row's logits do not depend on the
// other rows of its batch, since MatMul adds the terms of every product in the
// same order (phase 1, derivation 6). Loss leaves every Grad as it is.
func TestLossInBatches(t *testing.T) {
	rng := tensor.NewRNG(5)
	m := New(small("tanh"), rng)
	randomize(m, rng)
	ids := randomText(rng, 10000, m.Config.V)
	pos := span(m.Config.Context, len(ids))
	one := m.LossGrad(ids, pos)
	grads := gradients(m)
	if got := m.Loss(ids, pos); !(math.Abs(got-one) <= 1e-12) {
		t.Errorf("Loss in batches %v, one batch %v", got, one)
	}
	for i, p := range m.Params() {
		if !slices.Equal(p.Grad.Data, grads[i]) {
			t.Errorf("Loss changed the gradient of %s", paramNames[i])
		}
	}
}

// TestContextAcrossSplits (D1): the context of a position is the n ids before
// it in the whole text, whatever split they are in. For every val position
// whose context reaches into a chunk of another split, the logits equal those
// of its context alone, a text of n ids whose next position is t = n: a copy,
// since a slice of ids could still be read past its end, up to its capacity.
// Which split a position is in is read before From(MaxContext), which drops
// the first 16 positions from every split.
func TestContextAcrossSplits(t *testing.T) {
	rng := tensor.NewRNG(6)
	m := New(small("gelu"), rng)
	randomize(m, rng)
	ids := randomText(rng, 2000, m.Config.V)
	all := dataset.ChunkSplit(len(ids), 100, 0.2, 0.1, 1)
	split := all.From(MaxContext)
	n := m.Config.Context
	var crossing int
	for _, t0 := range split.Val {
		if _, inVal := slices.BinarySearch(all.Val, t0-n); inVal {
			continue
		}
		crossing++
		got := m.Forward(ids, []int{t0})
		want := m.Forward(slices.Clone(ids[t0-n:t0]), []int{n})
		if !slices.Equal(got.Data, want.Data) {
			t.Errorf("position %d: logits %v, from its context alone %v", t0, got.Data, want.Data)
		}
	}
	if crossing == 0 {
		t.Fatal("no val position has a context in another split")
	}
	t.Logf("%d of %d val positions have a context that reaches into another split", crossing, len(split.Val))
}

// TestOverfitOneBatch is the sanity check of the whole model, which phase 7
// repeats for the GPT: the main model (V = 65, n = 8, d = 16, H = 256, tanh)
// trained by plain SGD on one batch of 32 positions in a random text drives
// its loss from ln 65 = 4.17 under 0.05 within 500 steps. The 32 contexts
// are all different, so a loss near 0 is possible without a corpus.
func TestOverfitOneBatch(t *testing.T) {
	const steps, lr, goal = 500, 0.3, 0.05
	rng := tensor.NewRNG(7)
	m := New(mainModel(65, "tanh"), rng)
	ids := randomText(rng, 40, m.Config.V)
	pos := span(m.Config.Context, len(ids))
	seen := map[string]bool{}
	for _, i := range pos {
		seen[fmt.Sprint(ids[i-m.Config.Context:i])] = true
	}
	if len(seen) != len(pos) {
		t.Fatalf("%d different contexts among %d positions", len(seen), len(pos))
	}
	var loss float64
	for step := range steps {
		m.ZeroGrad()
		loss = m.LossGrad(ids, pos)
		if loss < goal {
			t.Logf("loss %.4f at step %d", loss, step)
			return
		}
		sgd(m, lr)
	}
	t.Errorf("loss %v after %d steps, want below %v", loss, steps, goal)
}

// sgd moves every parameter against its gradient, W ← W − lr·Grad: the plain
// update of TestOverfitOneBatch, written out so that the test checks the
// model's gradients alone; optim.SGD adds L2 (D7).
func sgd(m *Model, lr float32) {
	for _, p := range m.Params() {
		for i, g := range p.Grad.Data {
			p.W.Data[i] -= lr * g
		}
	}
}

// TestBadInputPanics: a bad configuration; a position without a full context
// or without a target, no positions, an id outside [0, V); Backward before any
// Forward or of the wrong shape; Sample after a prompt shorter than the
// context or of n < 0, by its own check (the short prompt would panic later,
// on an index, anyway), and from a model with a logit of NaN or +Inf. Every
// input is checked before anything is added, so the gradients stay 0.
func TestBadInputPanics(t *testing.T) {
	good := small("tanh")
	configs := []struct {
		name   string
		change func(c *Config)
	}{
		{"V = 0", func(c *Config) { c.V = 0 }},
		{"Context = 0", func(c *Config) { c.Context = 0 }},
		{"Context above MaxContext", func(c *Config) { c.Context = MaxContext + 1 }},
		{"Emb = 0", func(c *Config) { c.Emb = 0 }},
		{"Hidden = 0", func(c *Config) { c.Hidden = 0 }},
		{"Act = relu", func(c *Config) { c.Act = "relu" }},
	}
	for _, bad := range configs {
		c := good
		bad.change(&c)
		testutil.MustPanic(t, "New with "+bad.name, func() { New(c, tensor.NewRNG(1)) })
	}

	m := New(good, tensor.NewRNG(1))
	ids := []int{1, 2, 3, 4, 5}
	calls := []struct {
		name string
		call func()
	}{
		{"Backward before Forward", func() { m.Backward(tensor.New(1, good.V)) }},
		{"Forward of a position before n", func() { m.Forward(ids, []int{2}) }},
		{"Forward of a position past the end", func() { m.Forward(ids, []int{6}) }},
		{"Forward of an id outside [0, V)", func() { m.Forward([]int{1, 7, 2, 3}, []int{3}) }},
		{"LossGrad of a position with no target", func() { m.LossGrad(ids, []int{3, 5}) }},
		{"LossGrad of a target outside [0, V)", func() { m.LossGrad([]int{1, 2, 3, 7}, []int{3}) }},
		{"LossGrad of no positions", func() { m.LossGrad(ids, nil) }},
		{"Loss of no positions", func() { m.Loss(ids, nil) }},
		{"Loss of a position with no target", func() { m.Loss(ids, []int{3, 5}) }},
		{"Backward of the wrong shape", func() { m.Forward(ids, []int{3, 4}); m.Backward(tensor.New(3, good.V)) }},
		{"Sample after an id outside [0, V)", func() { m.Sample(tensor.NewRNG(1), []int{1, 7, 2}, 5) }},
	}
	for _, c := range calls {
		testutil.MustPanic(t, c.name, c.call)
	}
	for _, c := range []struct {
		name string
		call func()
	}{
		{"a prompt shorter than the context", func() { m.Sample(tensor.NewRNG(1), []int{1, 2}, 5) }},
		{"n < 0", func() { m.Sample(tensor.NewRNG(1), ids, -1) }},
	} {
		func() {
			defer func() {
				if r := recover(); !strings.HasPrefix(fmt.Sprint(r), "mlp: Sample: ") {
					t.Errorf("Sample of %s: panic %v, want Sample's own", c.name, r)
				}
			}()
			c.call()
		}()
	}
	for i, p := range m.Params() {
		if !testutil.IsZero(p.Grad.Data) {
			t.Errorf("a call that panicked added %v into the gradient of %s", p.Grad.Data, paramNames[i])
		}
	}
	for _, x := range []float32{float32(math.NaN()), float32(math.Inf(1))} {
		diverged := New(good, tensor.NewRNG(1))
		diverged.Out.B.W.Data[2] = x
		testutil.MustPanic(t, fmt.Sprintf("Sample from a model with a logit of %v", x),
			func() { diverged.Sample(tensor.NewRNG(1), ids, 5) })
	}
}

// TestSampleFollowsTheContext: two models built by hand, whose next id is
// certain, show which ids of the context Sample reads. With V = 3, n = 2 and
// d = H = 3, C is the identity, so E is the one-hot vectors of the two ids
// side by side; W₁ = 10 from block q of E into unit j of the id j, so h_j =
// tanh(10) ≈ 1 if x_{t−n+q} = j and 0 otherwise; and W₂ = 50 from unit j to
// the id f(j), so f(j) has the logit 50, every other id 0, and a
// probability below e⁻⁵⁰. "Last + 1" reads the last id (q = 1, f(j) =
// j + 1 mod 3); "two back" reads the first id of the context (q = 0, f(j) =
// j). A prompt longer than the context gives the same sample, and so does
// every seed.
func TestSampleFollowsTheContext(t *testing.T) {
	tests := []struct {
		name   string
		block  int // the q whose id the hidden layer reads
		shift  int // f(j) = j + shift mod 3
		prompt []int
		want   []int
	}{
		{"last + 1", 1, 1, []int{0, 2}, []int{0, 1, 2, 0, 1, 2, 0}},
		{"last + 1, a longer prompt", 1, 1, []int{1, 1, 1, 0, 2}, []int{0, 1, 2, 0, 1, 2, 0}},
		{"two back", 0, 0, []int{0, 2}, []int{0, 2, 0, 2, 0, 2, 0}},
		{"two back, a longer prompt", 0, 0, []int{2, 2, 1, 0}, []int{1, 0, 1, 0, 1, 0, 1}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			m := New(Config{V: 3, Context: 2, Emb: 3, Hidden: 3, Act: "tanh"}, tensor.NewRNG(1))
			clear(m.Emb.Table.W.Data)
			clear(m.Hidden.W.W.Data)
			for j := range 3 {
				m.Emb.Table.W.Data[j*3+j] = 1
				m.Hidden.W.W.Data[(tt.block*3+j)*3+j] = 10
				m.Out.W.W.Data[j*3+(j+tt.shift)%3] = 50
			}
			for seed := range uint64(5) {
				if got := m.Sample(tensor.NewRNG(seed), tt.prompt, len(tt.want)); !slices.Equal(got, tt.want) {
					t.Errorf("seed %d: Sample = %v, want %v", seed, got, tt.want)
				}
			}
		})
	}
}

// TestSampleDraws: at D5's initialization W₂ = 0 and b₂ = 0, so every logit
// is 0 and every probability 1/V, and the k-th id drawn is ⌊u_k·V⌋ for the
// k-th u of the RNG (up to the rounding of 1/V to float32, which moves a
// boundary by about 10⁻⁸). Sample draws one u per id and no more, in order:
// the same seed gives the same sample, the RNG then continues where the n
// draws left it, and n = 0 draws nothing.
func TestSampleDraws(t *testing.T) {
	cfg := small("gelu")
	m := New(cfg, tensor.NewRNG(1))
	prompt := randomText(tensor.NewRNG(2), cfg.Context, cfg.V)
	for _, n := range []int{0, 1, 1000} {
		rng, us := tensor.NewRNG(3), tensor.NewRNG(3)
		got := m.Sample(rng, prompt, n)
		want := make([]int, n)
		for k := range want {
			want[k] = int(us.Float64() * float64(cfg.V))
		}
		if !slices.Equal(got, want) {
			t.Errorf("n = %d: Sample = %v, want ⌊u·V⌋ = %v", n, got, want)
		}
		if rng.Float64() != us.Float64() {
			t.Errorf("n = %d: the RNG has not moved by exactly n draws", n)
		}
	}
}
