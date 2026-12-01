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

// filled returns a Param of n numbers, all w, whose gradients are all g.
func filled(n int, w, g float32) *nn.Param {
	p := nn.NewParam(tensor.New(n))
	for i := range n {
		p.W.Data[i], p.Grad.Data[i] = w, g
	}
	return p
}

// isBF16 reports whether every number of xs is a bf16 number: its low 16
// bits are 0.
func isBF16(xs []float32) bool {
	for _, x := range xs {
		if math.Float32bits(x)&0xFFFF != 0 {
			return false
		}
	}
	return true
}

// neighbor returns the bf16 number next to the bf16 number w in the direction
// of x ≠ w, in float64: its bits one step of the high half away from 0 if x
// lies farther from 0 than w on w's side, and one step toward 0 otherwise,
// across 0 to the least subnormal of the other sign. It reads no rounding, so
// it can check one.
func neighbor(w, x float32) float64 {
	b := math.Float32bits(w)
	switch {
	case w == 0 && x > 0:
		b = 0x00010000
	case w == 0:
		b = 0x80010000
	case (x > w) == (w > 0): // away from 0
		b += 0x10000
	default:
		b -= 0x10000
	}
	return float64(math.Float32frombits(b))
}

// lostByDerivation7 reports whether rounding w1, Adam's float32 result, to
// nearest takes it back to the bf16 number w0 that it started from: when it
// lies within half the gap from w0 to w0's neighbor on its side, or exactly
// at half the gap with w0 even, whose last bit of fraction is 0 (derivation 7
// of tasks/11-modern.md). At a power of two the gap toward 0 is half the gap
// away from it, which the neighbor gives.
func lostByDerivation7(w0, w1 float32) bool {
	if w1 == w0 {
		return true
	}
	gap := math.Abs(neighbor(w0, w1) - float64(w0))
	d := math.Abs(float64(w1) - float64(w0))
	even := math.Float32bits(w0)>>16&1 == 0
	return d < gap/2 || d == gap/2 && even
}

// TestBF16Nearest (derivation 7 of tasks/11-modern.md): NewBF16 rounds every
// weight to nearest at once, and a step rounds each of Adam's results to
// nearest. An update is lost exactly where derivation 7 says, by the gaps to
// the neighbors computed here from the bits, without a rounding: the step's
// weights are w₀ where lostByDerivation7 holds, and RoundBF16 of AdamW's
// result elsewhere, the result of an AdamW without the wrapper on the same
// numbers. Lost counts them, of the numbers that AdamW moved: not those of a
// parameter beside them that it does not move, of gradient 0 and no decay.
// Called again, it reads 0 and 0.
//
// The weights are bf16 numbers of both signs over binades 2⁻⁶ to 2¹, the
// powers of two among them, with gradients ±1 and AdamW at η = 10⁻³ and
// λ = 0.1. The first step of Adam moves a number by about η, so the updates
// are lost from the binade where half a gap passes 10⁻³, 2⁻¹ and up, and
// kept below it: both happen hundreds of times.
//
// Exact ties, which those weights almost never give, are checked apart.
// AdamW's first step at λ = 0 and g = ±1 takes w₀ to w₀ − η·g/(1 + ε) in
// float64, which float32 rounds to w₀ ∓ η: at η = 2⁻⁸, half the gap of 2⁻⁷
// over [1, 2), each w₁ lies halfway between w₀ and its neighbor, and goes to
// the even one of the two: back to w₀ if w₀ is even, lost, and on to the
// neighbor if it is odd.
func TestBF16Nearest(t *testing.T) {
	const lr, lambda = 1e-3, 0.1
	rng := tensor.NewRNG(1)
	var ws, gs []float32
	for e := -6; e <= 1; e++ {
		for k := range 64 {
			w := float32(math.Ldexp(1+float64(k)/64, e)) // a bf16 number: 6 bits of fraction
			if k > 0 {
				w = tensor.RoundBF16(w * float32(1+rng.Float64()/64))
			}
			for _, sign := range []float32{1, -1} {
				ws, gs = append(ws, sign*w), append(gs, float32(2*rng.IntN(2)-1))
			}
		}
	}
	n := len(ws)
	p := nn.NewParam(tensor.FromSlice(slices.Clone(ws), 2, n/2))
	copy(p.Grad.Data, gs)
	ref := clones([]*nn.Param{p})
	copy(ref[0].Grad.Data, gs)
	plain := NewAdamW(ref, AdamBeta1, 0.95, lambda)
	still := filled(16, 0.5, 0) // a vector, not decayed, of gradient 0: AdamW moves none of it
	o := NewBF16(NewAdamW([]*nn.Param{p, still}, AdamBeta1, 0.95, lambda), false, 1)
	if !testutil.SameBits(p.W.Data, ws) {
		t.Fatal("NewBF16 changed weights that were bf16 numbers")
	}
	o.Step(lr)
	plain.Step(lr)

	var wantLost int
	for i, w1 := range ref[0].W.Data {
		want := tensor.RoundBF16(w1)
		if lostByDerivation7(ws[i], w1) {
			want = ws[i]
			wantLost++
		}
		if got := p.W.Data[i]; got != want {
			t.Errorf("w₀ = %v, AdamW's w₁ = %v: the step gives %v, want %v", ws[i], w1, got, want)
		}
	}
	lost, moved := o.Lost()
	t.Logf("%d of %d updates lost", lost, moved)
	if lost != wantLost || moved != n {
		t.Errorf("Lost() = %d, %d, want %d, %d: the numbers that AdamW moved", lost, moved, wantLost, n)
	}
	if !slices.Equal(still.W.Data, filled(16, 0.5, 0).W.Data) {
		t.Errorf("numbers that AdamW does not move became %v", still.W.Data)
	}
	if !(lost > 100 && n-lost > 100) {
		t.Errorf("%d of %d updates lost, want both outcomes", lost, n)
	}
	if lost, moved := o.Lost(); lost != 0 || moved != 0 {
		t.Errorf("Lost() again = %d, %d, want 0, 0", lost, moved)
	}

	q := nn.NewParam(tensor.Randn(rng, 3, 5))
	w := slices.Clone(q.W.Data)
	NewBF16(NewAdamW([]*nn.Param{q}, AdamBeta1, 0.95, lambda), true, 1)
	for i, x := range w {
		if q.W.Data[i] != tensor.RoundBF16(x) {
			t.Errorf("NewBF16 of a stochastic rounding: weight %v becomes %v, want %v to nearest", x, q.W.Data[i], tensor.RoundBF16(x))
		}
	}

	var tied []float32 // 1 + k·2⁻⁷: even at even k
	for k := 1; k <= 8; k++ {
		tied = append(tied, 1+float32(k)/128)
	}
	for _, g := range []float32{1, -1} {
		ps := make([]*nn.Param, 2) // AdamW's alone, and through BF16
		for i := range ps {
			ps[i] = nn.NewParam(tensor.FromSlice(slices.Clone(tied), len(tied)))
			for j := range ps[i].Grad.Data {
				ps[i].Grad.Data[j] = g
			}
		}
		NewAdamW(ps[:1], AdamBeta1, 0.95, 0).Step(1.0 / 256)
		NewBF16(NewAdamW(ps[1:], AdamBeta1, 0.95, 0), false, 1).Step(1.0 / 256)
		for i, w0 := range tied {
			want := w0
			if math.Float32bits(w0)>>16&1 == 1 {
				want = w0 - g/128
			}
			if w1, got := ps[0].W.Data[i], ps[1].W.Data[i]; w1 != w0-g/256 || got != want {
				t.Errorf("g = %v, w₀ = %v: AdamW's w₁ %v, want the tie %v; the step gives %v, want the even %v", g, w0, w1, w0-g/256, got, want)
			}
		}
	}
}

// TestBF16Bits: the stochastic rounding's bits (D12 of tasks/11-modern.md).
//   - roundBits(base, i) is the high 16 bits of SplitMix64's output i + 1
//     from the state base: from 0, those of the reference implementation's
//     first four, 0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4, 0x06C45D188009454F
//     and 0xF88BB8A8724C81EC (Steele et al. 2014).
//   - Each (seed, step, parameter) of a grid of 3 × 4 × 4 starts a stream of
//     its own: each of the three reaches the bits.
func TestBF16Bits(t *testing.T) {
	for i, want := range []uint16{0xE220, 0x6E78, 0x06C4, 0xF88B} {
		if got := roundBits(0, i); got != want {
			t.Errorf("roundBits(0, %d) = %#04x, want SplitMix64's %#04x", i, got, want)
		}
	}
	seen := map[uint64]bool{}
	for seed := range uint64(3) {
		for step := uint64(1); step <= 4; step++ {
			for k := range 4 {
				if b := stream(seed, step, k); seen[b] {
					t.Errorf("stream(%d, %d, %d) = %#x, another's", seed, step, k, b)
				} else {
					seen[b] = true
				}
			}
		}
	}
}

// TestBF16Stochastic (derivation 7): stochastic rounding keeps in expectation
// the updates that rounding to nearest loses. Each of two parameters of 2¹⁶
// numbers holds one weight, 1 or −1.5, whose gradient moves it away from 0 by
// u = η·|g|/(|g| + ε) ≈ η a step, 0.3 of the gap of 2⁻⁷ above it, at λ = 0. So
// every number of a parameter has the same w₁, whose low half is f·2¹⁶.
//   - After the first step, exactly the numbers whose 16 random bits r carry,
//     low + r ≥ 2¹⁶, are the upper neighbor and the rest are w₀, counted over
//     the bits of the stochastic rounding (roundBits); Lost counts the rest
//     as lost. Their count lies within 4.5σ of the binomial's mean 2¹⁶·f.
//   - After 8 steps the mean of a parameter has moved by 8u, within 4.5
//     standard errors, √(8/(4·2¹⁶)) gaps, where to nearest every update is
//     lost and nothing has moved.
func TestBF16Stochastic(t *testing.T) {
	const n, steps = 1 << 16, 8
	gap := math.Ldexp(1, -7)
	lr := float32(0.3 * gap)
	start, grads := []float32{1, -1.5}, []float32{-1, 1}
	for _, sr := range []bool{true, false} {
		params := []*nn.Param{filled(n, start[0], grads[0]), filled(n, start[1], grads[1])}
		o := NewBF16(NewAdamW(params, AdamBeta1, 0.95, 0), sr, 7)
		for step := 1; step <= steps; step++ {
			o.Step(lr)
			if step > 1 || !sr {
				continue
			}
			lost, moved := o.Lost()
			var wantLost int
			for k, p := range params {
				one := filled(1, start[k], grads[k]) // AdamW's w₁ of every number
				NewAdamW([]*nn.Param{one}, AdamBeta1, 0.95, 0).Step(lr)
				w0, low := start[k], int(math.Float32bits(one.W.Data[0])&0xFFFF)
				base := stream(7, 1, k)
				up, carried := 0, 0
				for i, w := range p.W.Data {
					if w != w0 {
						up++
					}
					if low+int(roundBits(base, i)) >= 1<<16 {
						carried++
					}
				}
				mean, sd := float64(n*low)/(1<<16), math.Sqrt(n*float64(low)/(1<<16)*(1-float64(low)/(1<<16)))
				t.Logf("w₀ = %v: %d of %d rounded up, the binomial's mean %.1f ± %.1f", w0, up, n, mean, sd)
				if up != carried {
					t.Errorf("w₀ = %v: %d rounded up, want the %d whose bits carry", w0, up, carried)
				}
				if !(math.Abs(float64(up)-mean) <= 4.5*sd) {
					t.Errorf("w₀ = %v: %d rounded up, want within 4.5σ of %.1f", w0, up, mean)
				}
				wantLost += n - up
			}
			if lost != wantLost || moved != 2*n {
				t.Errorf("Lost() = %d, %d, want %d, %d", lost, moved, wantLost, 2*n)
			}
		}
		for k, p := range params {
			w0 := float64(start[k])
			var sum float64
			for _, w := range p.W.Data {
				sum += float64(w)
			}
			moved := math.Abs(sum/n - w0)
			want, se := 0.0, gap*math.Sqrt(steps/(4.0*n))
			if sr {
				want = steps * float64(lr)
			}
			t.Logf("stochastic %t, w₀ = %v: the mean moved by %.6g after %d steps of %.6g, standard error %.2g", sr, w0, moved, steps, lr, se)
			if !(math.Abs(moved-want) <= 4.5*se) {
				t.Errorf("stochastic %t, w₀ = %v: the mean moved by %v, want %v within %v", sr, w0, moved, want, 4.5*se)
			}
		}
	}
}

// TestBF16State: a BF16's state is its Adam's (MarshalBinary), and a run
// resumed from it rounds as the unbroken run does. Six steps straight, and
// three steps, the state, a new Adam and BF16 over the weights then, the state
// read back and three steps more, with the same gradients, give the same
// bits, to nearest and stochastically, and the same step count. Every weight
// is a bf16 number after every step, and the moments are not.
func TestBF16State(t *testing.T) {
	const lr = 0.01
	for _, sr := range []bool{false, true} {
		rng := tensor.NewRNG(2)
		grads := make([][]float32, 6)
		for s := range grads {
			grads[s] = tensor.Randn(rng, 4*5+5).Data
		}
		newParams := func(ws [][]float32) []*nn.Param {
			return []*nn.Param{nn.NewParam(tensor.FromSlice(slices.Clone(ws[0]), 4, 5)), nn.NewParam(tensor.FromSlice(slices.Clone(ws[1]), 5))}
		}
		step := func(o *BF16, ps []*nn.Param, s int) {
			copy(ps[0].Grad.Data, grads[s][:20])
			copy(ps[1].Grad.Data, grads[s][20:])
			o.Step(lr)
			for _, p := range ps {
				if !isBF16(p.W.Data) {
					t.Errorf("stochastic %t, step %d: a weight is not a bf16 number", sr, s+1)
				}
			}
		}
		start := [][]float32{tensor.Randn(rng, 20).Data, tensor.Randn(rng, 5).Data}

		straight := newParams(start)
		a := NewAdamW(straight, AdamBeta1, 0.95, 0.1)
		so := NewBF16(a, sr, 3)
		for s := range 6 {
			step(so, straight, s)
		}

		first := newParams(start)
		fo := NewBF16(NewAdamW(first, AdamBeta1, 0.95, 0.1), sr, 3)
		for s := range 3 {
			step(fo, first, s)
		}
		state, err := fo.MarshalBinary()
		if want, _ := fo.adam.MarshalBinary(); err != nil || !slices.Equal(state, want) {
			t.Fatalf("stochastic %t: MarshalBinary is not the Adam's (%v)", sr, err)
		}
		resumed := newParams([][]float32{first[0].W.Data, first[1].W.Data})
		ra := NewAdamW(resumed, AdamBeta1, 0.95, 0.1)
		ro := NewBF16(ra, sr, 3)
		if err := ro.UnmarshalBinary(state); err != nil {
			t.Fatal(err)
		}
		for s := 3; s < 6; s++ {
			step(ro, resumed, s)
		}
		for i := range straight {
			if !testutil.SameBits(resumed[i].W.Data, straight[i].W.Data) {
				t.Errorf("stochastic %t: parameter %d resumed is %v, straight %v", sr, i, resumed[i].W.Data, straight[i].W.Data)
			}
		}
		if ra.Steps() != 6 || a.Steps() != 6 {
			t.Errorf("stochastic %t: steps %d resumed and %d straight, want 6", sr, ra.Steps(), a.Steps())
		}
		if isBF16(a.m[0]) || isBF16(a.v[0]) {
			t.Errorf("stochastic %t: the moments are bf16 numbers", sr)
		}
		if err := ro.UnmarshalBinary(state[1:]); err == nil {
			t.Errorf("stochastic %t: UnmarshalBinary of a cut state returns no error", sr)
		}
	}
}

// TestBF16Parallel: a step of a parameter past tensor.ParallelWork rounds, and
// counts, to the same bits and numbers on 1 to 8 cores (testutil.SameAtWorkers),
// to nearest and stochastically. Another seed rounds otherwise.
func TestBF16Parallel(t *testing.T) {
	run := func(sr bool, seed uint64) []float64 {
		rng := tensor.NewRNG(4)
		p := param(rng, 300, 300)
		o := NewBF16(NewAdamW([]*nn.Param{p}, AdamBeta1, 0.95, 0.1), sr, seed)
		o.Step(0.01)
		lost, moved := o.Lost()
		return append(testutil.Float64s(p.W), float64(lost), float64(moved))
	}
	for _, sr := range []bool{false, true} {
		t.Run(fmt.Sprintf("stochastic %t", sr), func(t *testing.T) {
			testutil.SameAtWorkers(t, func() []float64 { return run(sr, 5) })
		})
	}
	if slices.Equal(run(true, 5), run(true, 6)) {
		t.Error("two seeds round alike")
	}
}
