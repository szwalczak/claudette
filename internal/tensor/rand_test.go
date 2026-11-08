package tensor

import (
	"math"
	"slices"
	"strings"
	"testing"
)

// draws returns the first n samples of draw from NewRNG(seed).
func draws(seed uint64, n int, draw func(*RNG) float64) []float64 {
	r := NewRNG(seed)
	xs := make([]float64, n)
	for i := range xs {
		xs[i] = draw(r)
	}
	return xs
}

// TestRNGSeed checks, for Normal and for Float64, that a seed fixes the
// sequence, and that different seeds give different ones (an RNG that ignored
// its seed would pass the first check).
func TestRNGSeed(t *testing.T) {
	const n = 100
	seeds := []uint64{0, 1, 2, 1 << 63}
	for _, d := range []struct {
		name string
		draw func(*RNG) float64
	}{
		{"Normal", (*RNG).Normal},
		{"Float64", (*RNG).Float64},
	} {
		seqs := make([][]float64, len(seeds))
		for i, s := range seeds {
			seqs[i] = draws(s, n, d.draw)
			if !slices.Equal(seqs[i], draws(s, n, d.draw)) {
				t.Errorf("%s, seed %d: two runs differ", d.name, s)
			}
			for j := range i {
				if slices.Equal(seqs[i], seqs[j]) {
					t.Errorf("%s: seeds %d and %d give the same sequence", d.name, s, seeds[j])
				}
			}
		}
	}
}

// moment is an estimate of E[f(X)], the average of N terms f(X), which must
// lie within 5 standard errors √(Var f(X) / N) of the exact value
// (derivation 3). The seeds are fixed, so the checks are deterministic.
type moment struct {
	name  string
	sum   float64 // Σ f(X) over N terms
	terms float64 // N
	want  float64 // E[f(X)]
	varF  float64 // Var f(X)
}

// checkMoments runs one subtest per moment and logs how many standard errors
// each estimate lies from the exact value.
func checkMoments(t *testing.T, ms []moment) {
	for _, m := range ms {
		t.Run(m.name, func(t *testing.T) {
			got := m.sum / m.terms
			dev := (got - m.want) / math.Sqrt(m.varF/m.terms) // in standard errors
			t.Logf("got %.5f, want %.5f: %+.2f standard errors", got, m.want, dev)
			if !(math.Abs(dev) <= 5) { // not >, so that a NaN fails
				t.Error("more than 5 standard errors away")
			}
		})
	}
}

// TestNormalMoments compares the moments of 10⁶ samples with those of N(0, 1).
//
// The pair moment E[Z₀Z₁] = 0 is taken within Box–Muller pairs. It catches a
// broken cached sample: if Z₁ repeated Z₀, every other moment would still pass.
func TestNormalMoments(t *testing.T) {
	const n = 1_000_000
	r := NewRNG(1)
	var sum1, sum2, sum4, sumPair float64
	for range n / 2 {
		z0, z1 := r.Normal(), r.Normal() // one Box–Muller pair
		sumPair += z0 * z1
		for _, z := range [...]float64{z0, z1} {
			sum1 += z
			sum2 += z * z
			sum4 += z * z * z * z
		}
	}
	checkMoments(t, []moment{
		{"mean E[z]", sum1, n, 0, 1},
		{"variance E[z²]", sum2, n, 1, 2},      // E[z⁴] − 1
		{"4th moment E[z⁴]", sum4, n, 3, 96},   // E[z⁸] − E[z⁴]² = 105 − 9
		{"pair E[z₀z₁]", sumPair, n / 2, 0, 1}, // E[z₀²]·E[z₁²]
	})
}

// TestFloat64Moments compares the mean and variance of 10⁶ samples with those
// of U(0, 1), and checks that every sample lies in [0, 1). With c = u − ½,
// Var u = E[c²] = 1/12 and Var c² = E[c⁴] − (1/12)² = 1/80 − 1/144 = 1/180,
// so 5 standard errors are 1.4·10⁻³ and 3.7·10⁻⁴.
func TestFloat64Moments(t *testing.T) {
	const n = 1_000_000
	r := NewRNG(1)
	var sum1, sum2 float64
	for range n {
		u := r.Float64()
		if !(0 <= u && u < 1) {
			t.Fatalf("sample %v outside [0, 1)", u)
		}
		sum1 += u
		sum2 += (u - 0.5) * (u - 0.5)
	}
	checkMoments(t, []moment{
		{"mean E[u]", sum1, n, 0.5, 1.0 / 12},
		{"variance E[(u − ½)²]", sum2, n, 1.0 / 12, 1.0 / 180},
	})
}

// TestIntN checks that IntN is ⌊u·n⌋ of the next Float64 of the same stream,
// for n from 1 to far above any length of the project, that every sample is
// in [0, n), and that each of a few values comes up about 1/n of the time.
func TestIntN(t *testing.T) {
	const samples = 70_000
	for _, n := range []int{1, 2, 7, 65, 1000, 1 << 40} {
		r, want := NewRNG(3), NewRNG(3)
		counts := make([]int, min(n, 7))
		for range samples {
			k := r.IntN(n)
			if w := int(want.Float64() * float64(n)); k != w {
				t.Fatalf("n = %d: IntN = %d, want ⌊u·n⌋ = %d", n, k, w)
			}
			if !(0 <= k && k < n) {
				t.Fatalf("n = %d: IntN = %d, outside [0, n)", n, k)
			}
			if k < len(counts) {
				counts[k]++
			}
		}
		// A count is binomial: mean samples/n, standard deviation below its root.
		for k, c := range counts {
			mean := float64(samples) / float64(n)
			if !(math.Abs(float64(c)-mean) <= 5*math.Sqrt(mean)) {
				t.Errorf("n = %d: %d came up %d times in %d, want about %.0f", n, k, c, samples, mean)
			}
		}
	}

	testPanics(t, []panicCase{
		{"n = 0", func() { NewRNG(1).IntN(0) }},
		{"n = -1", func() { NewRNG(1).IntN(-1) }},
	})
}

// TestRandn checks that Randn fills Data in row-major order with the next
// Size() samples of r, rounded to float32. The calls share one RNG, so they
// must read one continuous sequence, including the Box–Muller sample cached
// between the first and the second call.
func TestRandn(t *testing.T) {
	shapes := [][]int{{3}, nil, {2, 0}, {2, 2}}
	r, want := NewRNG(7), NewRNG(7)
	for _, shape := range shapes {
		x := Randn(r, shape...)
		if !slices.Equal(x.Shape, shape) {
			t.Errorf("Shape = %v, want %v", x.Shape, shape)
		}
		for i, v := range x.Data {
			if w := float32(want.Normal()); v != w {
				t.Errorf("shape %v: Data[%d] = %v, want %v", shape, i, v, w)
			}
		}
	}

	testPanics(t, []panicCase{
		{"negative dimension", func() { Randn(NewRNG(1), 2, -1) }},
	})
}

// TestRNGMarshal (D12 of tasks/08-tinystories.md): an RNG made from the state of
// another draws what that one would have drawn next, normals, uniforms and
// indices interleaved, whether it held the spare normal of a Box–Muller pair or
// not, and so does the zero value given the same state. The state is 29 bytes and
// says whether a spare is held. Writing it changes nothing, so the original goes
// on as if it had not been written.
func TestRNGMarshal(t *testing.T) {
	next := func(r *RNG) []float64 {
		var xs []float64
		for range 5 {
			xs = append(xs, r.Normal(), r.Float64(), float64(r.IntN(1000)))
		}
		return xs
	}
	for _, tt := range []struct {
		name    string
		normals int // drawn before the state is written: an odd number holds a spare
	}{
		{"fresh", 0},
		{"a spare held", 3},
		{"no spare held", 4},
	} {
		t.Run(tt.name, func(t *testing.T) {
			r, straight := NewRNG(5), NewRNG(5)
			for range tt.normals {
				r.Normal()
				straight.Normal()
			}
			b, err := r.MarshalBinary()
			if err != nil {
				t.Fatal(err)
			}
			if len(b) != 29 || b[20] != byte(tt.normals%2) {
				t.Errorf("the state is %d bytes with the flag %d, want 29 and %d", len(b), b[20], tt.normals%2)
			}
			restored, zero := NewRNG(99), new(RNG)
			for _, u := range []*RNG{restored, zero} {
				if err := u.UnmarshalBinary(b); err != nil {
					t.Fatal(err)
				}
			}
			want := next(straight)
			for name, u := range map[string]*RNG{"the original": r, "an RNG of another seed": restored, "the zero value": zero} {
				if got := next(u); !slices.Equal(got, want) {
					t.Errorf("%s, given the state, draws %v, want %v", name, got, want)
				}
			}
		})
	}
}

// TestRNGUnmarshalErrors: a state of another length, one that rand.PCG refuses
// and a flag of the spare that is neither 0 nor 1 are errors, and the RNG draws
// on as it would have.
func TestRNGUnmarshalErrors(t *testing.T) {
	good, err := NewRNG(1).MarshalBinary()
	if err != nil {
		t.Fatal(err)
	}
	change := func(f func(b []byte) []byte) []byte { return f(slices.Clone(good)) }
	for _, tt := range []struct {
		name string
		b    []byte
		want string
	}{
		{"empty", nil, "0 bytes of state, want 29"},
		{"a byte short", good[:28], "28 bytes of state"},
		{"a byte more", append(slices.Clone(good), 0), "30 bytes of state"},
		{"not PCG's", change(func(b []byte) []byte { b[0] = 'x'; return b }), "tensor: RNG: "},
		{"the flag 2", change(func(b []byte) []byte { b[20] = 2; return b }), "neither 0 nor 1"},
	} {
		r, want := NewRNG(7), NewRNG(7)
		r.Normal()
		want.Normal()
		if err := r.UnmarshalBinary(tt.b); err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("%s: UnmarshalBinary = %v, want an error containing %q", tt.name, err, tt.want)
		}
		if got, w := r.Normal(), want.Normal(); got != w {
			t.Errorf("%s: after the error the RNG draws %v, want %v, as before it", tt.name, got, w)
		}
	}
}
