package tensor

import (
	"math"
	"slices"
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
