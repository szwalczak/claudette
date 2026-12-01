package scaling

import (
	"fmt"
	"math"
	"testing"

	"tolk/internal/testutil"
)

// TestMeanSD: MeanSD on numbers worked by hand.
//   - {1, 2, 3, 4}: x̄ = 2.5, s² = (2.25 + 0.25 + 0.25 + 2.25)/3 = 5/3;
//   - {2, 4}: x̄ = 3, s = √2, the divisor n − 1 = 1, where n would give 1;
//   - 10⁸ + {1, 2, 3}: x̄ = 10⁸ + 2 and s = 1, exactly, by two passes. One
//     pass, Σx² − n·x̄², subtracts two numbers near 3·10¹⁶, whose float64
//     spacing is 4, and keeps nothing of the 2 between them;
//   - equal numbers: s = 0;
//   - a NaN makes both NaN.
//
// Each number is exact in float64, and so is every step on it, so each
// result is compared to the bit. Fewer than two numbers panic.
func TestMeanSD(t *testing.T) {
	for _, tt := range []struct {
		name     string
		xs       []float64
		mean, sd float64
	}{
		{"one to four", []float64{1, 2, 3, 4}, 2.5, math.Sqrt(5.0 / 3)},
		{"two", []float64{2, 4}, 3, math.Sqrt2},
		{"near 1e8", []float64{1e8 + 1, 1e8 + 2, 1e8 + 3}, 1e8 + 2, 1},
		{"equal", []float64{0.75, 0.75, 0.75}, 0.75, 0},
		{"NaN", []float64{1, math.NaN(), 3}, math.NaN(), math.NaN()},
	} {
		mean, sd := MeanSD(tt.xs)
		if !testutil.Same(mean, tt.mean) || !testutil.Same(sd, tt.sd) {
			t.Errorf("%s: MeanSD(%v) = %v, %v, want %v, %v", tt.name, tt.xs, mean, sd, tt.mean, tt.sd)
		}
	}
	for _, xs := range [][]float64{nil, {1.96}} {
		testutil.MustPanicWith(t, "MeanSD of one number", "scaling: MeanSD of", func() { MeanSD(xs) })
	}
}

// TestPooledSD: PooledSD on cases worked by hand.
//   - Three pairs, (1, 3), (2, 2) and (5, 7): squares 2, 0 and 2 about the
//     pairs' means, so s² = 4/3 at 3 degrees of freedom.
//   - Groups of three, one, none and two, (1, 2, 3), (10), () and (4, 6):
//     squares 2 and 2 at 2 and 1 degrees of freedom, and the groups of one
//     and of none add nothing: s² = 4/3 at 3, though 10 lies far from every
//     other number.
//   - One group is MeanSD's: 1 to 4 give 5/3 at 3.
//   - Pairs of one shift each, (1, 3) and (101, 103): the means do not
//     enter, s² = (2 + 2)/2.
//   - A NaN gives NaN.
//   - No group of two numbers or more panics.
func TestPooledSD(t *testing.T) {
	for _, tt := range []struct {
		name   string
		groups [][]float64
		sd     float64
		dof    int
	}{
		{"pairs", [][]float64{{1, 3}, {2, 2}, {5, 7}}, math.Sqrt(4.0 / 3), 3},
		{"three, one, none, two", [][]float64{{1, 2, 3}, {10}, {}, {4, 6}}, math.Sqrt(4.0 / 3), 3},
		{"one group", [][]float64{{1, 2, 3, 4}}, math.Sqrt(5.0 / 3), 3},
		{"far apart", [][]float64{{1, 3}, {101, 103}}, math.Sqrt(2), 2},
		{"NaN", [][]float64{{1, math.NaN()}, {2, 3}}, math.NaN(), 2},
	} {
		sd, dof := PooledSD(tt.groups)
		if !testutil.Same(sd, tt.sd) || dof != tt.dof {
			t.Errorf("%s: PooledSD = %v at %d degrees of freedom, want %v at %d", tt.name, sd, dof, tt.sd, tt.dof)
		}
	}
	for _, groups := range [][][]float64{nil, {{1}, {2}}} {
		testutil.MustPanicWith(t, fmt.Sprintf("PooledSD(%v)", groups), "scaling: PooledSD of", func() { PooledSD(groups) })
	}
}

// TestTHalf: tHalf against Student's F − ½ in closed form at ν = 1 to 4, at
// t from 0 to 100, θ = atan(t/√ν):
//
//	ν = 1:  atan(t)/π
//	ν = 2:  t / (2·√(2 + t²))
//	ν = 3:  (atan(t/√3) + (t/√3)/(1 + t²/3)) / π
//	ν = 4:  (3/4)·(s − s³/3),   s = t/√(4 + t²)
//
// within 10⁻¹², Simpson's bound at ν = 4 (tHalf). At t = 0 it is 0.
func TestTHalf(t *testing.T) {
	closed := []func(t float64) float64{
		1: func(t float64) float64 { return math.Atan(t) / math.Pi },
		2: func(t float64) float64 { return t / (2 * math.Sqrt(2+t*t)) },
		3: func(t float64) float64 {
			u := t / math.Sqrt(3)
			return (math.Atan(u) + u/(1+u*u)) / math.Pi
		},
		4: func(t float64) float64 {
			s := t / math.Sqrt(4+t*t)
			return 0.75 * (s - s*s*s/3)
		},
	}
	for nu := 1; nu <= 4; nu++ {
		for _, x := range []float64{0, 1e-10, 0.5, 1, 2.776, 4.303, 12.706, 100} {
			got := tHalf(math.Atan(x/math.Sqrt(float64(nu))), nu)
			if want := closed[nu](x); !(math.Abs(got-want) <= 1e-12) || x == 0 && got != 0 {
				t.Errorf("ν = %d: F(%v) − ½ = %v, want %v", nu, x, got, want)
			}
		}
	}
}

// TestTQuantile: TQuantile against the closed forms of derivation 5.
//   - ν = 1: t_p = tan(π·(p − ½)), 12.706 at p = 0.975.
//   - ν = 2: t_p = (2p − 1)/√(2p·(1 − p)), 4.303.
//   - Both within 10⁻⁹ of t_p: tHalf's error, below 10⁻¹², over the density
//     at t_p, 5·10⁻⁴ at ν = 2 and p = 0.995, is 2·10⁻⁹ in t at worst.
//   - ν = 4: D9's 2.776 to its three places, and F of the closed form at
//     t_p is p (TestTHalf's) within 10⁻¹².
//   - The normal limit: at ν = 10⁴ and 10⁶, t_p lies within 10⁻⁷ of
//     z + (z³ + z)/(4ν), z = √2·erf⁻¹(2p − 1) being the normal quantile, 1.95996
//     at p = 0.975; the next term of that series is below 3·10⁻⁸ at ν = 10⁴.
//   - It is odd about p = ½, where it is 0.
//   - It panics at p = 0, p = 1, a NaN, and dof = 0.
func TestTQuantile(t *testing.T) {
	ps := []float64{0.6, 0.9, 0.975, 0.995}
	for _, p := range ps {
		if got, want := TQuantile(p, 1), math.Tan(math.Pi*(p-0.5)); !(math.Abs(got-want) <= 1e-9*want) {
			t.Errorf("ν = 1: t_%v = %v, want %v", p, got, want)
		}
		if got, want := TQuantile(p, 2), (2*p-1)/math.Sqrt(2*p*(1-p)); !(math.Abs(got-want) <= 1e-9*want) {
			t.Errorf("ν = 2: t_%v = %v, want %v", p, got, want)
		}
		t4 := TQuantile(p, 4)
		s := t4 / math.Sqrt(4+t4*t4)
		if f := 0.5 + 0.75*(s-s*s*s/3); !(math.Abs(f-p) <= 1e-12) {
			t.Errorf("ν = 4: F(t_%v) = %v, want %v", p, f, p)
		}
		z := math.Sqrt2 * math.Erfinv(2*p-1)
		for _, nu := range []int{10_000, 1_000_000} {
			want := z + (z*z*z+z)/(4*float64(nu))
			if got := TQuantile(p, nu); !(math.Abs(got-want) <= 1e-7) {
				t.Errorf("ν = %d: t_%v = %v, want %v (z = %v)", nu, p, got, want, z)
			}
		}
		for _, nu := range []int{1, 4, 30} {
			if lo, hi := TQuantile(1-p, nu), TQuantile(p, nu); lo != -hi {
				t.Errorf("ν = %d: t_%v = %v, want −t_%v = %v", nu, 1-p, lo, p, -hi)
			}
		}
	}
	for _, tt := range []struct {
		nu   int
		want float64
	}{{1, 12.706}, {2, 4.303}, {4, 2.776}} {
		if got := TQuantile(0.975, tt.nu); math.Round(got*1000)/1000 != tt.want {
			t.Errorf("t_0.975 at ν = %d is %v, want %v", tt.nu, got, tt.want)
		}
	}
	for _, nu := range []int{1, 5} {
		if got := TQuantile(0.5, nu); got != 0 {
			t.Errorf("ν = %d: t_0.5 = %v, want 0", nu, got)
		}
	}
	for _, tt := range []struct {
		p   float64
		dof int
	}{{0, 4}, {1, 4}, {math.NaN(), 4}, {0.975, 0}} {
		testutil.MustPanicWith(t, "TQuantile", "scaling: TQuantile", func() { TQuantile(tt.p, tt.dof) })
	}
}

// TestCompare: Compare and D9's rule on cases worked by hand, each value of
// a d a multiple of 1/8, exact in float64.
//   - "helps": base 1 to 5, variant lower by 0.25 or 0.5, d = (−¼, −½, −¼,
//     −½, −½): d̄ = −0.4, Σ(d − d̄)² = 2·0.15² + 3·0.1² = 0.075, s² =
//     0.01875, SE = √(0.01875/5) = 0.0612372, and the half-width
//     2.776445·SE = 0.1700218. The interval is [−0.5700218, −0.2299782]. Unpaired,
//     the spread of the bases alone, s = 1.58, would hold 0.
//   - "hurts": the same, with the sign turned.
//   - "within the noise": d = (−½, ¼, −¼, ½, 0), d̄ = 0.
//   - two seeds: d = (−1, −½), d̄ = −¾, s = √(1/8), SE = ¼, and Student's t
//     at one degree of freedom, 12.706: [−3.926, 2.426].
//   - d all equal: SE = 0, and the interval is the point d̄.
//   - An interval that ends at 0, on either side, holds 0: within the noise.
//   - a NaN gives no verdict; other lengths, or one pair, panic.
func TestCompare(t *testing.T) {
	base := []float64{1, 2, 3, 4, 5}
	add := func(base, d []float64) []float64 {
		v := make([]float64, len(base))
		for i := range v {
			v[i] = base[i] + d[i]
		}
		return v
	}
	down := []float64{-0.25, -0.5, -0.25, -0.5, -0.5}
	up := []float64{0.25, 0.5, 0.25, 0.5, 0.5}
	se := math.Sqrt(0.01875 / 5)
	half := TQuantile(0.975, 4) * se
	t1 := math.Tan(math.Pi * 0.475)
	for _, tt := range []struct {
		name          string
		base, variant []float64
		want          Paired
		verdict       string
	}{
		{"helps", base, add(base, down), Paired{5, -0.4, se, -0.4 - half, -0.4 + half}, "helps"},
		{"hurts", base, add(base, up), Paired{5, 0.4, se, 0.4 - half, 0.4 + half}, "hurts"},
		{"within the noise", base, add(base, []float64{-0.5, 0.25, -0.25, 0.5, 0}), Paired{5, 0, math.Sqrt(0.15625 / 5), -TQuantile(0.975, 4) * math.Sqrt(0.15625/5), TQuantile(0.975, 4) * math.Sqrt(0.15625/5)}, "within the noise"},
		{"two seeds", []float64{2, 3}, []float64{1, 2.5}, Paired{2, -0.75, 0.25, -0.75 - 0.25*t1, -0.75 + 0.25*t1}, "within the noise"},
		{"equal", base, add(base, []float64{-0.125, -0.125, -0.125, -0.125, -0.125}), Paired{5, -0.125, 0, -0.125, -0.125}, "helps"},
	} {
		got := Compare(tt.base, tt.variant)
		w := tt.want
		if got.N != w.N || !near(got.Mean, w.Mean, 1e-14) || !near(got.SE, w.SE, 1e-14) || !near(got.Lo, w.Lo, 1e-13) || !near(got.Hi, w.Hi, 1e-13) {
			t.Errorf("%s: Compare = %+v, want %+v", tt.name, got, w)
		}
		if v := got.Verdict(); v != tt.verdict {
			t.Errorf("%s: Verdict = %q, want %q", tt.name, v, tt.verdict)
		}
	}
	if got := Compare(base, add(base, down)); !(math.Abs(got.Lo+0.5700218) <= 1e-7 && math.Abs(got.Hi+0.2299782) <= 1e-7) {
		t.Errorf("helps: [%v, %v], want [−0.5700218, −0.2299782]", got.Lo, got.Hi)
	}
	for _, p := range []Paired{{Lo: -1, Hi: 0}, {Lo: 0, Hi: 1}, {Lo: 0, Hi: 0}} {
		if v := p.Verdict(); v != "within the noise" {
			t.Errorf("[%v, %v]: Verdict = %q, want within the noise", p.Lo, p.Hi, v)
		}
	}
	if v := Compare(base, []float64{1, math.NaN(), 3, 4, 5}).Verdict(); v != "no verdict" {
		t.Errorf("a NaN: Verdict = %q, want no verdict", v)
	}
	for _, tt := range []struct {
		name, prefix  string
		base, variant []float64
	}{
		{"lengths", "scaling: Compare", []float64{1, 2, 3}, []float64{1, 2}},
		{"one pair", "scaling: Compare", []float64{1}, []float64{2}},
	} {
		testutil.MustPanicWith(t, tt.name, tt.prefix, func() { Compare(tt.base, tt.variant) })
	}
}
