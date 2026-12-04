package symmetry

import (
	"math"
	"slices"
	"testing"

	"tolk/internal/testutil"
)

// The tests of step 1's predictions (derivations 2 and 5 of
// tasks/12c-symmetry.md) where the answer has a closed form.

// TestShrink: at a constant rate Shrink is (1 − ηλ)^{2T} within 10⁻¹²
// relatively, 1 for no steps and at λ = 0, 0 at ηλ = 1, and it multiplies
// over a schedule in any order; it refuses a negative λ and ηλ > 1.
func TestShrink(t *testing.T) {
	const eta, lambda, steps = float32(3e-3), 0.1, 3300
	rates := slices.Repeat([]float32{eta}, steps)
	want := math.Pow(1-float64(eta)*lambda, 2*steps)
	if got := Shrink(rates, lambda); !(math.Abs(got-want) <= 1e-12*want) {
		t.Errorf("Shrink at a constant rate = %v, want %v", got, want)
	}
	if Shrink(nil, lambda) != 1 || Shrink(rates, 0) != 1 || Shrink([]float32{1}, 1) != 0 {
		t.Errorf("Shrink of no steps %v, at λ = 0 %v, at ηλ = 1 %v; want 1, 1 and 0", Shrink(nil, lambda), Shrink(rates, 0), Shrink([]float32{1}, 1))
	}
	a, b := []float32{1e-3, 3e-3, 2e-3}, []float32{2e-3, 1e-3, 3e-3}
	if x, y := Shrink(a, lambda), Shrink(b, lambda); !(math.Abs(x-y) <= 1e-15) {
		t.Errorf("Shrink depends on the order of the rates: %v and %v", x, y)
	}
	testutil.MustPanicWith(t, "Shrink at λ < 0", "symmetry: Shrink:", func() { Shrink(rates, -0.1) })
	testutil.MustPanicWith(t, "Shrink at ηλ > 1", "symmetry: Shrink:", func() { Shrink([]float32{2}, 1) })
	testutil.MustPanicWith(t, "Shrink at NaN", "symmetry: Shrink:", func() { Shrink(rates, math.NaN()) })
}

// TestAnglePath (derivation 5): at a constant η, λ = 0.1 and β₁ = 0.9 the
// squared norm relaxes as (1 − ηλ)^{2t} with a time constant 1/(2ηλ) = 1,667
// steps, so after 30,000 the norm is the fixed point √(ηc/(2λ − ηλ²)) and the
// angle √(2ηλ·k)·√(1 − ηλ/2), 5.6·10⁻³ rad, within 10⁻⁶ relatively, from a
// start above and one below. At λ = 0 there is no fixed point: r_T² = r_0² +
// c·Σ η_t² exactly but for rounding. The first angle is η·√(ck)/r_0, and
// NoiseShare(0.9) = 1/19 to rounding. It takes c = 1 and β₁ = 0, whose step
// is the noise itself, and refuses what derivation 5 cannot take.
func TestAnglePath(t *testing.T) {
	const eta, lambda, beta1, c = float32(3e-3), 0.1, 0.9, 16384
	rates := slices.Repeat([]float32{eta}, 30000)
	e := float64(eta)
	k := NoiseShare(beta1)
	if !(math.Abs(k-1.0/19) <= 1e-15) {
		t.Errorf("NoiseShare(0.9) = %v, want 1/19", k)
	}
	fixed := math.Sqrt(e * c / (2*lambda - e*lambda*lambda))
	angle := math.Sqrt(2*e*lambda*k) * math.Sqrt(1-e*lambda/2)
	for _, r0 := range []float64{0.1 * fixed, 10 * fixed} {
		norms, angles := AnglePath(r0, c, rates, lambda, beta1)
		if len(norms) != len(rates)+1 || len(angles) != len(rates) || norms[0] != r0 {
			t.Fatalf("r0 %v: %d norms and %d angles from %v", r0, len(norms), len(angles), norms[0])
		}
		if first := e * math.Sqrt(c*k) / r0; angles[0] != first {
			t.Errorf("r0 %v: the first angle %v, want η·√(ck)/r0 = %v", r0, angles[0], first)
		}
		if got := norms[len(rates)]; !(math.Abs(got-fixed) <= 1e-6*fixed) {
			t.Errorf("r0 %v: the norm after 30,000 steps %v, want the fixed point %v", r0, got, fixed)
		}
		if got := angles[len(rates)-1]; !(math.Abs(got-angle) <= 1e-6*angle) {
			t.Errorf("r0 %v: the angle after 30,000 steps %v, want %v", r0, got, angle)
		}
	}
	t.Logf("the equilibrium at η = 3·10⁻³, λ = 0.1, β₁ = 0.9: angle %.4g rad, norm %.4g for c = %d", angle, fixed, c)
	norms, _ := AnglePath(1, c, rates[:1000], 0, beta1)
	if want := math.Sqrt(1 + c*1000*e*e); !(math.Abs(norms[1000]-want) <= 1e-12*want) {
		t.Errorf("at λ = 0, r after 1,000 steps %v, want √(r0² + c·Ση²) = %v", norms[1000], want)
	}
	if _, a := AnglePath(1, 1, rates[:1], lambda, 0); a[0] != e {
		t.Errorf("c = 1, β₁ = 0: the first angle %v, want η = %v", a[0], e)
	}
	for _, bad := range []struct {
		name          string
		r0            float64
		c             int
		lambda, beta1 float64
	}{{"r0 = 0", 0, c, lambda, beta1}, {"c = 0", 1, 0, lambda, beta1}, {"λ < 0", 1, c, -1, beta1}, {"β₁ = 1", 1, c, lambda, 1}, {"r0 NaN", math.NaN(), c, lambda, beta1}} {
		testutil.MustPanicWith(t, bad.name, "symmetry: AnglePath:", func() { AnglePath(bad.r0, bad.c, rates[:1], bad.lambda, bad.beta1) })
	}
}
