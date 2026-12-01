package micrograd

import (
	"math"
	"slices"
	"testing"

	"tolk/internal/tensor"
)

// TestXORData checks the four points and their labels: −1 where the
// coordinates are equal, +1 where they differ. Changing the returned slices
// must not change the next call's.
func TestXORData(t *testing.T) {
	xs, ys := XOR()
	want := [][]float64{{0, 0}, {0, 1}, {1, 0}, {1, 1}}
	if !slices.EqualFunc(xs, want, slices.Equal) || !slices.Equal(ys, []float64{-1, 1, 1, -1}) {
		t.Fatalf("XOR() = %v, %v; want %v, [-1 1 1 -1]", xs, ys, want)
	}
	xs[0][0], ys[0] = 7, 7
	if xs, ys := XOR(); xs[0][0] != 0 || ys[0] != -1 {
		t.Errorf("after changing the first result, XOR() starts with %v → %v", xs[0], ys[0])
	}
}

// TestMoons checks the moons without noise (derivation 8). The first n/2
// points (rounded down) have label −1 and lie on the unit circle at an angle
// t in [0, π]; the rest have label +1, and mapping (x, y) back to
// (1 − x, ½ − y) must give such a point too. For 10⁴ points, t is uniform on
// [0, π), so its mean must lie within 5 standard errors π/√(12·N) of π/2.
func TestMoons(t *testing.T) {
	for _, n := range []int{0, 1, 2, 7, 10_000} {
		xs, ys := Moons(tensor.NewRNG(1), n, 0)
		if len(xs) != n || len(ys) != n {
			t.Fatalf("n = %d: %d points and %d labels", n, len(xs), len(ys))
		}
		var sumT float64
		for i, p := range xs {
			x, y, label := p[0], p[1], -1.0
			if i >= n/2 {
				x, y, label = 1-x, 0.5-y, 1 // back to (cos t, sin t)
			}
			angle := math.Atan2(y, x)
			if ys[i] != label || !(math.Abs(math.Hypot(x, y)-1) <= 1e-15) || !(0 <= angle && angle <= math.Pi) {
				t.Errorf("n = %d: point %d is %v with label %v, want label %v on its half-circle", n, i, p, ys[i], label)
			}
			sumT += angle
		}
		if n == 10_000 {
			mean, se := sumT/float64(n), math.Pi/math.Sqrt(12*float64(n))
			if !(math.Abs(mean-math.Pi/2) <= 5*se) {
				t.Errorf("mean angle %v, want π/2 ± %v (5 standard errors)", mean, 5*se)
			}
		}
	}
}

// TestMoonsNoise checks the noise. Moons draws the same samples with noise 0,
// so with the same seed, noisy points minus clean ones are the noise alone:
// 2·10⁴ samples of N(0, σ²), whose mean and mean square must lie within 5
// standard errors σ/√N and σ²·√(2/N) of 0 and σ². The noise of x and of y
// must be independent: the mean of dx·dy over the 10⁴ points must lie within
// 5 standard errors σ²/√n of 0.
func TestMoonsNoise(t *testing.T) {
	const n, sigma = 10_000, 0.1
	noisy, _ := Moons(tensor.NewRNG(2), n, sigma)
	clean, _ := Moons(tensor.NewRNG(2), n, 0)
	var sum, sumSq, sumXY float64
	for i := range noisy {
		dx, dy := noisy[i][0]-clean[i][0], noisy[i][1]-clean[i][1]
		sum, sumSq, sumXY = sum+dx+dy, sumSq+dx*dx+dy*dy, sumXY+dx*dy
	}
	samples, v := float64(2*n), sigma*sigma
	mean, meanSq, meanXY := sum/samples, sumSq/samples, sumXY/n
	if !(math.Abs(mean) <= 5*sigma/math.Sqrt(samples)) || !(math.Abs(meanSq-v) <= 5*v*math.Sqrt(2/samples)) ||
		!(math.Abs(meanXY) <= 5*v/math.Sqrt(n)) {
		t.Errorf("noise mean %v, mean square %v, mean of dx·dy %v; want 0, %v and 0 within 5 standard errors", mean, meanSq, meanXY, v)
	}
}
