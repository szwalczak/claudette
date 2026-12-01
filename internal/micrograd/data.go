package micrograd

import (
	"math"

	"tolk/internal/tensor"
)

// XOR returns the four points of the XOR problem (derivation 7) and their
// labels, −1 where the two coordinates are equal and +1 where they differ:
//
//	(0, 0) → −1    (0, 1) → +1    (1, 0) → +1    (1, 1) → −1
//
// No line separates the two classes, so a classifier needs a hidden layer.
// Each call returns new slices, which the caller may change.
func XOR() (xs [][]float64, ys []float64) {
	return [][]float64{{0, 0}, {0, 1}, {1, 0}, {1, 1}}, []float64{-1, 1, 1, -1}
}

// Moons returns n points of the two-moons data set (derivation 8) and their
// labels. For t uniform on [0, π), the first n/2 points (rounded down) lie on
// the upper moon and the rest on the lower one, which reaches into it:
//
//	(cos t, sin t) → −1    (1 − cos t, ½ − sin t) → +1
//
// plus noise from N(0, noise²) on each coordinate. No line separates the two
// classes. For each point in turn, Moons draws t = π·r.Float64() and then
// the noise of x and of y with r.Normal, also when noise is 0, so the same
// seed with noise 0 gives the same points without their noise.
func Moons(r *tensor.RNG, n int, noise float64) (xs [][]float64, ys []float64) {
	xs, ys = make([][]float64, n), make([]float64, n)
	for i := range n {
		t := math.Pi * r.Float64()
		x, y, label := math.Cos(t), math.Sin(t), -1.0
		if i >= n/2 {
			x, y, label = 1-x, 0.5-y, 1
		}
		xs[i] = []float64{x + noise*r.Normal(), y + noise*r.Normal()}
		ys[i] = label
	}
	return xs, ys
}
