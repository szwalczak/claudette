package micrograd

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
