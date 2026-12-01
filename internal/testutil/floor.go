package testutil

import (
	"fmt"
	"math"

	"tolk/internal/tensor"
)

// The noise floor of a model (derivation 6 of tasks/10b-gpu.md): how far a
// perturbation of the size of a rounding in every weight moves its outputs,
// measured on the CPU, from which the tolerance of the GPU's outputs is set
// before the GPU computes any.

// FloorFactor is derivation 6's 10: two computations of one output that round
// otherwise, the GPU's and the CPU's, or a cache that rolls and the band it
// computes (step 12 of tasks/11-modern.md), lie within 10·Δ of each other, Δ
// the floor of that output (Floor).
const FloorFactor = 10

// Nudged returns a copy of each slice that ws point to, with every entry
// moved by one ulp of float32, up or down at random (math.Nextafter32), the
// directions drawn from tensor.NewRNG(seed), one rng.IntN(2) an entry, in the
// order of ws: the nudged of Floor(ws, Nudged(ws, seed), run). One ulp is
// twice the largest rounding error of a number, so the floor errs on the
// loose side. ±0 moves to ± the least subnormal, ±MaxFloat32 away from 0 to
// ±Inf, and a NaN stays NaN. The slices are left as they are.
func Nudged(ws []*[]float32, seed uint64) [][]float32 {
	rng := tensor.NewRNG(seed)
	up, down := float32(math.Inf(1)), float32(math.Inf(-1))
	nudged := make([][]float32, len(ws))
	for i, w := range ws {
		nudged[i] = make([]float32, len(*w))
		for j, x := range *w {
			to := up
			if rng.IntN(2) == 0 {
				to = down
			}
			nudged[i][j] = math.Nextafter32(x, to)
		}
	}
	return nudged
}

// Floor returns run's outputs with the weights as they are, and Δ: the
// largest change of an output (MaxDiff) when every weight moves by one ulp.
// It calls run once with the slices that ws point to, and once with nudged in
// their place, nudged[i] for *ws[i] (Nudged), and then puts the slices back,
// even if run panics: the weights end as they began, the same slices, which a
// model that checks its weights by pointer (D8 of tasks/10b-gpu.md) finds
// unchanged. run may return a buffer of its own that its next call
// overwrites: the outputs are a copy.
//
// Panics unless nudged has one slice for each of ws, of the same length.
func Floor[F float32 | float64](ws []*[]float32, nudged [][]float32, run func() []F) (outputs []F, delta float64) {
	if len(ws) != len(nudged) {
		panic(fmt.Sprintf("testutil: Floor: %d weights and %d nudged", len(ws), len(nudged)))
	}
	for i, w := range ws {
		if len(*w) != len(nudged[i]) {
			panic(fmt.Sprintf("testutil: Floor: weight %d has %d numbers, its nudged copy %d", i, len(*w), len(nudged[i])))
		}
	}
	outputs = append([]F(nil), run()...)
	swap := func() {
		for i, w := range ws {
			*w, nudged[i] = nudged[i], *w
		}
	}
	swap()
	defer swap()
	return outputs, MaxDiff(outputs, run())
}

// MaxDiff returns the largest |a_i − b_i| over two slices of one length, in
// float64, which holds the difference of two float32s exactly. A NaN on
// either side gives NaN, which a tolerance check, !(Δ <= tol), fails, and so
// does an infinity on both. 0 for no pair.
//
// Panics unless a and b have one length.
func MaxDiff[F float32 | float64](a, b []F) float64 {
	if len(a) != len(b) {
		panic(fmt.Sprintf("testutil: MaxDiff of %d and %d numbers", len(a), len(b)))
	}
	var largest float64
	for i := range a {
		if d := math.Abs(float64(a[i]) - float64(b[i])); Larger(d, largest) {
			largest = d
		}
	}
	return largest
}
