//go:build !purego

package tensor

import (
	"slices"
	"testing"
)

// archKernels are the kernels of the machine's architecture: matmulNEON here.
var archKernels = []matmulKernel{{"neon", matmulNEON}}

// TestNEONBlocks checks the assembly against matmulBlocked, bit for bit, at
// the shapes of the edges (edgeShapes). neonBlocks must write every element of
// its 4×16 blocks with matmulBlocked's bits, and leave every other one as it
// was. With TestMatMulBlockedFrom, this shows that matmulNEON writes each
// element of C once, by one of its two parts, which the bits of a whole product
// cannot show. Then matmulNEON, both parts, must give all of matmulBlocked's
// bits. TestMatMulKernels and TestMatMulKernelsBitForBit run it on the shapes
// of every kernel, and TestMatMulKernelsInBounds against pages that cannot be
// read.
func TestNEONBlocks(t *testing.T) {
	for _, s := range edgeShapes() {
		a, b := s.inputs()
		want := make([]float32, s.m*s.n)
		matmulBlocked(want, a, b, s.m, s.k, s.n)
		got := slices.Repeat([]float32{sentinel}, s.m*s.n)
		neonBlocks(got, a, b, s.m/4, s.n/16, s.k, s.n)
		m4, n16 := s.m-s.m%4, s.n-s.n%16
		if err := checkWritten(got, want, s.m, s.n, func(i, j int) bool { return i < m4 && j < n16 }); err != nil {
			t.Errorf("%v: neonBlocks: %v", s, err)
		}
		got = slices.Repeat([]float32{sentinel}, s.m*s.n)
		matmulNEON(got, a, b, s.m, s.k, s.n)
		if differ := bitDiffs(got, want); differ > 0 {
			t.Errorf("%v: %d of %d elements differ from matmulBlocked", s, differ, len(want))
		}
	}
}

// TestMatMulNEONPanics: a buffer one element too short for its product panics
// before the assembly runs, which would read or write past its end. At
// 4×4×16 the product is one block of neonBlocks, and nothing is left for the Go
// kernel, whose bounds checks would panic otherwise.
func TestMatMulNEONPanics(t *testing.T) {
	const m, k, n = 4, 4, 16
	buffers := func(da, db, dc int) (c, a, b []float32) {
		return make([]float32, m*n+dc), make([]float32, m*k+da), make([]float32, k*n+db)
	}
	testPanics(t, []panicCase{
		{"a short", func() { c, a, b := buffers(-1, 0, 0); matmulNEON(c, a, b, m, k, n) }},
		{"b short", func() { c, a, b := buffers(0, -1, 0); matmulNEON(c, a, b, m, k, n) }},
		{"c short", func() { c, a, b := buffers(0, 0, -1); matmulNEON(c, a, b, m, k, n) }},
	})
}
