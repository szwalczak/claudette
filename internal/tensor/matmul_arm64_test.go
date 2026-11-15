//go:build !purego

package tensor

import (
	"slices"
	"testing"
)

// archKernels are the kernels of the machine's architecture: matmulNEON here.
var archKernels = []matmulKernel{{"neon", matmulNEON}}

// TestNEONBlocks checks the assembly against matmulBlocked, bit for bit, at
// the shapes of the edges (edgeShapes), with B's rows apart by each of rowGaps.
// neonBlocks must write every element of its 4×16 blocks with matmulBlocked's
// bits, and neonRows every element of its 1×16 blocks, here in all m rows, and
// each must leave every other one as it was. With TestMatMulBlockedFrom, this
// shows that matmulNEON writes each element of C once, by one of its three
// parts, which the bits of a whole product cannot show. Then matmulNEON, all
// three parts, must give all of matmulBlocked's bits. TestMatMulKernels and
// TestMatMulKernelsBitForBit run it on the shapes of every kernel, and
// TestMatMulKernelsInBounds against pages that cannot be read.
func TestNEONBlocks(t *testing.T) {
	for _, s := range edgeShapes() {
		a, b := s.inputs()
		want := make([]float32, s.m*s.n)
		matmulBlocked(want, a, b, s.m, s.k, s.n, s.n)
		m4, n16 := s.m-s.m%4, s.n-s.n%16
		for _, gap := range rowGaps {
			bs, ldb := spaced(b, s.k, s.n, gap)
			got := slices.Repeat([]float32{sentinel}, s.m*s.n)
			neonBlocks(got, a, bs, s.m/4, s.n/16, s.k, s.n, ldb)
			if err := checkWritten(got, want, s.m, s.n, func(i, j int) bool { return i < m4 && j < n16 }); err != nil {
				t.Errorf("%v, B's rows %d apart: neonBlocks: %v", s, ldb, err)
			}
			got = slices.Repeat([]float32{sentinel}, s.m*s.n)
			neonRows(got, a, bs, s.m, s.n/16, s.k, s.n, ldb)
			if err := checkWritten(got, want, s.m, s.n, func(_, j int) bool { return j < n16 }); err != nil {
				t.Errorf("%v, B's rows %d apart: neonRows: %v", s, ldb, err)
			}
			got = slices.Repeat([]float32{sentinel}, s.m*s.n)
			matmulNEON(got, a, bs, s.m, s.k, s.n, ldb)
			if differ := bitDiffs(got, want); differ > 0 {
				t.Errorf("%v, B's rows %d apart: %d of %d elements differ from matmulBlocked", s, ldb, differ, len(want))
			}
		}
	}
}

// TestMatMulNEONPanics: a buffer one element too short for its product panics
// before the assembly runs, which would read or write past its end, and so do
// columns outside [0, n) or reversed, which would move its start. At
// 4×4×16 the product is one block of neonBlocks, and nothing is left for the Go
// kernel, whose bounds checks would panic otherwise. B is too short twice: for
// its rows n apart, and for its rows n + 4 apart though it would hold them n
// apart.
func TestMatMulNEONPanics(t *testing.T) {
	const m, k, n = 4, 4, 16
	buffers := func(da, db, dc int) (c, a, b []float32) {
		return make([]float32, m*n+dc), make([]float32, m*k+da), make([]float32, k*n+db)
	}
	testPanics(t, []panicCase{
		{"a short", func() { c, a, b := buffers(-1, 0, 0); matmulNEON(c, a, b, m, k, n, n) }},
		{"b short", func() { c, a, b := buffers(0, -1, 0); matmulNEON(c, a, b, m, k, n, n) }},
		{"c short", func() { c, a, b := buffers(0, 0, -1); matmulNEON(c, a, b, m, k, n, n) }},
		{"b short for its stride", func() {
			c, a, b := buffers(0, span(k, n, n+4)-1-k*n, 0)
			matmulNEON(c, a, b, m, k, n, n+4)
		}},
		{"a column before 0", func() { c, a, b := buffers(0, 0, 0); matmulNEONCols(c, a, b, m, k, n, n, -1, n) }},
		{"the columns reversed", func() { c, a, b := buffers(0, 0, 0); matmulNEONCols(c, a, b, m, k, n, n, 9, 8) }},
		{"a column past n", func() { c, a, b := buffers(0, 0, 0); matmulNEONCols(c, a, b, m, k, n, n, 0, n+1) }},
	})
}
