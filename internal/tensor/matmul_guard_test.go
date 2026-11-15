//go:build darwin || linux

package tensor

import (
	"fmt"
	"os"
	"runtime/debug"
	"slices"
	"syscall"
	"testing"
	"unsafe"
)

// guarded returns room for at least n float32 in memory of its own, mapped
// with mmap(2) in whole pages, that lies between two pages which cannot be read
// or written. Reading or writing a float32 past either end of it is then a
// fault, where on the heap it would read or overwrite a neighbor in silence.
// The memory is unmapped when t ends.
func guarded(t *testing.T, n int) []float32 {
	t.Helper()
	page := os.Getpagesize()
	size := (4*n + page - 1) / page * page // whole pages
	mem, err := syscall.Mmap(-1, 0, page+size+page, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_ANON|syscall.MAP_PRIVATE)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := syscall.Munmap(mem); err != nil {
			t.Error(err)
		}
	})
	for _, g := range [][]byte{mem[:page], mem[page+size:]} {
		if err := syscall.Mprotect(g, syscall.PROT_NONE); err != nil {
			t.Fatal(err)
		}
	}
	return unsafe.Slice((*float32)(unsafe.Pointer(&mem[page])), size/4)
}

// against copies x into mem, memory from guarded, against its end if atEnd
// and against its start if not, and returns the copy.
func against(mem, x []float32, atEnd bool) []float32 {
	start := 0
	if atEnd {
		start = len(mem) - len(x)
	}
	y := mem[start : start+len(x) : start+len(x)]
	copy(y, x)
	return y
}

// TestMatMulKernelsInBounds runs the kernels of the architecture, matmulNEON
// on arm64, with A, B and C each against a page that cannot be read or
// written: at their ends, then at their starts. The kernels in Go have bounds
// checks, but the assembly has none, so this is the test that it touches no
// memory outside its slices. A fault panics, by debug.SetPanicOnFault, and
// fails the test; the result must still be naive's, bit for bit. The shapes
// are matmulTestShapes and edgeShapes. Only the latter have m mod 4 = 0 with
// k mod 4 ≠ 0 and n ≥ 16, where the last row of A ends in the assembly's
// single steps. B's rows are apart by each of rowGaps, and B ends with its last
// row, so a kernel that steps a row of B too far, or reads B as k rows of ldb,
// touches the page after it. matmulBlocked runs too, as the control that the
// pages are where they should be: it touches nothing outside its slices, or its
// bounds checks would panic. matmulFastCols runs over tiles of 20 columns
// (inTiles), so the assembly starts at columns that are not multiples of 16 and
// ends the last tile at the end of C and of B's last row (step 6b of
// tasks/10-gpt2.md).
//
// The fault must happen on the test's goroutine, which debug.SetPanicOnFault
// covers. On a worker of matmulParallel it would end the test binary before any
// test reports, so the parallel kernels, which run matmulFast on subslices of
// these, are not here.
func TestMatMulKernelsInBounds(t *testing.T) {
	shapes := slices.Concat(matmulTestShapes, edgeShapes())
	most := 0 // elements of the largest operand
	for _, s := range shapes {
		most = max(most, s.m*s.k, s.k*(s.n+slices.Max(rowGaps)), s.m*s.n)
	}
	for _, kr := range slices.Concat([]matmulKernel{{"blocked", matmulBlocked}}, archKernels,
		[]matmulKernel{{"fast in tiles of 20", inTiles(20)}}) {
		for _, atEnd := range []bool{true, false} {
			t.Run(fmt.Sprintf("%s/end=%t", kr.name, atEnd), func(t *testing.T) {
				memA, memB, memC := guarded(t, most), guarded(t, most), guarded(t, most)
				defer debug.SetPanicOnFault(debug.SetPanicOnFault(true))
				for _, s := range shapes {
					a0, b0 := s.inputs()
					want := make([]float32, s.m*s.n)
					matmulNaive(want, a0, b0, s.m, s.k, s.n, s.n)
					for _, gap := range rowGaps {
						bs, ldb := spaced(b0, s.k, s.n, gap)
						a, b := against(memA, a0, atEnd), against(memB, bs, atEnd)
						c := against(memC, make([]float32, s.m*s.n), atEnd)
						func() {
							defer func() {
								if r := recover(); r != nil {
									t.Fatalf("%v, B's rows %d apart: the kernel touched memory outside its slices: %v", s, ldb, r)
								}
							}()
							kr.f(c, a, b, s.m, s.k, s.n, ldb)
						}()
						if differ := bitDiffs(c, want); differ > 0 {
							t.Errorf("%v, B's rows %d apart: %d of %d elements differ from naive", s, ldb, differ, len(want))
						}
					}
				}
			})
		}
	}
}
