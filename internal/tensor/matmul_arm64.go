//go:build !purego

package tensor

import "fmt"

// The NEON kernel (D18 and derivation 10 of tasks/08-tinystories.md): the
// products of an arm64 machine, four lanes of float32 at a time. The build tag
// purego leaves it out, and the Go kernel runs instead (matmul_generic.go).

// matmulFast is the kernel that MatMul runs on one core, and on each block of
// rows of matmulParallelBy: matmulNEON here, matmulBlocked where there is no
// NEON kernel.
func matmulFast(c, a, b []float32, m, k, n int) { matmulNEON(c, a, b, m, k, n) }

// matmulNEON computes C = A·B like matmulNaive (same buffers and overlap rule),
// with neonBlocks for the 4×16 blocks of C and matmulBlockedFrom for the rest:
// 4×4 blocks in the columns that do not fill a block of 16, then the columns
// and rows left over. Each cᵢⱼ gets its terms in the order p = 0 … k−1,
// starting from 0, every one fused, so the result is matmulBlocked's to the
// bit (derivation 10).
//
// The assembly has no bounds checks, so this checks the lengths that
// matmulNaive only states: len(a) = m·k, len(b) = k·n and len(c) = m·n, or at
// least those. A mistake then panics, as a Go kernel's would, and does not
// write into memory that is not c's.
func matmulNEON(c, a, b []float32, m, k, n int) {
	if len(a) < m*k || len(b) < k*n || len(c) < m*n {
		panic(fmt.Sprintf("tensor: buffers of %d, %d and %d elements for a product %d×%d×%d",
			len(a), len(b), len(c), m, k, n))
	}
	neonBlocks(c, a, b, m/4, n/16, k, n)
	matmulBlockedFrom(c, a, b, m, k, n, n-n%16)
}

// neonBlocks computes the 4×16 blocks of C = A·B in rows [0, 4·panels) and
// columns [0, 16·blocks), in arm64 assembly (matmul_arm64.s). Buffers as in
// matmulNaive: a holds A (m×k), b holds B (k×n) and c receives C (m×n), row
// by row, so it reads and writes only within them when 4·panels ≤ m and
// 16·blocks ≤ n. Nothing is checked: matmulNEON checks for it.
//
// For the block of rows i … i+3 and columns j … j+15, each step p adds a
// column of A times a row of B, as matmulBlocked's 4×4 block does, but four
// columns of C to a vector register:
//
//	c[i+r, j … j+15] += a[i+r, p]·b[p, j … j+15]  for r = 0 … 3,  p = 0 … k−1
//
// The 16 sums start from 0 and each step adds to them with one fused
// multiply-add per lane (FMLA), where matmulBlocked has one FMADDS, so each
// cᵢⱼ gets matmulBlocked's bits. Elements of C outside the blocks are left
// unchanged. With panels or blocks 0 it returns at once, and with k = 0 it
// writes zeros.
//
//go:noescape
func neonBlocks(c, a, b []float32, panels, blocks, k, n int)
