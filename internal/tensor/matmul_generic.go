//go:build !arm64 || purego

package tensor

// matmulFast is the kernel that MatMul runs on one core: matmulBlocked here,
// where there is no NEON kernel (matmul_arm64.go), or the build tag purego
// leaves it out.
func matmulFast(c, a, b []float32, m, k, n, ldb int) { matmulBlocked(c, a, b, m, k, n, ldb) }

// matmulFastCols is matmulFast on the columns [j0, j1) of C, which
// matmulParallelTiled runs on each of its blocks: matmulBlockedCols here.
func matmulFastCols(c, a, b []float32, m, k, n, ldb, j0, j1 int) {
	matmulBlockedCols(c, a, b, m, k, n, ldb, j0, j1)
}
