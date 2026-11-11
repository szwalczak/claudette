//go:build !arm64 || purego

package tensor

// matmulFast is the kernel that MatMul runs on one core, and on each block of
// rows of matmulParallelBy: matmulBlocked here, where there is no NEON kernel
// (matmul_arm64.go), or the build tag purego leaves it out.
func matmulFast(c, a, b []float32, m, k, n, ldb int) { matmulBlocked(c, a, b, m, k, n, ldb) }
