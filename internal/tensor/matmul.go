package tensor

import "fmt"

// Matrix multiplication (derivations 5 and 6). MatMul checks shapes and makes
// its inputs contiguous; the kernels work on contiguous row-major buffers with
// explicit dimensions (decision D1), so their loops index plain slices. Every
// kernel stays in the code with its own test and benchmark (decision D5).

// MatMul returns the matrix product C = A·B of a 2-D tensor a (m×k) and a 2-D
// tensor b (k×n), as a new contiguous m×n tensor (derivation 5):
//
//	cᵢⱼ = Σₚ aᵢₚ·bₚⱼ,  p = 0 … k−1
//
// Inputs may be views; non-contiguous ones are copied first (decision D1).
// The sum is accumulated in float32 (decision D4); derivation 6 bounds its
// error. For k = 0 every sum is empty, so C is all zeros.
//
// Panics unless a and b are 2-D and a.Shape[1] == b.Shape[0].
func MatMul(a, b *Tensor) *Tensor {
	if len(a.Shape) != 2 || len(b.Shape) != 2 || a.Shape[1] != b.Shape[0] {
		panic(fmt.Sprintf("tensor: cannot multiply %v by %v: want shapes (m,k) and (k,n)", a.Shape, b.Shape))
	}
	m, k, n := a.Shape[0], a.Shape[1], b.Shape[1]
	c := New(m, n)
	// A contiguous tensor's elements are Data[:Size()]; Data itself may be longer.
	matmulNaive(c.Data, a.Contiguous().Data[:m*k], b.Contiguous().Data[:k*n], m, k, n)
	return c
}

// matmulNaive computes C = A·B on row-major buffers: a holds A (m×k), b holds
// B (k×n) and c receives C (m×n), so len(a) = m·k, len(b) = k·n and
// len(c) = m·n. The lengths are not checked; MatMul guarantees them. c is
// overwritten, and must not overlap a or b.
//
// Loop order i-j-k: the inner loop is the dot product of row i of A and
// column j of B, with offsets from strides (k,1) and (n,1) (derivation 1):
//
//	c[i·n+j] = Σₚ a[i·k+p]·b[p·n+j]
//
// It walks B down a column, 4n bytes per step (derivation 5). The sum is
// accumulated in float32, in the order p = 0, 1, …, k−1.
func matmulNaive(c, a, b []float32, m, k, n int) {
	for i := range m {
		for j := range n {
			var s float32
			for p := range k {
				s += a[i*k+p] * b[p*n+j]
			}
			c[i*n+j] = s
		}
	}
}

// matmulIKJ computes C = A·B like matmulNaive (same buffers, lengths and
// overlap rule), with loop order i-k-j (derivation 5). Row i of C is the sum
// of the rows of B, each scaled by one element of row i of A:
//
//	c[i,:] = 0,  then  c[i,:] += a[i,p]·b[p,:]  for p = 0, 1, …, k−1
//
// The inner loop walks a row of B and a row of C sequentially, and its
// iterations are independent: no chain through one accumulator. Each cᵢⱼ
// still gets its terms in the order p = 0, 1, …, k−1, starting from 0, as in
// matmulNaive.
//
// The rows are subslices, so the inner loop indexes them by j alone, with no
// i·n + j to compute, and ranging over ci needs no bounds check on ci[j].
func matmulIKJ(c, a, b []float32, m, k, n int) {
	for i := range m {
		ci := c[i*n : i*n+n] // row i of C
		clear(ci)
		for p, aip := range a[i*k : i*k+k] { // aip = A[i,p]
			bp := b[p*n : p*n+n] // row p of B
			// bp and ci both have length n, but the compiler cannot prove
			// it. This reslice tells it, and drops the bounds check on bp[j].
			bp = bp[:len(ci)]
			for j := range ci {
				ci[j] += aip * bp[j]
			}
		}
	}
}

// tileSize is matmulTiled's block size along every dimension, chosen with
// BenchmarkTileSize (step 8): of 16, 32, 64, 128 and 256, 64 was the fastest
// at every benchmark size from N = 128 up. At N = 64, tiles of 64 and more
// cover the whole matrix, so they do the same work.
const tileSize = 64

// matmulTiled computes C = A·B like matmulNaive (same buffers, lengths and
// overlap rule): it is matmulTiledBy with blocks of tileSize. On the M3 it is
// slower than matmulIKJ, which is not memory-bound (Results, step 8).
func matmulTiled(c, a, b []float32, m, k, n int) {
	matmulTiledBy(c, a, b, m, k, n, tileSize)
}

// matmulTiledBy computes C = A·B like matmulNaive, with the loops of
// matmulIKJ split into blocks of t along i, p and j (derivation 5). With
// I = [i₀, i₀+t), P = [p₀, p₀+t) and J = [j₀, j₀+t), the last block in each
// dimension clipped to the matrix, the outer loops visit the blocks in the
// order i-k-j, and the inner loops add one block product to C:
//
//	c[i,J] += a[i,p]·b[p,J]  for i ∈ I, then p ∈ P
//
// The t×t block b[P,J] is used once for every row i ∈ I, and the segment
// c[i,J] once for every p ∈ P. For t = 64 the blocks of A, B and C take
// 16 KB each, so all three fit in L1 (128 KB) together.
//
// C is cleared first, since each element gets the sums of several blocks P.
// The blocks P come in increasing order, so each cᵢⱼ still gets its terms in
// the order p = 0, 1, …, k−1, starting from 0, as in matmulNaive.
//
// Panics if t < 1.
func matmulTiledBy(c, a, b []float32, m, k, n, t int) {
	if t < 1 {
		panic(fmt.Sprintf("tensor: tile size %d, want at least 1", t))
	}
	clear(c)
	for i0 := 0; i0 < m; i0 += t {
		i1 := min(i0+t, m)
		for p0 := 0; p0 < k; p0 += t {
			p1 := min(p0+t, k)
			for j0 := 0; j0 < n; j0 += t {
				j1 := min(j0+t, n)
				for i := i0; i < i1; i++ {
					ci := c[i*n+j0 : i*n+j1] // c[i,J]
					for p := p0; p < p1; p++ {
						aip := a[i*k+p]
						bp := b[p*n+j0 : p*n+j1] // b[p,J]
						bp = bp[:len(ci)]        // as in matmulIKJ: no bounds check on bp[j]
						for j := range ci {
							ci[j] += aip * bp[j]
						}
					}
				}
			}
		}
	}
}
