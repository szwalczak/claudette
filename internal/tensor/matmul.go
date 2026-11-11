package tensor

import (
	"fmt"
	"runtime"
)

// Matrix multiplication (derivations 5 and 6). MatMul checks shapes and makes
// A contiguous, and B unless the entries of each of its rows are adjacent; the
// kernels work on row-major buffers with explicit dimensions (decision D1), and
// B's row stride (step 7 of tasks/09-inference.md), so their loops index plain
// slices. Every kernel stays in the code with its own test and benchmark
// (decision D5).

// MatMul returns the matrix product C = A·B of a 2-D tensor a (m×k) and a 2-D
// tensor b (k×n), as a new contiguous m×n tensor (derivation 5):
//
//	cᵢⱼ = Σₚ aᵢₚ·bₚⱼ,  p = 0 … k−1
//
// Inputs may be views. A is copied first unless it is contiguous (decision
// D1). B is read where it is if the entries of each of its rows are adjacent,
// its last stride 1, as in the first columns of a wider matrix, the Kᵀ that a
// cache keeps (step 7 of tasks/09-inference.md); otherwise it is copied too.
// The sum is accumulated in float32 (decision D4); derivation 6 bounds its
// error. For k = 0 every sum is empty, so C is all zeros.
//
// It runs the fastest kernel (step 12): matmulFast on one core, which is
// matmulNEON on arm64 (step 13 of tasks/08-tinystories.md) and matmulBlocked
// elsewhere, or matmulParallel on every core once m·k·n reaches parallelMin.
// All of them add the terms of each cᵢⱼ in the order of matmulNaive, so the
// result does not depend on the choice, nor on the number of cores, nor on the
// build tag purego (derivation 6). It may depend on the architecture: arm64
// fuses each step into one multiply-add, rounded once, and amd64 fuses it
// only from GOAMD64=v3 on.
//
// Panics unless a and b are 2-D and a.Shape[1] == b.Shape[0].
func MatMul(a, b *Tensor) *Tensor { return matmul(nil, a, b, true) }

// MatMulSerial is MatMul on the calling goroutine, with matmulFast at every
// size (D7 of tasks/08-tinystories.md): for the products inside a unit of
// ParallelFor, which other goroutines already run in parallel. Its result is
// MatMul's, to the bit. Panics as MatMul does.
func MatMulSerial(a, b *Tensor) *Tensor { return matmul(nil, a, b, false) }

// MatMulInto is MatMul into Reuse(c, m, n), which it returns: the same kernel
// and the same bits, in a buffer that a layer keeps (D10 of
// tasks/08-tinystories.md). Every entry is written, so c's old numbers do not
// matter. Views are read as MatMul reads them, and one that it copies goes
// through Contiguous, which allocates; a layer copies a transposed operand into
// a buffer of its own with TransposeInto instead, and so allocates nothing. c
// must not share memory with a or b. Panics as MatMul does.
func MatMulInto(c, a, b *Tensor) *Tensor { return matmul(c, a, b, true) }

// MatMulSerialInto is MatMulSerial into Reuse(c, m, n), as MatMulInto is
// MatMul's: for the products inside a unit of ParallelFor.
func MatMulSerialInto(c, a, b *Tensor) *Tensor { return matmul(c, a, b, false) }

// matmul is MatMul into Reuse(c, m, n), which may run on every core if
// parallel, and MatMulSerial if not.
func matmul(c, a, b *Tensor, parallel bool) *Tensor {
	if len(a.Shape) != 2 || len(b.Shape) != 2 || a.Shape[1] != b.Shape[0] {
		panic(fmt.Sprintf("tensor: cannot multiply %v by %v: want shapes (m,k) and (k,n)", a.Shape, b.Shape))
	}
	m, k, n := a.Shape[0], a.Shape[1], b.Shape[1]
	c = Reuse(c, m, n)
	kernel := matmulFast
	if parallel && m*k*n >= parallelMin {
		kernel = matmulParallel
	}
	bd, ldb := rowStrided(b)
	// A contiguous tensor's elements are Data[:Size()]; Data itself may be longer.
	kernel(c.Data, a.Contiguous().Data[:m*k], bd, m, k, n, ldb)
	return c
}

// rowStrided returns a matrix t (k×n) as a kernel reads B: row p is
// data[p·ld : p·ld+n]. That is t's own memory if the entries of each row are
// adjacent, its last stride 1, as in a contiguous matrix, the first columns of
// a wider one, whose rows are further apart than n, or a row broadcast down,
// whose rows are 0 apart. Otherwise it is the memory of Contiguous(t), a copy
// whose rows are n apart.
func rowStrided(t *Tensor) (data []float32, ld int) {
	if t.Strides[1] != 1 {
		t = t.Contiguous() // t itself if contiguous, with n ≤ 1 or no entries: Strides[0] still steps a row
	}
	return t.Data, t.Strides[0]
}

// span returns how many elements a matrix of rows×cols, whose rows are ld
// apart, takes from its first to its last, (rows−1)·ld + cols: a buffer's least
// length for it. 0 if the matrix is empty.
func span(rows, cols, ld int) int {
	if rows == 0 || cols == 0 {
		return 0
	}
	return (rows-1)*ld + cols
}

// parallelMin is the size m·k·n from which MatMul runs on every core: 64³,
// about 0.5 MFLOP, 18 µs on one core with matmulBlocked. For smaller products,
// starting the workers and waking their threads costs more than they save
// (step 10). matmulNEON takes 4.5 µs at 64³, where eight workers are 7–11%
// slower than one, and they are 28% faster at 72³ (step 13 of
// tasks/08-tinystories.md).
// That puts the crossing near 68³, as phase 1's rule T₁ > t₀·S/(S − 1) does at
// t₀ ≈ 4 µs, so 64³ stays: a threshold anywhere between costs a few percent on
// the products near it, and none of a training step's are.
const parallelMin = 64 * 64 * 64

// matmulNaive computes C = A·B on row-major buffers: a holds A (m×k), b holds
// B (k×n) with its rows ldb apart, and c receives C (m×n), so len(a) = m·k,
// len(b) ≥ span(k, n, ldb) and len(c) = m·n. Row p of B is
// b[p·ldb : p·ldb+n]: ldb is n for a contiguous B, and more for the first n
// columns of a wider matrix, such as the Kᵀ of a cache (step 7 of
// tasks/09-inference.md). The lengths are not checked; MatMul guarantees them.
// c is overwritten, and must not overlap a or b.
//
// Loop order i-j-k: the inner loop is the dot product of row i of A and
// column j of B, with offsets from strides (k,1) and (ldb,1) (derivation 1):
//
//	c[i·n+j] = Σₚ a[i·k+p]·b[p·ldb+j]
//
// It walks B down a column, 4·ldb bytes per step (derivation 5). The sum is
// accumulated in float32, in the order p = 0, 1, …, k−1.
func matmulNaive(c, a, b []float32, m, k, n, ldb int) {
	for i := range m {
		for j := range n {
			var s float32
			for p := range k {
				s += a[i*k+p] * b[p*ldb+j]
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
// matmulNaive. It is matmulIKJBlock with the whole of C as the block.
func matmulIKJ(c, a, b []float32, m, k, n, ldb int) {
	matmulIKJBlock(c, a, b, k, n, ldb, 0, m, 0, n)
}

// matmulIKJBlock computes the block C[I,J] of C = A·B, for I = [i0, i1) and
// J = [j0, j1), with loop order i-k-j (derivation 5) limited to it:
//
//	c[i,J] = 0,  then  c[i,J] += a[i,p]·b[p,J]  for p = 0, 1, …, k−1
//
// Buffers and overlap rule as in matmulNaive (m is not needed). The block must
// lie inside C, 0 ≤ i0 ≤ i1 ≤ m and 0 ≤ j0 ≤ j1 ≤ n; this is not checked.
// Elements of C outside the block are left unchanged. With I or J empty it
// returns at once: matmulBlocked calls it on an empty J whenever n is a
// multiple of 4.
//
// The rows are subslices, so the inner loop indexes them by j alone, with no
// i·n + j to compute, and ranging over ci needs no bounds check on ci[j].
func matmulIKJBlock(c, a, b []float32, k, n, ldb, i0, i1, j0, j1 int) {
	if j0 == j1 {
		return // the loops below would still run (i1−i0)·k times, on empty rows
	}
	for i := i0; i < i1; i++ {
		ci := c[i*n+j0 : i*n+j1] // c[i,J]
		clear(ci)
		for p, aip := range a[i*k : i*k+k] { // aip = A[i,p]
			bp := b[p*ldb+j0 : p*ldb+j1] // b[p,J]
			// bp and ci both have length j1−j0, but the compiler cannot
			// prove it. This reslice tells it, and drops the bounds check on
			// bp[j].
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
func matmulTiled(c, a, b []float32, m, k, n, ldb int) {
	matmulTiledBy(c, a, b, m, k, n, ldb, tileSize)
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
func matmulTiledBy(c, a, b []float32, m, k, n, ldb, t int) {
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
						bp := b[p*ldb+j0 : p*ldb+j1] // b[p,J]
						bp = bp[:len(ci)]            // as in matmulIKJBlock: no bounds check on bp[j]
						for j := range ci {
							ci[j] += aip * bp[j]
						}
					}
				}
			}
		}
	}
}

// matmulBlocked computes C = A·B like matmulNaive (same buffers, lengths and
// overlap rule), one 4×4 block of C at a time, held in 16 local variables
// that the compiler keeps in registers (derivation 5). For the block of rows
// i…i+3 and columns j…j+3, each step p adds the outer product of a column of
// A and a row of B:
//
//	c[i+r, j+s] += a[i+r, p]·b[p, j+s]  for r, s = 0 … 3
//
// The step loads 8 values and does 16 FMAs; matmulIKJ loads 2 values and
// stores 1 for every FMA. The 16 sums are independent, so the FMAs need not
// wait for one another. Each cᵢⱼ still gets its terms in the order
// p = 0, 1, …, k−1, starting from 0, as in matmulNaive.
//
// When m or n is not a multiple of 4, the rows and columns left over go to
// matmulIKJBlock.
func matmulBlocked(c, a, b []float32, m, k, n, ldb int) {
	matmulBlockedFrom(c, a, b, m, k, n, ldb, 0)
}

// matmulBlockedFrom is matmulBlocked on the columns [j0, n) of C: the 4×4
// blocks from column j0 on, then the columns left over, and the rows left over
// from column j0 on. The columns [0, j0) are left unchanged: matmulNEON's
// assembly has computed them. j0 is a multiple of 4, at most n−n%4; this is not
// checked. At j0 = 0 it is matmulBlocked.
func matmulBlockedFrom(c, a, b []float32, m, k, n, ldb, j0 int) {
	m4, n4 := m-m%4, n-n%4
	for i := 0; i < m4; i += 4 {
		// Rows i…i+3 of A, all of length k, so a0[p] … a3[p] for p < k need
		// no bounds check.
		a0 := a[i*k:][:k]
		a1 := a[(i+1)*k:][:k]
		a2 := a[(i+2)*k:][:k]
		a3 := a[(i+3)*k:][:k]
		for j := j0; j < n4; j += 4 {
			var c00, c01, c02, c03,
				c10, c11, c12, c13,
				c20, c21, c22, c23,
				c30, c31, c32, c33 float32
			for p := range k {
				x0, x1, x2, x3 := a0[p], a1[p], a2[p], a3[p] // a[i…i+3, p]
				// With the end given, the compiler knows the slice is not
				// empty, and skips 4 instructions that keep the pointer of an
				// empty slice from pointing past the end of b.
				bp := (*[4]float32)(b[p*ldb+j : p*ldb+j+4]) // b[p, j…j+3]
				y0, y1, y2, y3 := bp[0], bp[1], bp[2], bp[3]
				c00, c01, c02, c03 = c00+x0*y0, c01+x0*y1, c02+x0*y2, c03+x0*y3
				c10, c11, c12, c13 = c10+x1*y0, c11+x1*y1, c12+x1*y2, c13+x1*y3
				c20, c21, c22, c23 = c20+x2*y0, c21+x2*y1, c22+x2*y2, c23+x2*y3
				c30, c31, c32, c33 = c30+x3*y0, c31+x3*y1, c32+x3*y2, c33+x3*y3
			}
			*(*[4]float32)(c[i*n+j:]) = [4]float32{c00, c01, c02, c03}
			*(*[4]float32)(c[(i+1)*n+j:]) = [4]float32{c10, c11, c12, c13}
			*(*[4]float32)(c[(i+2)*n+j:]) = [4]float32{c20, c21, c22, c23}
			*(*[4]float32)(c[(i+3)*n+j:]) = [4]float32{c30, c31, c32, c33}
		}
	}
	matmulIKJBlock(c, a, b, k, n, ldb, 0, m4, n4, n) // the columns left over
	matmulIKJBlock(c, a, b, k, n, ldb, m4, m, j0, n) // the rows left over
}

// parallelRows is the number of rows of C in each block of matmulParallelBy:
// the height of matmulBlocked's 4×4 block and of matmulNEON's 4×16, so only
// the last block has rows left over. Every 4 rows read all of B whatever the
// block size, so smaller blocks cost only more steps of the counter, and leave
// less work for the slowest core at the end (derivation 5). Of 4, 8, 16 and 32
// rows, 4 was the fastest (step 10).
const parallelRows = 4

// matmulParallel computes C = A·B like matmulNaive (same buffers, lengths and
// overlap rule): it is matmulParallelBy with one worker for each thread the
// Go scheduler runs at once, runtime.GOMAXPROCS(0), 8 on the M3.
func matmulParallel(c, a, b []float32, m, k, n, ldb int) {
	matmulParallelBy(c, a, b, m, k, n, ldb, runtime.GOMAXPROCS(0))
}

// matmulParallelBy computes C = A·B like matmulNaive, with up to w workers
// running matmulFast at once, each on its own blocks of rows of C
// (derivation 5). The rows I = [i₀, i₁) of C need only the same rows of A,
// and all of B:
//
//	c[I,:] = a[I,:]·B
//
// In row-major order these rows are the subslices c[i₀n : i₁n] and
// a[i₀k : i₁k], so matmulFast computes them unchanged. The workers write
// disjoint rows of C and only read A and B, so they need no locks. A worker
// that finishes a block takes the next one from a shared counter, so faster
// cores do more blocks (dynamic scheduling): parallelForBy, whose caller is one
// of the workers, and returns when every block is done.
//
// Each cᵢⱼ is computed by matmulFast, so its terms come in the order
// p = 0, 1, …, k−1, starting from 0, as in matmulNaive.
//
// Panics if w < 1.
func matmulParallelBy(c, a, b []float32, m, k, n, ldb, w int) {
	blocks := (m + parallelRows - 1) / parallelRows
	parallelForBy(blocks, w, func(i int) {
		i0 := i * parallelRows
		i1 := min(i0+parallelRows, m)
		matmulFast(c[i0*n:i1*n], a[i0*k:i1*k], b, i1-i0, k, n, ldb)
	})
}
