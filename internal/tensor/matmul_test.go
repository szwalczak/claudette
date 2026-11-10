package tensor

import (
	"fmt"
	"math"
	"slices"
	"testing"
)

// matmulKernel is a matmul kernel and its name in test and benchmark names.
type matmulKernel struct {
	name string
	f    func(c, a, b []float32, m, k, n int)
}

// matmulKernels lists every matmul kernel (decision D5); BenchmarkMatMul
// runs each one. archKernels are those of the machine's architecture: neon on
// arm64 (matmul_arm64_test.go), none elsewhere.
var matmulKernels = slices.Concat([]matmulKernel{
	{"naive", matmulNaive},
	{"ikj", matmulIKJ},
	{"tiled", matmulTiled},
	{"blocked", matmulBlocked},
}, archKernels, []matmulKernel{
	{"parallel", matmulParallel},
})

// matmulTestKernels are the kernels the tests run: matmulKernels plus
// matmulTiledBy with tiles of 1 (one element per block) and 3 (a clipped
// last block along most dimensions of matmulTestShapes), and matmulParallelBy
// with 1 worker (the caller alone) and 3 (fewer than the blocks of some shapes,
// more than those of others). Naive comes first: TestMatMulKernelsBitForBit
// compares the others with it.
var matmulTestKernels = slices.Concat(matmulKernels,
	kernelsBy("tiled", matmulTiledBy, 1, 3), kernelsBy("parallel", matmulParallelBy, 1, 3))

// kernelsBy returns one kernel for each of the values x: f with its last
// argument set to x, named name followed by x. For matmulTiledBy x is the
// tile size, for matmulParallelBy the number of workers.
func kernelsBy(name string, f func(c, a, b []float32, m, k, n, x int), xs ...int) []matmulKernel {
	kernels := make([]matmulKernel, len(xs))
	for i, x := range xs {
		kernels[i] = matmulKernel{fmt.Sprintf("%s%d", name, x), func(c, a, b []float32, m, k, n int) {
			f(c, a, b, m, k, n, x)
		}}
	}
	return kernels
}

// matmulShape is the shape of a product (m×k)·(k×n), named m×k×n in test
// and benchmark names.
type matmulShape struct{ m, k, n int }

func (s matmulShape) String() string { return fmt.Sprintf("%dx%dx%d", s.m, s.k, s.n) }

// inputs returns row-major A (m×k) and B (k×n) with entries from N(0,1),
// the same for every call with this shape.
func (s matmulShape) inputs() (a, b []float32) {
	r := NewRNG(1)
	return Randn(r, s.m, s.k).Data, Randn(r, s.k, s.n).Data
}

// matmulRef returns C = A·B and |A|·|B| for row-major A (m×k) and B (k×n),
// both computed in float64: the reference for checkMatMul (derivation 6).
// A product of two float32 values is exact in float64 (24 + 24 bits < 53),
// so the only error is in the float64 sums, about 2²⁹ times smaller than the
// float32 bound being checked.
func matmulRef(a, b []float32, m, k, n int) (c, abs []float64) {
	c, abs = make([]float64, m*n), make([]float64, m*n)
	for i := range m {
		for j := range n {
			for p := range k {
				x := float64(a[i*k+p]) * float64(b[p*n+j])
				c[i*n+j] += x
				abs[i*n+j] += math.Abs(x)
			}
		}
	}
	return c, abs
}

// checkMatMul returns nil if got, an m×n result for A·B, is within the error
// bound of derivation 6 at every element:
//
//	|ĉᵢⱼ − cᵢⱼ| ≤ γₖ·(|A|·|B|)ᵢⱼ,  γₖ = k·u / (1 − k·u),  u = 2⁻²⁴
//
// where c and |A|·|B| come from matmulRef. Otherwise it returns an error for
// the first element outside the bound. For k = 0 the bound is 0, so C must be
// exactly zero. The bound does not depend on the summation order, so it
// checks every kernel.
func checkMatMul(got, a, b []float32, m, k, n int) error {
	want, abs := matmulRef(a, b, m, k, n)
	const u = 0x1p-24 // float32 unit roundoff
	gamma := float64(k) * u / (1 - float64(k)*u)
	for i := range m {
		for j := range n {
			x := i*n + j
			diff, bound := math.Abs(float64(got[x])-want[x]), gamma*abs[x]
			// Every comparison with NaN is false, so !(diff ≤ bound) rejects a
			// NaN, while diff > bound would let it through.
			if !(diff <= bound) {
				return fmt.Errorf("c[%d,%d] = %v, want %v ± %.3g", i, j, got[x], want[x], bound)
			}
		}
	}
	return nil
}

// TestMatMulRef checks the reference against a product computed by hand:
//
//	[ 1 −2  3] · [ 7  8]   [ 1·7 − 2·9 + 3·11   1·8 − 2·10 + 3·12]   [ 22  24]
//	[−4  5 −6]   [ 9 10] = [−4·7 + 5·9 − 6·11  −4·8 + 5·10 − 6·12] = [−49 −54]
//	             [11 12]
//
// With the signs dropped, the same sums give |A|·|B| = [[58 64] [139 154]].
func TestMatMulRef(t *testing.T) {
	c, abs := matmulRef([]float32{1, -2, 3, -4, 5, -6}, []float32{7, 8, 9, 10, 11, 12}, 2, 3, 2)
	if want := []float64{22, 24, -49, -54}; !slices.Equal(c, want) {
		t.Errorf("C = %v, want %v", c, want)
	}
	if want := []float64{58, 64, 139, 154}; !slices.Equal(abs, want) {
		t.Errorf("|A|·|B| = %v, want %v", abs, want)
	}
}

// TestCheckMatMul checks that the tolerance is tight enough to catch a
// typical bug. At m = n = 4 and k = 1024, the size used in derivation 6, the
// bound is about 0.04, and skipping one term shifts an element by one product
// of two N(0,1) samples, about 0.6 on average.
func TestCheckMatMul(t *testing.T) {
	const m, k, n = 4, 1024, 4
	a, b := matmulShape{m, k, n}.inputs()
	tests := []struct {
		name    string
		mutate  func(c []float32)
		wantErr bool
	}{
		{"correct", func(c []float32) {}, false},
		{"last term skipped", func(c []float32) { // a loop bound off by one
			for i := range m {
				for j := range n {
					c[i*n+j] -= a[i*k+k-1] * b[(k-1)*n+j]
				}
			}
		}, true},
		{"one NaN", func(c []float32) { c[5] = float32(math.NaN()) }, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c := make([]float32, m*n)
			matmulNaive(c, a, b, m, k, n)
			tt.mutate(c)
			if err := checkMatMul(c, a, b, m, k, n); (err != nil) != tt.wantErr {
				t.Errorf("checkMatMul = %v; want an error: %v", err, tt.wantErr)
			}
		})
	}
}

// matmulTestShapes are the shapes every kernel is tested on. Among them, m
// and n take every remainder mod 4, and values below 4: matmulBlocked's rows
// and columns left over, and no full 4×4 block.
var matmulTestShapes = []matmulShape{
	{1, 1, 1},
	{1, 7, 1},   // a dot product
	{5, 1, 3},   // an outer product: k = 1, one rounding per element
	{1, 13, 17}, // a row vector times a matrix
	{17, 13, 1}, // a matrix times a column vector
	{7, 11, 13}, // primes
	{31, 37, 41},
	{64, 64, 64},  // a multiple of 64
	{65, 63, 127}, // next to multiples of 64
	{3, 1031, 5},  // long dot products: k is a prime above 1024
	{10, 3, 6},    // 4×4 blocks with 2 rows and 2 columns left over
	{5, 0, 6},     // k = 0: C is all zeros
	{0, 5, 3},     // empty C
	{4, 5, 0},
}

// TestMatMulKernels checks every kernel against the float64 reference, with
// the bound from derivation 6. C starts out as NaN, so an element the kernel
// does not write fails the check. The inputs must come out unchanged:
// checkMatMul computes the reference from them after the call, so it would
// accept a kernel that, say, cleared a before using it.
func TestMatMulKernels(t *testing.T) {
	for _, kr := range matmulTestKernels {
		t.Run(kr.name, func(t *testing.T) {
			for _, s := range matmulTestShapes {
				t.Run(s.String(), func(t *testing.T) {
					a, b := s.inputs()
					a0, b0 := slices.Clone(a), slices.Clone(b)
					c := slices.Repeat([]float32{float32(math.NaN())}, s.m*s.n)
					kr.f(c, a, b, s.m, s.k, s.n)
					if !slices.Equal(a, a0) || !slices.Equal(b, b0) {
						t.Error("the kernel changed its inputs")
					}
					if err := checkMatMul(c, a, b, s.m, s.k, s.n); err != nil {
						t.Error(err)
					}
				})
			}
		})
	}
}

// TestMatMulKernelsBitForBit checks the prediction of derivation 6. Every
// kernel adds the terms of each cᵢⱼ in the order p = 0, 1, …, k−1, starting
// from 0, and the compiler treats each x*y + z the same way (on arm64 it
// fuses it into one FMADDS), so every kernel gives naive's result bit for
// bit. Correctness rests on TestMatMulKernels: a kernel that fails only here
// sums in another order or rounds differently.
func TestMatMulKernelsBitForBit(t *testing.T) {
	for _, kr := range matmulTestKernels[1:] { // all but naive, the first
		t.Run(kr.name, func(t *testing.T) {
			for _, s := range matmulTestShapes {
				a, b := s.inputs()
				want, got := make([]float32, s.m*s.n), make([]float32, s.m*s.n)
				matmulNaive(want, a, b, s.m, s.k, s.n)
				kr.f(got, a, b, s.m, s.k, s.n)
				if differ := bitDiffs(got, want); differ > 0 {
					t.Errorf("%v: %d of %d elements differ from naive", s, differ, len(got))
				}
			}
		})
	}
}

// bitDiffs returns how many elements of got and want, of equal length, differ
// in their bits. Bits, not values: == would equate −0 with +0.
func bitDiffs(got, want []float32) int {
	differ := 0
	for x := range got {
		if math.Float32bits(got[x]) != math.Float32bits(want[x]) {
			differ++
		}
	}
	return differ
}

// sentinel is a NaN with a payload, 0x7fc0dead. The hardware's NaNs have none
// (0x7fc00000), so no product of the tests gives these bits. A test fills C
// with it, and so sees which elements a kernel writes.
var sentinel = math.Float32frombits(0x7fc0dead)

// checkWritten returns nil if got, an m×n result, holds want's bits where
// written(i, j) holds and sentinel's everywhere else. Otherwise it returns an
// error for the first element that does not.
func checkWritten(got, want []float32, m, n int, written func(i, j int) bool) error {
	for i := range m {
		for j := range n {
			x := sentinel
			if written(i, j) {
				x = want[i*n+j]
			}
			if g := got[i*n+j]; math.Float32bits(g) != math.Float32bits(x) {
				return fmt.Errorf("c[%d,%d] = %v (%#08x), want %v (%#08x)",
					i, j, g, math.Float32bits(g), x, math.Float32bits(x))
			}
		}
	}
	return nil
}

// edgeShapes are the shapes of the tests of the kernels' edges: every m from
// 0 to 9 and n from 0 to 37 at k = 0, 1, 2 and 19. So no block of 4 rows, one
// and two of them, no block of 16 columns, one and two, and every remainder of
// m mod 4 and of n mod 16.
func edgeShapes() []matmulShape {
	var shapes []matmulShape
	for _, k := range []int{0, 1, 2, 19} {
		for m := range 10 {
			for n := range 38 {
				shapes = append(shapes, matmulShape{m, k, n})
			}
		}
	}
	return shapes
}

// TestMatMulBlockedFrom checks the part of matmulBlocked that matmulNEON
// calls: from every column j0 that is a multiple of 4, it gives
// matmulBlocked's bits everywhere but the block of rows [0, m−m%4) and columns
// [0, j0), which it leaves as it was. An element that matmulNEON wrote twice,
// once in its assembly and once here, would get the same bits both times, so
// only C filled with the sentinel shows it.
func TestMatMulBlockedFrom(t *testing.T) {
	for _, s := range edgeShapes() {
		a, b := s.inputs()
		want := make([]float32, s.m*s.n)
		matmulBlocked(want, a, b, s.m, s.k, s.n)
		m4 := s.m - s.m%4
		for j0 := 0; j0 <= s.n-s.n%4; j0 += 4 {
			got := slices.Repeat([]float32{sentinel}, s.m*s.n)
			matmulBlockedFrom(got, a, b, s.m, s.k, s.n, j0)
			if err := checkWritten(got, want, s.m, s.n, func(i, j int) bool { return i >= m4 || j >= j0 }); err != nil {
				t.Errorf("%v from column %d: %v", s, j0, err)
			}
		}
	}
}

// TestMatMulDispatch runs MatMul just below parallelMin, where it uses
// matmulFast, and at it, where it uses matmulParallel. Either way the
// result is naive's bit for bit (derivation 6); which kernel ran shows only
// in the speed.
func TestMatMulDispatch(t *testing.T) {
	const n = 64
	m := parallelMin / (n * n)
	for _, s := range []matmulShape{{m - 1, n, n}, {m, n, n}} {
		t.Run(s.String(), func(t *testing.T) {
			a, b := s.inputs()
			want := make([]float32, s.m*s.n)
			matmulNaive(want, a, b, s.m, s.k, s.n)
			got := MatMul(FromSlice(a, s.m, s.k), FromSlice(b, s.k, s.n))
			if differ := bitDiffs(got.Data, want); differ > 0 {
				t.Errorf("%d of %d elements differ from naive", differ, len(want))
			}
		})
	}
}

// TestMatMul checks the wrapper: shapes, views as inputs, and empty
// dimensions. The values are small integers, so float32 holds every product
// and sum exactly.
func TestMatMul(t *testing.T) {
	tests := []struct {
		name      string
		a, b      *Tensor
		wantShape []int
		wantData  []float32
	}{
		// The product from TestMatMulRef.
		{"(2,3)·(3,2)", FromSlice([]float32{1, -2, 3, -4, 5, -6}, 2, 3), FromSlice([]float32{7, 8, 9, 10, 11, 12}, 3, 2),
			[]int{2, 2}, []float32{22, 24, -49, -54}},
		// [[0 3] [1 4] [2 5]] · [[1] [10]]: the strided view is copied first.
		{"strided (3,2)·(2,1)", transposedView(), FromSlice([]float32{1, 10}, 2, 1), []int{3, 1}, []float32{30, 41, 52}},
		{"(1,1)·(1,1)", FromSlice([]float32{3}, 1, 1), FromSlice([]float32{-2}, 1, 1), []int{1, 1}, []float32{-6}},
		{"k = 0", New(2, 0), New(0, 3), []int{2, 3}, []float32{0, 0, 0, 0, 0, 0}},
		{"m = 0", New(0, 3), New(3, 2), []int{0, 2}, nil},
		{"n = 0", New(2, 3), New(3, 0), []int{2, 0}, nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			checkTensor(t, MatMul(tt.a, tt.b), tt.wantShape, tt.wantData)
		})
	}
}

func TestMatMulPanics(t *testing.T) {
	testPanics(t, []panicCase{
		{"inner dimensions differ", func() { MatMul(New(2, 3), New(2, 3)) }},
		{"a is 1-D", func() { MatMul(New(3), New(3, 2)) }},
		{"b is 1-D", func() { MatMul(New(2, 3), New(3)) }},
		{"b is 3-D", func() { MatMul(New(2, 3), New(3, 2, 1)) }},
		{"scalars", func() { MatMul(New(), New()) }},
		// With m > 0 either would loop forever, as i₀ += t never reaches m. With
		// m = 0 a missing check fails fast instead: there is no panic.
		{"tile size 0", func() { matmulTiledBy(nil, nil, nil, 0, 0, 0, 0) }},
		{"negative tile size", func() { matmulTiledBy(nil, nil, nil, 0, 0, 0, -1) }},
		// Without the check, the caller would do all the work alone.
		{"0 workers", func() { matmulParallelBy(nil, nil, nil, 0, 0, 0, 0) }},
	})
}

// benchmarkShapes are the sizes from the benchmark protocol: square
// N = 64 … 2048, which crosses the cache sizes, and an MLP layer,
// (2048×256)·(256×1024).
var benchmarkShapes = []matmulShape{
	{64, 64, 64}, {128, 128, 128}, {256, 256, 256}, {512, 512, 512},
	{1024, 1024, 1024}, {2048, 2048, 2048},
	{2048, 256, 1024},
}

// BenchmarkMatMul runs every kernel on the sizes from the benchmark protocol.
func BenchmarkMatMul(b *testing.B) {
	benchmarkKernels(b, matmulKernels, benchmarkShapes)
}

// BenchmarkTileSize sweeps matmulTiled's tile size around the 64 that
// derivation 5 suggests (step 8). Its name leaves out MatMul, so the
// benchmark protocol (-bench MatMul) skips it.
func BenchmarkTileSize(b *testing.B) {
	benchmarkKernels(b, kernelsBy("tiled", matmulTiledBy, 16, 32, 64, 128, 256), benchmarkShapes)
}

// BenchmarkWorkers measures matmulParallelBy's speedup over matmulFast, the
// kernel that each of its workers runs, with 1, 2, 4 and 8 workers (step 10;
// matmulFast was matmulBlocked then). Besides the protocol sizes it runs
// N = 32 and 48, between which parallelism starts to pay off. Like
// BenchmarkTileSize, the benchmark protocol skips it.
func BenchmarkWorkers(b *testing.B) {
	kernels := slices.Concat([]matmulKernel{{"fast", matmulFast}},
		kernelsBy("parallel", matmulParallelBy, 1, 2, 4, 8))
	benchmarkKernels(b, kernels, slices.Concat([]matmulShape{{32, 32, 32}, {48, 48, 48}}, benchmarkShapes))
}

// benchmarkKernels runs each kernel on each of the shapes. Besides ns/op it
// reports GFLOPS, 2·m·k·n per product (derivation 5); after the loop, b.N
// holds the total number of iterations.
func benchmarkKernels(b *testing.B, kernels []matmulKernel, shapes []matmulShape) {
	for _, kr := range kernels {
		b.Run(kr.name, func(b *testing.B) {
			for _, s := range shapes {
				b.Run(s.String(), func(b *testing.B) {
					x, y := s.inputs() // not a, b: b is the benchmark
					c := make([]float32, s.m*s.n)
					for b.Loop() {
						kr.f(c, x, y, s.m, s.k, s.n)
					}
					flops := 2 * float64(s.m) * float64(s.k) * float64(s.n)
					b.ReportMetric(flops*float64(b.N)/b.Elapsed().Seconds()/1e9, "GFLOPS")
				})
			}
		})
	}
}
