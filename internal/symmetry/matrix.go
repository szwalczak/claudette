package symmetry

import (
	"fmt"
	"math"

	"tolk/internal/tensor"
)

// The small dense matrices of the package: row-major float64, k ≤ a few
// hundred, plain loops.

// Haar returns a k×k orthogonal matrix drawn from Haar measure on O(k): a
// Gaussian matrix of k² draws of rng.Normal (row-major), whose columns are
// orthonormalized in order by Gram–Schmidt, each twice. That is the QR
// decomposition of the Gaussian matrix with R's diagonal positive, which
// makes Q Haar (Mezzadri 2007, from memory); a QR that leaves R's signs to
// the algorithm does not. QᵀQ = I within about k·u.
//
// Panics unless k ≥ 1.
func Haar(rng *tensor.RNG, k int) []float64 {
	if k < 1 {
		panic(fmt.Sprintf("symmetry: Haar: k = %d, want k ≥ 1", k))
	}
	q := make([]float64, k*k)
	for i := range q {
		q[i] = rng.Normal()
	}
	col := make([]float64, k)
	for j := range k {
		for e := range k {
			col[e] = q[e*k+j]
		}
		orthogonalize(col, q, k, k, j)
		n := norm(col)
		for e := range k {
			q[e*k+j] = col[e] / n
		}
	}
	return q
}

// gaussian returns n draws of rng.Normal times scale.
func gaussian(rng *tensor.RNG, n int, scale float64) []float64 {
	x := make([]float64, n)
	for i := range x {
		x[i] = scale * rng.Normal()
	}
	return x
}

// identity returns the k×k identity matrix.
func identity(k int) []float64 {
	m := make([]float64, k*k)
	for i := range k {
		m[i*k+i] = 1
	}
	return m
}

// transpose returns the c×r transpose of the r×c matrix a.
func transpose(a []float64, r, c int) []float64 {
	t := make([]float64, r*c)
	for i := range r {
		for j := range c {
			t[j*r+i] = a[i*c+j]
		}
	}
	return t
}

// mul returns a·b for a n×k and b k×m, all row-major.
func mul(a, b []float64, n, k, m int) []float64 {
	c := make([]float64, n*m)
	for i := range n {
		for p := range k {
			x := a[i*k+p]
			for j := range m {
				c[i*m+j] += x * b[p*m+j]
			}
		}
	}
	return c
}

// dot returns Σ a_i·b_i over two slices of one length.
func dot(a, b []float64) float64 {
	var s float64
	for i := range a {
		s += a[i] * b[i]
	}
	return s
}

// norm returns the Euclidean (Frobenius) norm of a.
func norm(a []float64) float64 { return math.Sqrt(dot(a, a)) }

// orthogonalize removes from x (r numbers) its parts along columns 0 … j−1 of
// the r×c matrix w, twice (Gram–Schmidt's "twice is enough"), and leaves x
// unnormalized.
func orthogonalize(x, w []float64, r, c, j int) {
	for range 2 {
		for i := range j {
			var dot float64
			for e := range r {
				dot += w[e*c+i] * x[e]
			}
			for e := range r {
				x[e] -= dot * w[e*c+i]
			}
		}
	}
}
