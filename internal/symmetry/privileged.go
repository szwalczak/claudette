package symmetry

import (
	"fmt"

	"tolk/internal/dataset"
	"tolk/internal/gpt"
	"tolk/internal/tensor"
)

// Step 4 of tasks/12c-symmetry.md: is a head's basis privileged? A k×k Gram
// matrix of a head, S = XᵀX or R = Y·Yᵀ of either pair, turns as Qᵀ·S·Q under
// the compact part O(k) of the pair's symmetry. Its eigenvalues do not see the
// basis; its diagonal, the squared norms of the hidden coordinates, does.
// Derivation 6 weighs the diagonal's spread against what a basis drawn from
// Haar measure gives, and the kurtosis of a head's value coordinates on text
// says the same of its activations.

// Ratio returns derivation 6's statistic of the symmetric k×k matrix s:
//
//	ρ = V_diag / ((2/(k+2))·V_s),   s̄ = tr s/k
//	V_diag = (1/k)·Σ_j (s_jj − s̄)²,   V_s = (1/k)·‖s − s̄·I‖²_F
//
// V_s is the variance of s's eigenvalues, read without them: s − s̄·I is
// symmetric with eigenvalues s_i − s̄, so its squared Frobenius norm is their
// sum of squares. Under any law of s that s ↦ Qᵀ·s·Q keeps, Q Haar on O(k),
// E ρ = 1 (derivation 6). The diagonal of s − s̄·I is part of its entries, so
// 0 ≤ ρ ≤ (k+2)/2: ρ = (k+2)/2 exactly when s is diagonal (the entries off it
// are 0, and ρ is computed as (k+2)/2 · dg/(dg + off) with off their sum of
// squares), and ρ = 0 when its diagonal is constant. Scaling s, adding c·I to
// it or turning it by a signed permutation leaves ρ, to rounding. Every entry
// is read, so a matrix symmetric to rounding gives ρ to rounding. NaN when
// s = c·I, k = 1 among them: dg = off = 0, and every basis is alike.
//
// Panics unless k ≥ 1 and len(s) = k².
func Ratio(s []float64, k int) float64 {
	if k < 1 || len(s) != k*k {
		panic(fmt.Sprintf("symmetry: Ratio: %d numbers for k = %d, want k ≥ 1 and k²", len(s), k))
	}
	var tr float64
	for j := range k {
		tr += s[j*k+j]
	}
	mean := tr / float64(k)
	var dg, off float64
	for i := range k {
		for j := range k {
			if i == j {
				d := s[i*k+i] - mean
				dg += d * d
			} else {
				off += s[i*k+j] * s[i*k+j]
			}
		}
	}
	return ratio(dg, dg+off, k)
}

// ratio returns derivation 6's ρ = (k+2)/2 · dg/vs from the diagonal's sum of
// squared deviations dg and the eigenvalues' vs, both about s̄: Ratio's and
// RatioNull.Of's one formula.
func ratio(dg, vs float64, k int) float64 { return float64(k+2) / 2 * dg / vs }

// PairRatios returns derivation 6's statistic under RoPE's torus for each
// pair of channels l = (2l, 2l+1) of the symmetric k×k matrix s, k even. A
// turn of the pair by α takes its 2×2 diagonal block [[a, c], [c, b]] to one
// whose half-difference of the diagonal is r·cos(2α + α₀), with h = (a − b)/2
// and r² = h² + c², so
//
//	ρ_l = h² / (r²/2) = 2h² / (h² + c²) ∈ [0, 2]
//
// 2 exactly for a diagonal block, 0 for a constant diagonal. Under a uniform
// α, ρ_l = 2·cos²ψ with ψ uniform: mean 1 and variance 1/2 exactly
// (E cos⁴ψ = 3/8), the null of a torus that nothing privileges. c is the mean
// of the block's two entries off its diagonal. NaN for a block that is a
// multiple of I.
//
// Panics unless k ≥ 2 is even and len(s) = k².
func PairRatios(s []float64, k int) []float64 {
	if k < 2 || k%2 != 0 || len(s) != k*k {
		panic(fmt.Sprintf("symmetry: PairRatios: %d numbers for k = %d, want k ≥ 2 even and k²", len(s), k))
	}
	out := make([]float64, k/2)
	for l := range out {
		p, q := 2*l, 2*l+1
		h := (s[p*k+p] - s[q*k+q]) / 2
		c := (s[p*k+q] + s[q*k+p]) / 2
		out[l] = 2 * h * h / (h*h + c*c)
	}
	return out
}

// RatioNull is derivation 6's null for k×k Gram matrices: n rotations drawn
// once from Haar measure on O(k), against which any number of matrices are
// weighed, each by the same draws.
type RatioNull struct {
	K  int
	qs [][]float64 // the rotations, each k×k
}

// NewRatioNull draws n rotations of O(k) from rng by Haar, one after the
// other.
//
// Panics unless k ≥ 1 and n ≥ 2.
func NewRatioNull(rng *tensor.RNG, k, n int) *RatioNull {
	if k < 1 || n < 2 {
		panic(fmt.Sprintf("symmetry: NewRatioNull: k = %d and n = %d, want k ≥ 1 and n ≥ 2", k, n))
	}
	z := &RatioNull{K: k, qs: make([][]float64, n)}
	for i := range z.qs {
		z.qs[i] = Haar(rng, k)
	}
	return z
}

// Of returns n draws of ρ(Qᵀ·s·Q), Q Haar: the law of Ratio given s's
// eigenvalues, which is what a basis drawn from Haar measure gives, one draw
// for each of z's rotations, in their order. With s = U·Λ·Uᵀ (Eigen),
// Qᵀ·s·Q = Q′ᵀ·Λ·Q′ with Q′ = UᵀQ, which is Haar when Q is (the measure is
// invariant under left multiplication); so Of turns Λ by z's rotations Q′
// themselves, whose diagonal is Σ_i λ_i·Q′_ij², k² a draw rather than k³.
// Their mean is 1 within its Monte Carlo error √(Var/n), since E ρ = 1
// exactly (derivation 6). V_s is the variance of the λ_i, which every draw
// shares. NaN in every draw when the λ_i are all equal.
//
// Panics unless len(s) = K², and as Eigen does unless s is symmetric to the
// bit and finite.
func (z *RatioNull) Of(s []float64) []float64 {
	k := z.K
	if len(s) != k*k {
		panic(fmt.Sprintf("symmetry: RatioNull.Of: %d numbers, want K² = %d", len(s), k*k))
	}
	vals, _ := Eigen(s, k)
	var mean float64
	for _, v := range vals {
		mean += v
	}
	mean /= float64(k)
	var vs float64
	for _, v := range vals {
		vs += (v - mean) * (v - mean)
	}
	out := make([]float64, len(z.qs))
	d := make([]float64, k)
	for n, q := range z.qs {
		clear(d)
		for i, v := range vals {
			row := q[i*k : (i+1)*k]
			for j, x := range row {
				d[j] += v * x * x
			}
		}
		var dg float64
		for _, x := range d {
			dg += (x - mean) * (x - mean)
		}
		out[n] = ratio(dg, vs, k)
	}
	return out
}

// Kurtosis returns the mean, over the rows of v (rows×k, row-major) that are
// not 0, of each row's excess kurtosis about 0 across its k coordinates:
//
//	κ(x) = k·Σ_i x_i⁴ / (Σ_i x_i²)² − 3 ∈ [−2, k − 3]
//
// −2 when every |x_i| is equal, k − 3 when one coordinate holds the row. It is
// about 0, not about the row's mean, so that its null is exact: for x turned
// by Q Haar, x/‖x‖ is uniform on the unit sphere, E u_i⁴ = 3/(k(k+2))
// (derivation 6), and E κ = −6/(k+2) for every x ≠ 0 (KurtosisNull). The
// measure of a privileged basis that the replication of Elhage et al. reports
// (the kurtosis of a vector's coordinates, averaged over tokens), about 0.
// NaN when every row is 0.
//
// Panics unless k ≥ 1 and len(v) is a multiple of k.
func Kurtosis(v []float64, k int) float64 {
	if k < 1 || len(v)%k != 0 {
		panic(fmt.Sprintf("symmetry: Kurtosis: %d numbers for k = %d, want k ≥ 1 dividing them", len(v), k))
	}
	var a kurtMean
	for r := 0; r < len(v); r += k {
		a.add(kurtosis(v[r : r+k]))
	}
	return a.mean()
}

// KurtosisNull returns −6/(k+2), the mean of Kurtosis over a basis drawn from
// Haar measure on O(k), for any rows.
func KurtosisNull(k int) float64 { return -6 / float64(k+2) }

// kurtMean is Kurtosis's mean over rows, kept as its sum and its count.
type kurtMean struct {
	sum  float64
	rows int
}

// add adds a row's κ, unless ok is false: a row of 0, which has none.
func (a *kurtMean) add(k float64, ok bool) {
	if ok {
		a.sum, a.rows = a.sum+k, a.rows+1
	}
}

// mean returns the mean of the rows added: NaN if there were none.
func (a kurtMean) mean() float64 { return a.sum / float64(a.rows) }

// kurtosis returns κ(x) of Kurtosis and true, or false when x is 0.
func kurtosis[F number](x []F) (float64, bool) {
	var s2, s4 float64
	for _, v := range x {
		q := float64(v) * float64(v)
		s2 += q
		s4 += q * q
	}
	if s2 == 0 {
		return 0, false
	}
	return float64(len(x))*s4/(s2*s2) - 3, true
}

// ValueKurtosis runs m on each of windows alone, at evaluation (no masks),
// and returns Kurtosis over the rows of all of them, each row once:
//
//   - heads[i]: of head i's value coordinates v = LN₁(x)·W_V + b_V, in Heads'
//     order, k = d_h: LN₁'s float32 output times the head's values pair
//     X = [W_V; b_V] in float64 (valueRow);
//   - stream[l]: of the residual stream x that enters block l, k = d.
//
// The embedding is gpt's own, C[x] + P[pos] (C[x] with RoPE), pos counted from
// 0 in each window. It runs the model's layers one by one (Tok, Pos, each
// LN₁ and each Block's Forward), so like gpt.Model.Inspect it is called
// between runs: the layers keep this call's inputs until the next pass
// overwrites them. A block's heads run on every core, each head a unit that
// sums its rows in order, so the numbers are the same at any number of
// workers.
//
// Panics as Heads does, and unless there is a window and every window holds
// 1 to T ids, each in [0, V).
func ValueKurtosis(m *gpt.Model, windows [][]uint16) (heads, stream []float64) {
	checkWindows(m.Config, windows)
	hs := Heads(m)
	c := m.Config
	d, dh := c.D, c.D/c.Heads
	hk, sk := make([]kurtMean, len(hs)), make([]kurtMean, len(m.Blocks))
	for _, w := range windows {
		t := len(w)
		x := embed(m, w)
		for l, b := range m.Blocks {
			for r := range t {
				sk[l].add(kurtosis(x.Data[r*d : (r+1)*d]))
			}
			n := b.LN1.Forward(x, true).Data
			tensor.ParallelFor(c.Heads, func(h int) {
				i := l*c.Heads + h
				v := make([]float64, dh)
				for r := range t {
					valueRow(v, n[r*d:(r+1)*d], hs[i].Values.X)
					hk[i].add(kurtosis(v))
				}
			})
			x = b.Forward(x, t, nil)
		}
	}
	return means(hk), means(sk)
}

// ValWindows returns the windows of ValueKurtosis from the runs of a
// corpus's val, runs of ids's positions: the first min(len, t) ids of every
// s-th run, s the stride that spreads rows rows over all of them, until rows
// rows are taken or the runs end. Each window is a slice of ids (step 4 of
// tasks/12c-symmetry.md).
func ValWindows(ids []uint16, runs []dataset.Range, t, rows int) [][]uint16 {
	total := 0
	for _, r := range runs {
		total += min(r.Hi-r.Lo, t)
	}
	stride := max(1, total/rows)
	var ws [][]uint16
	n := 0
	for i := 0; i < len(runs) && n < rows; i += stride {
		r := runs[i]
		w := ids[r.Lo : r.Lo+min(r.Hi-r.Lo, t)]
		ws, n = append(ws, w), n+len(w)
	}
	return ws
}

// checkWindows panics unless windows holds a window and each holds 1 to c.T
// ids, each in [0, c.V): ValueKurtosis's check, before any pass.
func checkWindows(c gpt.Config, windows [][]uint16) {
	if len(windows) == 0 {
		panic("symmetry: ValueKurtosis: no windows, want at least one")
	}
	for i, w := range windows {
		if len(w) < 1 || len(w) > c.T {
			panic(fmt.Sprintf("symmetry: ValueKurtosis: window %d of %d ids, want 1 to T = %d", i, len(w), c.T))
		}
		for _, id := range w {
			if int(id) >= c.V {
				panic(fmt.Sprintf("symmetry: ValueKurtosis: id %d in window %d, want < V = %d", id, i, c.V))
			}
		}
	}
}

// embed returns gpt's embedding of the window w: C[w] + P[0 … t−1], or C[w]
// with RoPE, which has no table of positions. C[w] is Tok's own tensor until
// its next Forward; the sum is a new one.
func embed(m *gpt.Model, w []uint16) *tensor.Tensor {
	ids, pos := make([]int, len(w)), make([]int, len(w))
	for j, id := range w {
		ids[j], pos[j] = int(id), j
	}
	x := m.Tok.Forward(ids, 1)
	if m.Pos != nil {
		x = tensor.Add(x, m.Pos.Forward(pos, 1))
	}
	return x
}

// valueRow writes v = [n 1]·X into v (d_h numbers) for one row n of LN₁'s
// output (d numbers) and a head's values pair X ((d+1)×d_h): b_V, X's last
// row, plus n_j times X's row j for j in order.
func valueRow(v []float64, n []float32, x []float64) {
	dh := len(v)
	copy(v, x[len(n)*dh:])
	for j, a := range n {
		row := x[j*dh : (j+1)*dh]
		for q := range v {
			v[q] += float64(a) * row[q]
		}
	}
}

// means returns the mean of each accumulator.
func means(acc []kurtMean) []float64 {
	out := make([]float64, len(acc))
	for i, a := range acc {
		out[i] = a.mean()
	}
	return out
}
