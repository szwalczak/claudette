package symmetry

import (
	"fmt"
	"math"
	"math/cmplx"
	"testing"

	"tolk/internal/optim"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// D11's experiment at η = 0.1 (tasks/12c-symmetry.md, "D11 at η = 0.1"): what
// makes the toy's flux and its turned law. Free runs whose v̂ or noise is
// replaced (TestD11Interventions, TestD11Laws, TestD11OrbitPart), the drift
// measured free of the jitter's bias (TestD11Drift), its theory in b₁'s model
// (TestD11ColumnsTheory, TestD11ColumnsMomentum) and in Adam's, refined one
// assumption at a time (TestD11AdamTheory, TestD11Scale), and runs whose angle
// is pinned (TestD11Pinned, TestD11PinnedParts). Each logs the numbers that
// the notes give.

// What stands in Adam's v̂ in a free run, and its name in the logs.
const (
	vAdam     = iota // Adam's own EMA of g²
	vColumns         // b₁'s model: σ²G_kk/B, the column norms alone
	vIsserlis        // E[g²] at θ, per coordinate, exactly
)

var modelName = [...]string{vAdam: "adam", vColumns: "columns", vIsserlis: "isserlis"}

// d11Runs is the number of free runs of a case, run in parallel.
const d11Runs = 32

// alignedToy is the toy with U turned by α in the plane (e₁, e₂), W = (e₁, e₂).
func alignedToy(alpha float64) *Toy {
	c, s := math.Cos(alpha), math.Sin(alpha)
	t := &Toy{N: 4, M: 4, S: [2]float64{2, 1}, Sigma: 1, Batch: 8,
		U: []float64{c, -s, s, c, 0, 0, 0, 0}, W: []float64{1, 0, 0, 1, 0, 0, 0, 0}}
	t.Target = make([]float64, 16)
	for i := range 4 {
		for j := range 4 {
			t.Target[i*4+j] = t.S[0]*t.U[i*2]*t.W[j*2] + t.S[1]*t.U[i*2+1]*t.W[j*2+1]
		}
	}
	return t
}

// modelV writes a model's v at θ into v, model vColumns or vIsserlis. b₁'s
// model is σ²·G_kk/B: (G_O)_kk on V's column k, (G_V)_kk on O's row k, G_O =
// O·Oᵀ, G_V = Vᵀ·V. Isserlis's is a batch's E[g²], coordinate by coordinate:
// with E = V·O − M* and μ the population's gradient, V's (i, k) has μ²(1 +
// 1/B) + (σ² + ‖E_i‖²)·(G_O)_kk/B and O's (k, j) has μ²(1 + 1/B) +
// (‖(VᵀE)_k‖² + σ²(G_V)_kk)/B; with the noise Gaussian (gauss), μ² + σ²G_kk/B.
func modelV(t *Toy, theta, v []float64, model int, gauss bool) {
	vv, o := t.split(theta)
	n, m, b := t.N, t.M, float64(t.Batch)
	s2 := t.Sigma * t.Sigma
	var gO, gV [2]float64
	for k := range 2 {
		for j := range m {
			gO[k] += o[k*m+j] * o[k*m+j]
		}
		for i := range n {
			gV[k] += vv[2*i+k] * vv[2*i+k]
		}
	}
	if model == vColumns {
		for i := range n {
			for k := range 2 {
				v[2*i+k] = s2 * gO[k] / b
			}
		}
		for k := range 2 {
			for j := range m {
				v[2*n+k*m+j] = s2 * gV[k] / b
			}
		}
		return
	}
	e := make([]float64, n*m)
	for i := range n {
		for j := range m {
			e[i*m+j] = vv[2*i]*o[j] + vv[2*i+1]*o[m+j] - t.Target[i*m+j]
		}
	}
	for i := range n {
		var eet float64
		for j := range m {
			eet += e[i*m+j] * e[i*m+j]
		}
		for k := range 2 {
			var mu float64
			for j := range m {
				mu += e[i*m+j] * o[k*m+j]
			}
			if gauss {
				v[2*i+k] = mu*mu + s2*gO[k]/b
			} else {
				v[2*i+k] = mu*mu*(1+1/b) + (s2+eet)*gO[k]/b
			}
		}
	}
	for k := range 2 {
		ve := make([]float64, m) // row k of Vᵀ·E
		for j := range m {
			for i := range n {
				ve[j] += vv[2*i+k] * e[i*m+j]
			}
		}
		var veev float64
		for j := range m {
			veev += ve[j] * ve[j]
		}
		for j := range m {
			if gauss {
				v[2*n+k*m+j] = ve[j]*ve[j] + s2*gV[k]/b
			} else {
				v[2*n+k*m+j] = ve[j]*ve[j]*(1+1/b) + (veev+s2*gV[k])/b
			}
		}
	}
}

// gaussGrad writes the population's gradient plus Jᵀζ into r.g, ζ ~ N(0,
// (σ²/B)·I_{nm}) drawn from the run's batches: Gaussian noise of covariance
// (σ²/B)·GN(θ), the theory's, without the batch's E-terms or its kurtosis.
// G_V gains Z·Oᵀ and G_O gains Vᵀ·Z.
func gaussGrad(r *ToyRun) {
	t := r.Toy
	t.FullGrad(r.Theta, r.g)
	v, o := t.split(r.Theta)
	gv, gom := t.split(r.g)
	n, m := t.N, t.M
	c := t.Sigma / math.Sqrt(float64(t.Batch))
	for i := range n {
		for j := range m {
			z := c * r.data.Normal()
			for k := range 2 {
				gv[2*i+k] += z * o[k*m+j]
				gom[k*m+j] += v[2*i+k] * z
			}
		}
	}
}

// d11Step is ToyRun.Step for AdamW with v̂ from the model (Adam's own for
// vAdam; vm is the buffer of the others) and the batch's noise Gaussian when
// gauss. It returns the step's component along the orbit, ⟨Δθ, T_J⟩/‖T_J‖²,
// T_J = (V·J, −J·O), with T_J at the step's start (Itô) and at its midpoint
// (Stratonovich; T_J is linear in θ).
func d11Step(r *ToyRun, eta float64, model int, gauss bool, vm []float64) (ito, mid float64) {
	t := r.Toy
	if gauss {
		gaussGrad(r)
	} else {
		t.Sample(r.data, r.xs, r.ys)
		t.Grad(r.Theta, r.xs, r.ys, r.g)
	}
	if model != vAdam {
		modelV(t, r.Theta, vm, model, gauss)
	}
	// T_J: V·J has columns (v₂, −v₁); −J·O has rows (o₂, −o₁).
	v, o := t.split(r.Theta)
	n, m := t.N, t.M
	tj := make([]float64, len(r.Theta))
	for i := range n {
		tj[2*i], tj[2*i+1] = v[2*i+1], -v[2*i]
	}
	for j := range m {
		tj[2*n+j], tj[2*n+m+j] = o[m+j], -o[j]
	}
	r.T++
	op := r.Opt
	c1, c2 := 1-math.Pow(op.Beta1, float64(r.T)), 1-math.Pow(op.Beta2, float64(r.T))
	var dot, nn float64
	delta := make([]float64, len(r.Theta))
	for i, g := range r.g {
		r.m[i] = op.Beta1*r.m[i] + (1-op.Beta1)*g
		var vh float64
		if model == vAdam {
			r.v[i] = op.Beta2*r.v[i] + (1-op.Beta2)*g*g
			vh = r.v[i] / c2
		} else {
			vh = vm[i]
		}
		d := -eta * (r.m[i]/c1/(math.Sqrt(vh)+optim.AdamEps) + op.Lambda*r.Theta[i])
		dot += d * tj[i]
		nn += tj[i] * tj[i]
		delta[i] = d
		r.Theta[i] += d
	}
	dv, do := delta[:2*n], delta[2*n:]
	var dm, nm float64
	for i := range n {
		a, b := tj[2*i]+dv[2*i+1]/2, tj[2*i+1]-dv[2*i]/2
		dm += dv[2*i]*a + dv[2*i+1]*b
		nm += a*a + b*b
	}
	for j := range m {
		a, b := tj[2*n+j]+do[m+j]/2, tj[2*n+m+j]-do[j]/2
		dm += do[j]*a + do[m+j]*b
		nm += a*a + b*b
	}
	return dot / nn, dm / nm
}

// d11Case is a free run's setting: the toy, the optimizer, the rate, what
// stands in v̂, and whether the batch's noise is Gaussian.
type d11Case struct {
	name  string
	toy   *Toy
	opt   ToyOpt
	eta   float64
	model int
	gauss bool
}

// burnt returns run s of c, θ₀ from seed + 2s at scale 0.5 and batches from
// seed + 2s + 1, after 5·10⁴ steps with Adam's own v̂ (a model's v̂ has no μ²,
// which is large far from the target) and 10⁵ with c's; and the buffer of the
// model's v̂.
func (c d11Case) burnt(s int, seed uint64) (*ToyRun, []float64) {
	run := c.toy.NewRun(c.opt, c.toy.Init(tensor.NewRNG(seed+uint64(2*s)), 0.5), tensor.NewRNG(seed+uint64(2*s)+1))
	vm := make([]float64, c.toy.Size())
	for range 50000 {
		d11Step(run, c.eta, vAdam, c.gauss, vm)
	}
	for range 100000 {
		d11Step(run, c.eta, c.model, c.gauss, vm)
	}
	return run, vm
}

// modeOf returns the mode on the folded circle [0, π/2) of a law whose first
// harmonic E e^{4iφ} is z.
func modeOf(z complex128) float64 {
	a := cmplx.Phase(z) / 4
	if a < 0 {
		a += quarter
	}
	return a
}

// meanSE returns the mean of x and its standard error.
func meanSE(x []float64) (m, se float64) {
	for _, v := range x {
		m += v
	}
	m /= float64(len(x))
	var s2 float64
	for _, v := range x {
		s2 += (v - m) * (v - m)
	}
	return m, math.Sqrt(s2 / float64(len(x)-1) / float64(len(x)))
}

// TestD11Interventions runs 32 free runs × 3·10⁶ steps of each case after the
// burn-in (seeds 7000 + 2s): the mean turn a step J and its error over the
// runs, the orbit part ⟨Δθ, T_J⟩/‖T_J‖² with T_J at each step's start (Itô) and
// at its midpoint, E e^{4iφ} and its mode, and the folded law in 8 bins. The
// symmetries hold J at 0 for b₁'s model (O(n)×O(m) acts on U and W) and for U
// along the axes (a reflection maps φ to −φ), and make J odd in U's turn α;
// each is checked within 3 standard errors.
func TestD11Interventions(t *testing.T) {
	testutil.LongExperiment(t)
	const steps = 3000000
	slow := adamW
	slow.Beta2 = 0.999
	haar := toyOf(8)
	cases := []d11Case{
		{"haar adam", haar, adamW, 0.1, vAdam, false},
		{"haar columns", haar, adamW, 0.1, vColumns, false},
		{"haar isserlis", haar, adamW, 0.1, vIsserlis, false},
		{"haar adam β₂=0.999", haar, slow, 0.1, vAdam, false},
		{"aligned α=0 adam", alignedToy(0), adamW, 0.1, vAdam, false},
		{"aligned α=π/8 adam", alignedToy(math.Pi / 8), adamW, 0.1, vAdam, false},
		{"aligned α=−π/8 adam", alignedToy(-math.Pi / 8), adamW, 0.1, vAdam, false},
	}
	type flux struct{ j, se float64 }
	got := map[string]flux{}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			turns, orbit, midp := make([]float64, d11Runs), make([]float64, d11Runs), make([]float64, d11Runs)
			z := make([]complex128, d11Runs)
			hist := make([][]float64, d11Runs)
			tensor.ParallelFor(d11Runs, func(s int) {
				run, vm := c.burnt(s, 7000)
				prev, circ := c.toy.Angle(run.Theta)
				var total, sumI, sumM float64
				var zs complex128
				h := make([]float64, 8)
				for i := range steps {
					ito, mid := d11Step(run, c.eta, c.model, c.gauss, vm)
					sumI += float64(circ) * ito
					sumM += float64(circ) * mid
					if i%10 == 9 {
						phi, cc := c.toy.Angle(run.Theta)
						circ = cc
						total += math.Remainder(phi-prev, 2*math.Pi)
						prev = phi
						zs += cmplx.Exp(complex(0, 4*phi))
						h[bin(phi, quarter, 8)]++
					}
				}
				turns[s], orbit[s], midp[s] = total, sumI, sumM
				z[s] = zs / complex(float64(steps/10), 0)
				for i := range h {
					h[i] /= float64(steps / 10)
				}
				hist[s] = h
			})
			diff := make([]float64, d11Runs)
			for s := range diff {
				diff[s] = orbit[s] - midp[s]
			}
			var zm complex128
			hm := make([]float64, 8)
			for s := range d11Runs {
				zm += z[s] / d11Runs
				for i := range hm {
					hm[i] += hist[s][i] / d11Runs
				}
			}
			per := 1e6 / float64(steps)
			mt, st := meanSE(turns)
			mo, so := meanSE(orbit)
			mm, sm := meanSE(midp)
			md, sd := meanSE(diff)
			got[c.name] = flux{mt * per, st * per}
			t.Logf("%-20s J = %+.2f ± %.2f e-6 rad a step; orbit part %+.2f ± %.2f, at the midpoint %+.2f ± %.2f, Itô − midpoint %+.3f ± %.3f; E e^{4iφ} = %.3f∠%+.3f, mode %.3f rad; law %.3f",
				c.name, mt*per, st*per, mo*per, so*per, mm*per, sm*per, md*per, sd*per, cmplx.Abs(zm), cmplx.Phase(zm), modeOf(zm), hm)
		})
	}
	for _, name := range []string{"haar columns", "aligned α=0 adam"} {
		if f, ok := got[name]; ok && !(math.Abs(f.j) <= 3*f.se) {
			t.Errorf("%s: J = %+.2f ± %.2f e-6, which its symmetry holds at 0", name, f.j, f.se)
		}
	}
	p, pok := got["aligned α=π/8 adam"]
	m, mok := got["aligned α=−π/8 adam"]
	if se := math.Hypot(p.se, m.se); pok && mok && !(math.Abs(p.j+m.j) <= 3*se) {
		t.Errorf("J(π/8) + J(−π/8) = %+.2f ± %.2f e-6, which the reflection holds at 0", p.j+m.j, se)
	}
}

// TestD11Laws measures where the law turns: E e^{4iφ} of 32 free runs × 3·10⁵
// steps after the burn-in (seeds 9000 + 2s) at η = 0.03 to 0.13, for b₁'s
// model and for Adam with U Haar's and along the axes. Its real part crosses 0
// where the law's mode moves from π/4 to 0.
func TestD11Laws(t *testing.T) {
	testutil.LongExperiment(t)
	const steps = 300000
	for _, c := range []struct {
		name  string
		toy   *Toy
		model int
	}{{"haar columns", toyOf(8), vColumns}, {"haar adam", toyOf(8), vAdam}, {"aligned α=0 adam", alignedToy(0), vAdam}} {
		for _, eta := range []float64{0.03, 0.05, 0.065, 0.08, 0.1, 0.13} {
			dc := d11Case{fmt.Sprintf("%s η=%g", c.name, eta), c.toy, adamW, eta, c.model, false}
			t.Run(dc.name, func(t *testing.T) {
				z := make([]complex128, d11Runs)
				tensor.ParallelFor(d11Runs, func(s int) {
					run, vm := dc.burnt(s, 9000)
					var zs complex128
					for i := range steps {
						d11Step(run, eta, dc.model, false, vm)
						if i%10 == 9 {
							phi, _ := dc.toy.Angle(run.Theta)
							zs += cmplx.Exp(complex(0, 4*phi))
						}
					}
					z[s] = zs / complex(float64(steps/10), 0)
				})
				var zm complex128
				re := make([]float64, d11Runs)
				for s := range d11Runs {
					zm += z[s] / d11Runs
					re[s] = real(z[s])
				}
				_, se := meanSE(re)
				t.Logf("%-28s E e^{4iφ} = %+.3f %+.3fi (±%.3f), mode %.3f", dc.name, real(zm), imag(zm), se, modeOf(zm))
			})
		}
	}
}

// driftFit accumulates a least-squares fit of y on [1, x].
type driftFit struct{ n, sx, sy, sxx, sxy float64 }

func (f *driftFit) add(x, y float64) {
	f.n++
	f.sx += x
	f.sy += y
	f.sxx += x * x
	f.sxy += x * y
}

// slope returns r and J of y = J + r·x.
func (f *driftFit) slope() (r, j float64) {
	vx := f.sxx/f.n - (f.sx/f.n)*(f.sx/f.n)
	r = (f.sxy/f.n - f.sx*f.sy/(f.n*f.n)) / vx
	return r, f.sy/f.n - r*f.sx/f.n
}

// fourier accumulates the least-squares fit of y on (1, sin 4φ, cos 4φ).
type fourier struct {
	a [9]float64
	y [3]float64
}

func (f *fourier) add(phi, y float64) {
	r := [3]float64{1, math.Sin(4 * phi), math.Cos(4 * phi)}
	for p := range 3 {
		for q := range 3 {
			f.a[p*3+q] += r[p] * r[q]
		}
		f.y[p] += r[p] * y
	}
}

func (f *fourier) merge(o *fourier) {
	for i := range f.a {
		f.a[i] += o.a[i]
	}
	for i := range f.y {
		f.y[i] += o.y[i]
	}
}

// coef returns the fit's constant and its sin 4φ and cos 4φ coefficients.
func (f *fourier) coef() []float64 { return solveLinear(f.a[:], f.y[:], 3) }

// b1Sin returns b₁'s sin 4φ coefficient at η and λ, 2·E[b₁(φ)·sin 4φ] over a
// quarter by 1,000 midpoints.
func b1Sin(toy *Toy, eta, lambda float64) float64 {
	var a float64
	for i := range 1000 {
		phi := (float64(i) + 0.5) * quarter / 1000
		a += 2 * firstOrderDrift(toy.S, eta, lambda, phi) * math.Sin(4*phi) / 1000
	}
	return a
}

// inB1 fits b(φ) at the angles phis on (1, sin 4φ, cos 4φ) and returns its sin
// and cos coefficients in units of b₁'s sin coefficient, and its constant.
func inB1(toy *Toy, eta, lambda float64, phis, bs []float64) (r, c, mean float64) {
	var f fourier
	for i, phi := range phis {
		f.add(phi, bs[i])
	}
	co, b1 := f.coef(), b1Sin(toy, eta, lambda)
	return co[1] / b1, co[2] / b1, co[0]
}

// TestD11Drift measures the angle's drift in units of b₁, r: the slope of a
// regression of an increment of the smoothed angle ψ on b₁ at its start (32
// free runs × 2·10⁶ steps a case after the burn-in, seeds 11000 + 2s; φ every
// 10 steps, unwrapped and smoothed over 300). Plain KM takes ψ(t + 300) − ψ(t)
// on ψ(t), which the jitter left in ψ(t) biases toward the mode; the offset
// increment ψ(t + 600) − ψ(t + 300) on ψ(t) is free of it but decays over the
// lag, which a second offset, ψ(t + 1,300) − ψ(t + 300), measures: r₀ =
// r·e^{450k} at lag 0, k = ln(r/r')/350. Also the offset's intercept J, its
// Fourier fit on (1, sin 4ψ, cos 4ψ), whose constant is the flux, and E
// e^{4iφ}. The cases: Adam and b₁'s model at η = 0.03 to 0.1, then Adam at
// η = 0.065 and 0.1 with β₂ = 0.99 and 0.999 and with Gaussian noise.
func TestD11Drift(t *testing.T) {
	testutil.LongExperiment(t)
	const steps = 2000000
	const every, w, lag = 10, 30, 30 // samples: 300 steps
	toy := toyOf(8)
	var cases []d11Case
	for _, model := range []int{vAdam, vColumns} {
		for _, eta := range []float64{0.03, 0.05, 0.065, 0.08, 0.1} {
			cases = append(cases, d11Case{fmt.Sprintf("%s η=%g", modelName[model], eta), toy, adamW, eta, model, false})
		}
	}
	for _, eta := range []float64{0.065, 0.1} {
		for _, b2 := range []float64{0.99, 0.999} {
			opt := adamW
			opt.Beta2 = b2
			cases = append(cases, d11Case{fmt.Sprintf("adam β₂=%g η=%g", b2, eta), toy, opt, eta, vAdam, false})
		}
		cases = append(cases, d11Case{fmt.Sprintf("adam gauss η=%g", eta), toy, adamW, eta, vAdam, true})
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			b1 := func(phi float64) float64 { return firstOrderDrift(toy.S, c.eta, c.opt.Lambda, phi) }
			rPlain, rOff, rLong, jOff := make([]float64, d11Runs), make([]float64, d11Runs), make([]float64, d11Runs), make([]float64, d11Runs)
			z := make([]complex128, d11Runs)
			fits := make([]fourier, d11Runs)
			tensor.ParallelFor(d11Runs, func(s int) {
				run, vm := c.burnt(s, 11000)
				p := make([]float64, 0, steps/every)
				for i := range steps {
					d11Step(run, c.eta, c.model, c.gauss, vm)
					if i%every == every-1 {
						phi, _ := toy.Angle(run.Theta)
						p = append(p, phi)
					}
				}
				p = Unwrap(p)
				var zs complex128
				for _, phi := range p {
					zs += cmplx.Exp(complex(0, 4*phi))
				}
				z[s] = zs / complex(float64(len(p)), 0)
				ps := Smooth(p, w)
				var fp, fo, fl driftFit
				tau := float64(lag * every)
				for i := 0; i+2*lag < len(ps); i++ {
					x := b1(ps[i])
					fp.add(x, (ps[i+lag]-ps[i])/tau)
					y := (ps[i+2*lag] - ps[i+lag]) / tau
					fo.add(x, y)
					fits[s].add(ps[i], y)
				}
				for i := 0; i+lag+100 < len(ps); i++ {
					fl.add(b1(ps[i]), (ps[i+lag+100]-ps[i+lag])/float64(100*every))
				}
				rPlain[s], _ = fp.slope()
				rOff[s], jOff[s] = fo.slope()
				rLong[s], _ = fl.slope()
			})
			var pooled fourier
			var zm complex128
			for s := range d11Runs {
				pooled.merge(&fits[s])
				zm += z[s] / d11Runs
			}
			coef, a1 := pooled.coef(), b1Sin(toy, c.eta, c.opt.Lambda)
			mp, sp := meanSE(rPlain)
			mo, so := meanSE(rOff)
			ml, sl := meanSE(rLong)
			mj, sj := meanSE(jOff)
			k := math.Log(mo/ml) / 350
			t.Logf("%-22s r at lag 0 %.3f; plain %.3f ± %.3f, offset %.3f ± %.3f, offset to 1,300 %.3f ± %.3f; J %+.2f ± %.2f e-6; Fourier sin %.3f, cos %.3f (of b₁'s %.3g), flux %+.2f e-6; E e^{4iφ} = %.3f∠%+.3f",
				c.name, mo*math.Exp(k*450), mp, sp, mo, so, ml, sl, mj*1e6, sj*1e6, coef[1]/a1, coef[2]/a1, a1, coef[0]*1e6, cmplx.Abs(zm), cmplx.Phase(zm))
		})
	}
}

// TestD11OrbitPart splits each step's exact turn Δφ = φ(θ + Δθ) − φ(θ) into
// dφ·Δθ (central differences of Angle along Δθ) and the rest, Itô's
// ½∇²φ[Δθ, Δθ], and compares dφ·Δθ with the orbit part ⟨Δθ, T_J⟩/‖T_J‖²,
// with T_J at the step's start and at its midpoint: Adam at η = 0.1, 32 free
// runs × 10⁶ steps after the burn-in, seeds 7000 + 2s, for U Haar's and
// turned by ±π/8.
func TestD11OrbitPart(t *testing.T) {
	testutil.LongExperiment(t)
	const steps = 1000000
	for _, c := range []d11Case{
		{"haar adam", toyOf(8), adamW, 0.1, vAdam, false},
		{"aligned α=π/8 adam", alignedToy(math.Pi / 8), adamW, 0.1, vAdam, false},
		{"aligned α=−π/8 adam", alignedToy(-math.Pi / 8), adamW, 0.1, vAdam, false},
	} {
		t.Run(c.name, func(t *testing.T) {
			var acc [5][]float64 // exact, dφ·Δθ, Itô orbit part, midpoint orbit part, exact − dφ·Δθ
			for k := range acc {
				acc[k] = make([]float64, d11Runs)
			}
			tensor.ParallelFor(d11Runs, func(s int) {
				toy := c.toy
				run, vm := c.burnt(s, 7000)
				before, th := make([]float64, toy.Size()), make([]float64, toy.Size())
				for range steps {
					copy(before, run.Theta)
					phi0, circ := toy.Angle(before)
					ito, mid := d11Step(run, c.eta, c.model, c.gauss, vm)
					phi1, _ := toy.Angle(run.Theta)
					exact := math.Remainder(phi1-phi0, 2*math.Pi)
					const eps = 0.01
					for i := range th {
						th[i] = before[i] + eps*(run.Theta[i]-before[i])
					}
					pp, _ := toy.Angle(th)
					for i := range th {
						th[i] = before[i] - eps*(run.Theta[i]-before[i])
					}
					pm, _ := toy.Angle(th)
					lin := math.Remainder(pp-pm, 2*math.Pi) / (2 * eps)
					acc[0][s] += exact
					acc[1][s] += lin
					acc[2][s] += float64(circ) * ito
					acc[3][s] += float64(circ) * mid
					acc[4][s] += exact - lin
				}
			})
			per := 1e6 / float64(steps)
			line := ""
			for _, k := range []struct {
				name string
				a, b int
			}{{"exact", 0, -1}, {"dφ·Δθ", 1, -1}, {"exact − dφ·Δθ", 4, -1}, {"orbit part", 2, -1}, {"dφ·Δθ − orbit part", 1, 2}, {"exact − midpoint", 0, 3}} {
				x := append([]float64(nil), acc[k.a]...)
				if k.b >= 0 {
					for s := range x {
						x[s] -= acc[k.b][s]
					}
				}
				m, se := meanSE(x)
				line += fmt.Sprintf("%s %.3f ± %.3f; ", k.name, m*per, se*per)
			}
			t.Logf("%-20s (e-6 a step) %s", c.name, line)
		})
	}
}

// ---- the theory ----

// hessians returns the population's Hessian of L at θ (full) and its
// Gauss–Newton part, n×n row-major: the full one by central differences of
// FullGrad (exact for a cubic gradient but for rounding), Gauss–Newton's as
// ⟨J·e_a, J·e_b⟩, J·e = δV·O + V·δO the product's change along each basis
// direction.
func hessians(toy *Toy, theta []float64) (full, gn []float64) {
	n := len(theta)
	full, gn = make([]float64, n*n), make([]float64, n*n)
	gp, gm := make([]float64, n), make([]float64, n)
	const h = 1e-4
	th := append([]float64(nil), theta...)
	for j := range n {
		th[j] = theta[j] + h
		toy.FullGrad(th, gp)
		th[j] = theta[j] - h
		toy.FullGrad(th, gm)
		th[j] = theta[j]
		for i := range n {
			full[i*n+j] = (gp[i] - gm[i]) / (2 * h)
		}
	}
	jac := make([][]float64, n)
	v, o := toy.split(theta)
	nn, m := toy.N, toy.M
	for d := range n {
		e := make([]float64, n)
		e[d] = 1
		dv, do := toy.split(e)
		p := make([]float64, nn*m)
		for a := range nn {
			for j := range m {
				for k := range 2 {
					p[a*m+j] += dv[2*a+k]*o[k*m+j] + v[2*a+k]*do[k*m+j]
				}
			}
		}
		jac[d] = p
	}
	for i := range n {
		for j := range n {
			gn[i*n+j] = dot(jac[i], jac[j])
		}
	}
	return full, gn
}

// solveLinear returns x of a·x = b, a n×n row-major (neither changed), by
// Gaussian elimination with partial pivoting.
func solveLinear(a, b []float64, n int) []float64 {
	a, x := append([]float64(nil), a...), append([]float64(nil), b...)
	for c := range n {
		p := c
		for r := c + 1; r < n; r++ {
			if math.Abs(a[r*n+c]) > math.Abs(a[p*n+c]) {
				p = r
			}
		}
		for k := range n {
			a[c*n+k], a[p*n+k] = a[p*n+k], a[c*n+k]
		}
		x[c], x[p] = x[p], x[c]
		for r := c + 1; r < n; r++ {
			f := a[r*n+c] / a[c*n+c]
			for k := c; k < n; k++ {
				a[r*n+k] -= f * a[c*n+k]
			}
			x[r] -= f * x[c]
		}
	}
	for c := n - 1; c >= 0; c-- {
		for k := c + 1; k < n; k++ {
			x[c] -= a[c*n+k] * x[k]
		}
		x[c] /= a[c*n+c]
	}
	return x
}

// alongEigen returns E f(θ + δ) − f(θ), δ ~ N(0, S), to second order, ½∂²f[S]:
// half the second central differences of f (out numbers) along S's
// eigenvectors vecs (columns), weighted by their eigenvalues vals, the
// negative ones skipped.
func alongEigen(f func(th, out []float64), theta, vals, vecs []float64, out int) []float64 {
	n := len(theta)
	res := make([]float64, out)
	f0, fp, fm := make([]float64, out), make([]float64, out), make([]float64, out)
	f(theta, f0)
	th := make([]float64, n)
	const h = 1e-2
	for k := range n {
		if vals[k] <= 0 {
			continue
		}
		for i := range n {
			th[i] = theta[i] + h*vecs[i*n+k]
		}
		f(th, fp)
		for i := range n {
			th[i] = theta[i] - h*vecs[i*n+k]
		}
		f(th, fm)
		for i := range out {
			res[i] += 0.5 * vals[k] * (fp[i] + fm[i] - 2*f0[i]) / (h * h)
		}
	}
	return res
}

// expectAlong is alongEigen with S given whole.
func expectAlong(f func(th, out []float64), theta, s []float64, out int) []float64 {
	vals, vecs := Eigen(s, len(theta))
	return alongEigen(f, theta, vals, vecs, out)
}

// balancedAt returns the balanced point of angle φ on the circle +1 at the
// target: V = U·Σ^½·R(φ), O = R(φ)ᵀ·Σ^½·Wᵀ.
func balancedAt(toy *Toy, phi float64) []float64 {
	n, m := toy.N, toy.M
	c, s := math.Cos(phi), math.Sin(phi)
	q := []float64{c, -s, s, c}
	theta := make([]float64, toy.Size())
	v, o := toy.split(theta)
	for i := range n {
		for k := range 2 {
			for l := range 2 {
				v[2*i+k] += toy.U[2*i+l] * math.Sqrt(toy.S[l]) * q[l*2+k]
			}
		}
	}
	for k := range 2 {
		for j := range m {
			for l := range 2 {
				o[k*m+j] += q[l*2+k] * math.Sqrt(toy.S[l]) * toy.W[2*j+l]
			}
		}
	}
	return theta
}

// nSolve returns the drift b = −η·(M's skew part) of b₁'s generalized
// equation N(D⊙T(M)) = N(λ·D⊙θ + extra) at θ: T(M) = (V·M, −M·O) the orbit's
// tangent, N(x) = Vᵀx_V − x_O·Oᵀ the moment map's 2×2, M = m·J + a symmetric
// part, J = [[0, −1], [1, 0]].
func nSolve(toy *Toy, lambda, eta float64, theta, d, extra []float64) float64 {
	n := toy.Size()
	vv, o := toy.split(theta)
	nOf := func(x []float64) []float64 {
		xv, xo := toy.split(x)
		r := make([]float64, 4)
		for k := range 2 {
			for l := range 2 {
				for i := range toy.N {
					r[k*2+l] += vv[2*i+k] * xv[2*i+l]
				}
				for j := range toy.M {
					r[k*2+l] -= xo[k*toy.M+j] * o[l*toy.M+j]
				}
			}
		}
		return r
	}
	lin := make([]float64, 16)
	for e := range 4 {
		mm := make([]float64, 4)
		mm[e] = 1
		t := make([]float64, n)
		tv, to := toy.split(t)
		for i := range toy.N {
			for l := range 2 {
				for k := range 2 {
					tv[2*i+l] += vv[2*i+k] * mm[k*2+l]
				}
			}
		}
		for k := range 2 {
			for j := range toy.M {
				for l := range 2 {
					to[k*toy.M+j] -= mm[k*2+l] * o[l*toy.M+j]
				}
			}
		}
		for i := range t {
			t[i] *= d[i]
		}
		col := nOf(t)
		for r := range 4 {
			lin[r*4+e] = col[r]
		}
	}
	rhs := make([]float64, n)
	for i := range rhs {
		rhs[i] = lambda*d[i]*theta[i] + extra[i]
	}
	mSol := solveLinear(lin, nOf(rhs), 4)
	return -eta * (mSol[2] - mSol[1]) / 2
}

// properS returns the jitter's covariance of θ̇ = −(P·H + λ)δ + P·ξ, Cov ξ =
// (σ²/B)·H, with H's zero modes left at 0: S = P^½·α·K(K + λ)⁻¹·P^½, K =
// P^½·H·P^½, α = ησ²/2B.
func properS(toy *Toy, h, p []float64, lambda, eta float64) []float64 {
	n := len(p)
	k := make([]float64, n*n)
	for i := range n {
		for j := i; j < n; j++ {
			x := math.Sqrt(p[i]) * h[i*n+j] * math.Sqrt(p[j])
			if i != j {
				x = (x + math.Sqrt(p[j])*h[j*n+i]*math.Sqrt(p[i])) / 2
			}
			k[i*n+j], k[j*n+i] = x, x
		}
	}
	vals, vecs := Eigen(k, n)
	alpha := eta * toy.Sigma * toy.Sigma / (2 * float64(toy.Batch))
	s := make([]float64, n*n)
	for e := range n {
		if vals[e] < 1e-9 {
			continue
		}
		f := alpha * vals[e] / (vals[e] + lambda)
		for i := range n {
			for j := range n {
				s[i*n+j] += f * vecs[i*n+e] * vecs[j*n+e]
			}
		}
	}
	for i := range n {
		for j := i; j < n; j++ {
			x := (s[i*n+j] + s[j*n+i]) / 2 * math.Sqrt(p[i]*p[j])
			s[i*n+j], s[j*n+i] = x, x
		}
	}
	return s
}

// dPTerm returns D⊙E[(∂P·δ)⊙(H·δ)] for a jitter whose E[δ·(H·δ)ᵀ] is S·H,
// P = 1/√v and D = √v of the model at θ: Σ_k ∂_k P_i (S·H)_ki, times D_i, by
// central differences of the model's v.
func dPTerm(toy *Toy, theta, h, s []float64, model int) []float64 {
	n := len(theta)
	v0 := make([]float64, n)
	modelV(toy, theta, v0, model, false)
	sh := mul(s, h, n, n, n)
	out := make([]float64, n)
	th := append([]float64(nil), theta...)
	vp, vm := make([]float64, n), make([]float64, n)
	const eps = 1e-5
	for k := range n {
		th[k] = theta[k] + eps
		modelV(toy, th, vp, model, false)
		th[k] = theta[k] - eps
		modelV(toy, th, vm, model, false)
		th[k] = theta[k]
		for i := range n {
			dp := (1/math.Sqrt(vp[i]) - 1/math.Sqrt(vm[i])) / (2 * eps)
			out[i] += dp * sh[k*n+i]
		}
	}
	for i := range out {
		out[i] *= math.Sqrt(v0[i])
	}
	return out
}

// momentumCov returns the stationary covariances of the jitter's linear step
// with Adam's momentum, δ' = (1 − ηλ)δ − ηP·m', m' = β·m + (1 − β)(H·δ + ξ),
// Cov ξ = cn: S = E[δδᵀ], and X = E[δ·m'ᵀ], the jitter's covariance with the
// momentum it steps by. When u is not nil, z = (δ, m) is projected after each
// step, z ← z − ρ·u·(a·δ) with a·u_δ = 1: the orbit's mode u taken out of the
// jitter at ρ = 1, or pulled back at the rate ρ a step. Σ_z is iterated 6,000
// steps to its fixed point.
func momentumCov(h, cn, p []float64, lambda, eta, beta float64, u, a []float64, rho float64) (s, x []float64) {
	n := len(p)
	nz := 2 * n
	f := make([]float64, nz*nz)
	g := make([]float64, nz*n)
	for i := range n {
		for j := range n {
			f[(n+i)*nz+j] = (1 - beta) * h[i*n+j]
			f[i*nz+j] = -eta * p[i] * (1 - beta) * h[i*n+j]
		}
		f[(n+i)*nz+n+i] = beta
		f[i*nz+i] += 1 - eta*lambda
		f[i*nz+n+i] = -eta * p[i] * beta
		g[(n+i)*n+i] = 1 - beta
		g[i*n+i] = -eta * p[i] * (1 - beta)
	}
	if u != nil {
		pr := identity(nz)
		for r := range nz {
			for c := range n {
				pr[r*nz+c] -= rho * u[r] * a[c]
			}
		}
		f = mul(pr, f, nz, nz, nz)
		g = mul(pr, g, nz, nz, n)
	}
	q := mul(mul(g, cn, nz, n, n), transpose(g, nz, n), nz, n, nz)
	sig := append([]float64(nil), q...)
	ft := transpose(f, nz, nz)
	for range 6000 {
		sig = mul(mul(f, sig, nz, nz, nz), ft, nz, nz, nz)
		for i := range sig {
			sig[i] += q[i]
		}
	}
	s, x = make([]float64, n*n), make([]float64, n*n)
	for i := range n {
		for j := range n {
			s[i*n+j] = (sig[i*nz+j] + sig[j*nz+i]) / 2
		}
	}
	sh := mul(s, h, n, n, n)
	for i := range n {
		for j := range n {
			x[i*n+j] = beta*sig[i*nz+n+j] + (1-beta)*sh[i*n+j] // ξ is independent of δ
		}
	}
	return s, x
}

// columnsAt returns b₁'s model at the balanced point of φ: θ̄, D = √v and P =
// 1/√v of its v, and the Gauss–Newton Hessian.
func columnsAt(toy *Toy, phi float64) (theta, d, p, gn []float64) {
	theta = balancedAt(toy, phi)
	n := toy.Size()
	v := make([]float64, n)
	modelV(toy, theta, v, vColumns, false)
	d, p = make([]float64, n), make([]float64, n)
	for j := range v {
		d[j], p[j] = math.Sqrt(v[j]), 1/math.Sqrt(v[j])
	}
	_, gn = hessians(toy, theta)
	return theta, d, p, gn
}

// TestD11ColumnsTheory computes the drift of b₁'s model at order η, its sin
// 4φ coefficient over 16 angles in units of b₁'s: the cubic term ½∇³L[S] with
// S = αP and with the proper S, whose zero modes get no variance, which agree
// with each other and with the closed form b₁·[1 − (n + m)η/(4λ√(G₁₁G₂₂))];
// then the term of P following θ, E[(∂P·δ)⊙(H·δ)], whose sum with the cubic
// term is the closed form with n − 1 for n, b₁·[1 − (n − 1)η/(2λ√(G₁₁G₂₂))].
// Each agreement is checked within 0.01 of b₁, the closed forms at π/8.
func TestD11ColumnsTheory(t *testing.T) {
	testutil.Experiment(t)
	toy := toyOf(8)
	const lambda, k = 0.1, 16
	names := []string{"b₁ (no noise)", "b₁ closed form", "cubic, S = αP", "cubic, S proper", "∂P, S proper", "cubic + ∂P, S proper"}
	for _, eta := range []float64{0.03, 0.1} {
		var f [6]float64
		for i := range k {
			phi := (float64(i) + 0.5) * quarter / k
			theta, d, p, gn := columnsAt(toy, phi)
			n := toy.Size()
			alpha := eta * toy.Sigma * toy.Sigma / (2 * float64(toy.Batch))
			grad := func(th, out []float64) { toy.FullGrad(th, out) }
			sDiag := make([]float64, n*n)
			for j := range n {
				sDiag[j*n+j] = alpha * p[j]
			}
			sProper := properS(toy, gn, p, lambda, eta)
			cDiag := expectAlong(grad, theta, sDiag, n)
			cProper := expectAlong(grad, theta, sProper, n)
			dp := dPTerm(toy, theta, gn, sProper, vColumns)
			both := make([]float64, n)
			for j := range both {
				both[j] = cProper[j] + dp[j]
			}
			bs := []float64{
				nSolve(toy, lambda, eta, theta, d, make([]float64, n)),
				firstOrderDrift(toy.S, eta, lambda, phi),
				nSolve(toy, lambda, eta, theta, d, cDiag),
				nSolve(toy, lambda, eta, theta, d, cProper),
				nSolve(toy, lambda, eta, theta, d, dp),
				nSolve(toy, lambda, eta, theta, d, both),
			}
			for j := range bs {
				f[j] += 2 * bs[j] * math.Sin(4*phi) / k
			}
		}
		r := make([]float64, len(f))
		for j := range f {
			r[j] = f[j] / f[0]
			t.Logf("η = %.2f %-22s sin 4φ part %+.2f e-6, %.3f of b₁", eta, names[j], f[j]*1e6, r[j])
		}
		g := math.Sqrt((1 + math.Pow(math.Cos(math.Pi/8), 2)) * (1 + math.Pow(math.Sin(math.Pi/8), 2)))
		cubic, withP := 1-8*eta/(4*lambda*g), 1-3*eta/(2*lambda*g)
		t.Logf("η = %.2f closed forms at π/8: 1 − (n+m)η/(4λ√(G₁₁G₂₂)) = %.3f; with ∂P, 1 − (n−1)η/(2λ√(G₁₁G₂₂)) = %.3f", eta, cubic, withP)
		for _, c := range []struct {
			what      string
			got, want float64
		}{{"S = αP against S proper", r[2], r[3]}, {"S proper against the closed form", r[3], cubic}, {"cubic + ∂P against its closed form", r[5], withP}} {
			if !(math.Abs(c.got-c.want) <= 0.01) {
				t.Errorf("η = %.2f: %s: %.3f against %.3f of b₁", eta, c.what, c.got, c.want)
			}
		}
	}
}

// TestD11ColumnsMomentum adds Adam's momentum to b₁'s model at order η (8
// angles, η = 0.03 to 0.1): the cubic term with S from the momentum's
// covariance, and the term of P following θ with and without the momentum,
// whose correlation of δ with the noise it averaged cancels that term to
// (1 − β₁)/(1 + β₁) of itself. In units of b₁'s sin 4φ coefficient.
func TestD11ColumnsMomentum(t *testing.T) {
	testutil.Experiment(t)
	toy := toyOf(8)
	const lambda, k = 0.1, 8
	names := []string{"b₁", "cubic (S of momentum)", "∂P, no momentum", "∂P, momentum", "cubic + ∂P, momentum"}
	for _, eta := range []float64{0.03, 0.05, 0.065, 0.08, 0.1} {
		var f [5]float64
		for i := range k {
			phi := (float64(i) + 0.5) * quarter / k
			theta, d, p, gn := columnsAt(toy, phi)
			n := toy.Size()
			cn := scaled(gn, toy.Sigma*toy.Sigma/float64(toy.Batch))
			s, x := momentumCov(gn, cn, p, lambda, eta, adamW.Beta1, nil, nil, 0)
			grad := func(th, out []float64) { toy.FullGrad(th, out) }
			c3 := expectAlong(grad, theta, s, n)
			dpm := dPTerm(toy, theta, identity(n), x, vColumns) // Σ_k ∂_k P_i X_ki, times D_i
			dp0 := dPTerm(toy, theta, gn, s, vColumns)
			both := make([]float64, n)
			for j := range both {
				both[j] = c3[j] + dpm[j]
			}
			bs := []float64{nSolve(toy, lambda, eta, theta, d, make([]float64, n)), nSolve(toy, lambda, eta, theta, d, c3),
				nSolve(toy, lambda, eta, theta, d, dp0), nSolve(toy, lambda, eta, theta, d, dpm), nSolve(toy, lambda, eta, theta, d, both)}
			for j := range bs {
				f[j] += 2 * bs[j] * math.Sin(4*phi) / k
			}
		}
		line := ""
		for j := range f {
			line += fmt.Sprintf("%s %.3f; ", names[j], f[j]/f[0])
		}
		t.Logf("η = %.3f, of b₁: %s", eta, line)
	}
}

// noiseCov returns the covariance of a batch's gradient at θ, n×n. Each
// coordinate of a sample's gradient is (u·z)(w·z), z = (x, ξ) ~ N(0, I): V's
// (i, k) has u = (E_i, −σe_i) and w = (O_k, 0); O's (k, j) has u = ((VᵀE)_k,
// −σV_·k) and w = (e_j, 0). Isserlis gives Cov = [(u·u')(w·w') +
// (u·w')(w·u')]/B. With the noise Gaussian (gauss) it is (σ²/B)·GN.
func noiseCov(toy *Toy, theta []float64, gauss bool) []float64 {
	if gauss {
		_, gn := hessians(toy, theta)
		return scaled(gn, toy.Sigma*toy.Sigma/float64(toy.Batch))
	}
	n, m := toy.N, toy.M
	size := toy.Size()
	v, o := toy.split(theta)
	e := make([]float64, n*m)
	for i := range n {
		for j := range m {
			e[i*m+j] = v[2*i]*o[j] + v[2*i+1]*o[m+j] - toy.Target[i*m+j]
		}
	}
	zd := m + n
	us, ws := make([]float64, size*zd), make([]float64, size*zd)
	for i := range n {
		for k := range 2 {
			c := 2*i + k
			copy(us[c*zd:c*zd+m], e[i*m:(i+1)*m])
			us[c*zd+m+i] = -toy.Sigma
			copy(ws[c*zd:c*zd+m], o[k*m:(k+1)*m])
		}
	}
	for k := range 2 {
		for j := range m {
			c := 2*n + k*m + j
			for i := range n {
				for jj := range m {
					us[c*zd+jj] += v[2*i+k] * e[i*m+jj]
				}
				us[c*zd+m+i] = -toy.Sigma * v[2*i+k]
			}
			ws[c*zd+j] = 1
		}
	}
	cov := make([]float64, size*size)
	for a := range size {
		ua, wa := us[a*zd:(a+1)*zd], ws[a*zd:(a+1)*zd]
		for b := range size {
			ub, wb := us[b*zd:(b+1)*zd], ws[b*zd:(b+1)*zd]
			cov[a*size+b] = (dot(ua, ub)*dot(wa, wb) + dot(ua, wb)*dot(wa, ub)) / float64(toy.Batch)
		}
	}
	return cov
}

// angleGrad returns ∇φ at θ by central differences of Angle.
func angleGrad(toy *Toy, theta []float64) []float64 {
	n := len(theta)
	a := make([]float64, n)
	th := append([]float64(nil), theta...)
	const h = 1e-5
	for i := range n {
		th[i] = theta[i] + h
		p, _ := toy.Angle(th)
		th[i] = theta[i] - h
		q, _ := toy.Angle(th)
		th[i] = theta[i]
		a[i] = math.Remainder(p-q, 2*math.Pi) / (2 * h)
	}
	return a
}

// orbitMode returns the orbit's mode u = (T_J, H·T_J) of the jitter's
// dynamics in z = (δ, m), and a = ∇φ/(∇φ·T_J), so that a·δ is the jitter's
// angle and a·u_δ = 1.
func orbitMode(toy *Toy, theta, h []float64) (u, a []float64) {
	n := len(theta)
	vv, o := toy.split(theta)
	t := make([]float64, n)
	for i := range toy.N {
		t[2*i], t[2*i+1] = vv[2*i+1], -vv[2*i]
	}
	for j := range toy.M {
		t[2*toy.N+j], t[2*toy.N+toy.M+j] = o[toy.M+j], -o[j]
	}
	g := angleGrad(toy, theta)
	gt := dot(g, t)
	a = make([]float64, n)
	for i := range a {
		a[i] = g[i] / gt
	}
	u = make([]float64, 2*n)
	copy(u, t)
	for i := range n {
		for j := range n {
			u[n+i] += h[i*n+j] * t[j]
		}
	}
	return u, a
}

// thOpt switches adamTheory's refinements on, one assumption at a time.
type thOpt struct {
	jitterV bool    // the jitter's part of E[v] in v
	cubic   bool    // the cubic term ½∇³L[S] in the mean gradient
	rest    bool    // S, the noise and v's part taken again at the current θ every 1,000 iterations, not only at the balanced point
	cond    bool    // the orbit's mode taken out of the jitter's dynamics
	kappa   float64 // with cond and κ > 0, the orbit's mode pulled back at the rate ηκ a step instead
	noise   bool    // the batch's own noise covariance averaged over the jitter, C + ½∂²C[S], not (σ²/B)·GN
	avgH    bool    // the jitter's Hessian averaged over the jitter, GN + ½∂²GN[S]
	gauss   bool    // the batch's noise Gaussian of covariance (σ²/B)·GN, in v and in the noise
	out     *thOut  // when not nil, where the rest point and S there are written
}

// thOut is what adamTheory ends at: the rest point and the jitter's S there.
type thOut struct{ theta, s []float64 }

// adamTheory returns the angle and the drift along the orbit at the rest point
// of the mean flow θ̇ = −((∇L + c3)/√(v(θ) + dv) + λθ) with its orbit part
// taken out (a row-dependent v gives M a symmetric part, a balance that moves,
// so the drift is not read at the balanced point), started at the balanced
// point of φ₀: v Isserlis's, dv the jitter's part of E[v] and c3 = ½∇³L[S], S
// the jitter's covariance with Adam's momentum, made consistent with v in
// three rounds, and the refinements of o. The flow takes 20,000 steps of 0.02;
// the drift is η times its orbit part there.
func adamTheory(toy *Toy, lambda, eta, phi0 float64, o thOpt) (phi, b float64) {
	n := toy.Size()
	theta := balancedAt(toy, phi0)
	dv, c3, dn, dh := make([]float64, n), make([]float64, n), make([]float64, n*n), make([]float64, n*n)
	gnOf := func(th, out []float64) { _, gn := hessians(toy, th); copy(out, gn) }
	var vals, vecs []float64
	grad := func(th, out []float64) { toy.FullGrad(th, out) }
	isserlis := func(th, out []float64) { modelV(toy, th, out, vIsserlis, o.gauss) }
	noise := func(th, out []float64) { copy(out, noiseCov(toy, th, o.gauss)) }
	symmetric := func(x []float64) { // to the bit, for Eigen
		for i := range n {
			for j := i + 1; j < n; j++ {
				m := (x[i*n+j] + x[j*n+i]) / 2
				x[i*n+j], x[j*n+i] = m, m
			}
		}
	}
	refresh := func(rounds int) {
		v0 := make([]float64, n)
		modelV(toy, theta, v0, vIsserlis, o.gauss)
		_, gn := hessians(toy, theta)
		h := gn
		if o.avgH {
			h = make([]float64, n*n)
			for i := range h {
				h[i] = gn[i] + dh[i]
			}
		}
		cn := scaled(gn, toy.Sigma*toy.Sigma/float64(toy.Batch))
		var cn0 []float64
		if o.noise {
			cn0 = noiseCov(toy, theta, o.gauss)
			for i := range cn {
				cn[i] = cn0[i] + dn[i]
			}
		}
		p := make([]float64, n)
		for range rounds {
			for i := range p {
				p[i] = 1 / math.Sqrt(v0[i]+dv[i])
			}
			var u, a []float64
			if o.cond {
				u, a = orbitMode(toy, theta, h)
			}
			rho := 1.0
			if o.kappa > 0 {
				rho = eta * (o.kappa - lambda)
			}
			s, _ := momentumCov(h, cn, p, lambda, eta, adamW.Beta1, u, a, rho)
			vals, vecs = Eigen(s, n)
			if o.noise {
				copy(dn, alongEigen(noise, theta, vals, vecs, n*n))
				symmetric(dn)
				for i := range cn {
					cn[i] = cn0[i] + dn[i]
				}
			}
			if o.jitterV {
				copy(dv, alongEigen(isserlis, theta, vals, vecs, n))
			}
			if o.avgH {
				copy(dh, alongEigen(gnOf, theta, vals, vecs, n*n))
				symmetric(dh)
				for i := range h {
					h[i] = gn[i] + dh[i]
				}
			}
		}
	}
	refresh(3)
	g, vm, f, tj := make([]float64, n), make([]float64, n), make([]float64, n), make([]float64, n)
	flow := func(it int) float64 {
		if it%1000 == 0 && it > 0 && o.rest {
			refresh(1)
		}
		if o.cubic && it%1000 == 0 {
			c3 = alongEigen(grad, theta, vals, vecs, n)
		}
		toy.FullGrad(theta, g)
		modelV(toy, theta, vm, vIsserlis, o.gauss)
		vv, oo := toy.split(theta)
		for i := range toy.N {
			tj[2*i], tj[2*i+1] = vv[2*i+1], -vv[2*i]
		}
		for j := range toy.M {
			tj[2*toy.N+j], tj[2*toy.N+toy.M+j] = oo[toy.M+j], -oo[j]
		}
		var d, nn float64
		for i := range f {
			f[i] = -((g[i]+c3[i])/math.Sqrt(vm[i]+dv[i]) + lambda*theta[i])
			d += f[i] * tj[i]
			nn += tj[i] * tj[i]
		}
		return d / nn
	}
	for it := range 20000 {
		cJ := flow(it)
		for i := range theta {
			theta[i] += 0.02 * (f[i] - cJ*tj[i])
		}
	}
	cJ := flow(1)
	phi, _ = toy.Angle(theta)
	if o.out != nil {
		o.out.theta = append([]float64(nil), theta...)
		o.out.s = make([]float64, n*n)
		for e := range n {
			for i := range n {
				for j := range n {
					o.out.s[i*n+j] += vals[e] * vecs[i*n+e] * vecs[j*n+e]
				}
			}
		}
	}
	return phi, eta * cJ
}

// TestD11AdamTheory computes Adam's drift along the orbit by adamTheory at 16
// angles and fits it on (1, sin 4φ, cos 4φ), in units of b₁'s sin
// coefficient, r and cos, with its mean: for U Haar's, the theory at order η
// (the deterministic flow, which is the mean field of Isserlis's v, then the
// jitter in v, the cubic term, both) and at second order (the batch's noise
// on the jitter, the Hessian averaged over it, both at the rest point), the
// orbit's mode taken out of the jitter or pulled back, and the noise made
// Gaussian; for U along the axes and turned by π/8, the order-η theory.
func TestD11AdamTheory(t *testing.T) {
	testutil.LongExperiment(t)
	all := []float64{0.03, 0.05, 0.065, 0.08, 0.1}
	both := thOpt{jitterV: true, cubic: true}
	with := func(f func(o *thOpt)) thOpt { o := both; f(&o); return o }
	type cfg struct {
		name string
		o    thOpt
	}
	order1 := []cfg{{"deterministic", thOpt{}}, {"jitter in v", thOpt{jitterV: true}}, {"cubic", thOpt{cubic: true}}, {"both", both}}
	order2 := []cfg{
		{"+noise", with(func(o *thOpt) { o.noise = true })},
		{"+noise+avgH", with(func(o *thOpt) { o.noise, o.avgH = true, true })},
		{"+rest+noise+avgH", with(func(o *thOpt) { o.rest, o.noise, o.avgH = true, true, true })},
	}
	orbit := []cfg{
		{"orbit's mode out", with(func(o *thOpt) { o.cond = true })},
		{"κ = 2λ", with(func(o *thOpt) { o.cond, o.kappa = true, 0.2 })},
		{"κ = 5λ", with(func(o *thOpt) { o.cond, o.kappa = true, 0.5 })},
	}
	gauss := []cfg{{"gauss +noise", with(func(o *thOpt) { o.noise, o.gauss = true, true })}}
	haar := toyOf(8)
	for _, c := range []struct {
		name string
		toy  *Toy
		etas []float64
		cfgs []cfg
	}{
		{"haar", haar, all, append(order1, order2...)},
		{"haar", haar, []float64{0.1}, orbit},
		{"haar", haar, []float64{0.065, 0.1}, gauss},
		{"aligned α=0", alignedToy(0), all, []cfg{{"both", both}}},
		{"aligned α=π/8", alignedToy(math.Pi / 8), all, []cfg{{"both", both}}},
	} {
		for _, eta := range c.etas {
			for _, cf := range c.cfgs {
				t.Run(fmt.Sprintf("%s η=%g %s", c.name, eta, cf.name), func(t *testing.T) {
					const k = 16
					phis, bs := make([]float64, k), make([]float64, k)
					tensor.ParallelFor(k, func(i int) {
						phis[i], bs[i] = adamTheory(c.toy, 0.1, eta, (float64(i)+0.5)*quarter/k, cf.o)
					})
					r, cos, mean := inB1(c.toy, eta, 0.1, phis, bs)
					t.Logf("%-14s η = %.3f %-18s r %.3f, cos %.3f, mean %+.2f e-6", c.name, eta, cf.name, r, cos, mean*1e6)
				})
			}
		}
	}
}

// residual returns ‖V·O − M*‖².
func residual(toy *Toy, theta []float64) float64 {
	v, o := toy.split(theta)
	var r float64
	for i := range toy.N {
		for j := range toy.M {
			e := v[2*i]*o[j] + v[2*i+1]*o[toy.M+j] - toy.Target[i*toy.M+j]
			r += e * e
		}
	}
	return r
}

// TestD11Scale compares where the state lives: E‖V‖², E‖O‖² and E‖V·O − M*‖²
// of 16 free runs × 4·10⁵ steps (seeds 31000 + 2s, after 10⁵ steps) against
// the theory's rest point plus tr S, with S at the balanced point (+noise) and
// at the rest point (+rest+noise), and against the balanced point's.
func TestD11Scale(t *testing.T) {
	testutil.LongExperiment(t)
	toy := toyOf(8)
	n := toy.Size()
	nv := 2 * toy.N
	for _, eta := range []float64{0.05, 0.1} {
		const runs, steps = 16, 400000
		res := make([][3]float64, runs)
		tensor.ParallelFor(runs, func(s int) {
			run := toy.NewRun(adamW, toy.Init(tensor.NewRNG(uint64(2*s+31000)), 0.5), tensor.NewRNG(uint64(2*s+31001)))
			for range 100000 {
				run.Step(eta)
			}
			var a [3]float64
			for i := range steps {
				run.Step(eta)
				if i%10 == 0 {
					v, o := toy.split(run.Theta)
					a[0] += dot(v, v)
					a[1] += dot(o, o)
					a[2] += residual(toy, run.Theta)
				}
			}
			for k := range a {
				a[k] /= float64(steps / 10)
			}
			res[s] = a
		})
		var sim [3]float64
		for _, a := range res {
			for k := range a {
				sim[k] += a[k] / runs
			}
		}
		t.Logf("η = %.2f free runs:        ‖V‖² %.4f, ‖O‖² %.4f, ‖VO − M*‖² %.5f", eta, sim[0], sim[1], sim[2])
		bv, bo := toy.split(balancedAt(toy, 0.3))
		t.Logf("η = %.2f balanced point:   ‖V‖² %.4f, ‖O‖² %.4f", eta, dot(bv, bv), dot(bo, bo))
		for _, cfg := range []struct {
			name string
			o    thOpt
		}{{"+noise", thOpt{jitterV: true, cubic: true, noise: true}}, {"+rest+noise", thOpt{jitterV: true, cubic: true, rest: true, noise: true}}} {
			const k = 16
			outs := make([]thOut, k)
			tensor.ParallelFor(k, func(i int) {
				o := cfg.o
				o.out = &outs[i]
				adamTheory(toy, 0.1, eta, (float64(i)+0.5)*quarter/k, o)
			})
			var a [5]float64
			for _, out := range outs {
				v, o := toy.split(out.theta)
				var sv, so float64
				for i := range nv {
					sv += out.s[i*n+i]
				}
				for i := nv; i < n; i++ {
					so += out.s[i*n+i]
				}
				a[0] += dot(v, v) / k
				a[1] += dot(o, o) / k
				a[2] += sv / k
				a[3] += so / k
				a[4] += residual(toy, out.theta) / k
			}
			t.Logf("η = %.2f theory %-12s rest ‖V‖² %.4f + tr S_V %.4f = %.4f, ‖O‖² %.4f + tr S_O %.4f = %.4f; ‖VO − M*‖² at rest %.5f",
				eta, cfg.name, a[0], a[2], a[0]+a[2], a[1], a[3], a[1]+a[3], a[4])
		}
	}
}

// ---- the drift at a pinned angle ----

// pinRun is a toy's AdamW run whose angle is held at φ₀: after each step the
// symmetry's turn that brings Angle back to φ₀ acts on θ, on m and on the
// second moments, kept whole for each row of V and column of O (2×2 each) so
// that the turn acts on them exactly; Adam's v is their diagonal.
type pinRun struct {
	r      *ToyRun
	c      []float64 // V's row i at 3i, O's column j at 3(n + j): (c₁₁, c₁₂, c₂₂)
	phi0   float64
	before []float64 // θ at the step's start
}

// newPinRun returns a run from the balanced point of φ₀, its batches drawn
// from seed.
func newPinRun(toy *Toy, opt ToyOpt, phi0 float64, seed uint64) *pinRun {
	r := toy.NewRun(opt, balancedAt(toy, phi0), tensor.NewRNG(seed))
	return &pinRun{r: r, c: make([]float64, 3*(toy.N+toy.M)), phi0: phi0, before: make([]float64, toy.Size())}
}

// pairs calls f on each 2-vector the turn acts on, V's rows and O's columns,
// with the indices of their two entries in θ.
func pairs(t *Toy, f func(k, a, b int)) {
	for i := range t.N {
		f(i, 2*i, 2*i+1)
	}
	for j := range t.M {
		f(t.N+j, 2*t.N+j, 2*t.N+t.M+j)
	}
}

// step takes one of ToyRun's steps, keeps the second moments' off-diagonals
// beside its v, and turns the angle back to φ₀; it returns the turn, the
// step's Δφ, and adds Δθ before the turn to dt when dt is not nil.
func (p *pinRun) step(eta float64, dt []float64) float64 {
	r, t := p.r, p.r.Toy
	copy(p.before, r.Theta)
	r.Step(eta)
	if dt != nil {
		for i, x := range r.Theta {
			dt[i] += x - p.before[i]
		}
	}
	o := r.Opt
	pairs(t, func(k, a, b int) {
		c := p.c[3*k : 3*k+3]
		c[0], c[1], c[2] = r.v[a], o.Beta2*c[1]+(1-o.Beta2)*r.g[a]*r.g[b], r.v[b]
	})
	phi, circ := t.Angle(r.Theta)
	d := math.Remainder(phi-p.phi0, 2*math.Pi)
	co, s := math.Cos(float64(-circ)*d), math.Sin(float64(-circ)*d)
	turn := func(x []float64, a, b int) {
		x[a], x[b] = x[a]*co+x[b]*s, -x[a]*s+x[b]*co
	}
	pairs(t, func(k, a, b int) {
		turn(r.Theta, a, b)
		turn(r.m, a, b)
		c := p.c[3*k : 3*k+3]
		c11 := c[0]*co*co + 2*c[1]*s*co + c[2]*s*s
		c12 := (c[2]-c[0])*s*co + c[1]*(co*co-s*s)
		c22 := c[0]*s*s - 2*c[1]*s*co + c[2]*co*co
		c[0], c[1], c[2] = c11, c12, c22
		r.v[a], r.v[b] = c11, c22
	})
	return d
}

// TestD11PinHolds checks pinRun: 2,000 steps at η = 0.1 leave the angle at φ₀
// within 10⁻¹², and v is the second moments' diagonal after each.
func TestD11PinHolds(t *testing.T) {
	toy := toyOf(8)
	p := newPinRun(toy, adamW, 0.3, 1)
	var worst float64
	for range 2000 {
		p.step(0.1, nil)
		phi, _ := toy.Angle(p.r.Theta)
		worst = math.Max(worst, math.Abs(phi-0.3))
		pairs(toy, func(k, a, b int) {
			if p.r.v[a] != p.c[3*k] || p.r.v[b] != p.c[3*k+2] {
				t.Fatalf("pair %d: v = (%g, %g), the second moments' diagonal (%g, %g)", k, p.r.v[a], p.r.v[b], p.c[3*k], p.c[3*k+2])
			}
		})
	}
	if !(worst <= 1e-12) {
		t.Errorf("the angle after pinning is off by %g", worst)
	}
}

// pinBurn is a pinned run's burn-in at η: ten times the slowest transverse
// time 1/ηλ, and twenty of v's memory 1/(1 − β₂).
func pinBurn(opt ToyOpt, eta float64) int {
	return max(int(10/(eta*opt.Lambda)), int(20/(1-opt.Beta2)))
}

// TestD11Pinned fits the pinned drift, the mean turn a step at 8 angles over
// 16 runs × 3·10⁵ steps after the burn-in (batches from seeds 20000 + 1000i +
// s), on (1, sin 4φ, cos 4φ), in units of b₁'s sin 4φ coefficient: at η =
// 0.03 to 0.1, and with β₂ = 0.999 at η = 0.065 and 0.1.
func TestD11Pinned(t *testing.T) {
	testutil.LongExperiment(t)
	const steps, k, runs = 300000, 8, 16
	toy := toyOf(8)
	slow := adamW
	slow.Beta2 = 0.999
	type cfg struct {
		opt ToyOpt
		eta float64
	}
	var cfgs []cfg
	for _, eta := range []float64{0.03, 0.05, 0.065, 0.08, 0.1} {
		cfgs = append(cfgs, cfg{adamW, eta})
	}
	cfgs = append(cfgs, cfg{slow, 0.065}, cfg{slow, 0.1})
	for _, c := range cfgs {
		t.Run(fmt.Sprintf("β₂=%g η=%g", c.opt.Beta2, c.eta), func(t *testing.T) {
			burn := pinBurn(c.opt, c.eta)
			phis, ms, ses := make([]float64, k), make([]float64, k), make([]float64, k)
			tensor.ParallelFor(k, func(i int) {
				phis[i] = (float64(i) + 0.5) * quarter / k
				per := make([]float64, runs)
				for s := range runs {
					p := newPinRun(toy, c.opt, phis[i], uint64(1000*i+20000+s))
					for range burn {
						p.step(c.eta, nil)
					}
					var sum float64
					for range steps {
						sum += p.step(c.eta, nil)
					}
					per[s] = sum / steps
				}
				ms[i], ses[i] = meanSE(per)
			})
			r, cos, mean := inB1(toy, c.eta, c.opt.Lambda, phis, ms)
			seMax := 0.0
			for _, se := range ses {
				seMax = math.Max(seMax, se)
			}
			// the sin coefficient's error: Σ sin²4φ = k/2 over these angles
			b1 := b1Sin(toy, c.eta, c.opt.Lambda)
			t.Logf("pinned β₂ %v η = %.3f: r %.3f ± %.3f, cos %.3f, mean %+.2f ± %.2f e-6 (burn %d, %d×%d steps an angle)",
				c.opt.Beta2, c.eta, r, seMax*math.Sqrt(2.0/k)/b1, cos, mean*1e6, seMax/math.Sqrt(k)*1e6, burn, runs, steps)
		})
	}
}

// orbitPart returns ⟨x, T_J(θ)⟩/‖T_J(θ)‖².
func orbitPart(toy *Toy, theta, x []float64) float64 {
	vv, o := toy.split(theta)
	var d, nn float64
	for i := range toy.N {
		a, b := vv[2*i+1], -vv[2*i]
		d += x[2*i]*a + x[2*i+1]*b
		nn += a*a + b*b
	}
	for j := range toy.M {
		a, b := o[toy.M+j], -o[j]
		d += x[2*toy.N+j]*a + x[2*toy.N+toy.M+j]*b
		nn += a*a + b*b
	}
	return d / nn
}

// TestD11PinnedParts takes, at each of 8 pinned angles (16 runs × 2·10⁵ steps
// after the burn-in, the seeds of TestD11Pinned), the mean turn, ∇φ(θ̄)·E[Δθ] and the
// orbit part of E[Δθ] at θ̄, θ̄ the mean state at a step's start and Δθ the
// step before its turn, and fits each on (1, sin 4φ, cos 4φ) in units of b₁'s
// sin coefficient, at η = 0.05 and 0.1.
func TestD11PinnedParts(t *testing.T) {
	testutil.LongExperiment(t)
	const steps, k, runs = 200000, 8, 16
	toy := toyOf(8)
	n := toy.Size()
	for _, eta := range []float64{0.05, 0.1} {
		t.Run(fmt.Sprintf("η=%g", eta), func(t *testing.T) {
			burn := pinBurn(adamW, eta)
			phis := make([]float64, k)
			turn, grad, orb := make([]float64, k), make([]float64, k), make([]float64, k)
			tensor.ParallelFor(k, func(i int) {
				phis[i] = (float64(i) + 0.5) * quarter / k
				mean, dt := make([]float64, n), make([]float64, n)
				var sum float64
				for s := range runs {
					p := newPinRun(toy, adamW, phis[i], uint64(1000*i+20000+s))
					for range burn {
						p.step(eta, nil)
					}
					for range steps {
						for j, x := range p.r.Theta {
							mean[j] += x
						}
						sum += p.step(eta, dt)
					}
				}
				for j := range mean {
					mean[j] /= runs * steps
					dt[j] /= runs * steps
				}
				turn[i] = sum / (runs * steps)
				grad[i] = dot(angleGrad(toy, mean), dt)
				orb[i] = orbitPart(toy, mean, dt)
			})
			for _, f := range []struct {
				name string
				b    []float64
			}{{"turn (pinned)", turn}, {"∇φ(θ̄)·E[Δθ]", grad}, {"orbit part of E[Δθ] at θ̄", orb}} {
				r, cos, mean := inB1(toy, eta, adamW.Lambda, phis, f.b)
				t.Logf("η = %.3f %-28s r %.3f, cos %.3f, mean %+.2f e-6", eta, f.name, r, cos, mean*1e6)
			}
		})
	}
}
