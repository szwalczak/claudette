package scaling

import (
	"bytes"
	"cmp"
	"fmt"
	"io"
	"math"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"tolk/internal/gpt"
	"tolk/internal/plot"
	"tolk/internal/recipe"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// The isoFLOP runs of step 3 of tasks/11-modern.md (D10, derivation 6), and
// the tests of the vertex and of a law's optimum.

// TestIsoVertex: IsoVertex on curves whose vertex is known.
//   - A parabola in ln N, of a = 0.3 and its vertex at the family's k = 4.5
//     and a loss of 2.05, through the sizes 2 to 6 of the budget 10¹⁴: the
//     vertex is that parabola's, to 10⁻⁹, in either count where x is ln N in
//     that count; k* is 4.5, N_opt is N(k*) and D_opt is Tokens(10¹⁴, k*).
//   - The same losses read in the other count give another k*: the x of the
//     five sizes are spaced otherwise, and the vertex is fitted, not moved.
//   - Two seeds at each size, the losses moved by +e and −e: the vertex of
//     the ten points is the one of the five means (derivation 6).
//   - A parabola that opens downward, a = −0.3, has no minimum: ok is false,
//     and only C, Count and A are set.
//   - A nearly flat parabola whose vertex lies at x* = 800 or −800 has no
//     finite N_opt above 0: ok is false.
//   - isoInside, the report's column, puts the vertex at k* = 4.5 inside the
//     sizes 2 to 6, and one at k* = 8, or none, outside them.
//   - It panics on a budget that is not finite and above 0, on sizes and
//     losses of two lengths, on a size below 1, and on two distinct sizes.
func TestIsoVertex(t *testing.T) {
	const c, a, loss, kOpt = 1e14, 0.3, 2.05, 4.5
	ks := []int{2, 3, 4, 5, 6}
	curve := func(count Count, a, x0, loss float64) []float64 {
		vals := make([]float64, len(ks))
		for i, k := range ks {
			x := math.Log(count.N(float64(k)))
			vals[i] = a*(x-x0)*(x-x0) + loss
		}
		return vals
	}
	for _, count := range []Count{Chinchilla, Kaplan} {
		x0 := math.Log(count.N(kOpt))
		v, ok := IsoVertex(c, count, ks, curve(count, a, x0, loss))
		if !ok || v.C != c || v.Count != count || !near(v.A, a, 1e-9) || !near(v.X, x0, 1e-9) || !near(v.Loss, loss, 1e-9) ||
			!near(v.K, kOpt, 1e-9) || !near(v.N, count.N(v.K), 1e-14) || v.D != Tokens(c, v.K) || v.Ratio() != v.D/v.N {
			t.Errorf("%s: IsoVertex = %+v, %v; want a = %v, x* = %v, L* = %v, k* = %v, its N and D", count, v, ok, a, x0, loss, kOpt)
		}
		other := Kaplan
		if count == Kaplan {
			other = Chinchilla
		}
		w, ok := IsoVertex(c, other, ks, curve(count, a, x0, loss))
		if !ok || !(math.Abs(w.K-kOpt) > 0.05) {
			t.Errorf("%s's curve read in %s: k* = %v, %v; want a vertex more than 0.05 from %v", count, other, w.K, ok, kOpt)
		}
		t.Logf("%s's curve, vertex at k* = %v, read in %s: k* = %.3f", count, kOpt, other, w.K)
	}

	rng := tensor.NewRNG(3)
	means := curve(Chinchilla, a, math.Log(Chinchilla.N(kOpt)), loss)
	var ks2 []int
	var vals2 []float64
	for i, k := range ks {
		means[i] += 0.01 * rng.Normal()
		e := 0.01 * rng.Normal()
		ks2, vals2 = append(ks2, k, k), append(vals2, means[i]+e, means[i]-e)
	}
	v1, ok1 := IsoVertex(c, Chinchilla, ks, means)
	v2, ok2 := IsoVertex(c, Chinchilla, ks2, vals2)
	if !ok1 || !ok2 || !near(v2.X, v1.X, 1e-12) || !near(v2.A, v1.A, 1e-9) || !near(v2.Loss, v1.Loss, 1e-12) {
		t.Errorf("two seeds at each size: vertex %+v, %v; want the means' %+v, %v", v2, ok2, v1, ok1)
	}

	x0 := math.Log(Chinchilla.N(kOpt))
	if v, ok := IsoVertex(c, Kaplan, ks, curve(Kaplan, -a, x0, loss)); ok || v.C != c || v.Count != Kaplan || !near(v.A, -a, 1e-9) ||
		!math.IsNaN(v.X) || !math.IsNaN(v.Loss) || !math.IsNaN(v.N) || !math.IsNaN(v.K) || !math.IsNaN(v.D) {
		t.Errorf("a parabola that opens downward: %+v, %v; want no vertex, a = %v", v, ok, -a)
	}
	for _, far := range []float64{800, -800} {
		if v, ok := IsoVertex(c, Chinchilla, ks, curve(Chinchilla, 1e-6, far, 0)); ok || !(v.A > 0) || !math.IsNaN(v.N) {
			t.Errorf("a vertex at x* = %v: %+v, %v; want a > 0 and no vertex", far, v, ok)
		}
	}

	in, _ := IsoVertex(c, Chinchilla, ks, curve(Chinchilla, a, x0, loss))
	out, _ := IsoVertex(c, Chinchilla, ks, curve(Chinchilla, a, math.Log(Chinchilla.N(8)), loss))
	none, _ := IsoVertex(c, Chinchilla, ks, curve(Chinchilla, -a, x0, loss))
	if !isoInside(in, ks) || isoInside(out, ks) || isoInside(none, ks) {
		t.Errorf("isoInside at k* = %v, %v and none: %v, %v, %v; want true, false, false",
			in.K, out.K, isoInside(in, ks), isoInside(out, ks), isoInside(none, ks))
	}

	vals := curve(Chinchilla, a, x0, loss)
	for _, tt := range []struct {
		name string
		c    float64
		ks   []int
		vals []float64
	}{
		{"a budget of 0", 0, ks, vals},
		{"a budget of NaN", math.NaN(), ks, vals},
		{"a budget of +Inf", math.Inf(1), ks, vals},
		{"a loss too few", c, ks, vals[:4]},
		{"k = 0", c, []int{0, 3, 4, 5, 6}, vals},
		{"two sizes", c, []int{2, 3, 2, 3, 3}, vals},
	} {
		testutil.MustPanicWith(t, tt.name, "scaling: IsoVertex", func() { IsoVertex(tt.c, Chinchilla, tt.ks, tt.vals) })
	}
}

// slope returns dL/d ln k of the law l, fitted with N in count, at the size k
// of the family and the budget c, by derivation 6's derivatives:
//
//	dL/d ln k = −α·A·N^(−α)·(k·N'/N) + β·B·D^(−β)·(k·fwd'/fwd),
//
// with D = c/(3·fwd), whose D^(−β) = (3·fwd/c)^β grows as fwd^β, and the
// derivatives of the polynomials of FamilySize.
func slope(l Law, count Count, c, k float64) float64 {
	n := count.N(k)
	_, _, fwd := FamilySize(k)
	dn := 36864*k*k + 832*k + 139328
	if count == Kaplan {
		dn -= 139328
	}
	dfwd := 73728*k*k + 65536*k + 262144
	small := -l.Alpha * l.A * math.Pow(n, -l.Alpha) * k * dn / n
	large := l.Beta * l.B * math.Pow(Tokens(c, k), -l.Beta) * k * dfwd / fwd
	return small + large
}

// TestOptimum: the law's best size over the family.
//   - gridLaw, in either count, at D10's three budgets and at 10¹⁰ and
//     10²³, where k* is 0.075 and 86 in Chinchilla's count, near the grid's
//     ends: k is the root of dL/d ln k (slope), found by bisection, to
//     5·10⁻⁵ of itself, half the grid's step in ln k; the size grows with
//     the budget.
//   - A law without A, which makes the smallest model best, without B,
//     which makes the largest best, and a law of NaNs have no optimum
//     among the sizes: ok is false and k NaN.
//   - It panics on a budget that is not finite and above 0.
func TestOptimum(t *testing.T) {
	for _, count := range []Count{Chinchilla, Kaplan} {
		last := 0.0
		for _, c := range []float64{1e10, 1e14, 3e14, 1e15, 1e23} {
			k, ok := Optimum(gridLaw, count, c)
			lo, hi := math.Log(k)-0.01, math.Log(k)+0.01 // ln k of the root, where the slope turns from below 0 to above
			for range 60 {
				mid := (lo + hi) / 2
				if slope(gridLaw, count, c, math.Exp(mid)) < 0 {
					lo = mid
				} else {
					hi = mid
				}
			}
			if !ok || !(math.Abs(math.Log(k)-lo) <= 5e-5) || !(k > last) {
				t.Errorf("%s at %v: Optimum = %v, %v; want the root of dL/d ln k, %v, to 5e-5 of it, above %v", count, c, k, ok, math.Exp(lo), last)
			}
			t.Logf("%s at %g: k* = %.4f, the root %.4f, N_opt %.0f, D_opt %.0f", count, c, k, math.Exp(lo), count.N(k), Tokens(c, k))
			last = k
		}
	}
	noA, noB := gridLaw, gridLaw
	noA.A, noB.B = 0, 0
	nan := Law{E: math.NaN(), A: 1, B: 1, Alpha: 0.3, Beta: 0.3}
	for _, l := range []Law{noA, noB, nan} {
		if k, ok := Optimum(l, Chinchilla, 1e14); ok || !math.IsNaN(k) {
			t.Errorf("Optimum(%+v) = %v, %v; want none", l, k, ok)
		}
	}
	for _, c := range []float64{0, -1, math.NaN(), math.Inf(1)} {
		testutil.MustPanicWith(t, fmt.Sprintf("Optimum at %v", c), "scaling: Optimum", func() { Optimum(gridLaw, Chinchilla, c) })
	}
}

// isoRecipe returns the recipe of the family's size k at the budget c, its
// initialization drawn from seed (derivation 6): s27's, phase 8's recipe of
// D2, at Family(k)'s shape, d = 32k with k heads and L = k, trained for
// S = round(Tokens(c, k)/8192) steps of 32 windows of 256, with a warmup of
// round(S/10) steps and a point of the log every ⌈S/10⌉ steps, 11 points,
// on samples of 2¹⁸ positions (D10).
func isoRecipe(c float64, k int, seed uint64) recipe.Recipe {
	r, f := s27(), Family(k)
	r.Emb, r.Heads, r.Layers = f.D, f.Heads, f.L
	r.Steps = int(math.Round(Tokens(c, float64(k)) / float64(r.Batch*r.Context)))
	r.Warmup, r.Every, r.Eval, r.Seed = (r.Steps+5)/10, (r.Steps+9)/10, 1<<18, seed
	return r
}

// isoJob returns the job of the size k at the budget c (isoRecipe), its
// initialization drawn from seed and its data from seed + 1, at the peak
// rate lr. Its name, unique in the experiment, is the budget's, the size's
// and the seed's, and the rate's where it is not s27's 3·10⁻³:
// 1e14-k2-seed1, 3e14-k3-seed1-lr0.006.
func isoJob(c float64, k int, seed uint64, lr float64) job {
	r := isoRecipe(c, k, seed)
	name := fmt.Sprintf("%s-k%d-seed%d", strings.Replace(strconv.FormatFloat(c, 'g', -1, 64), "e+", "e", 1), k, seed)
	if lr != r.LR {
		r.LR = lr
		name += "-lr" + strconv.FormatFloat(lr, 'g', -1, 64)
	}
	return job{Name: name, Recipe: r, Data: seed + 1}
}

// The rate's check (D10, derivation 6): at isoRateBudget, the sizes
// isoRateKs run again at the rates isoRates, with the seed 1.
var (
	isoRateBudget = 3e14
	isoRateKs     = []int{3, 7}
	isoRates      = []float64{6e-3, 1.5e-3}
)

// TestIsoRecipe: the jobs of TestIsoFLOP.
//   - Each runs a recipe that passes Check, of Family(k)'s shape, and is
//     s27's but for its shape, its steps, warmup, points, samples and seeds.
//   - Its tokens spend the budget to within half a step: |C'/C − 1| ≤
//     1/(2S), and under 4.4·10⁻⁴ on the grid, whose steps run from 505 to
//     12,935 (derivation 6).
//   - Its log has 11 points: step 0, every ⌈S/10⌉ steps, and the last.
//   - Every name of the experiment, the rate's runs and a third seed's
//     among them, is unique, and the data's seed is the initialization's
//     plus 1.
func TestIsoRecipe(t *testing.T) {
	names := map[string]bool{}
	least, most, worst := math.MaxInt, 0, 0.0
	lr := s27().LR
	for _, b := range isoBudgets {
		for k := b.k0; k < b.k0+5; k++ {
			for seed := uint64(1); seed <= 3; seed++ {
				rates := []float64{lr}
				if b.c == isoRateBudget && slices.Contains(isoRateKs, k) && seed == 1 {
					rates = append(rates, isoRates...)
				}
				for _, rate := range rates {
					j := isoJob(b.c, k, seed, rate)
					r := j.Recipe
					if names[j.Name] || j.Data != seed+1 || r.LR != rate {
						t.Errorf("%s: a name seen before, data %d, rate %v; want a new name, %d and %v", j.Name, j.Data, r.LR, seed+1, rate)
					}
					names[j.Name] = true
					if err := r.Check(); err != nil {
						t.Errorf("%s: %v", j.Name, err)
					}
					want := s27()
					want.Emb, want.Heads, want.Layers, want.LR = 32*k, k, k, rate
					want.Steps, want.Warmup, want.Every, want.Eval, want.Seed = r.Steps, r.Warmup, r.Every, 1<<18, seed
					if r != want || (gpt.Config{V: r.Vocab, T: r.Context, D: r.Emb, Heads: r.Heads, L: r.Layers}) != Family(k) {
						t.Errorf("%s: recipe %+v, want s27's at Family(%d): %+v", j.Name, r, k, want)
					}
					step := float64(r.Batch * r.Context)
					spent := 3 * float64(Forward(Family(k))) * step * float64(r.Steps)
					points := r.Steps/r.Every + 1 // step 0 and every Every steps
					if r.Steps%r.Every != 0 {
						points++ // the last
					}
					if dev := math.Abs(spent/b.c - 1); !(dev <= 1/(2*float64(r.Steps))) || r.Warmup != int(math.Round(float64(r.Steps)/10)) || points != 11 {
						t.Errorf("%s: %d steps spend %v of %v, warmup %d, %d points; want within 1/(2S), round(S/10) and 11", j.Name, r.Steps, spent, b.c, r.Warmup, points)
					}
					least, most = min(least, r.Steps), max(most, r.Steps)
					worst = max(worst, math.Abs(spent/b.c-1))
				}
			}
		}
	}
	if least != 505 || most != 12935 || !(worst < 4.4e-4) {
		t.Errorf("steps from %d to %d, |C'/C − 1| up to %.3g; want 505 to 12,935 and under 4.4e-4", least, most, worst)
	}
}

// isoRun is a run of TestIsoFLOP: its budget c, its size k, the seed of its
// initialization, whose data's seed is the next, its peak rate lr, and its
// result.
type isoRun struct {
	c    float64
	k    int
	seed uint64
	lr   float64
	res  result
}

// tokens returns D, the tokens that the run trained on: its steps of Batch
// windows of T.
func (r isoRun) tokens() float64 {
	return float64(r.res.Taken * r.res.Job.Recipe.Batch * r.res.Job.Recipe.Context)
}

// isoThirdSeed is the pooled σ of the pairs at 10¹⁴ above which that budget
// runs a third seed (derivation 6): step 1's σ of a run, 0.0094, times
// √(χ²₅(0.95)/5), with χ²₅'s quantile 0.95, 11.0705: 0.0140.
var isoThirdSeed = 0.0094 * math.Sqrt(11.0705/5)

// TestIsoFLOP is step 3 of tasks/11-modern.md (D10, derivation 6): the
// isoFLOP runs, on the GPU, and the scaling law fitted on them.
//
// At each budget of 10¹⁴, 3·10¹⁴ and 10¹⁵ FLOPs it trains the family's five
// sizes, k = 2–6, 3–7 and 4–8 (isoJob), with the seeds (1, 2) and (2, 3).
// After 10¹⁴, the budget whose k = 4 trains phase 8's 10.6M tokens, it
// reads the pooled σ of its pairs, and runs a third seed there if that is
// above isoThirdSeed. Then the rate's check: k = 3 and 7 at 3·10¹⁴ at
// 6·10⁻³ and 1.5·10⁻³, with the seeds (1, 2). A run that diverges fails the
// test. Then it logs the analysis (isoReport).
//
// The runs take about 5 hours, alone on the machine for their speeds; their
// files are in checkpoints/phase11/isoflop/, and an interrupted test
// resumes at its first run without a result (D15). Once every run is
// there, the test reads them back and logs the analysis in seconds:
//
//	LLM_LONG=1 LLM_CHARTS=tasks/11-modern go test -v -timeout 0 -run 'TestIsoFLOP$' ./internal/scaling
func TestIsoFLOP(t *testing.T) {
	testutil.LongExperiment(t)
	h := newHarness(t, "isoflop", isoRecipe(1e14, 2, 1))
	train := func(c float64, k int, seed uint64, lr float64) isoRun {
		res := h.must(t, isoJob(c, k, seed, lr))
		if res.Diverged {
			t.Fatalf("%s diverged at step %d", res.Job.Name, res.Taken)
		}
		return isoRun{c: c, k: k, seed: seed, lr: lr, res: res}
	}
	lr := s27().LR
	var runs, rates []isoRun
	for i, b := range isoBudgets {
		for seed := uint64(1); seed <= 2; seed++ {
			for k := b.k0; k < b.k0+5; k++ {
				runs = append(runs, train(b.c, k, seed, lr))
			}
		}
		if i > 0 {
			continue
		}
		sd, dof := PooledSD(isoGroups(runs, b.c))
		verdict := "no third seed"
		if sd > isoThirdSeed {
			verdict = "a third seed runs"
		}
		t.Logf("%s: the pooled σ of the pairs %.4f at %d degrees of freedom, against %.4f: %s", b.label, sd, dof, isoThirdSeed, verdict)
		if sd > isoThirdSeed {
			for k := b.k0; k < b.k0+5; k++ {
				runs = append(runs, train(b.c, k, 3, lr))
			}
		}
	}
	for _, k := range isoRateKs {
		for _, rate := range isoRates {
			rates = append(rates, train(isoRateBudget, k, 1, rate))
		}
	}
	isoReport(t, runs, rates)
}

// isoGroups returns the losses of the runs at the budget c, a group for each
// size, in the order of the runs: the seeds' spread at each size.
func isoGroups(runs []isoRun, c float64) [][]float64 {
	var groups [][]float64
	at := map[int]int{} // a size's group
	for _, r := range runs {
		if r.c != c {
			continue
		}
		i, ok := at[r.k]
		if !ok {
			i = len(groups)
			at[r.k] = i
			groups = append(groups, nil)
		}
		groups[i] = append(groups[i], r.res.Val)
	}
	return groups
}

// isoCurve returns the sizes and the losses of the runs at the budget c, of
// the seed seed, or of every seed at seed 0.
func isoCurve(runs []isoRun, c float64, seed uint64) (ks []int, vals []float64) {
	for _, r := range runs {
		if r.c == c && (seed == 0 || r.seed == seed) {
			ks, vals = append(ks, r.k), append(vals, r.res.Val)
		}
	}
	return ks, vals
}

// isoLawPoints returns the runs as points of a law in count: the run's N in
// count, the tokens it trained on, and its loss.
func isoLawPoints(runs []isoRun, count Count) []Point {
	ps := make([]Point, len(runs))
	for i, r := range runs {
		ps[i] = Point{N: count.N(float64(r.k)), D: r.tokens(), Val: r.res.Val}
	}
	return ps
}

// isoReport logs the analysis of TestIsoFLOP's runs, and of the rate's
// check, rates (derivation 6), and with LLM_CHARTS draws each count's
// isoFLOP chart (isoChart):
//   - the table of the runs (isoTable), and each budget's pooled σ;
//   - in each count, Chinchilla's and Kaplan's, the vertices and the power
//     laws (isoVertices), and the law with its valley, the budgets left out
//     and its optimum (isoLaw);
//   - the laws' predictions of phase 8's runs (isoPredictions);
//   - the rate's check (isoRateCheck).
//
// It returns what it found, for its rehearsal to check (isoSummary).
func isoReport(t *testing.T, runs, rates []isoRun) (s isoSummary) {
	isoTable(t, append(slices.Clone(runs), rates...))
	s.sigma = map[float64]float64{}
	for _, b := range isoBudgets {
		sd, dof := PooledSD(isoGroups(runs, b.c))
		s.sigma[b.c] = sd
		t.Logf("%s: the pooled σ of the seeds %.4f at %d degrees of freedom", b.label, sd, dof)
	}
	for _, count := range []Count{Chinchilla, Kaplan} {
		s.aN[count] = isoVertices(t, runs, count)
		s.laws[count] = isoLaw(t, runs, count)
		name := "isoflop"
		if count == Kaplan {
			name += "-kaplan"
		}
		testutil.DrawChart(t, name, isoChart(runs, count))
	}
	isoPredictions(t, s.laws)
	s.bound, s.shift = isoRateCheck(t, runs, rates, s.sigma[isoRateBudget])
	return s
}

// isoSummary is what isoReport finds: each budget's pooled σ, by its C; in
// each count, indexed by Count, the vertices' a_N (isoVertices) and the
// law (isoLaw); and the rate's check's bound on |d| and each size's shift
// (isoRateCheck).
type isoSummary struct {
	sigma map[float64]float64
	aN    [2]float64
	laws  [2]Law
	bound float64
	shift map[int]float64
}

// isoTable logs a row for each run: its budget, its size in both counts, its
// steps and tokens, its tokens a parameter, its seeds and rate, its loss,
// and its speed and times.
func isoTable(t *testing.T, runs []isoRun) {
	rows := []string{"C      k  N          N blocks   steps  D (M)    D/N    seeds  lr      val (nats)  tokens/s  steps (s)  evals (s)"}
	for _, r := range runs {
		n := Chinchilla.N(float64(r.k))
		rows = append(rows, fmt.Sprintf("%-5.0e  %d  %-9.0f  %-9.0f  %5d  %7.3f  %5.1f  %d, %d   %-6g  %10.6f  %8.0f  %9.1f  %9.1f",
			r.c, r.k, n, Kaplan.N(float64(r.k)), r.res.Taken, r.tokens()/1e6, r.tokens()/n, r.seed, r.res.Job.Data, r.lr,
			r.res.Val, r.res.speed(), r.res.Steps, r.res.Evals))
	}
	t.Logf("the runs, all of val at S = 128:\n%s", strings.Join(rows, "\n"))
}

// isoInside reports whether the vertex v lies between the least and the
// largest of the sizes ks, in its count: false where v has none, its X NaN.
func isoInside(v Vertex, ks []int) bool {
	return v.X >= math.Log(v.Count.N(float64(slices.Min(ks)))) && v.X <= math.Log(v.Count.N(float64(slices.Max(ks))))
}

// isoVertices logs, in count, each budget's vertex from all its runs and
// from each seed's, and the power laws of N_opt and D_opt in C across the
// budgets, from all the runs and from each seed's (derivation 6). It
// returns a_N, the exponent of N_opt from all the runs' vertices, or NaN
// where fewer than two budgets have one.
func isoVertices(t *testing.T, runs []isoRun, count Count) (aN float64) {
	seeds := map[uint64]bool{}
	for _, r := range runs {
		seeds[r.seed] = true
	}
	rows := []string{"C      a        k*     N_opt      D_opt (M)  D/N     L*      inside  k* by seed"}
	lnC, lnN, lnD := []float64{}, []float64{}, []float64{}
	bySeed := map[uint64][2][]float64{} // each seed's ln C and ln N_opt
	for _, b := range isoBudgets {
		ks, vals := isoCurve(runs, b.c, 0)
		v, ok := IsoVertex(b.c, count, ks, vals)
		var per []string
		for s := uint64(1); seeds[s]; s++ {
			ks, vals := isoCurve(runs, b.c, s)
			if len(ks) == 0 {
				per = append(per, "—")
				continue
			}
			w, ok := IsoVertex(b.c, count, ks, vals)
			per = append(per, fmt.Sprintf("%.2f", w.K))
			if ok {
				p := bySeed[s]
				bySeed[s] = [2][]float64{append(p[0], math.Log(b.c)), append(p[1], math.Log(w.N))}
			}
		}
		rows = append(rows, fmt.Sprintf("%-5.0e  %7.4f  %5.2f  %-9.0f  %9.3f  %6.2f  %.4f  %-6v  %s",
			b.c, v.A, v.K, v.N, v.D/1e6, v.Ratio(), v.Loss, isoInside(v, ks), strings.Join(per, ", ")))
		if ok {
			lnC, lnN, lnD = append(lnC, math.Log(b.c)), append(lnN, math.Log(v.N)), append(lnD, math.Log(v.D))
		}
	}
	t.Logf("the vertices in %s (inside: between the budget's least and largest size):\n%s", count, strings.Join(rows, "\n"))
	if len(lnC) < 2 {
		t.Logf("%s: %d vertices, no power law", count, len(lnC))
		return math.NaN()
	}
	aN, bN := Line(lnC, lnN)
	aD, bD := Line(lnC, lnD)
	t.Logf("%s, from %d vertices: N_opt = %.4g·C^%.3f, D_opt = %.4g·C^%.3f; Kaplan's a_N 0.73, Chinchilla's 0.50",
		count, len(lnC), math.Exp(bN), aN, math.Exp(bD), aD)
	for s := uint64(1); seeds[s]; s++ {
		if p := bySeed[s]; distinct(p[0]) >= 2 {
			a, _ := Line(p[0], p[1])
			t.Logf("%s, the seed %d alone, from %d vertices: a_N %.3f", count, s, len(p[0]), a)
		}
	}
	return aN
}

// isoLaw fits Chinchilla's law to the runs in count (FitLaw, derivation 6)
// and logs it: its five numbers, its RSS and the RMS of its residuals, its
// own exponent β/(α + β), and whether α or β lies at an end of FitLaw's
// grid, where the least RSS may lie beyond it; the valley of the fits within 10% of its RSS;
// the law fitted with each budget left out, and its error on that budget;
// and the law's optimum over the family at each budget (Optimum). It returns
// the law, or a law of NaNs, and fails t, if no pair of the grid fits.
func isoLaw(t *testing.T, runs []isoRun, count Count) Law {
	ps := isoLawPoints(runs, count)
	fits := FitLaw(ps)
	if len(fits) == 0 {
		t.Errorf("%s: no law fits the runs", count)
		nan := math.NaN()
		return Law{E: nan, A: nan, B: nan, Alpha: nan, Beta: nan}
	}
	l := fits[0]
	edge := func(e float64) bool { return e == exponent(gridLo) || e == exponent(gridHi) }
	t.Logf("the law in %s: L = %.4f + %.5g/N^%.2f + %.5g/D^%.2f; RSS %.4g, RMS %.4f over %d runs; β/(α+β) = %.3f; at the grid's edge %v",
		count, l.E, l.A, l.Alpha, l.B, l.Beta, l.RSS, math.Sqrt(l.RSS/float64(len(ps))), len(ps), l.Beta/(l.Alpha+l.Beta), edge(l.Alpha) || edge(l.Beta))

	valley := fits[:1]
	for len(valley) < len(fits) && fits[len(valley)].RSS <= 1.1*l.RSS {
		valley = fits[:len(valley)+1]
	}
	span := func(f func(Fit) float64) string {
		lo, hi := math.Inf(1), math.Inf(-1)
		for _, v := range valley {
			lo, hi = min(lo, f(v)), max(hi, f(v))
		}
		return fmt.Sprintf("%.4g to %.4g", lo, hi)
	}
	t.Logf("%s: the valley, %d fits within 10%% of the least RSS: α %s, β %s, E %s, A %s, B %s, β/(α+β) %s", count, len(valley),
		span(func(f Fit) float64 { return f.Alpha }), span(func(f Fit) float64 { return f.Beta }), span(func(f Fit) float64 { return f.E }),
		span(func(f Fit) float64 { return f.A }), span(func(f Fit) float64 { return f.B }),
		span(func(f Fit) float64 { return f.Beta / (f.Alpha + f.Beta) }))
	for _, end := range []Fit{slices.MinFunc(valley, byAlpha), slices.MaxFunc(valley, byAlpha)} {
		t.Logf("%s: at the valley's α = %.2f: L = %.4f + %.5g/N^%.2f + %.5g/D^%.2f, RSS %.4g", count, end.Alpha, end.E, end.A, end.Alpha, end.B, end.Beta, end.RSS)
	}

	for _, b := range isoBudgets {
		var in, out []isoRun
		for _, r := range runs {
			if r.c == b.c {
				out = append(out, r)
			} else {
				in = append(in, r)
			}
		}
		fits := FitLaw(isoLawPoints(in, count))
		if len(fits) == 0 {
			t.Logf("%s without %s: no law fits", count, b.label)
			continue
		}
		f := fits[0]
		var sum, worst float64
		for _, p := range isoLawPoints(out, count) {
			e := p.Val - f.Loss(p.N, p.D)
			sum, worst = sum+e, max(worst, math.Abs(e))
		}
		t.Logf("%s without %s: α %.2f, β %.2f, E %.4f; on %s val − L is %+.4f on average, %.4f at most",
			count, b.label, f.Alpha, f.Beta, f.E, b.label, sum/float64(len(out)), worst)
	}

	for _, b := range isoBudgets {
		if k, ok := Optimum(l.Law, count, b.c); ok {
			t.Logf("%s: the law's optimum at %s: k* = %.2f, N_opt %.0f, D_opt %.3fM, D/N %.2f, L %.4f",
				count, b.label, k, count.N(k), Tokens(b.c, k)/1e6, Tokens(b.c, k)/count.N(k), l.Loss(count.N(k), Tokens(b.c, k)))
		} else {
			t.Logf("%s: the law has no optimum at %s among k = 1/16 to 256", count, b.label)
		}
	}
	return l.Law
}

// byAlpha orders fits by their α.
func byAlpha(p, q Fit) int { return cmp.Compare(p.Alpha, q.Alpha) }

// phase8Runs are phase 8's four runs of D1 of tasks/11-modern.md, on the
// CPU: each one's shape, its steps of 8,192 tokens, and its val, all of val
// at S = 128, which the laws predict (derivation 6). S27 lies inside the
// family, between two budgets; md20 is the family's k = 6; mw20 and mw85
// have d/L = 64, off the family's shape, and mw85 2.4 times past its
// largest budget.
var phase8Runs = []struct {
	name  string
	c     gpt.Config
	steps int
	val   float64
}{
	{"S27", Family(4), 3300, 1.9609},
	{"md20, the deeper M", Family(6), 2440, 1.8746},
	{"mw20, the wider M", gpt.Config{V: 4096, T: 256, D: 256, Heads: 8, L: 4}, 2440, 1.8372},
	{"mw85, the wider M", gpt.Config{V: 4096, T: 256, D: 256, Heads: 8, L: 4}, 10376, 1.5326},
}

// isoPredictions logs what the law of each count predicts of phase 8's four
// runs, and of S27 on the GPU, the mean of step 1's nine runs if
// checkpoints/phase11/noise/ has them, against each one's val.
func isoPredictions(t *testing.T, laws [2]Law) {
	rows := []string{"run                  N          N blocks   D (M)    C          val     Chinchilla's law  error    Kaplan's law  error"}
	row := func(name string, c gpt.Config, steps int, val float64) {
		m := gpt.New(c, tensor.NewRNG(1))
		n, blocks, d := float64(m.NumParams()), blockParams(m), float64(steps*8192)
		lc, lk := laws[Chinchilla].Loss(n, d), laws[Kaplan].Loss(float64(blocks), d)
		rows = append(rows, fmt.Sprintf("%-19s  %-9.0f  %-9d  %7.3f  %.3e  %.4f  %16.4f  %+.4f  %12.4f  %+.4f",
			name, n, blocks, d/1e6, 3*float64(Forward(c))*d, val, lc, val-lc, lk, val-lk))
	}
	for _, r := range phase8Runs {
		row(r.name, r.c, r.steps, r.val)
	}
	var gpu []float64
	for _, s := range [][2]uint64{{1, 2}, {2, 2}, {3, 2}, {4, 2}, {5, 2}, {1, 3}, {1, 4}, {1, 5}, {1, 6}} {
		j := noiseJob(s[0], s[1])
		res, err := load(filepath.Join(runsDir, "noise", j.Name), j)
		if err != nil {
			t.Logf("step 1's runs are not all there (%v): S27 on the GPU is left out", err)
			gpu = nil
			break
		}
		gpu = append(gpu, res.Val)
	}
	if len(gpu) > 0 {
		mean, sd := MeanSD(gpu)
		row(fmt.Sprintf("S27 on the GPU, %d", len(gpu)), Family(4), 3300, mean)
		t.Logf("S27 on the GPU: the mean of step 1's %d runs, σ %.4f", len(gpu), sd)
	}
	t.Logf("the laws' predictions, error = val − L:\n%s", strings.Join(rows, "\n"))
}

// isoRateCheck logs the rate's check (derivation 6): each run of rates against
// the run of its size, budget and seed at s27's rate, d = v_rate − v, which
// moves the point by more than the noise if |d| > 1.96·√2·sigma, sigma being
// that budget's pooled σ. Where a size's best rate has d < 0, it fits the
// budget's parabola again with that size's points moved by d, each size
// alone and both together, and logs the moved vertex in both counts. It
// returns the bound on |d|, and each size's best d below 0, by which its
// points moved.
func isoRateCheck(t *testing.T, runs, rates []isoRun, sigma float64) (bound float64, shift map[int]float64) {
	bound = 1.96 * math.Sqrt2 * sigma
	if len(rates) == 0 {
		return bound, nil
	}
	shift = map[int]float64{}
	for _, r := range rates {
		i := slices.IndexFunc(runs, func(b isoRun) bool { return b.c == r.c && b.k == r.k && b.seed == r.seed })
		if i < 0 {
			t.Errorf("%s has no run at s27's rate to compare with", r.res.Job.Name)
			continue
		}
		d := r.res.Val - runs[i].res.Val
		t.Logf("k = %d at %g: val %.4f against %.4f at %g, d = %+.4f; beyond the noise, |d| > %.4f: %v",
			r.k, r.lr, r.res.Val, runs[i].res.Val, runs[i].lr, d, bound, math.Abs(d) > bound)
		if d < shift[r.k] {
			shift[r.k] = d
		}
	}
	moved := func(only map[int]float64) []isoRun { // at every budget, though only isoRateBudget's are read
		out := slices.Clone(runs)
		for i, r := range out {
			if d, ok := only[r.k]; ok {
				out[i].res.Val += d
			}
		}
		return out
	}
	var cases []map[int]float64
	for _, k := range isoRateKs {
		if d, ok := shift[k]; ok {
			cases = append(cases, map[int]float64{k: d})
		}
	}
	if len(cases) == 2 {
		cases = append(cases, shift)
	}
	for _, count := range []Count{Chinchilla, Kaplan} {
		ks, vals := isoCurve(runs, isoRateBudget, 0)
		v, _ := IsoVertex(isoRateBudget, count, ks, vals)
		for _, only := range cases {
			ks, vals := isoCurve(moved(only), isoRateBudget, 0)
			w, _ := IsoVertex(isoRateBudget, count, ks, vals)
			var by []string
			for _, k := range isoRateKs {
				if d, ok := only[k]; ok {
					by = append(by, fmt.Sprintf("k = %d by %+.4f", k, d))
				}
			}
			t.Logf("%s at %g, %s: k* %.2f → %.2f, N_opt %.0f → %.0f, inside the sizes %v",
				count, isoRateBudget, strings.Join(by, " and "), v.K, w.K, v.N, w.N, isoInside(w, ks))
		}
	}
	return bound, shift
}

// isoChart draws the isoFLOP chart of the runs in count: each budget's runs
// against x = ln N, each run a short level stroke at its loss, 0.06 wide in
// x, and the budget's parabola from x 0.15 before its least size to 0.15
// past its largest, where it has a minimum, in the budget's color.
func isoChart(runs []isoRun, count Count) func(io.Writer) error {
	return func(w io.Writer) error {
		var series []plot.Series
		for _, b := range isoBudgets {
			var x, y []float64
			ks, vals := isoCurve(runs, b.c, 0)
			if v, ok := IsoVertex(b.c, count, ks, vals); ok {
				lo, hi := math.Log(count.N(float64(b.k0)))-0.15, math.Log(count.N(float64(b.k0+4)))+0.15
				for i := range 61 {
					u := lo + (hi-lo)*float64(i)/60
					x, y = append(x, u), append(y, v.A*(u-v.X)*(u-v.X)+v.Loss)
				}
				x, y = append(x, math.NaN()), append(y, math.NaN())
			}
			for i, k := range ks {
				u := math.Log(count.N(float64(k)))
				x, y = append(x, u-0.03, u+0.03, math.NaN()), append(y, vals[i], vals[i], math.NaN())
			}
			series = append(series, plot.Series{Name: b.label, X: x, Y: y})
		}
		xLabel := "ln N, every parameter (Chinchilla's count)"
		if count == Kaplan {
			xLabel = "ln N, the blocks' parameters (Kaplan's count)"
		}
		return plot.Lines(w, "IsoFLOP curves: val against the model's size at three budgets", xLabel, "val (nats)", nil, series)
	}
}

// TestIsoReport rehearses TestIsoFLOP's analysis (isoReport) on runs made by
// gridLaw, L = 1.2 + 40/N^0.34 + 60/D^0.28, at each run's own N and D: the
// two seeds of each size at its loss + e and − e, e of σ 0.0094, so that each
// size's mean is the law's; and the rate's runs at seed 1's loss + d, d =
// −0.05 for k = 3 at 6·10⁻³ and +0.01 for the others.
//   - Each budget's pooled σ is the pairs' own: each size's pair adds
//     (2e)²/2 at one degree of freedom, so s² = Σ 2e²/5.
//   - The vertices' a_N in Chinchilla's count is the law's own optimum's
//     over the family (optimumSlope) to 0.005, as in TestFitNoise without
//     noise: each size's mean is the law's.
//   - The law in Chinchilla's count is gridLaw, as on the means
//     (derivation 6): the pairs' ±e add only to its RSS. Kaplan's is
//     another, fitted on other N.
//   - The rate's check calls a |d| beyond 2.77 times 3·10¹⁴'s σ a move, and
//     moves k = 3 alone, by −0.05.
//   - Each chart draws.
//
// It logs the whole analysis, to be read before TestIsoFLOP's own. It draws
// no chart into LLM_CHARTS, which would replace the experiment's. It runs
// under -short too, as TestArchReport does: its checks are the report's only
// test, and it takes about a second (the review of phase 11).
func TestIsoReport(t *testing.T) {
	t.Setenv("LLM_CHARTS", "")
	rng := tensor.NewRNG(5)
	lr := s27().LR
	var runs []isoRun
	sigma := map[float64]float64{} // each budget's σ by construction
	for _, b := range isoBudgets {
		e := make([]float64, 5) // each size's
		var ss float64
		for i := range e {
			e[i] = 0.0094 * rng.Normal()
			ss += 2 * e[i] * e[i]
		}
		sigma[b.c] = math.Sqrt(ss / 5)
		for _, s := range []struct {
			seed uint64
			sign float64
		}{{1, 1}, {2, -1}} {
			for k := b.k0; k < b.k0+5; k++ {
				j := isoJob(b.c, k, s.seed, lr)
				r := isoRun{c: b.c, k: k, seed: s.seed, lr: lr, res: result{Job: j, Taken: j.Recipe.Steps, Steps: 100, Evals: 30}}
				r.res.Val = gridLaw.Loss(Chinchilla.N(float64(k)), r.tokens()) + s.sign*e[k-b.k0]
				runs = append(runs, r)
			}
		}
	}
	var rates []isoRun
	for _, k := range isoRateKs {
		i := slices.IndexFunc(runs, func(r isoRun) bool { return r.c == isoRateBudget && r.k == k && r.seed == 1 })
		for _, rate := range isoRates {
			d := 0.01
			if k == 3 && rate == 6e-3 {
				d = -0.05
			}
			r := runs[i]
			r.lr, r.res.Job = rate, isoJob(isoRateBudget, k, 1, rate)
			r.res.Val += d
			rates = append(rates, r)
		}
	}
	s := isoReport(t, runs, rates)
	for _, b := range isoBudgets {
		if !near(s.sigma[b.c], sigma[b.c], 1e-9) {
			t.Errorf("%s: the pooled σ %v, want the pairs' %v", b.label, s.sigma[b.c], sigma[b.c])
		}
	}
	if own := optimumSlope(gridLaw); !(math.Abs(s.aN[Chinchilla]-own) <= 0.005) {
		t.Errorf("the vertices' a_N in Chinchilla's count %v, want the law's optimum's %v to 0.005", s.aN[Chinchilla], own)
	}
	if !isLaw(s.laws[Chinchilla], gridLaw) || s.laws[Kaplan] == s.laws[Chinchilla] {
		t.Errorf("the laws in Chinchilla's count %+v and Kaplan's %+v, want %+v and another", s.laws[Chinchilla], s.laws[Kaplan], gridLaw)
	}
	if !near(s.bound, 2.7719*sigma[isoRateBudget], 1e-4) {
		t.Errorf("the rate's check: a move beyond %v, want 2.77 times 3e14's σ %v", s.bound, sigma[isoRateBudget])
	}
	if len(s.shift) != 1 || !near(s.shift[3], -0.05, 1e-9) {
		t.Errorf("the rate's check moves %v, want k = 3 alone by −0.05", s.shift)
	}
	for _, count := range []Count{Chinchilla, Kaplan} {
		var b bytes.Buffer
		if err := isoChart(runs, count)(&b); err != nil || !strings.Contains(b.String(), "</svg>") {
			t.Errorf("%s: the chart: %v, %d bytes", count, err, b.Len())
		}
	}
}
