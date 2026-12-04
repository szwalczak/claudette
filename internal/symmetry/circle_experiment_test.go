package symmetry

import (
	"encoding/csv"
	"fmt"
	"io"
	"math"
	"math/cmplx"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"tolk/internal/cli"
	"tolk/internal/plot"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// Step 3's measurement (tasks/12c-symmetry.md, step 3's Results, fixed
// before the runs): the stationary law of AdamW's angle on the toy's
// circles, predicted from its drift and noise on 20 long runs
// (TestCirclePrediction), then histogrammed over 1,000 seeds
// (TestCircleDensity).

// The experiment's settings: the folded circle of π/2 (the law's period,
// TestCircleEquivariant) in 32 bins, the two rates, the lags of Kramers and
// Moyal, the long runs and the seeds.
const (
	quarter     = math.Pi / 2
	circleBins  = 32
	longRuns    = 20
	longBurn    = 100000
	longSteps   = 10000000
	longEvery   = 10
	densitySeed = 1000
	seeds       = 1000
	seedSteps   = 1000000
)

// smoothSteps is the window of the smoothed angle, past the jitter's
// correlation (step 3's Results, the pilot) and short of the slow motion.
const smoothSteps = 300

var (
	circleRates = []float64{0.03, 0.1}
	circleLags  = []int{30, 100, 300, 1000, 3000} // steps, the angle's
	smoothLags  = []int{300, 1000, 3000}          // steps, the smoothed angle's
)

// circleDir is where the experiment's files go.
var circleDir = filepath.Join(testutil.CheckpointDir, "phase12c", "circle")

// longPaths runs the 20 long runs at the rate η, run s from init seed
// 2s + 5000 and batches 2s + 5001: a burn-in, then the angle every 10 steps,
// unwrapped; and each run's circle at the end.
func longPaths(toy *Toy, eta float64) (paths [][]float64, circles []int) {
	paths, circles = make([][]float64, longRuns), make([]int, longRuns)
	tensor.ParallelFor(longRuns, func(s int) {
		run := toy.NewRun(adamW, toy.Init(tensor.NewRNG(uint64(2*s+5000)), 0.5), tensor.NewRNG(uint64(2*s+5001)))
		for range longBurn {
			run.Step(eta)
		}
		p := make([]float64, 0, longSteps/longEvery)
		for t := range longSteps {
			run.Step(eta)
			if t%longEvery == 0 {
				phi, _ := toy.Angle(run.Theta)
				p = append(p, phi)
			}
		}
		_, circles[s] = toy.Angle(run.Theta)
		paths[s] = Unwrap(p)
	})
	return paths, circles
}

// lagVariance returns Var(Δφ) over all increments of the paths at the lag of
// `lag` samples: the jitter's plateau, then the slow motion's growth.
func lagVariance(paths [][]float64, lag int) float64 {
	var s, s2 float64
	var n int
	for _, p := range paths {
		for t := 0; t+lag < len(p); t++ {
			d := p[t+lag] - p[t]
			s += d
			s2 += d * d
			n++
		}
	}
	m := s / float64(n)
	return s2/float64(n) - m*m
}

// mixing returns the e-folding lag, in steps, of the centered
// autocorrelation of z = e^{4iφ}, the first Fourier mode of the folded
// circle: how long the folded law takes to forget where it was. The lags
// double from one sample; −1 if it does not fall below 1/e within the paths.
func mixing(paths [][]float64) int {
	zs := make([][]complex128, len(paths))
	var mean complex128
	var n int
	for i, p := range paths {
		zs[i] = make([]complex128, len(p))
		for t, phi := range p {
			zs[i][t] = cmplx.Exp(complex(0, 4*phi))
			mean += zs[i][t]
			n++
		}
	}
	mean /= complex(float64(n), 0)
	acf := func(lag int) float64 {
		var c, v float64
		for _, z := range zs {
			for t := 0; t+lag < len(z); t++ {
				a, b := z[t]-mean, z[t+lag]-mean
				c += real(b * cmplx.Conj(a))
				v += real(a * cmplx.Conj(a))
			}
		}
		return c / v
	}
	for lag := 1; lag < len(paths[0])/10; lag *= 2 {
		if acf(lag) < 1/math.E {
			return lag * longEvery
		}
	}
	return -1
}

// firstOrderDrift is the drift along the circle that AdamW's mean step has
// to first order in ηλ, at a balanced point whose hidden Gram matrix is
// G = R(φ)ᵀ·diag(s)·R(φ), with Adam's √v̂ of the noise alone, σ/√B times
// √R_kk on V's column k and √S_kk on O's row k (a proposal for the joint
// work of D11, derived in step 3's Results):
//
//	b₁(φ) = ηλ·(s₁ − s₂)²·sin 4φ / (4·(√G₁₁ + √G₂₂)·(G₂₂√G₁₁ + G₁₁√G₂₂))
//
// stable where sin 4φ falls through 0: φ = π/4 + kπ/2, the hidden coordinates
// of equal norm.
func firstOrderDrift(s [2]float64, eta, lambda, phi float64) float64 {
	c, sn := math.Cos(phi), math.Sin(phi)
	g11, g22 := s[0]*c*c+s[1]*sn*sn, s[0]*sn*sn+s[1]*c*c
	r11, r22 := math.Sqrt(g11), math.Sqrt(g22)
	return eta * lambda * (s[0] - s[1]) * (s[0] - s[1]) * math.Sin(4*phi) / (4 * (r11 + r22) * (g22*r11 + g11*r22))
}

// centers returns the centers of the folded circle's bins.
func centers() []float64 {
	x := make([]float64, circleBins)
	for i := range x {
		x[i] = (float64(i) + 0.5) * quarter / circleBins
	}
	return x
}

// predictionFile names the prediction of the rate η.
func predictionFile(eta float64) string {
	return filepath.Join(circleDir, fmt.Sprintf("prediction-eta%v.csv", eta))
}

// TestCirclePrediction (step 3, predicted first): at each rate, 20 runs of
// 10⁷ steps after 10⁵ of burn-in, the angle every 10 steps. Logged: Var(Δφ)
// against the lag, the folded mixing time, each run's circle and its net
// turn. Then for the angle itself ("p", at the lags of circleLags) and for
// the angle smoothed over 300 steps ("s", Smooth, at the lags of
// smoothLags, none shorter than the window): Kramers and Moyal's drift and
// noise at each lag beside the first-order drift, the law that Stationary
// gives, its spread by halving the runs (50 halvings, q = 0.99), and the
// runs' own histogram, the ergodic estimate. Written to
// checkpoints/phase12c/circle/ for TestCircleDensity, which must not run
// before it.
func TestCirclePrediction(t *testing.T) {
	testutil.LongExperiment(t)
	if err := os.MkdirAll(circleDir, 0o755); err != nil {
		t.Fatal(err)
	}
	toy := toyOf(8)
	x := centers()
	for _, eta := range circleRates {
		paths, circles := longPaths(toy, eta)
		var line string
		for _, lag := range []int{1, 3, 10, 30, 100, 300, 1000, 3000, 10000} {
			line += fmt.Sprintf(" %d: %.3g", lag*longEvery, lagVariance(paths, lag))
		}
		t.Logf("η = %v: Var(Δφ) at the lag (steps):%s", eta, line)
		var turns float64
		for _, p := range paths {
			turns += math.Abs(p[len(p)-1]-p[0]) / quarter
		}
		t.Logf("η = %v: folded mixing time %d steps; circles %v; |net turn| %.1f quarters a run on average", eta, mixing(paths), circles, turns/longRuns)
		drift := make([]float64, circleBins)
		for i, phi := range x {
			drift[i] = firstOrderDrift(toy.S, eta, adamW.Lambda, phi)
		}
		t.Logf("η = %v: first-order drift (10⁻⁶ a step)%s", eta, testutil.FormatRow(" %.3g", scaled(drift, 1e6)))
		smoothed := make([][]float64, longRuns)
		for i, p := range paths {
			smoothed[i] = Smooth(p, smoothSteps/longEvery)
		}
		header, cols := []string{"phi", "drift1"}, [][]float64{x, drift}
		var spreads []string
		for _, kind := range []struct {
			name  string
			paths [][]float64
			lags  []int
		}{{"p", paths, circleLags}, {"s", smoothed, smoothLags}} {
			h, c, sp := predictKind(t, eta, kind.name, kind.paths, kind.lags)
			header, cols, spreads = append(header, h...), append(cols, c...), append(spreads, sp...)
		}
		if err := cli.ReplaceFile(predictionFile(eta), func(w io.Writer) error { return writeColumns(w, header, cols) }); err != nil {
			t.Fatal(err)
		}
		if err := cli.ReplaceFile(spreadFile(eta), func(w io.Writer) error {
			_, err := io.WriteString(w, strings.Join(spreads, "\n")+"\n")
			return err
		}); err != nil {
			t.Fatal(err)
		}
	}
}

// spreadFile names the spreads of the prediction of the rate η.
func spreadFile(eta float64) string {
	return filepath.Join(circleDir, fmt.Sprintf("spread-eta%v.txt", eta))
}

// predictKind returns, for one kind of path (name "p" or "s"), the columns
// of its prediction and their spreads: the runs' histogram (name + "hist"),
// and at each lag τ the law (name + τ), b, D and the count n of Kramers and
// Moyal; logging each law's distance to the runs' histogram and to the
// uniform, its peak, its flux and its cut bins.
func predictKind(t *testing.T, eta float64, name string, paths [][]float64, lags []int) (header []string, cols [][]float64, spreads []string) {
	x := centers()
	flat := func(ps [][]float64) []float64 {
		var f []float64
		for _, p := range ps {
			f = append(f, p...)
		}
		return f
	}
	hist := Hist(flat(paths), quarter, circleBins)
	histSpread := halvesSpread(longRuns, 50, 0.99, 11, quarter, func(idx []int) []float64 { return Hist(flat(pick(paths, idx)), quarter, circleBins) })
	header, cols = []string{name + "hist"}, [][]float64{hist}
	spreads = []string{fmt.Sprintf("%shist %v", name, histSpread)}
	t.Logf("η = %v, %s: the runs' histogram%s (spread %.4f)", eta, name, testutil.FormatRow(" %.4f", hist), histSpread)
	for _, tau := range lags {
		lag := tau / longEvery
		km := KramersMoyal(paths, longEvery, lag, quarter, circleBins)
		p, flux := Stationary(km.B, km.D, quarter)
		spread := halvesSpread(longRuns, 50, 0.99, 12, quarter, func(idx []int) []float64 {
			k := KramersMoyal(pick(paths, idx), longEvery, lag, quarter, circleBins)
			q, _ := Stationary(k.B, k.D, quarter)
			return q
		})
		cut, peak := 0, 0
		n := make([]float64, circleBins)
		for i := range km.N {
			n[i] = float64(km.N[i])
			if !valid(km.B[i], km.D[i]) {
				cut++
			}
			if p[i] > p[peak] {
				peak = i
			}
		}
		col := fmt.Sprintf("%s%d", name, tau)
		header = append(header, col, "b"+col, "D"+col, "n"+col)
		cols = append(cols, p, km.B, km.D, n)
		spreads = append(spreads, fmt.Sprintf("%s %v", col, spread))
		t.Logf("η = %v, %s: W₁(prediction, the runs' histogram) %.4f, the prediction's spread %.4f; W₁ to uniform %.4f; peak at %.3f rad; flux %.3g a step; %d bins cut",
			eta, col, W1(p, hist, quarter), spread, W1(p, uniform(circleBins), quarter), x[peak], flux, cut)
		t.Logf("η = %v, %s: b (10⁻⁶ a step)%s", eta, col, testutil.FormatRow(" %.3g", scaled(km.B, 1e6)))
		t.Logf("η = %v, %s: D (10⁻⁶ a step)%s", eta, col, testutil.FormatRow(" %.3g", scaled(km.D, 1e6)))
		t.Logf("η = %v, %s: law%s", eta, col, testutil.FormatRow(" %.4f", p))
	}
	return header, cols, spreads
}

// writeColumns writes a CSV of the header and equal columns.
func writeColumns(w io.Writer, header []string, cols [][]float64) error {
	c := csv.NewWriter(w)
	if err := c.Write(header); err != nil {
		return err
	}
	for i := range cols[0] {
		row := make([]string, len(cols))
		for j := range cols {
			row[j] = format(cols[j][i])
		}
		if err := c.Write(row); err != nil {
			return err
		}
	}
	c.Flush()
	return c.Error()
}

// readPrediction returns the prediction file's columns by name and its
// spreads, or skips t, naming the test that writes them.
func readPrediction(t *testing.T, eta float64) (cols map[string][]float64, spreads map[string]float64) {
	t.Helper()
	f, err := os.Open(predictionFile(eta))
	if err != nil {
		t.Skipf("%v; run TestCirclePrediction first", err)
	}
	defer f.Close()
	header, data, err := plot.ReadCSV(f)
	if err != nil {
		t.Fatal(err)
	}
	cols = map[string][]float64{}
	for j, h := range header {
		cols[h] = data[j]
	}
	b, err := os.ReadFile(spreadFile(eta))
	if err != nil {
		t.Fatal(err)
	}
	spreads = map[string]float64{}
	for _, line := range strings.Split(strings.TrimSpace(string(b)), "\n") {
		f := strings.Fields(line)
		if len(f) != 2 {
			t.Fatalf("spread line %q", line)
		}
		if spreads[f[0]], err = strconv.ParseFloat(f[1], 64); err != nil {
			t.Fatal(err)
		}
	}
	return cols, spreads
}

// twoSample returns W₁ between the laws of the angles a and b in k bins of
// the circle of length L, and the q-quantile of it over `draws` relabelings
// of the pooled angles into groups of their sizes: the permutation null
// that both are one law.
func twoSample(a, b []float64, period float64, k, draws int, q float64, seed uint64) (w, threshold float64) {
	w = W1(Hist(a, period, k), Hist(b, period, k), period)
	pooled := append(append([]float64(nil), a...), b...)
	idx := make([]int, len(pooled))
	for i := range idx {
		idx[i] = i
	}
	rng := tensor.NewRNG(seed)
	ws := make([]float64, draws)
	for d := range draws {
		shuffle(rng, idx)
		ws[d] = W1(Hist(pick(pooled, idx[:len(a)]), period, k), Hist(pick(pooled, idx[len(a):]), period, k), period)
	}
	slices.Sort(ws)
	return w, ws[min(draws-1, int(q*float64(draws)))]
}

// TestCircleDensity (step 3, measured): at each rate, 1,000 seeds of 10⁶
// steps, the angle at a quarter, a half, three quarters and the end of the
// run, and at the end the angle smoothed over its last 300 steps (the mean
// of e^{iφ} of every tenth step, as Smooth). Checked first, on the
// estimator: the two circles' laws on 2π are one law, and each quarter's
// law, folded, is the other three's (permutation tests at q = 0.99, 200
// relabelings, 64 and 32 bins); the law at half the run is the law at its
// end. Then the folded laws at the end, the angle's and the smoothed one's,
// against each of TestCirclePrediction's laws of their kind: held when W₁ is
// within √(spread² + spread²) of the two 99th percentiles.
func TestCircleDensity(t *testing.T) {
	testutil.LongExperiment(t)
	toy := toyOf(8)
	x := centers()
	for _, eta := range circleRates {
		cols, spreads := readPrediction(t, eta)
		snaps := make([][]float64, 4) // the angles at T/4, T/2, 3T/4 and T
		for i := range snaps {
			snaps[i] = make([]float64, seeds)
		}
		smooth := make([]float64, seeds)
		circles := make([]int, seeds)
		tensor.ParallelFor(seeds, func(s int) {
			run := toy.NewRun(adamW, toy.Init(tensor.NewRNG(uint64(2*s+densitySeed)), 0.5), tensor.NewRNG(uint64(2*s+densitySeed+1)))
			var c, sn float64
			for q := range 4 {
				for i := range seedSteps / 4 {
					run.Step(eta)
					if q == 3 && i >= seedSteps/4-smoothSteps && i%longEvery == 0 {
						phi, _ := toy.Angle(run.Theta)
						c, sn = c+math.Cos(phi), sn+math.Sin(phi)
					}
				}
				snaps[q][s], circles[s] = toy.Angle(run.Theta)
			}
			smooth[s] = math.Atan2(sn, c)
		})
		end := snaps[3]
		var plus, minus []float64
		for s, c := range circles {
			if c == 1 {
				plus = append(plus, end[s])
			} else {
				minus = append(minus, end[s])
			}
		}
		w, thr := twoSample(plus, minus, 2*math.Pi, 64, 200, 0.99, 21)
		t.Logf("η = %v: circles +1 and −1, %d and %d seeds: W₁ %.4f, permutation 99%% %.4f", eta, len(plus), len(minus), w, thr)
		if !(w <= thr) {
			t.Errorf("η = %v: the circles' laws differ: W₁ %.4f > %.4f", eta, w, thr)
		}
		for j := range 4 {
			var in, out []float64
			for _, phi := range end {
				if bin(phi, 2*math.Pi, 4) == j {
					in = append(in, phi)
				} else {
					out = append(out, phi)
				}
			}
			w, thr := twoSample(in, out, quarter, circleBins, 200, 0.99, uint64(22+j))
			t.Logf("η = %v: quarter %d, %d seeds, against the rest, folded: W₁ %.4f, permutation 99%% %.4f", eta, j, len(in), w, thr)
			if !(w <= thr) {
				t.Errorf("η = %v: quarter %d's law differs: W₁ %.4f > %.4f", eta, j, w, thr)
			}
		}
		half, thrHalf := twoSample(snaps[1], end, quarter, circleBins, 200, 0.99, 26)
		t.Logf("η = %v: the folded law at T/2 against T: W₁ %.4f, permutation 99%% %.4f (T/4: %.4f, 3T/4: %.4f)", eta, half, thrHalf,
			W1(Hist(snaps[0], quarter, circleBins), Hist(end, quarter, circleBins), quarter), W1(Hist(snaps[2], quarter, circleBins), Hist(end, quarter, circleBins), quarter))
		if !(half <= thrHalf) {
			t.Errorf("η = %v: not stationary by T/2: W₁ %.4f > %.4f", eta, half, thrHalf)
		}
		for _, kind := range []struct {
			name   string
			angles []float64
			lags   []int
		}{{"p", end, circleLags}, {"s", smooth, smoothLags}} {
			hist := Hist(kind.angles, quarter, circleBins)
			spread := halvesSpread(seeds, 200, 0.99, 27, quarter, func(idx []int) []float64 { return Hist(pick(kind.angles, idx), quarter, circleBins) })
			peak := 0
			for i := range hist {
				if hist[i] > hist[peak] {
					peak = i
				}
			}
			t.Logf("η = %v, %s: 1,000 seeds' folded law: W₁ to uniform %.4f, spread %.4f, peak at %.3f rad;%s",
				eta, kind.name, W1(hist, uniform(circleBins), quarter), spread, x[peak], testutil.FormatRow(" %.4f", hist))
			series := []plot.Series{{Name: "1,000 seeds", Y: scaled(hist, circleBins/quarter)}}
			names := []string{kind.name + "hist"}
			for _, tau := range kind.lags {
				names = append(names, fmt.Sprintf("%s%d", kind.name, tau))
			}
			for _, name := range names {
				p := cols[name]
				bound := math.Hypot(spreads[name], spread)
				w := W1(p, hist, quarter)
				held := "held"
				if !(w <= bound) {
					held = "failed"
				}
				t.Logf("η = %v: %s against the 1,000 seeds: W₁ %.4f, bound %.4f: %s", eta, name, w, bound, held)
				series = append(series, plot.Series{Name: name, Y: scaled(p, circleBins/quarter)})
			}
			testutil.DrawChart(t, fmt.Sprintf("circle-%s-eta%v", kind.name, eta), func(w io.Writer) error {
				return plot.Lines(w, fmt.Sprintf("the folded angle's density (%s), η = %v", kind.name, eta), "φ mod π/2 (rad)", "density", x, series)
			})
		}
	}
}

// infNorm returns ‖θ‖_∞, the largest |entry|.
func infNorm(theta []float64) float64 {
	var m float64
	for _, x := range theta {
		m = max(m, math.Abs(x))
	}
	return m
}

// TestCircleFullBatch (step 3, Xie and Li's picture): the toy at the
// population's gradient, σ = 0, the target scaled by 4 (s = (8, 4)), AdamW at
// λ = 1, whose limit points are KKT points of min L subject to ‖θ‖_∞ ≤ 1/λ
// (Xie and Li 2024) when η_t → 0 with Σ η_t = ∞: here η_t = 10⁻²/√(1 + t/100)
// for 2·10⁵ steps, 20 seeds. Predicted first, in closed form: on the target's
// balanced orbit f(α) = ‖(V*·R(α), R(α)ᵀ·O*)‖_∞ exceeds 1 everywhere (the
// bound binds), and the runs end near its least, φ_∞ mod π/2. Checked
// against the theorem: at a KKT point the skew part of N(μ ⊙ sign θ) is 0
// (N(∇L) = 0 and ∇L = −μ ⊙ sign θ), so φ is a critical point of ‖θ‖_∞
// along the point's own orbit; each run's end is tested as a local least of
// α ↦ ‖(V·R(α), R(α)ᵀ·O)‖_∞ within ±0.1 rad.
func TestCircleFullBatch(t *testing.T) {
	testutil.Experiment(t)
	toy := NewToy(tensor.NewRNG(1), 4, 4, [2]float64{8, 4}, 0, 0)
	opt := ToyOpt{Adam: true, Lambda: 1, Beta1: 0.9, Beta2: 0.95}
	star := balanced(toy, turnOf(0, 1))
	const grid = 20000
	fmin, fmax, phiInf := math.Inf(1), 0.0, 0.0
	for i := range grid {
		alpha := quarter * float64(i) / grid
		f := infNorm(actOn(toy, star, turnOf(alpha, 1)))
		if f < fmin {
			fmin, phiInf = f, alpha
		}
		fmax = max(fmax, f)
	}
	t.Logf("the target's balanced orbit: ‖θ‖_∞ from %.4f (at φ_∞ = %.4f rad mod π/2) to %.4f; the bound 1/λ = 1", fmin, phiInf, fmax)
	const n, steps = 20, 200000
	ends := make([][]float64, n)
	tensor.ParallelFor(n, func(s int) {
		run := toy.NewRun(opt, toy.Init(tensor.NewRNG(uint64(2*s+3000)), 0.5), nil)
		for step := range steps {
			run.Step(1e-2 / math.Sqrt(1+float64(step)/100))
		}
		ends[s] = run.Theta
	})
	g := make([]float64, toy.Size())
	for s, th := range ends {
		phi, c := toy.Angle(th)
		toy.FullGrad(th, g)
		e := infNorm(th)
		local := true
		for _, d := range []float64{-0.1, -0.03, -0.01, -0.003, 0.003, 0.01, 0.03, 0.1} {
			if infNorm(actOn(toy, th, turnOf(d, 1))) < e-1e-9 {
				local = false
			}
		}
		folded := math.Mod(phi, quarter)
		if folded < 0 {
			folded += quarter
		}
		d := math.Abs(folded - phiInf)
		d = min(d, quarter-d)
		t.Logf("seed %2d: φ = %+.4f on %+d (mod π/2 %.4f, %.4f from φ_∞); ‖θ‖_∞ = %.5f; local least along its orbit: %v; ‖∇L‖ = %.3g",
			s, phi, c, folded, d, e, local, norm(g))
		if !local {
			t.Errorf("seed %d: the end is not a local least of ‖θ‖_∞ along its orbit, which a KKT point is", s)
		}
	}
}
