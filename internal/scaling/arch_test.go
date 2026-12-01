package scaling

import (
	"errors"
	"fmt"
	"io"
	"io/fs"
	"math"
	"path/filepath"
	"strings"
	"testing"

	"tolk/internal/gpt"
	"tolk/internal/plot"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
	"tolk/internal/trainer"
)

// The controlled experiment of phase 11, step 8 of tasks/11-modern.md (D8,
// D9, derivation 5): GPT-2's layout against each of LLaMA's three changes
// alone and against the three together, each trained as S27 is, five seeds
// each, paired by seed.

// archVariant is a variant of D8: name names its runs' files, and norm, act
// and pos are the recipe's Norm, Act and Pos, the options of gpt.Config that
// it sets (D3), "" each for GPT-2's layout.
type archVariant struct{ name, norm, act, pos string }

// archVariants are D8's five, the baseline first: GPT-2's layout; RMSNorm,
// SwiGLU and RoPE, each alone; and the three together, LLaMA's block, last.
var archVariants = []archVariant{
	{name: "base"},
	{name: "rms", norm: "rms"},
	{name: "swiglu", act: "swiglu"},
	{name: "rope", pos: "rope"},
	{name: "all", norm: "rms", act: "swiglu", pos: "rope"},
}

// archSeeds is the number of seeds of each variant: 1 to archSeeds (D8).
const archSeeds = 5

// archJob returns the run of the variant v at the seed s: S27's run (s27)
// with v's options, its initialization drawn from s and its batches from
// s + 1, as recipe.New would draw them. So the seed s gives every variant the
// same batches, and RMSNorm and RoPE the baseline's initial weights as well
// (D6, D8). Its name is v's and the seed's: rope-seed3. The baseline at seed
// 1 is TestNoise's run (1, 2) under another name.
func archJob(v archVariant, s uint64) job {
	r := s27()
	r.Norm, r.Act, r.Pos, r.Seed = v.norm, v.act, v.pos, s
	return job{Name: fmt.Sprintf("%s-seed%d", v.name, s), Recipe: r, Data: s + 1}
}

// TestArchJobs: the jobs of TestArchitectures.
//   - Each runs a recipe that passes Check and is s27's but for its options
//     and its seed, and its flags name its options: -norm rms, -act swiglu
//     and -pos rope.
//   - Its batches' seed is its initialization's plus 1, and every name is
//     unique.
//   - The baseline at seed 1 is TestNoise's run (1, 2) but for its name.
//   - Each variant's model has derivation 4's parameters at S: 1,350,400
//     in GPT-2's layout, and 1,152, 7,552, 32,768 and 41,472 fewer. A token
//     costs Forward's FLOPs: 3,145,728, and 16,384 fewer with SwiGLU, whose
//     MLP is 6dh in the place of 16d².
func TestArchJobs(t *testing.T) {
	params := map[string]int{"base": 1350400, "rms": 1349248, "swiglu": 1342848, "rope": 1317632, "all": 1308928}
	flops := map[string]int64{"base": 3145728, "rms": 3145728, "swiglu": 3129344, "rope": 3145728, "all": 3129344}
	names := map[string]bool{}
	for _, v := range archVariants {
		for s := uint64(1); s <= archSeeds; s++ {
			j := archJob(v, s)
			r := j.Recipe
			if names[j.Name] || j.Data != s+1 {
				t.Errorf("%s: a name seen before, or data %d; want a new name and %d", j.Name, j.Data, s+1)
			}
			names[j.Name] = true
			if err := r.Check(); err != nil {
				t.Errorf("%s: %v", j.Name, err)
			}
			want := s27()
			want.Norm, want.Act, want.Pos, want.Seed = v.norm, v.act, v.pos, s
			if r != want {
				t.Errorf("%s: recipe %+v, want s27's with %+v: %+v", j.Name, r, v, want)
			}
			args := " " + strings.Join(r.Args(), " ") + " "
			for _, f := range []struct{ flag, value string }{{"norm", v.norm}, {"act", v.act}, {"pos", v.pos}} {
				if named := strings.Contains(args, " -"+f.flag+" "); named != (f.value != "") ||
					(named && !strings.Contains(args, " -"+f.flag+" "+f.value+" ")) {
					t.Errorf("%s: flags %s, want -%s %q named only if set", j.Name, args, f.flag, f.value)
				}
			}
		}
		c := gpt.Config{V: s27().Vocab, T: s27().Context, D: s27().Emb, Heads: s27().Heads, L: s27().Layers,
			Norm: v.norm, Act: v.act, Pos: v.pos}
		if n, f := gpt.New(c, tensor.NewRNG(1)).NumParams(), Forward(c); n != params[v.name] || f != flops[v.name] {
			t.Errorf("%s: %d parameters and %d FLOPs a token, want %d and %d", v.name, n, f, params[v.name], flops[v.name])
		}
	}
	base, noise := archJob(archVariants[0], 1), noiseJob(1, 2)
	base.Name = noise.Name
	if base != noise {
		t.Errorf("the baseline at seed 1 %+v, want TestNoise's run (1, 2) %+v", base, noise)
	}
}

// archRun is a run of TestArchitectures: its variant, its seed, its result,
// and its log, read back from its CSV file.
type archRun struct {
	v    archVariant
	seed uint64
	res  result
	log  []trainer.Point
}

// TestArchitectures is step 8 of tasks/11-modern.md (D8, D9, derivation 5):
// the controlled experiment, on the GPU. Each of the five variants
// (archVariants) trains S27's run at the seeds 1 to 5 (archJob), seed by
// seed, the five variants of a seed one after another, so that a test
// interrupted leaves whole sets of pairs. A run that diverges fails the
// test.
//
// The baseline at seed 1 runs first. It is TestNoise's run (1, 2) under
// another name, and two runs on the GPU give the same bits (D6 of
// tasks/10b-gpu.md), so its log must be that run's CSV to the byte and its
// val that run's to the bit, if checkpoints/phase11/noise/ has it
// (archSameAsNoise). Steps 4 to 7 changed the GPU's model, and this checks
// that they left GPT-2's layout as it was, within 7 minutes.
//
// Then it logs the analysis (archReport). The runs take about 3 hours, alone
// on the machine for their speeds; their files are in
// checkpoints/phase11/architectures/, and an interrupted test resumes at its
// first run without a result (D15). Once every run is there, the test reads
// them back and logs the analysis in seconds:
//
//	LLM_LONG=1 LLM_CHARTS=tasks/11-modern go test -v -timeout 0 -run 'TestArchitectures$' ./internal/scaling
func TestArchitectures(t *testing.T) {
	testutil.LongExperiment(t)
	h := newHarness(t, "architectures", s27())
	var runs []archRun
	for s := uint64(1); s <= archSeeds; s++ {
		for _, v := range archVariants {
			j := archJob(v, s)
			res := h.must(t, j)
			if res.Diverged {
				t.Fatalf("%s diverged at step %d", j.Name, res.Taken)
			}
			path := filepath.Join(h.dir, j.Name)
			if v == archVariants[0] && s == 1 {
				archSameAsNoise(t, path, res)
			}
			log, err := readLog(path + ".csv")
			if err != nil {
				t.Fatal(err)
			}
			runs = append(runs, archRun{v: v, seed: s, res: res, log: log})
		}
	}
	archReport(t, runs)
}

// archSameAsNoise checks the baseline's run at seed 1, whose files are
// path.csv and the others and whose result is res, against TestNoise's run
// (1, 2), the same job: the same val to the bit, and the same log to the
// byte. It logs instead that it cannot if TestNoise's result is not there;
// any other error fails t.
func archSameAsNoise(t *testing.T, path string, res result) {
	t.Helper()
	noise := filepath.Join(runsDir, "noise", noiseJob(1, 2).Name)
	old, err := load(noise, noiseJob(1, 2))
	if errors.Is(err, fs.ErrNotExist) {
		t.Logf("%v: the baseline at seed 1 is not compared with TestNoise's run (1, 2)", err)
		return
	}
	if err != nil {
		t.Fatal(err)
	}
	diff, err := sameFile(path+".csv", noise+".csv")
	if err != nil {
		t.Fatal(err)
	}
	switch {
	case res.Val != old.Val:
		t.Errorf("the baseline at seed 1: val %v, want TestNoise's run (1, 2)'s %v to the bit", res.Val, old.Val)
	case diff != "":
		t.Errorf("the baseline at seed 1: its log is not TestNoise's run (1, 2)'s: %s", diff)
	default:
		t.Logf("the baseline at seed 1 is TestNoise's run (1, 2): val %.6f to the bit, its log to the byte", res.Val)
	}
}

// archSummary is what archReport finds, by a variant's name: its paired
// comparison with the baseline and the correlation ρ of its pairs; the
// chance of a false call among the comparisons; the interaction, "all three"
// against the sum of the three alone; and the variant that trains at M, ""
// if none helps.
type archSummary struct {
	paired map[string]Paired
	rho    map[string]float64
	falses float64
	inter  Paired
	atM    string
}

// archReport logs the analysis of TestArchitectures' runs, a run of each
// variant at each seed in any order, and with LLM_CHARTS draws its two
// charts:
//   - the table of the runs (archTable);
//   - for each variant against the baseline, the differences dₛ by seed,
//     their mean, standard error and 95% interval, and D9's verdict
//     (Compare); and what pairing bought: s_d against the unpaired
//     √(s_b² + s_v²), with the correlation of the pairs that
//     s_d² = s_b² + s_v² − 2ρ·s_b·s_v gives (derivation 5), which holds for
//     the sample's statistics too;
//   - the chance of at least one false call among the comparisons if no
//     change did anything, 1 − 0.95⁴ (derivation 5);
//   - the interaction (D8): if the three changes added, "all three" would
//     score rms + swiglu + rope − 2·base at each seed, so Iₛ is its val
//     less that, and Compare gives their mean and interval, read without
//     D9's rule;
//   - the variant that trains at M (archAtM);
//   - each variant's val curve and its gap to the baseline along the run
//     (archSeries), as charts architectures.svg and architectures-gap.svg.
//
// It fails t if the runs are not one of each variant at each seed
// (archVals).
func archReport(t *testing.T, runs []archRun) (s archSummary) {
	archTable(t, runs)
	vals, err := archVals(runs)
	if err != nil {
		t.Fatal(err)
	}
	base, all, alone := archVariants[0], archVariants[len(archVariants)-1], archVariants[1:len(archVariants)-1]
	_, sb := MeanSD(vals[base.name])
	s.paired, s.rho = map[string]Paired{}, map[string]float64{}
	rows := []string{"variant  d by seed (nats)                                  mean     SE      95% interval         verdict           s_d     unpaired  ρ"}
	for _, v := range archVariants[1:] {
		p := Compare(vals[base.name], vals[v.name])
		_, sv := MeanSD(vals[v.name])
		sd := p.SE * math.Sqrt(float64(p.N))
		s.paired[v.name], s.rho[v.name] = p, (sb*sb+sv*sv-sd*sd)/(2*sb*sv)
		var ds []string
		for i, x := range vals[v.name] {
			ds = append(ds, fmt.Sprintf("%+.4f", x-vals[base.name][i]))
		}
		rows = append(rows, fmt.Sprintf("%-7s  %s  %+.4f  %.4f  [%+.4f, %+.4f]  %-16s  %.4f  %.4f    %.3f",
			v.name, strings.Join(ds, " "), p.Mean, p.SE, p.Lo, p.Hi, p.Verdict(), sd, math.Hypot(sb, sv), s.rho[v.name]))
	}
	s.atM = archAtM(s.paired)
	t.Logf("each variant against %s, paired by seed, dₛ = val_v(s) − val_base(s), at %d degrees of freedom (t = %.3f):\n%s",
		base.name, archSeeds-1, TQuantile(0.975, archSeeds-1), strings.Join(rows, "\n"))
	n := len(archVariants) - 1
	s.falses = 1 - math.Pow(0.95, float64(n))
	t.Logf("%d comparisons at 95%%: if no change did anything, at least one false call with a chance of about %.3f", n, s.falses)

	sum := make([]float64, archSeeds) // all's val if the three alone added
	for i := range sum {
		sum[i] = -2 * vals[base.name][i]
		for _, v := range alone {
			sum[i] += vals[v.name][i]
		}
	}
	s.inter = Compare(sum, vals[all.name])
	var alones float64
	for _, v := range alone {
		alones += s.paired[v.name].Mean
	}
	t.Logf("%s against the sum of the three alone: d̄ %+.4f, the three's sum %+.4f, the interaction %+.4f, SE %.4f, 95%% interval [%+.4f, %+.4f], read without D9's rule",
		all.name, s.paired[all.name].Mean, alones, s.inter.Mean, s.inter.SE, s.inter.Lo, s.inter.Hi)
	if s.atM == "" {
		t.Logf("no variant helps: no run at M (D9)")
	} else {
		t.Logf("the run at M (D9): %s, the lowest d̄ of those that help", s.atM)
	}
	testutil.DrawChart(t, "architectures", archChart(runs, false,
		"S27 in five layouts: val, the mean of five seeds", "val (nats)"))
	testutil.DrawChart(t, "architectures-gap", archChart(runs, true,
		"Each layout against GPT-2's: the mean of val − base over five seeds", "val − base's val (nats)"))
	return s
}

// archAtM returns the variant that trains at M (D9): of those whose paired
// comparison helps, the one of the lowest d̄, or "" if none helps. paired
// holds the comparisons by a variant's name.
func archAtM(paired map[string]Paired) string {
	atM := ""
	for _, v := range archVariants[1:] {
		p := paired[v.name] // a zero Paired is within the noise
		if p.Verdict() == "helps" && (atM == "" || p.Mean < paired[atM].Mean) {
			atM = v.name
		}
	}
	return atM
}

// archTable logs a row for each run: its variant, its seeds, its
// parameters, its val, and its speed and times.
func archTable(t *testing.T, runs []archRun) {
	rows := []string{"variant  seeds  params     val (nats)  tokens/s  steps (s)  evals (s)"}
	for _, r := range runs {
		rows = append(rows, fmt.Sprintf("%-7s  %d, %d   %-9d  %10.6f  %8.0f  %9.1f  %9.1f",
			r.v.name, r.seed, r.res.Job.Data, r.res.Params, r.res.Val, r.res.speed(), r.res.Steps, r.res.Evals))
	}
	t.Logf("the runs, all of val at S = 128:\n%s", strings.Join(rows, "\n"))
}

// archVals returns each variant's val by its name, the seed s at index
// s − 1. It is an error if a run is of a variant not in archVariants or of a
// seed outside 1 to archSeeds, if a job has two runs, or if one has none.
func archVals(runs []archRun) (map[string][]float64, error) {
	vals := map[string][]float64{}
	for _, v := range archVariants {
		vals[v.name] = make([]float64, archSeeds)
	}
	seen := map[string]bool{}
	for _, r := range runs {
		name := archJob(r.v, r.seed).Name
		if vals[r.v.name] == nil || r.seed < 1 || r.seed > archSeeds || seen[name] {
			return nil, fmt.Errorf("a run %s: of another variant, of a seed outside 1 to %d, or twice", name, archSeeds)
		}
		seen[name] = true
		vals[r.v.name][r.seed-1] = r.res.Val
	}
	if len(seen) != len(archVariants)*archSeeds {
		return nil, fmt.Errorf("%d runs, want %d variants at %d seeds", len(seen), len(archVariants), archSeeds)
	}
	return vals, nil
}

// archMeans returns the steps of the runs' logs, the first run's, and by a
// variant's name the mean of its seeds' val at each of them. It is an error
// if a log has other steps: their means would mix points.
func archMeans(runs []archRun) (steps []float64, means map[string][]float64, err error) {
	means, n := map[string][]float64{}, map[string]int{}
	if len(runs) > 0 {
		for _, p := range runs[0].log {
			steps = append(steps, float64(p.Step))
		}
	}
	for _, r := range runs {
		if len(r.log) != len(steps) {
			return nil, nil, fmt.Errorf("%s at seed %d: %d points, want %d", r.v.name, r.seed, len(r.log), len(steps))
		}
		m := means[r.v.name]
		if m == nil {
			m = make([]float64, len(steps))
			means[r.v.name] = m
		}
		for i, p := range r.log {
			if float64(p.Step) != steps[i] {
				return nil, nil, fmt.Errorf("%s at seed %d: point %d at step %d, want %v", r.v.name, r.seed, i, p.Step, steps[i])
			}
			m[i] += p.Val
		}
		n[r.v.name]++
	}
	for name, m := range means {
		for i := range m {
			m[i] /= float64(n[name])
		}
	}
	return steps, means, nil
}

// archSeries returns the steps of the runs' logs and a line for each
// variant: at each step, the mean of its seeds' val there (archMeans). With
// gap, it returns a line for each variant but the baseline, its mean less
// the baseline's, which is the mean of the paired dₛ along the run
// (derivation 5). A point's val is a sample of 2¹⁹ positions of val (D2),
// drawn from the seed, so one seed's variants share it; the last point's
// too, which is not all of val.
func archSeries(runs []archRun, gap bool) ([]float64, []plot.Series, error) {
	steps, means, err := archMeans(runs)
	if err != nil {
		return nil, nil, err
	}
	vs, base := archVariants, means[archVariants[0].name]
	if gap {
		vs = vs[1:]
	}
	var series []plot.Series
	for _, v := range vs {
		y := append([]float64(nil), means[v.name]...)
		if gap {
			for i := range y {
				y[i] -= base[i]
			}
		}
		series = append(series, plot.Series{Name: v.name, Y: y})
	}
	return steps, series, nil
}

// archChart draws archSeries(runs, gap) against the step, with the title
// and the label of the y axis given.
func archChart(runs []archRun, gap bool, title, y string) func(io.Writer) error {
	return func(w io.Writer) error {
		steps, series, err := archSeries(runs, gap)
		if err != nil {
			return err
		}
		return plot.Lines(w, title, "step", y, steps, series)
	}
}

// TestArchReport rehearses TestArchitectures' analysis (archReport) on runs
// made up so that each number is worked by hand. The baseline's val at the
// seeds 1 to 5 is 1.96 + e, e = (4, −2, 6, −8, 0)·10⁻³, and a variant's is
// the baseline's + δ + η, η = (4, −4, 2, −2, 0)·10⁻³, with δ = +0.002 for
// rms, −0.010 for swiglu, −0.020 for rope and +0.010 for all. Each run's log
// has 15 points, at the steps of S27's, its val 0.1·(14 − i) above the run's
// val at point i.
//   - Each variant's d̄ is its δ, since η's mean is 0, and s_d is η's,
//     √(40·10⁻⁶/4) = 0.0031623, so SE = √2·10⁻³ and the half-width is
//     t·SE = 2.776445·SE = 0.0039265: rms is within the noise, swiglu and
//     rope help, and all hurts.
//   - rope trains at M: it has the lowest d̄ of those that help. archAtM
//     picks the lowest d̄ of those that help wherever it stands among them,
//     passes over a lower d̄ within the noise, and picks none if none helps.
//   - ρ is the same for every variant: s_b² = 120·10⁻⁶/4 = 30·10⁻⁶, and
//     e + η = (8, −6, 8, −10, 0)·10⁻³ gives s_v² = 264·10⁻⁶/4 = 66·10⁻⁶,
//     so ρ = (30 + 66 − 10)/(2·√(30·66)) = 0.966353.
//   - Four comparisons give a false call with a chance of 1 − 0.95⁴ =
//     0.18549375.
//   - The interaction is all's δ less the three's, 0.010 − (0.002 − 0.010 −
//     0.020) = 0.038, with Iₛ = 0.038 − 2ηₛ and so SE = 2·√2·10⁻³.
//   - The curves' point i is the mean of the seeds' logs, 1.96 + δ +
//     0.1·(14 − i), the gap chart's every point is the variant's δ, and
//     archChart draws archSeries' lines. Logs of other steps are an error, an empty first log
//     among them.
//   - Runs that are not one of each variant at each seed are an error: a
//     run fewer, a job twice, a seed of 0 or past 5, or a variant not in D8.
//
// It draws no chart into LLM_CHARTS, which would replace the experiment's.
func TestArchReport(t *testing.T) {
	t.Setenv("LLM_CHARTS", "")
	e := []float64{4e-3, -2e-3, 6e-3, -8e-3, 0}
	eta := []float64{4e-3, -4e-3, 2e-3, -2e-3, 0}
	delta := map[string]float64{"base": 0, "rms": 0.002, "swiglu": -0.010, "rope": -0.020, "all": 0.010}
	steps := []int{0, 250, 500, 750, 1000, 1250, 1500, 1750, 2000, 2250, 2500, 2750, 3000, 3250, 3300}
	var runs []archRun
	for _, v := range archVariants {
		for s := uint64(1); s <= archSeeds; s++ {
			val := 1.96 + e[s-1]
			if v != archVariants[0] {
				val += delta[v.name] + eta[s-1]
			}
			r := archRun{v: v, seed: s, res: result{Job: archJob(v, s), Taken: 3300, Val: val, Steps: 280, Evals: 130}}
			for i, step := range steps {
				r.log = append(r.log, trainer.Point{Step: step, Val: val + 0.1*float64(len(steps)-1-i)})
			}
			runs = append(runs, r)
		}
	}
	s := archReport(t, runs)

	se := math.Sqrt2 * 1e-3
	verdicts := map[string]string{"rms": "within the noise", "swiglu": "helps", "rope": "helps", "all": "hurts"}
	for _, v := range archVariants[1:] {
		p := s.paired[v.name]
		if p.N != archSeeds || !near(p.Mean, delta[v.name], 1e-12) || !near(p.SE, se, 1e-9) ||
			!near(p.Hi-p.Mean, 2.776445*se, 1e-6) || p.Verdict() != verdicts[v.name] || !near(s.rho[v.name], 0.966353, 1e-6) {
			t.Errorf("%s: %+v, %s, ρ %v; want d̄ %v, SE %v, half-width %v, %s, ρ 0.966353",
				v.name, p, p.Verdict(), s.rho[v.name], delta[v.name], se, 2.776445*se, verdicts[v.name])
		}
	}
	if s.atM != "rope" {
		t.Errorf("the run at M: %q, want rope", s.atM)
	}
	if !near(s.falses, 0.18549375, 1e-12) {
		t.Errorf("the chance of a false call %v, want 0.18549375", s.falses)
	}
	if !near(s.inter.Mean, 0.038, 1e-12) || !near(s.inter.SE, 2*se, 1e-9) {
		t.Errorf("the interaction %+v, want 0.038 and SE %v", s.inter, 2*se)
	}

	for _, gap := range []bool{false, true} {
		x, lines, err := archSeries(runs, gap)
		vs := archVariants
		if gap {
			vs = vs[1:]
		}
		if err != nil || len(x) != len(steps) || x[len(x)-1] != 3300 || len(lines) != len(vs) {
			t.Fatalf("archSeries, gap %v: steps %v, %d lines, %v; want S27's and %d", gap, x, len(lines), err, len(vs))
		}
		for k, v := range vs {
			for i, y := range lines[k].Y {
				want := delta[v.name]
				if !gap {
					want += 1.96 + 0.1*float64(len(steps)-1-i)
				}
				if lines[k].Name != v.name || !near(y, want, 1e-12) {
					t.Errorf("archSeries, gap %v: %s at step %v: %v, want %s at %v", gap, lines[k].Name, x[i], y, v.name, want)
				}
			}
		}
		var got, want strings.Builder
		err = archChart(runs, gap, "title", "y")(&got)
		if err2 := plot.Lines(&want, "title", "step", "y", x, lines); err != nil || err2 != nil || got.String() != want.String() {
			t.Errorf("archChart, gap %v: %v, %v; want archSeries' lines drawn", gap, err, err2)
		}
	}

	edit := func(i int, f func(r *archRun)) []archRun {
		rs := append([]archRun(nil), runs...)
		f(&rs[i])
		return rs
	}
	logs := map[string][]archRun{
		"a point fewer": edit(7, func(r *archRun) { r.log = r.log[:14] }),
		"a step moved": edit(7, func(r *archRun) {
			r.log = append([]trainer.Point(nil), r.log...)
			r.log[3].Step++
		}),
		"the first log empty": edit(0, func(r *archRun) { r.log = nil }),
	}
	for name, rs := range logs {
		if _, _, err := archMeans(rs); err == nil {
			t.Errorf("%s: no error", name)
		}
		for _, gap := range []bool{false, true} {
			if err := archChart(rs, gap, "title", "y")(io.Discard); err == nil {
				t.Errorf("%s: the chart drew, gap %v", name, gap)
			}
		}
	}

	vals, err := archVals(runs)
	if err != nil {
		t.Fatalf("archVals: %v", err)
	}
	for _, r := range runs {
		if got := vals[r.v.name][r.seed-1]; got != r.res.Val {
			t.Errorf("archVals: %s at seed %d: %v, want %v", r.v.name, r.seed, got, r.res.Val)
		}
	}
	last := len(runs) - 1
	sets := map[string][]archRun{
		"a run fewer":         runs[:last],
		"a job twice":         append(runs[:last+1:last+1], runs[0]),
		"a seed of 0":         edit(last, func(r *archRun) { r.seed = 0 }),
		"a seed past 5":       edit(last, func(r *archRun) { r.seed = archSeeds + 1 }),
		"a variant not in D8": edit(last, func(r *archRun) { r.v = archVariant{name: "gqa"} }),
	}
	for name, rs := range sets {
		if _, err := archVals(rs); err == nil {
			t.Errorf("archVals, %s: no error", name)
		}
	}

	pair := func(mean, half float64) Paired {
		return Paired{N: archSeeds, Mean: mean, SE: half / 2.776445, Lo: mean - half, Hi: mean + half}
	}
	for _, c := range []struct {
		name   string
		paired map[string]Paired
		want   string
	}{
		{"none helps", map[string]Paired{"rms": pair(0.01, 0.02), "swiglu": pair(0.03, 0.02), "rope": pair(-0.01, 0.02), "all": pair(0, 1e-3)}, ""},
		{"the lowest of three, neither first nor last", map[string]Paired{"rms": pair(0.01, 0.02), "swiglu": pair(-0.03, 0.02), "rope": pair(-0.05, 0.02), "all": pair(-0.04, 0.02)}, "rope"},
		{"a lower d̄ within the noise", map[string]Paired{"rms": pair(-0.06, 0.07), "swiglu": pair(0, 0.01), "rope": pair(0.02, 0.01), "all": pair(-0.02, 0.01)}, "all"},
		{"rms alone, the others missing", map[string]Paired{"rms": pair(-0.02, 0.01)}, "rms"},
	} {
		if got := archAtM(c.paired); got != c.want {
			t.Errorf("archAtM, %s: %q, want %q", c.name, got, c.want)
		}
	}
}
