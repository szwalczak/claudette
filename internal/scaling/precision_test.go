package scaling

import (
	"fmt"
	"io"
	"math"
	"path/filepath"
	"strings"
	"testing"

	"llm/internal/optim"
	"llm/internal/plot"
	"llm/internal/testutil"
	"llm/internal/trainer"
)

// The bf16 training of phase 11, step 10 of tasks/11-modern.md (D12, D9,
// derivation 7): S27's run in each of D12's three ways to train in bf16, five
// seeds each, against step 8's baseline at the same seeds, paired by seed, on
// the GPU.

// precModes are D12's three ways, each the recipe's Precision, which also
// names the runs' files: the products in bf16; the weights stored in bf16,
// rounded to nearest; and rounded stochastically.
var precModes = []string{"bf16", "bf16-weights", "bf16-weights-sr"}

// precJob returns the run of mode at the seed s: step 8's baseline at s
// (archJob), S27's run in GPT-2's layout, with mode's precision, named by
// the mode and the seed: bf16-weights-seed3.
func precJob(mode string, s uint64) job {
	j := archJob(archVariants[0], s)
	j.Recipe.Precision = mode
	j.Name = fmt.Sprintf("%s-seed%d", mode, s)
	return j
}

// TestPrecisionJobs: the jobs of TestPrecision. Each is step 8's baseline at
// its seed but for its precision and its name: the same recipe otherwise and
// the same batches, so its pair differs by the precision alone. It passes
// Check, its flags are S27's with -precision and its mode after -pos's place,
// and every name is unique.
func TestPrecisionJobs(t *testing.T) {
	names := map[string]bool{}
	for _, mode := range precModes {
		for s := uint64(1); s <= archSeeds; s++ {
			j, base := precJob(mode, s), archJob(archVariants[0], s)
			r := j.Recipe
			r.Precision = ""
			if r != base.Recipe || j.Data != base.Data || names[j.Name] {
				t.Errorf("%s: %+v, data %d; want the baseline's %+v, data %d, under a new name", j.Name, j.Recipe, j.Data, base.Recipe, base.Data)
			}
			names[j.Name] = true
			if err := j.Recipe.Check(); err != nil {
				t.Errorf("%s: %v", j.Name, err)
			}
			want := strings.Replace(strings.Join(s27().Args(), " "), "-dropout 0", "-dropout 0 -precision "+mode, 1)
			if s > 1 {
				want += fmt.Sprintf(" -seed %d", s)
			}
			if got := strings.Join(j.Recipe.Args(), " "); got != want {
				t.Errorf("%s: the flags %s, want %s", j.Name, got, want)
			}
		}
	}
}

// precRun is a run of TestPrecision: its mode, "" for the baseline, its
// seed, its result, and its log, read back from its CSV file.
type precRun struct {
	mode string
	seed uint64
	res  result
	log  []trainer.Point
}

// TestPrecision is step 10 of tasks/11-modern.md (D12, D9, derivation 7):
// S27's run in each of the three modes of precModes at the seeds 1 to 5
// (precJob), on the GPU, seed by seed, against step 8's baseline at the same
// seeds, read back from checkpoints/phase11/architectures/ (or trained there
// if it is missing). A run that diverges fails the test. Then it logs the
// analysis (precReport). The 15 runs take about 1.8 hours, alone on the
// machine for their speeds; their files are in
// checkpoints/phase11/precision/, with the counts of the updates lost in the
// results of the weights' modes, and an interrupted test resumes at its first
// run without a result (D15). Once every run is there, the test reads them
// back and logs the analysis in seconds:
//
//	LLM_LONG=1 LLM_CHARTS=tasks/11-modern go test -v -timeout 0 -run 'TestPrecision$' ./internal/scaling
func TestPrecision(t *testing.T) {
	testutil.LongExperiment(t)
	h := newHarness(t, "precision", s27())
	base := &harness{ctx: h.ctx, c: h.c, dir: filepath.Join(runsDir, "architectures"), log: h.log}
	var runs []precRun
	for s := uint64(1); s <= archSeeds; s++ {
		for _, mode := range append([]string{""}, precModes...) {
			on, j := h, precJob(mode, s)
			if mode == "" {
				on, j = base, archJob(archVariants[0], s)
			}
			res := on.must(t, j)
			if res.Diverged {
				t.Fatalf("%s diverged at step %d", j.Name, res.Taken)
			}
			log, err := readLog(filepath.Join(on.dir, j.Name) + ".csv")
			if err != nil {
				t.Fatal(err)
			}
			runs = append(runs, precRun{mode: mode, seed: s, res: res, log: log})
		}
	}
	precReport(t, runs)
}

// precSummary is what precReport finds, by a mode: its paired comparison
// with the baseline; the chance of a false call among the three; and for
// the weights' modes the share of the updates lost, Σ lost / Σ moved over the
// seeds, at each point of the log but the first, and over the whole run.
type precSummary struct {
	paired map[string]Paired
	falses float64
	shares map[string][]float64
	whole  map[string]float64
}

// precReport logs the analysis of TestPrecision's runs, the baseline's and
// each mode's at each seed, in any order, and with LLM_CHARTS draws its two
// charts:
//   - the table of the runs;
//   - for each mode against the baseline, dₛ by seed, their mean, standard
//     error and 95% interval, and D9's verdict (Compare);
//   - the chance of at least one false call among the three comparisons if
//     no mode did anything, 1 − 0.95³ (derivation 5);
//   - for the two modes of the weights, the share of the updates lost at
//     each point of the log, with the rate of the step before the point,
//     and over the whole run (derivation 7);
//   - the mean val of each mode's seeds along the run, precision.svg, and the
//     shares lost along it, precision-lost.svg.
//
// It fails t if the runs are not one of each mode and of the baseline at
// each seed, or if their logs or counts do not line up.
func precReport(t *testing.T, runs []precRun) (s precSummary) {
	rows := []string{"mode             seeds  val (nats)  tokens/s  steps (s)  evals (s)"}
	for _, r := range runs {
		rows = append(rows, fmt.Sprintf("%-15s  %d, %d   %10.6f  %8.0f  %9.1f  %9.1f",
			precName(r.mode), r.seed, r.res.Job.Data, r.res.Val, r.res.speed(), r.res.Steps, r.res.Evals))
	}
	t.Logf("the runs, all of val at S = 128:\n%s", strings.Join(rows, "\n"))
	vals, err := precVals(runs)
	if err != nil {
		t.Fatal(err)
	}

	s.paired = map[string]Paired{}
	rows = []string{"mode             d by seed (nats)                                  mean     SE      95% interval         verdict"}
	for _, mode := range precModes {
		p := Compare(vals[""], vals[mode])
		s.paired[mode] = p
		var ds []string
		for i, x := range vals[mode] {
			ds = append(ds, fmt.Sprintf("%+.4f", x-vals[""][i]))
		}
		rows = append(rows, fmt.Sprintf("%-15s  %s  %+.4f  %.4f  [%+.4f, %+.4f]  %s",
			mode, strings.Join(ds, " "), p.Mean, p.SE, p.Lo, p.Hi, p.Verdict()))
	}
	t.Logf("each mode against float32, paired by seed, dₛ = val_mode(s) − val_base(s), at %d degrees of freedom (t = %.3f):\n%s",
		archSeeds-1, TQuantile(0.975, archSeeds-1), strings.Join(rows, "\n"))
	s.falses = 1 - math.Pow(0.95, float64(len(precModes)))
	t.Logf("%d comparisons at 95%%: if no mode did anything, at least one false call with a chance of about %.3f", len(precModes), s.falses)

	steps, shares, whole, err := precShares(runs)
	if err != nil {
		t.Fatal(err)
	}
	s.shares, s.whole = shares, whole
	r := s27()
	sched := optim.WarmupCosine(float32(r.LR), float32(r.LR/10), r.Warmup, r.Steps)
	rows = []string{"step  rate        lost, to nearest  lost, stochastically"}
	for i, step := range steps {
		rows = append(rows, fmt.Sprintf("%4.0f  %.4e  %16.4f  %20.4f", step, sched(int(step)-1), shares["bf16-weights"][i], shares["bf16-weights-sr"][i]))
	}
	t.Logf("the share of AdamW's updates that the rounding put back, Σ lost / Σ moved over the seeds, from the point before to each point (derivation 7):\n%s\nover the whole run: %.4f to nearest, %.4f stochastically",
		strings.Join(rows, "\n"), whole["bf16-weights"], whole["bf16-weights-sr"])

	testutil.DrawChart(t, "precision", func(w io.Writer) error {
		steps, series, err := precCurves(runs)
		if err != nil {
			return err
		}
		return plot.Lines(w, "S27 in float32 and in three ways of bf16: val, the mean of five seeds", "step", "val (nats)", steps, series)
	})
	testutil.DrawChart(t, "precision-lost", func(w io.Writer) error {
		return plot.Lines(w, "The share of AdamW's updates that bf16 weights lose, five seeds", "step", "lost / moved", steps,
			[]plot.Series{{Name: "to nearest", Y: shares["bf16-weights"]}, {Name: "stochastic", Y: shares["bf16-weights-sr"]}})
	})
	return s
}

// precName names a mode in a table: the baseline's "" as "float32".
func precName(mode string) string {
	if mode == "" {
		return "float32"
	}
	return mode
}

// precVals returns the val of the baseline, by "", and of each mode, the
// seed s at index s − 1. It is an error if a run is of a mode not in
// precModes, or of a seed outside 1 to archSeeds, if a pair of mode and seed
// has two runs, or if one has none.
func precVals(runs []precRun) (map[string][]float64, error) {
	vals := map[string][]float64{"": make([]float64, archSeeds)}
	for _, m := range precModes {
		vals[m] = make([]float64, archSeeds)
	}
	seen := map[[2]any]bool{}
	for _, r := range runs {
		key := [2]any{r.mode, r.seed}
		if vals[r.mode] == nil || r.seed < 1 || r.seed > archSeeds || seen[key] {
			return nil, fmt.Errorf("a run of %q at seed %d: of another mode, of a seed outside 1 to %d, or twice", r.mode, r.seed, archSeeds)
		}
		seen[key] = true
		vals[r.mode][r.seed-1] = r.res.Val
	}
	if want := (len(precModes) + 1) * archSeeds; len(seen) != want {
		return nil, fmt.Errorf("%d runs, want %d", len(seen), want)
	}
	return vals, nil
}

// precShares returns the steps of the points of the weights' modes' counts
// but the first, and by mode the share lost at each, Σ lost / Σ moved over
// the mode's seeds, and over the whole run. It is an error if a run of those
// modes has no counts, or counts at other steps than the first run's.
func precShares(runs []precRun) (steps []float64, shares map[string][]float64, whole map[string]float64, err error) {
	lost, moved := map[string][]int{}, map[string][]int{}
	var first []lostPoint
	for _, r := range runs {
		if r.mode != "bf16-weights" && r.mode != "bf16-weights-sr" {
			continue
		}
		if first == nil {
			first = r.res.Lost
			for _, p := range first[min(1, len(first)):] {
				steps = append(steps, float64(p.Step))
			}
		}
		if len(r.res.Lost) < 2 || len(r.res.Lost) != len(first) {
			return nil, nil, nil, fmt.Errorf("%s at seed %d: %d counts, want %d, at least 2", r.mode, r.seed, len(r.res.Lost), len(first))
		}
		if lost[r.mode] == nil {
			lost[r.mode], moved[r.mode] = make([]int, len(steps)), make([]int, len(steps))
		}
		for i, p := range r.res.Lost[1:] {
			if p.Step != first[i+1].Step {
				return nil, nil, nil, fmt.Errorf("%s at seed %d: a count at step %d, want %d", r.mode, r.seed, p.Step, first[i+1].Step)
			}
			lost[r.mode][i] += p.Lost
			moved[r.mode][i] += p.Moved
		}
	}
	shares, whole = map[string][]float64{}, map[string]float64{}
	for mode, l := range lost {
		var sl, sm int
		for i := range l {
			shares[mode] = append(shares[mode], float64(l[i])/float64(moved[mode][i]))
			sl, sm = sl+l[i], sm+moved[mode][i]
		}
		whole[mode] = float64(sl) / float64(sm)
	}
	return steps, shares, whole, nil
}

// precCurves returns the steps of the runs' logs and a line for the
// baseline and each mode: at each step, the mean of its seeds' val there
// (archMeans).
func precCurves(runs []precRun) ([]float64, []plot.Series, error) {
	var as []archRun
	for _, r := range runs {
		as = append(as, archRun{v: archVariant{name: precName(r.mode)}, seed: r.seed, res: r.res, log: r.log})
	}
	steps, means, err := archMeans(as)
	if err != nil {
		return nil, nil, err
	}
	var series []plot.Series
	for _, mode := range append([]string{""}, precModes...) {
		series = append(series, plot.Series{Name: precName(mode), Y: means[precName(mode)]})
	}
	return steps, series, nil
}

// TestPrecisionReport rehearses TestPrecision's analysis (precReport) on runs
// made up so that each number is worked by hand. The baseline's val at the
// seeds 1 to 5 is 1.96 + e, e = (4, −2, 6, −8, 0)·10⁻³, and a mode's is the
// baseline's + δ + η, η = (4, −4, 2, −2, 0)·10⁻³, with δ = +0.001 for bf16,
// +0.050 for bf16-weights and −0.010 for bf16-weights-sr. Each run of the
// weights' modes counts 1,000 numbers moved at each of the points after
// step 0, and lost 10·(i + s) of them at point i and seed s to nearest,
// s stochastically: never more than it moved.
//   - Each d̄ is δ, with SE = √2·10⁻³ and a half-width of 0.0039265 (as in
//     TestArchReport): bf16 is within the noise, bf16-weights hurts and
//     bf16-weights-sr helps. Three comparisons give a false call with a
//     chance of 1 − 0.95³ = 0.142625.
//   - The share lost to nearest at point i is Σₛ 10·(i + s)/5,000 =
//     0.01·i + 0.03, and over the whole run of 14 points 0.01·7.5 + 0.03 =
//     0.105; stochastically it is 15/5,000 = 0.003 at every point.
//   - A run fewer, a mode not in precModes, a run without counts, and counts
//     at other steps are errors.
//
// It draws no chart into LLM_CHARTS, which would replace the experiment's.
func TestPrecisionReport(t *testing.T) {
	t.Setenv("LLM_CHARTS", "")
	e := []float64{4e-3, -2e-3, 6e-3, -8e-3, 0}
	eta := []float64{4e-3, -4e-3, 2e-3, -2e-3, 0}
	delta := map[string]float64{"": 0, "bf16": 0.001, "bf16-weights": 0.05, "bf16-weights-sr": -0.010}
	steps := []int{0, 250, 500, 750, 1000, 1250, 1500, 1750, 2000, 2250, 2500, 2750, 3000, 3250, 3300}
	var runs []precRun
	for _, mode := range append([]string{""}, precModes...) {
		for s := uint64(1); s <= archSeeds; s++ {
			val := 1.96 + e[s-1]
			if mode != "" {
				val += delta[mode] + eta[s-1]
			}
			r := precRun{mode: mode, seed: s, res: result{Job: precJob(mode, s), Taken: 3300, Val: val, Steps: 280, Evals: 130}}
			for i, step := range steps {
				r.log = append(r.log, trainer.Point{Step: step, Val: val})
				if mode == "bf16-weights" || mode == "bf16-weights-sr" {
					p := lostPoint{Step: step}
					if i > 0 {
						p.Moved, p.Lost = 1000, int(s)
						if mode == "bf16-weights" {
							p.Lost = 10 * (i + int(s))
						}
					}
					r.res.Lost = append(r.res.Lost, p)
				}
			}
			runs = append(runs, r)
		}
	}
	s := precReport(t, runs)
	se := math.Sqrt2 * 1e-3
	verdicts := map[string]string{"bf16": "within the noise", "bf16-weights": "hurts", "bf16-weights-sr": "helps"}
	for _, mode := range precModes {
		p := s.paired[mode]
		if p.N != archSeeds || !near(p.Mean, delta[mode], 1e-12) || !near(p.SE, se, 1e-9) || !near(p.Hi-p.Mean, 2.776445*se, 1e-6) || p.Verdict() != verdicts[mode] {
			t.Errorf("%s: %+v, %s; want d̄ %v, SE %v, %s", mode, p, p.Verdict(), delta[mode], se, verdicts[mode])
		}
	}
	if !near(s.falses, 0.142625, 1e-12) {
		t.Errorf("the chance of a false call %v, want 0.142625", s.falses)
	}
	for i := range steps[1:] {
		if got, want := s.shares["bf16-weights"][i], 0.01*float64(i+1)+0.03; !near(got, want, 1e-12) {
			t.Errorf("to nearest, point %d: %v lost, want %v", i+1, got, want)
		}
		if got := s.shares["bf16-weights-sr"][i]; !near(got, 0.003, 1e-12) {
			t.Errorf("stochastically, point %d: %v lost, want 0.003", i+1, got)
		}
	}
	if !near(s.whole["bf16-weights"], 0.105, 1e-12) || !near(s.whole["bf16-weights-sr"], 0.003, 1e-12) {
		t.Errorf("over the whole run: %v", s.whole)
	}

	if _, err := precVals(runs[1:]); err == nil {
		t.Error("a run fewer: no error")
	}
	odd := append([]precRun(nil), runs...)
	odd[0].mode = "fp16"
	if _, err := precVals(odd); err == nil {
		t.Error("a mode not in precModes: no error")
	}
	for _, change := range []func(r *precRun){
		func(r *precRun) { r.res.Lost = nil },
		func(r *precRun) { r.res.Lost = append([]lostPoint(nil), r.res.Lost...); r.res.Lost[3].Step++ },
	} {
		odd := append([]precRun(nil), runs...)
		for i := range odd {
			if odd[i].mode == "bf16-weights-sr" && odd[i].seed == 2 {
				change(&odd[i])
			}
		}
		if _, _, _, err := precShares(odd); err == nil {
			t.Error("counts missing, or at another step: no error")
		}
	}
}
