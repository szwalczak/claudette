package scaling

import (
	"fmt"
	"io"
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

// Grouped-query attention of phase 11, step 11 of tasks/11-modern.md
// (derivation 8, D9): S27's run with G = 1 and 2 heads of keys and values
// for its H = 4 heads of queries, five seeds each, against step 8's baseline
// at the same seeds, which is G = 4, paired by seed, on the GPU.

// gqaHeads are the step's G below S's H = 4: one head of keys and values,
// multi-query attention, and two. G = 4 is GPT-2's layout, the baseline.
var gqaHeads = []int{1, 2}

// gqaMode names the runs of G heads of keys and values, and their mode in
// the analysis: kv1, and "" for the baseline's, G = 0, GPT-2's layout.
func gqaMode(g int) string {
	if g == 0 {
		return ""
	}
	return fmt.Sprintf("kv%d", g)
}

// gqaModes are the modes of gqaHeads.
func gqaModes() []string {
	var ms []string
	for _, g := range gqaHeads {
		ms = append(ms, gqaMode(g))
	}
	return ms
}

// gqaJob returns the run of G = g at the seed s: step 8's baseline at s
// (archJob), S27's run in GPT-2's layout, with g heads of keys and values,
// named by them and the seed: kv1-seed3. Its Proj has another shape, so its
// initial weights are not the baseline's, and only its batches pair it, as
// SwiGLU's do (D6 of tasks/11-modern.md). At g = 0 it is the baseline's
// job itself.
func gqaJob(g int, s uint64) job {
	j := archJob(archVariants[0], s)
	if g == 0 {
		return j
	}
	j.Recipe.KVHeads = g
	j.Name = fmt.Sprintf("%s-seed%d", gqaMode(g), s)
	return j
}

// TestGQAJobs: the jobs of TestGQA. Each is step 8's baseline at its seed
// but for its heads of keys and values and its name: the same recipe
// otherwise and the same batches, so its pair differs by G alone. It passes
// Check, its flags are S27's with -kv-heads after -dropout's place, and every
// name is unique. Each G's parameters and FLOPs a token are derivation 8's:
// Proj's 2·(d + 1)·(d − G·d_h) weights and 4·d·(d − G·d_h) FLOPs fewer a
// block than the baseline's 1,350,400 and 3,145,728. G = 0's job is the
// baseline's itself, of the mode "".
func TestGQAJobs(t *testing.T) {
	for s := uint64(1); s <= archSeeds; s++ {
		if j := gqaJob(0, s); j != archJob(archVariants[0], s) || gqaMode(0) != "" {
			t.Errorf("G = 0 at seed %d: %+v of mode %q, want the baseline's job of mode \"\"", s, j, gqaMode(0))
		}
	}
	names := map[string]bool{}
	params := map[int]int{1: 1_350_400 - 4*2*129*96, 2: 1_350_400 - 4*2*129*64}
	flops := map[int]int64{1: 3_145_728 - 4*4*128*96, 2: 3_145_728 - 4*4*128*64}
	for _, g := range gqaHeads {
		for s := uint64(1); s <= archSeeds; s++ {
			j, base := gqaJob(g, s), archJob(archVariants[0], s)
			r := j.Recipe
			r.KVHeads = 0
			if r != base.Recipe || j.Data != base.Data || names[j.Name] {
				t.Errorf("%s: %+v, data %d; want the baseline's %+v, data %d, under a new name", j.Name, j.Recipe, j.Data, base.Recipe, base.Data)
			}
			names[j.Name] = true
			if err := j.Recipe.Check(); err != nil {
				t.Errorf("%s: %v", j.Name, err)
			}
			want := strings.Replace(strings.Join(s27().Args(), " "), "-dropout 0", fmt.Sprintf("-dropout 0 -kv-heads %d", g), 1)
			if s > 1 {
				want += fmt.Sprintf(" -seed %d", s)
			}
			if got := strings.Join(j.Recipe.Args(), " "); got != want {
				t.Errorf("%s: the flags %s, want %s", j.Name, got, want)
			}
		}
		r := s27()
		c := gpt.Config{V: r.Vocab, T: r.Context, D: r.Emb, Heads: r.Heads, L: r.Layers, KVHeads: g}
		if n, f := gpt.New(c, tensor.NewRNG(1)).NumParams(), Forward(c); n != params[g] || f != flops[g] {
			t.Errorf("G = %d: %d parameters and %d FLOPs a token, want %d and %d", g, n, f, params[g], flops[g])
		}
	}
}

// TestGQA is step 11 of tasks/11-modern.md (derivation 8, D9): S27's run
// with the G of gqaHeads at the seeds 1 to 5 (gqaJob), on the GPU, seed by
// seed, against step 8's baseline at the same seeds, read back from
// checkpoints/phase11/architectures/ (or trained there if it is missing). A
// run that diverges fails the test. Then it logs the analysis (gqaReport).
// The 10 runs take about 70 minutes, alone on the machine for their speeds;
// their files are in checkpoints/phase11/gqa/, and an interrupted test
// resumes at its first run without a result (D15). Once every run is there,
// the test reads them back and logs the analysis in seconds:
//
//	LLM_LONG=1 LLM_CHARTS=tasks/11-modern go test -v -timeout 0 -run 'TestGQA$' ./internal/scaling
func TestGQA(t *testing.T) {
	testutil.LongExperiment(t)
	h := newHarness(t, "gqa", s27())
	base := &harness{ctx: h.ctx, c: h.c, dir: filepath.Join(runsDir, "architectures"), log: h.log}
	var runs []modeRun
	for s := uint64(1); s <= archSeeds; s++ {
		for _, g := range append([]int{0}, gqaHeads...) {
			on, j := h, gqaJob(g, s)
			if g == 0 {
				on = base
			}
			res := on.must(t, j)
			if res.Diverged {
				t.Fatalf("%s diverged at step %d", j.Name, res.Taken)
			}
			log, err := readLog(filepath.Join(on.dir, j.Name) + ".csv")
			if err != nil {
				t.Fatal(err)
			}
			runs = append(runs, modeRun{mode: gqaMode(g), seed: s, res: res, log: log})
		}
	}
	gqaReport(t, runs)
}

// gqaSummary is what gqaReport finds: each G's paired comparison with the
// baseline, by mode; the chance of a false call among them; and each G's
// tokens a second over the baseline's, the means of their seeds.
type gqaSummary struct {
	paired map[string]Paired
	falses float64
	speed  map[string]float64
}

// gqaReport logs the analysis of TestGQA's runs, the baseline's and each
// G's at each seed, in any order, and with LLM_CHARTS draws its chart:
//   - the table of the runs, with their parameters and speeds;
//   - for each G against the baseline, dₛ by seed, their mean, standard
//     error and 95% interval, and D9's verdict (modeCompare);
//   - the chance of at least one false call among the comparisons if no G
//     did anything, 1 − 0.95² (derivation 5);
//   - each G's parameters, FLOPs a token, cache at S's T = 256 and tokens a
//     second, against the baseline's (derivation 8);
//   - each G's mean difference from the baseline along the run, gqa.svg.
//
// It fails t if the runs are not one of each G and of the baseline at each
// seed, or if their logs do not line up.
func gqaReport(t *testing.T, runs []modeRun) (s gqaSummary) {
	modes, name := gqaModes(), gqaName
	rows := []string{"G      seeds  val (nats)  parameters  tokens/s  steps (s)  evals (s)"}
	for _, r := range runs {
		rows = append(rows, fmt.Sprintf("%-5s  %d, %d   %10.6f  %10d  %8.0f  %9.1f  %9.1f",
			name(r.mode), r.seed, r.res.Job.Data, r.res.Val, r.res.Params, r.res.speed(), r.res.Steps, r.res.Evals))
	}
	t.Logf("the runs, all of val at S = 128:\n%s", strings.Join(rows, "\n"))
	vals, err := modeVals(runs, modes)
	if err != nil {
		t.Fatal(err)
	}
	s.paired = modeCompare(t, vals, modes, "G = 4, GPT-2's")
	s.falses = 1 - math.Pow(0.95, float64(len(modes)))
	t.Logf("%d comparisons at 95%%: if no G did anything, at least one false call with a chance of about %.4f", len(modes), s.falses)

	speeds := map[string]float64{}
	for _, r := range runs {
		speeds[r.mode] += r.res.speed() / archSeeds
	}
	s.speed = map[string]float64{}
	r := s27()
	rows = []string{"G      parameters  FLOPs a token  cache at T (KiB)  tokens/s  against G = 4"}
	for _, g := range append([]int{0}, gqaHeads...) {
		mode := gqaMode(g)
		c := gpt.Config{V: r.Vocab, T: r.Context, D: r.Emb, Heads: r.Heads, L: r.Layers, KVHeads: g}
		_, kv := c.KV()
		s.speed[mode] = speeds[mode] / speeds[""]
		rows = append(rows, fmt.Sprintf("%-5s  %10d  %13d  %16d  %8.0f  %+12.4f",
			name(mode), gpt.New(c, tensor.NewRNG(1)).NumParams(), Forward(c), 2*c.L*c.T*kv*4/1024, speeds[mode], s.speed[mode]-1))
	}
	t.Logf("each G's size and speed, the speeds the means of its seeds' (derivation 8):\n%s", strings.Join(rows, "\n"))

	testutil.DrawChart(t, "gqa", func(w io.Writer) error {
		steps, series, err := modeSeries(runs, modes, name, true)
		if err != nil {
			return err
		}
		return plot.Lines(w, "S27 with G heads of keys and values, against G = 4: five seeds", "step", "val − G = 4's (nats)", steps, series)
	})
	return s
}

// gqaName names a mode in a table and a chart: the baseline's "" as
// "G = 4", and kv1 as "G = 1".
func gqaName(mode string) string {
	if mode == "" {
		return "G = 4"
	}
	return "G = " + strings.TrimPrefix(mode, "kv")
}

// TestGQAReport rehearses TestGQA's analysis (gqaReport) on runs made up so
// that each number is worked by hand. The baseline's val at the seeds 1 to 5
// is 1.96 + e, e = (4, −2, 6, −8, 0)·10⁻³, and a G's is the baseline's +
// δ + η, η = (4, −4, 2, −2, 0)·10⁻³, with δ = +0.020 for G = 1 and +0.001
// for G = 2. Every run takes 3,300 steps of 8,192 tokens, the baseline's in
// 280 s, G = 1's in 250 s and G = 2's in 266 s.
//   - Each d̄ is δ, with SE = √2·10⁻³ and a half-width of 0.0039265 (as in
//     TestArchReport): G = 1 hurts, and G = 2 is within the noise. Two
//     comparisons give a false call with a chance of 1 − 0.95² = 0.0975.
//   - The speeds against the baseline's are 280/250 = 1.12 and 280/266 =
//     1.0526316.
//   - Each log's points are the run's val, so the chart's gaps are δ + η's
//     mean, δ, at every point.
//   - A run fewer and a mode not in gqaModes are errors.
//
// It draws no chart into LLM_CHARTS, which would replace the experiment's.
func TestGQAReport(t *testing.T) {
	t.Setenv("LLM_CHARTS", "")
	e := []float64{4e-3, -2e-3, 6e-3, -8e-3, 0}
	eta := []float64{4e-3, -4e-3, 2e-3, -2e-3, 0}
	delta := map[string]float64{"": 0, "kv1": 0.020, "kv2": 0.001}
	secs := map[string]float64{"": 280, "kv1": 250, "kv2": 266}
	steps := []int{0, 250, 500, 750, 1000, 1250, 1500, 1750, 2000, 2250, 2500, 2750, 3000, 3250, 3300}
	var runs []modeRun
	for _, g := range append([]int{0}, gqaHeads...) {
		mode := gqaMode(g)
		for s := uint64(1); s <= archSeeds; s++ {
			val := 1.96 + e[s-1]
			if g > 0 {
				val += delta[mode] + eta[s-1]
			}
			r := modeRun{mode: mode, seed: s, res: result{Job: gqaJob(g, s), Taken: 3300, Val: val, Steps: secs[mode], Evals: 130}}
			for _, step := range steps {
				r.log = append(r.log, trainer.Point{Step: step, Val: val})
			}
			runs = append(runs, r)
		}
	}
	s := gqaReport(t, runs)
	se := math.Sqrt2 * 1e-3
	verdicts := map[string]string{"kv1": "hurts", "kv2": "within the noise"}
	for _, mode := range gqaModes() {
		p := s.paired[mode]
		if p.N != archSeeds || !near(p.Mean, delta[mode], 1e-12) || !near(p.SE, se, 1e-9) || !near(p.Hi-p.Mean, 2.776445*se, 1e-6) || p.Verdict() != verdicts[mode] {
			t.Errorf("%s: %+v, %s; want d̄ %v, SE %v, %s", mode, p, p.Verdict(), delta[mode], se, verdicts[mode])
		}
	}
	if !near(s.falses, 0.0975, 1e-12) {
		t.Errorf("the chance of a false call %v, want 0.0975", s.falses)
	}
	if !near(s.speed[""], 1, 1e-12) || !near(s.speed["kv1"], 1.12, 1e-12) || !near(s.speed["kv2"], 280.0/266, 1e-12) {
		t.Errorf("the speeds against the baseline's %v, want 1, 1.12 and %v", s.speed, 280.0/266)
	}
	_, series, err := modeSeries(runs, gqaModes(), gqaName, true)
	if err != nil {
		t.Fatal(err)
	}
	for i, line := range series {
		mode := gqaModes()[i]
		if line.Name != gqaName(mode) || len(line.Y) != len(steps) {
			t.Fatalf("line %d: %q of %d points, want %q of %d", i, line.Name, len(line.Y), gqaName(mode), len(steps))
		}
		for k, y := range line.Y {
			if !near(y, delta[mode], 1e-12) {
				t.Errorf("%s at point %d: a gap of %v, want %v", line.Name, k, y, delta[mode])
			}
		}
	}

	if _, err := modeVals(runs[1:], gqaModes()); err == nil {
		t.Error("a run fewer: no error")
	}
	odd := append([]modeRun(nil), runs...)
	odd[0].mode = "kv3"
	if _, err := modeVals(odd, gqaModes()); err == nil {
		t.Error("a mode not in gqaModes: no error")
	}
}
