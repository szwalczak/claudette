package gpt_test

import (
	"cmp"
	"fmt"
	"math"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"

	"tolk/internal/dataset"
	"tolk/internal/gpt"
	"tolk/internal/nn"
	"tolk/internal/plot"
	"tolk/internal/recipe"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
	"tolk/internal/trainer"
)

// The experiment of step 7 of tasks/07-gpt.md: what each part of a GPT gives, on the
// characters of Tiny Shakespeare. Every run is the sweep model of D12 at the chosen
// rate with one thing changed, and a run that several questions share runs once. At
// four runs at once, which is most of what this machine gives (step 6's Results),
// TestParts takes about an hour and TestInitScale about two and a half:
//
//	LLM_LONG=1 LLM_CHARTS=tasks/07-gpt go test -v -timeout 0 -parallel 4 -run TestParts ./internal/gpt
//	LLM_LONG=1 go test -v -timeout 0 -parallel 4 -run TestInitScale ./internal/gpt

// setup is what fixes a run. It is comparable, which is how questions share a run.
// unscaled and tableStd change a model after New, as adjust says.
type setup struct {
	row
	lr       float32
	seed     uint64
	unscaled bool
	tableStd float32
}

// baseline is the run every question changes one thing of.
var baseline = setup{row: sweepRow, lr: chosenRate, seed: firstSeed}

// rescale multiplies the weights of ps by f, in place.
func rescale(f float64, ps ...*nn.Param) {
	for _, p := range ps {
		for i, w := range p.W.Data {
			p.W.Data[i] = float32(float64(w) * f)
		}
	}
}

// adjust changes m, a new model of s, into what New does not draw: with unscaled the
// ends of the branches stand at σ and not at σ/√(2L), which D6's experiment tried
// and step 7 took out of New, and with tableStd the tables C and P have that std and
// not s.shape.Std, which has to be set.
func (s setup) adjust(m *gpt.Model) {
	if s.unscaled {
		for _, b := range m.Blocks {
			rescale(math.Sqrt(2*float64(s.shape.L)), b.Attn.Out.W, b.Fc2.W)
		}
	}
	if s.tableStd != 0 {
		rescale(float64(s.tableStd)/float64(s.shape.Std), m.Tok.Table, m.Pos.Table)
	}
}

// variant is a setup under the name it has in the table of a question.
type variant struct {
	name string
	setup
}

// changed returns baseline with change applied, under name.
func changed(name string, change func(s *setup)) variant {
	s := baseline
	change(&s)
	return variant{name, s}
}

// onBothSeeds returns baseline with change applied, on each of the two seeds of the
// sweep, under name and the seed.
func onBothSeeds(name string, change func(s *setup)) []variant {
	var runs []variant
	for _, seed := range []uint64{firstSeed, secondSeed} {
		runs = append(runs, changed(fmt.Sprintf("%s, seed %d", name, seed), func(s *setup) {
			change(s)
			s.seed = seed
		}))
	}
	return runs
}

// question is a table of Results: a title and the runs it compares.
type question struct {
	title string
	runs  []variant
}

// Phase 5's derived σ = 1/√d at the sweep model's d = 64 and at the main model's
// d = 128.
const (
	derivedStd     = 0.125
	derivedMainStd = 0.0884
)

// contextRuns returns the runs of the first question: T·B stays 2048, so each reads
// the same number of tokens, and each has a table of positions of its own length.
func contextRuns() []variant {
	return []variant{
		changed("T = 16, B = 128", func(s *setup) { s.shape.T, s.batch = 16, 128 }),
		{"T = 64, B = 32", baseline},
		changed("T = 128, B = 16", func(s *setup) { s.shape.T, s.batch = 128, 16 }),
	}
}

// depthRuns returns the runs of the third question: d follows L so that the parameters
// stay about equal. h = 4 has to divide it, and d = 88 is the nearest such d at L = 2,
// 92 being further.
func depthRuns() []variant {
	return []variant{
		changed("L = 2, d = 88", func(s *setup) { s.shape.L, s.shape.D = 2, 88 }),
		{"L = 4, d = 64", baseline},
		changed("L = 6, d = 52", func(s *setup) { s.shape.L, s.shape.D = 6, 52 }),
	}
}

// branchScale returns the runs of a question of the branch scale at the given Std, in
// fours of one L: two seeds scaled, then the two unscaled.
func branchScale(std float32) []variant {
	var runs []variant
	for _, l := range []int{4, 8} {
		for _, unscaled := range []bool{false, true} {
			name := fmt.Sprintf("L = %d, scaled", l)
			if unscaled {
				name = fmt.Sprintf("L = %d, unscaled", l)
			}
			runs = append(runs, onBothSeeds(name, func(s *setup) {
				s.shape.L, s.shape.Std, s.unscaled = l, std, unscaled
			})...)
		}
	}
	return runs
}

// questions returns what step 7 asks.
func questions() []question {
	var heads []variant
	for _, h := range []int{1, 2, 4, 8} {
		heads = append(heads, changed(fmt.Sprintf("h = %d", h), func(s *setup) { s.shape.Heads = h }))
	}
	return []question{
		{"context, at equal tokens", contextRuns()},
		{"heads", heads},
		{"depth, at about equal parameters", depthRuns()},
		{"tying", []variant{
			{"tied", baseline},
			changed("untied", func(s *setup) { s.shape.Untied = true }),
		}},
		{"initialization and rate, one decision", []variant{
			changed("σ = 0.02, η = 10⁻³", func(s *setup) { s.lr = 1e-3 }),
			{"σ = 0.02, η = 3·10⁻³", baseline},
			changed("σ = 1/√d, η = 10⁻³", func(s *setup) { s.shape.Std, s.lr = derivedStd, 1e-3 }),
			changed("σ = 1/√d, η = 3·10⁻³", func(s *setup) { s.shape.Std = derivedStd }),
		}},
		{"branch scale", branchScale(gpt2Std)},
	}
}

// distinct returns the runs of qs, each once, under the name it first has.
func distinct(qs []question) []variant {
	var runs []variant
	for _, q := range qs {
		for _, v := range q.runs {
			if !slices.ContainsFunc(runs, func(r variant) bool { return r.setup == v.setup }) {
				runs = append(runs, v)
			}
		}
	}
	return runs
}

// outcome is what a run leaves: the trained model, its log, how long the run took and
// its loss by context.
type outcome struct {
	model   *gpt.Model
	log     []trainer.Point
	took    time.Duration
	context []float64
}

// run trains s on c, and scores it by context.
func (s setup) run(t *testing.T, c *recipe.Corpus) outcome {
	m, ends, tc := s.start(t, c, s.lr, s.seed)
	s.adjust(m)
	start := time.Now()
	log := trainer.Run(m, c.IDs, ends, c.Split.Val.List(), adamW(m), tc)
	took := time.Since(start)
	losses, _ := lossByContext(m, c.IDs, c.Split.Val, contextStride)
	return outcome{m, log, took, losses}
}

// contextBands are the stretches of context a table reports, each read from all of
// val: at a stride of 8, eight neighbouring contexts together score every position.
var contextBands = [][2]int{{1, 8}, {9, 16}, {17, 32}, {33, 64}, {65, 128}}

// train runs every distinct run of qs, each once, in parallel.
func train(t *testing.T, c *recipe.Corpus, qs []question) map[setup]outcome {
	t.Helper()
	runs := distinct(qs)
	outcomes := make([]outcome, len(runs))
	t.Run("runs", func(t *testing.T) {
		for i, v := range runs {
			t.Run(v.name, func(t *testing.T) {
				t.Parallel()
				outcomes[i] = v.run(t, c)
			})
		}
	})
	done := map[setup]outcome{}
	for i, v := range runs {
		done[v.setup] = outcomes[i]
	}
	return done
}

// band returns the mean of losses, as lossByContext gives them, over the contexts lo
// … hi, or NaN if the model's T stops before hi.
func band(losses []float64, lo, hi int) float64 {
	if hi > len(losses) {
		return math.NaN()
	}
	var sum float64
	for _, l := range losses[lo-1 : hi] {
		sum += l
	}
	return sum / float64(hi-lo+1)
}

// report logs the table of q: each run's parameters, first loss, last point, steps
// clipped, time and loss by band of context.
func (q question) report(t *testing.T, done map[setup]outcome) {
	t.Helper()
	var bands []string
	for _, b := range contextBands {
		bands = append(bands, fmt.Sprintf("%7s", fmt.Sprintf("%d–%d", b[0], b[1])))
	}
	t.Logf("%s:", q.title)
	t.Logf("  %-26s %7s %6s %6s %6s %6s %5s %4s %6s %s", "run", "N", "first", "train", "val", "norm", "max", "clip", "time", strings.Join(bands, " "))
	for _, v := range q.runs {
		o := done[v.setup]
		end := lastPoint(o.log)
		losses := make([]float64, len(contextBands))
		for k, b := range contextBands {
			losses[k] = band(o.context, b[0], b[1])
		}
		t.Logf("  %-26s %7d %6.3f %6.4f %6.4f %6.3f %5.2f %4d %6v%s", v.name, o.model.NumParams(), o.log[0].Train, end.Train, end.Val,
			end.Norm, end.MaxNorm, clippedSteps(o.log), o.took.Round(time.Second), testutil.FormatRow(" %7.4f", losses))
	}
}

// meanVal returns the mean of the last val of the runs vs.
func meanVal(done map[setup]outcome, vs []variant) float64 {
	var sum float64
	for _, v := range vs {
		sum += lastPoint(done[v.setup].log).Val
	}
	return sum / float64(len(vs))
}

// reportBranchScale logs the mean of each four of runs, as branchScale gives them.
func reportBranchScale(t *testing.T, done map[setup]outcome, runs []variant) {
	t.Helper()
	for four := range slices.Chunk(runs, 4) {
		on, off := meanVal(done, four[:2]), meanVal(done, four[2:])
		t.Logf("L = %d, the mean val of 2 seeds: scaled %.4f, unscaled %.4f, the difference %+.4f", four[0].shape.L, on, off, off-on)
	}
}

// reach returns how a head reads its windows, of the matrices A in as, over the rows
// from T/2 on, where a head can look far: back is the mean of Σ_j A_ij·(i − j), how
// many rows back its weight lies, and self the mean of A_ii.
func reach(as []*tensor.Tensor) (back, self float64) {
	t := as[0].Shape[0]
	for _, a := range as {
		for i := t / 2; i < t; i++ {
			for j := range i + 1 {
				back += float64(i-j) * float64(a.At(i, j))
			}
			self += float64(a.At(i, i))
		}
	}
	rows := float64(len(as) * (t - t/2))
	return back / rows, self / rows
}

// top returns the columns of the k largest weights of row i of a, largest first,
// among the columns j ≤ i that row sees (D2).
func top(a *tensor.Tensor, i, k int) []int {
	js := testutil.Span(0, i+1)
	slices.SortStableFunc(js, func(p, q int) int { return cmp.Compare(a.At(i, q), a.At(i, p)) })
	return js[:min(k, len(js))]
}

// reaches logs reach for every block and head of m, on the windows that end at ends.
func reaches(t *testing.T, m *gpt.Model, ids []uint16, ends []int) {
	t.Helper()
	windows := len(ends)
	m.Forward(inputs(ids, ends, m.Config.T), m.Config.T)
	t.Logf("how far each head reads, on %d windows of val, a uniform head reading %.1f rows back:", windows, uniformBack(m.Config.T))
	t.Logf("  block  head   back   self")
	for l, b := range m.Blocks {
		for h := range b.Attn.Heads {
			as := make([]*tensor.Tensor, windows)
			for w := range as {
				as[w] = b.Attn.Weights(w, h)
			}
			back, self := reach(as)
			t.Logf("  %5d %5d %6.1f %6.3f", l+1, h+1, back, self)
		}
	}
}

// uniformBack returns reach's back of a head that weighs its prefix evenly: row i
// reads i/2 rows back in the mean.
func uniformBack(t int) float64 {
	var sum float64
	for i := t / 2; i < t; i++ {
		sum += float64(i) / 2
	}
	return sum / float64(t-t/2)
}

// looks logs what each head of m weighs most at the given rows of a sentence that
// fits a window (D15): the 3 largest weights, each with its character and how many
// rows back it lies.
func looks(t *testing.T, m *gpt.Model, c *recipe.Corpus, sentence string, rows []int) {
	t.Helper()
	ids, err := c.Tok.Encode(sentence)
	if err != nil {
		t.Fatal(err)
	}
	m.Forward(dataset.Uint16s(ids), len(ids))
	text := []rune(sentence)
	t.Logf("what each head weighs most in %q:", sentence)
	for _, i := range rows {
		t.Logf("  row %d, %q, predicting %q:", i, text[i], text[i+1])
		for l, b := range m.Blocks {
			for h := range b.Attn.Heads {
				a := b.Attn.Weights(0, h)
				var weights strings.Builder
				for _, j := range top(a, i, 3) {
					fmt.Fprintf(&weights, "  %q %.2f (%d back)", text[j], a.At(i, j), i-j)
				}
				t.Logf("    block %d, head %d:%s", l+1, h+1, weights.String())
			}
		}
	}
}

// sentence is the line of val D15 looks at, Juliet's, and its second "moon" the rows
// looked at: the same word, a known distance back, is what a head could reach for.
const sentence = "O, swear not by the moon, the inconstant moon,"

// contextChartFrom is the first context of the chart: before it the loss falls by
// more than the differences the chart is drawn to show.
const contextChartFrom = 6

// TestParts is the experiment of step 7: every question's table, the means of the
// branch scale, a chart of the loss by context at each T, and on the baseline what its
// heads read (D15).
func TestParts(t *testing.T) {
	testutil.LongExperiment(t)
	c := load(t, "shakespeare")
	qs := questions()
	done := train(t, c, qs)
	for _, q := range qs {
		q.report(t, done)
	}
	for lr, sim := range simSweep {
		if o, ok := done[setup{row: sweepRow, lr: lr, seed: firstSeed}]; ok {
			if got := lastPoint(o.log).Val; !(math.Abs(got-sim) <= simTol) {
				t.Errorf("η = %v: val %.4f, the simulation %.4f", lr, got, sim)
			}
		}
	}
	reportBranchScale(t, done, branchScale(gpt2Std))

	var lines []plot.Series
	for _, v := range contextRuns() {
		losses := done[v.setup].context[contextChartFrom-1:]
		x := make([]float64, len(losses))
		for k := range x {
			x[k] = float64(contextChartFrom + k)
		}
		lines = append(lines, plot.Series{Name: v.name, X: x, Y: losses})
	}
	chart(t, "parts-context", "The loss by context, at equal tokens", "context (characters)", "loss (nats)", nil, lines)

	base := done[baseline].model
	reaches(t, base, c.IDs, spread(gpt.Windows(c.Split.Val, base.Config.T), batchSize))
	n := len([]rune(sentence))
	looks(t, base, c, sentence, testutil.Span(n-6, n-1))
}

// mainInitRuns returns the main model with every table and matrix at 0.02 and then at
// 1/√d, on the two seeds of the sweep.
func mainInitRuns() []variant {
	var runs []variant
	for _, std := range []float32{gpt2Std, derivedMainStd} {
		runs = append(runs, onBothSeeds(fmt.Sprintf("main, σ = %v", std), func(s *setup) {
			s.row = mainRow
			s.shape.Std = std
		})...)
	}
	return runs
}

// matrixRuns returns the main model as New draws it with Std left 0, the matrices at
// 1/√d and the tables at 0.02, at the chosen rate and then at 6·10⁻³, on the two seeds
// of the sweep.
func matrixRuns() []variant {
	var runs []variant
	for _, lr := range []float32{chosenRate, 6e-3} {
		runs = append(runs, onBothSeeds(fmt.Sprintf("matrices, η = %v", lr), func(s *setup) {
			s.row, s.lr = mainRow, lr
			s.shape.Std = 0
		})...)
	}
	return runs
}

// initQuestions returns what TestInitScale asks.
func initQuestions() []question {
	return []question{
		{"σ, at η = 3·10⁻³", []variant{
			{"σ = 0.02", baseline},
			changed("σ = 0.05", func(s *setup) { s.shape.Std = 0.05 }),
			changed("σ = 0.125", func(s *setup) { s.shape.Std = derivedStd }),
			changed("σ = 0.3", func(s *setup) { s.shape.Std = 0.3 }),
		}},
		{"a second seed", []variant{
			changed("σ = 0.02, seed 3", func(s *setup) { s.seed = secondSeed }),
			changed("σ = 0.125, seed 3", func(s *setup) { s.shape.Std, s.seed = derivedStd, secondSeed }),
		}},
		{"η, at σ = 0.125", []variant{
			changed("η = 3·10⁻³", func(s *setup) { s.shape.Std = derivedStd }),
			changed("η = 6·10⁻³", func(s *setup) { s.shape.Std, s.lr = derivedStd, 6e-3 }),
			changed("η = 10⁻²", func(s *setup) { s.shape.Std, s.lr = derivedStd, 1e-2 }),
		}},
		{"which weights take σ = 0.125", []variant{
			{"neither", baseline},
			changed("the tables alone", func(s *setup) { s.tableStd = derivedStd }),
			changed("the matrices alone", func(s *setup) { s.shape.Std = 0 }),
			changed("both", func(s *setup) { s.shape.Std = derivedStd }),
		}},
		{"the main model", mainInitRuns()},
		{"the main model, the matrices alone", matrixRuns()},
		{"branch scale, as New draws the model", branchScale(0)},
	}
}

// TestInitScale follows up what TestParts did not expect: σ = 1/√d beat σ = 0.02 by
// 0.036 at the chosen rate, on one seed, where derivation 8 said the init hardly
// matters there. It asks whether a second seed agrees, where the best σ lies, whether
// η moves with it, which weights it comes from, and whether the main model, which
// steps 8 to 10 train, gains too, with the matrices alone and at a higher rate. The
// last question repeats TestParts' branch scale on the model that came out of this,
// whose ends are 6 times larger than the ones TestParts asked about.
func TestInitScale(t *testing.T) {
	testutil.LongExperiment(t)
	c := load(t, "shakespeare")
	qs := initQuestions()
	done := train(t, c, qs)
	for _, q := range qs {
		q.report(t, done)
	}
	main := mainInitRuns()
	gpt2, derived := meanVal(done, main[:2]), meanVal(done, main[2:])
	t.Logf("the main model, the mean val of 2 seeds: σ = %v %.4f, σ = %v %.4f, the difference %+.4f", gpt2Std, gpt2, derivedMainStd, derived, derived-gpt2)
	matrices := matrixRuns()
	chosen, faster := meanVal(done, matrices[:2]), meanVal(done, matrices[2:])
	t.Logf("the matrices alone, the mean val of 2 seeds: η = %v %.4f, η = 6·10⁻³ %.4f, the difference %+.4f", float32(chosenRate), chosen, faster, faster-chosen)
	reportBranchScale(t, done, branchScale(0))
}

// TestAdjust: unscaled multiplies the ends of the branches by √(2L), which brings them
// to the std of the rest, and tableStd sets the tables' std: both to float32's
// rounding, and neither moves any other weight, nor anything at all without them.
func TestAdjust(t *testing.T) {
	shape := gpt.Config{V: 7, T: 5, D: 12, Heads: 3, L: 2, Std: gpt2Std}
	draw := func() *gpt.Model { return gpt.New(shape, tensor.NewRNG(3)) }
	tests := []struct {
		name   string
		s      setup
		ratio  float64 // of the changed weights to New's
		change func(m *gpt.Model) []*nn.Param
	}{
		{"nothing", setup{}, 1, func(*gpt.Model) []*nn.Param { return nil }},
		{"unscaled", setup{unscaled: true}, 2, func(m *gpt.Model) []*nn.Param {
			var ps []*nn.Param
			for _, b := range m.Blocks {
				ps = append(ps, b.Attn.Out.W, b.Fc2.W)
			}
			return ps
		}},
		{"tableStd", setup{tableStd: 0.05}, 2.5, func(m *gpt.Model) []*nn.Param {
			return []*nn.Param{m.Tok.Table, m.Pos.Table}
		}},
	}
	for _, tt := range tests {
		s := tt.s
		s.shape = shape
		m, fresh := draw(), draw()
		s.adjust(m)
		moved := tt.change(m)
		for i, p := range m.Params() {
			f := 1.0
			if slices.Contains(moved, p) {
				f = tt.ratio
			}
			for k, w := range p.W.Data {
				if want := float64(fresh.Params()[i].W.Data[k]) * f; !(math.Abs(float64(w)-want) <= 1e-7*math.Abs(want)) {
					t.Fatalf("%s: parameter %d, entry %d: %v, want %v", tt.name, i, k, w, want)
				}
			}
		}
	}
}

// TestInitQuestions: the follow-up has the runs it names, once each, and each of its
// main runs is the main model at the d its σ was derived for.
func TestInitQuestions(t *testing.T) {
	if got := len(distinct(initQuestions())); got != 25 {
		t.Errorf("%d distinct runs, want 25", got)
	}
	for _, r := range slices.Concat(mainInitRuns(), matrixRuns()) {
		if r.shape.D != mainRow.shape.D {
			t.Errorf("%s has d = %d", r.name, r.shape.D)
		}
	}
	if got, want := float64(derivedMainStd), 1/math.Sqrt(float64(mainRow.shape.D)); !(math.Abs(got-want) <= 5e-5) {
		t.Errorf("derivedMainStd = %v, want 1/√d = %v", got, want)
	}
	if got, want := float64(derivedStd), 1/math.Sqrt(float64(sweepRow.shape.D)); got != want {
		t.Errorf("derivedStd = %v, want 1/√d = %v", got, want)
	}
}

// TestQuestions: the questions come to the plan's 19 runs, every run is a model New
// can build, the runs of context read the same tokens, and those of depth stay within
// 5% of the baseline's parameters.
func TestQuestions(t *testing.T) {
	const v = 65
	qs := questions()
	if got := len(distinct(qs)); got != 19 {
		t.Errorf("%d distinct runs, want the plan's 19", got)
	}
	for _, q := range qs {
		for _, r := range q.runs {
			shape := r.shape
			shape.V = v
			if err := shape.Check(); err != nil {
				t.Errorf("%s: %v", r.name, err)
			}
		}
	}
	for _, r := range contextRuns() {
		if got, want := r.shape.T*r.batch, sweepRow.shape.T*sweepRow.batch; got != want {
			t.Errorf("%s reads %d tokens a step, want %d", r.name, got, want)
		}
	}
	params := func(r row) float64 {
		shape := r.shape
		shape.V = v
		return float64(gpt.New(shape, tensor.NewRNG(1)).NumParams())
	}
	for _, r := range depthRuns() {
		if got := params(r.row)/params(sweepRow) - 1; !(math.Abs(got) <= 0.05) {
			t.Errorf("%s: %+.1f%% parameters", r.name, 100*got)
		}
	}
}

// TestDistinct: a run two questions share comes once, under its first name, and runs
// keep the order they first come in.
func TestDistinct(t *testing.T) {
	a := variant{"a", baseline}
	b := changed("b", func(s *setup) { s.seed = 9 })
	c := changed("c", func(s *setup) { s.lr = 1 })
	got := distinct([]question{{"", []variant{a, b}}, {"", []variant{c, {"a again", baseline}, b}}})
	if !slices.Equal(got, []variant{a, b, c}) {
		t.Errorf("distinct = %v, want a, b and c", got)
	}
}

// TestBranchScale: fours of one L, scaled then unscaled, each on the same two seeds,
// all at the Std asked for, and at σ = 0.02 the first of all is the baseline.
func TestBranchScale(t *testing.T) {
	if got := branchScale(gpt2Std); got[0].setup != baseline {
		t.Error("L = 4, scaled, on the first seed is not the baseline")
	}
	for _, std := range []float32{gpt2Std, 0} {
		runs := branchScale(std)
		if len(runs) != 8 {
			t.Fatalf("%d runs, want 8", len(runs))
		}
		for i, r := range runs {
			wantL, wantUnscaled, wantSeed := []int{4, 8}[i/4], i%4 >= 2, []uint64{firstSeed, secondSeed}[i%2]
			if c := r.shape; c.L != wantL || c.Std != std || r.unscaled != wantUnscaled || r.seed != wantSeed {
				t.Errorf("run %d is L = %d, std %v, unscaled %v, seed %d", i, c.L, c.Std, r.unscaled, r.seed)
			}
		}
	}
}

// TestOnBothSeeds: the change applies to each run, and the seeds are the sweep's.
func TestOnBothSeeds(t *testing.T) {
	runs := onBothSeeds("a", func(s *setup) {
		s.row = mainRow
		s.shape.Std = 0.5
	})
	if len(runs) != 2 {
		t.Fatalf("%d runs, want 2", len(runs))
	}
	for i, seed := range []uint64{firstSeed, secondSeed} {
		want := baseline
		want.row, want.seed = mainRow, seed
		want.shape.Std = 0.5
		if runs[i].setup != want {
			t.Errorf("run %d is %+v, want %+v", i, runs[i].setup, want)
		}
	}
}

// TestMeanVal: the mean of the last val of each run, by hand, over the points of no
// other step and no other run.
func TestMeanVal(t *testing.T) {
	a, b, c := changed("a", func(s *setup) { s.seed = 7 }), changed("b", func(s *setup) { s.seed = 8 }), changed("c", func(s *setup) { s.seed = 9 })
	done := map[setup]outcome{
		a.setup: {log: []trainer.Point{{Val: 9}, {Val: 1}}},
		b.setup: {log: []trainer.Point{{Val: 2}}},
		c.setup: {log: []trainer.Point{{Val: 100}}},
	}
	if got := meanVal(done, []variant{a, b}); got != 1.5 {
		t.Errorf("meanVal = %v, want 1.5", got)
	}
}

// TestStart: a run has the shape and the batch of its row, and the windows of its T,
// which is what makes the context question's tokens equal.
func TestStart(t *testing.T) {
	c := load(t, "shakespeare")
	for _, v := range contextRuns() {
		m, ends, tc := v.start(t, c, v.lr, v.seed)
		if got := m.Config; got.T != v.shape.T || got.V != c.Tok.Size() {
			t.Errorf("%s: a model of %+v", v.name, got)
		}
		if tc.Batch != v.batch {
			t.Errorf("%s: batch %d, want %d", v.name, tc.Batch, v.batch)
		}
		if !reflect.DeepEqual(ends, gpt.Windows(c.Train, v.shape.T)) {
			t.Errorf("%s: the windows are not those of T = %d", v.name, v.shape.T)
		}
	}
}

// TestBand: means by hand, and NaN past the end of a model's contexts.
func TestBand(t *testing.T) {
	losses := []float64{1, 2, 3, 4, 8}
	tests := []struct {
		lo, hi int
		want   float64
	}{{1, 1, 1}, {1, 4, 2.5}, {3, 5, 5}, {4, 6, math.NaN()}}
	for _, tt := range tests {
		if got := band(losses, tt.lo, tt.hi); !testutil.Same(got, tt.want) {
			t.Errorf("band(%d, %d) = %v, want %v", tt.lo, tt.hi, got, tt.want)
		}
	}
}

// TestReach: by hand on a window of 4, whose rows 2 and 3 count, and with two
// windows, the mean of the two. A head that weighs its prefix evenly reads what
// uniformBack says.
func TestReach(t *testing.T) {
	a := tensor.FromSlice([]float32{
		1, 0, 0, 0,
		1, 0, 0, 0,
		0.5, 0, 0.5, 0,
		0, 0, 0.25, 0.75,
	}, 4, 4)
	last := tensor.FromSlice([]float32{
		1, 0, 0, 0,
		1, 0, 0, 0,
		0, 0, 1, 0,
		0, 0, 0, 1,
	}, 4, 4)
	tests := []struct {
		as         []*tensor.Tensor
		back, self float64
	}{
		{[]*tensor.Tensor{a}, (1 + 0.25) / 2, (0.5 + 0.75) / 2},
		{[]*tensor.Tensor{a, last}, (1 + 0.25) / 4, (0.5 + 0.75 + 2) / 4},
	}
	for _, tt := range tests {
		if back, self := reach(tt.as); back != tt.back || self != tt.self {
			t.Errorf("reach of %d windows = %v, %v, want %v, %v", len(tt.as), back, self, tt.back, tt.self)
		}
	}

	const size = 6
	even := tensor.New(size, size)
	for i := range size {
		for j := range i + 1 {
			even.Set(1/float32(i+1), i, j)
		}
	}
	if back, _ := reach([]*tensor.Tensor{even}); !(math.Abs(back-uniformBack(size)) <= 1e-6) {
		t.Errorf("reach of an even head = %v, uniformBack %v", back, uniformBack(size))
	}
}

// TestTop: the largest first, ties in the order of their columns, no column past the
// row, and fewer than k where the row sees fewer.
func TestTop(t *testing.T) {
	a := tensor.FromSlice([]float32{
		1, 0.9, 0.9,
		0.2, 0.8, 0.9,
		0.3, 0.3, 0.4,
	}, 3, 3)
	tests := []struct {
		i, k int
		want []int
	}{{2, 2, []int{2, 0}}, {2, 3, []int{2, 0, 1}}, {1, 3, []int{1, 0}}, {0, 1, []int{0}}}
	for _, tt := range tests {
		if got := top(a, tt.i, tt.k); !slices.Equal(got, tt.want) {
			t.Errorf("top(row %d, %d) = %v, want %v", tt.i, tt.k, got, tt.want)
		}
	}
}
