package symmetry

import (
	"bytes"
	"encoding/csv"
	"errors"
	"math"
	"slices"
	"strconv"
	"strings"
	"testing"

	"tolk/internal/gpt"
	"tolk/internal/gpu"
	"tolk/internal/metal"
	"tolk/internal/nn"
	"tolk/internal/optim"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
	"tolk/internal/trainer"
)

// The tests of Watch, D5 of tasks/12c-symmetry.md: a run under it has the
// bits of a run under its Adam alone, and what it writes is what it says.

// watchSteps is the length of the tests' runs.
const watchSteps = 12

// watchRun trains m by trainer.Run for watchSteps steps of AdamW (λ = 0.1,
// β₂ = 0.95, a warmup and a cosine, clipped at 1) on a random text of c's
// vocabulary, its passes those of passes (m itself, or the GPU's over m's
// memory), and returns the log and the weights after it. With watch it wraps
// the AdamW in a Watch whose CSV it returns too.
func watchRun(t *testing.T, c gpt.Config, m *gpt.Model, passes trainer.Model, watch bool) ([]trainer.Point, [][]float32, []byte) {
	t.Helper()
	text := testutil.RandomText(tensor.NewRNG(2), 40*c.T, c.V)
	train := gpt.Windows(testutil.SpanRanges(1, len(text)), c.T)
	val := train.List()[:6]
	tc := trainer.Config{Batch: 4, Accum: 2, Steps: watchSteps, Every: 4, LR: optim.WarmupCosine(1e-2, 1e-3, 3, watchSteps), Clip: 1, Seed: 3}
	adam := optim.NewAdamW(m.Params(), optim.AdamBeta1, 0.95, 0.1)
	var opt optim.Optimizer = adam
	var buf bytes.Buffer
	var w *Watch
	if watch {
		w = NewWatch(adam, m, &buf)
		opt = w
	}
	log := trainer.Run(passes, text, train, val, opt, tc)
	if w != nil && w.Err() != nil {
		t.Fatal(w.Err())
	}
	return log, weightsCopy(m), buf.Bytes()
}

// logCSV returns log as trainer.WriteCSV writes it, every number in the
// shortest form that reads back as the same float64: two logs of the same
// bits, NaN at the first point included, write the same text.
func logCSV(log []trainer.Point) string {
	var b strings.Builder
	trainer.WriteCSV(&b, log) // a Builder never fails
	return b.String()
}

// TestWatchSameBits (D5): a run of the small GPT under Watch has the log and
// the weights of the run under its AdamW alone, to the bit, in two layouts
// (tied with the table of positions, untied with RoPE), on the CPU and on
// the GPU, whose passes read and write the CPU model's memory (skipped
// without Metal). The logs are compared as logCSV writes them, since the
// first point's NaNs are not equal to themselves. Watch's CSV holds what
// checkWatchCSV checks.
func TestWatchSameBits(t *testing.T) {
	ctx, err := gpu.New()
	if errors.Is(err, metal.ErrUnsupported) {
		t.Log(err, ": the GPU's runs are skipped")
		ctx = nil
	} else if err != nil {
		t.Fatal(err)
	}
	for _, c := range []gpt.Config{models[0], models[3]} {
		for _, device := range []string{"CPU", "GPU"} {
			if device == "GPU" && ctx == nil {
				continue
			}
			var logs [][]trainer.Point
			var weights [][][]float32
			var file []byte
			for _, watch := range []bool{false, true} {
				m := newModel(c, 1)
				var passes trainer.Model = m
				if device == "GPU" {
					g, err := gpu.NewModel(ctx, m)
					if err != nil {
						t.Fatal(err)
					}
					defer g.Release()
					passes = g
				}
				log, ws, csv := watchRun(t, c, m, passes, watch)
				logs, weights, file = append(logs, log), append(weights, ws), csv
			}
			if a, b := logCSV(logs[0]), logCSV(logs[1]); a != b {
				t.Errorf("%+v on the %s: the log under Watch differs from AdamW's:\n%s\n%s", c, device, b, a)
			}
			for k := range weights[0] {
				if !slices.Equal(weights[0][k], weights[1][k]) {
					t.Errorf("%+v on the %s: parameter %d differs under Watch", c, device, k)
				}
			}
			checkWatchCSV(t, c, file)
			t.Logf("%+v on the %s: %d points to the bit, val %.6f at step %d", c, device, len(logs[0]), logs[0][len(logs[0])-1].Val, watchSteps)
		}
	}
}

// checkWatchCSV holds a Watch's CSV of watchSteps steps of the small GPT c:
// the header's columns, one row per step numbered from 0, a rate in (0,
// 10⁻²], cosines in [−1, 1], angles in [0, π], and on every pair at every
// step the identity of derivation 2, res ≤ floor, the residual of the sums
// within their Floors.
func checkWatchCSV(t *testing.T, c gpt.Config, file []byte) {
	t.Helper()
	rows, err := csv.NewReader(bytes.NewReader(file)).ReadAll()
	if err != nil {
		t.Fatal(err)
	}
	m := newModel(c, 1)
	names, _ := Matrices(m)
	pairs := 2 * c.L * c.Heads
	if want := 2 + 4*len(names) + 6*pairs; len(rows) != watchSteps+1 || len(rows[0]) != want {
		t.Fatalf("%+v: %d rows of %d columns, want %d of %d", c, len(rows), len(rows[0]), watchSteps+1, want)
	}
	h := rows[0]
	if h[0] != "step" || h[1] != "lr" || h[2] != "C.norm" || h[5] != "C.angle" || h[len(h)-6] != "scores.1.3.dD" || h[len(h)-1] != "scores.1.3.floor" {
		t.Errorf("%+v: the header %v", c, h)
	}
	var worst float64
	for s, row := range rows[1:] {
		v := make([]float64, len(row))
		for i, x := range row {
			if v[i], err = strconv.ParseFloat(x, 64); err != nil {
				t.Fatalf("row %d: %v", s, err)
			}
		}
		if v[0] != float64(s) || !(v[1] > 0 && v[1] <= 1e-2) {
			t.Errorf("%+v: row %d is step %v at the rate %v", c, s, v[0], v[1])
		}
		for j := range names {
			cos, angle := v[2+4*j+2], v[2+4*j+3]
			if !(cos >= -1 && cos <= 1) || !(angle >= 0 && angle <= math.Pi) {
				t.Errorf("%+v, step %d, %s: cos %v and angle %v", c, s, names[j], cos, angle)
			}
		}
		for p := range pairs {
			at := 2 + 4*len(names) + 6*p
			res, floor := v[at+4], v[at+5]
			worst = max(worst, res/floor)
			if !(res <= floor) {
				t.Errorf("%+v, step %d, %s: res %.3g, want ≤ floor %.3g", c, s, strings.TrimSuffix(h[at], ".dD"), res, floor)
			}
		}
	}
	t.Logf("%+v: the identity's residual at most %.3f of Σ Floor", c, worst)
}

// TestWatchMeasures: one step of AdamW under Watch from the small GPT, its
// numbers against the weights before and after it. For every matrix, ‖w‖ is
// that of the weights before, ‖u‖ and cos(w, u) those of Moments'
// direction, and the angle that between the weights before and after,
// atan2(‖w ∧ w'‖, w·w'), within the rounding of the stored w': its
// tangent moves by at most u₃₂·‖w'‖/‖w‖ relative to the turn, so the
// tolerance is 4·u₃₂·‖w‖/(η‖u‖) of the angle, plus 10⁻¹². Start's D_0 is the
// balance before; Sums' parts add to D after − D_0 within Σ Floor.
func TestWatchMeasures(t *testing.T) {
	c := models[0]
	m := newModel(c, 1)
	ids := randomIDs(4*c.T, c.V, 6)
	m.ZeroGrad()
	m.LossGrad(ids, []int{c.T, 3 * c.T})
	adam := optim.NewAdamW(m.Params(), optim.AdamBeta1, 0.95, 0.1)
	var buf bytes.Buffer
	w := NewWatch(adam, m, &buf)
	if w.Start() != nil || w.Sums() != nil {
		t.Errorf("Start and Sums before a step: %v and %v, want nil", w.Start(), w.Sums())
	}
	names, mats := Matrices(m)
	befores := make([][]float32, len(mats))
	for i, p := range mats {
		befores[i] = slices.Clone(p.W.Data)
	}
	pairs := flatten(Heads(m))
	const lr = 3e-3
	w.Step(lr)
	rows, err := csv.NewReader(bytes.NewReader(buf.Bytes())).ReadAll()
	if err != nil || len(rows) != 2 {
		t.Fatalf("%d rows, %v", len(rows), err)
	}
	eta := float64(float32(lr))
	for i, p := range mats {
		got := make([]float64, 4)
		for j := range got {
			got[j], _ = strconv.ParseFloat(rows[1][2+4*i+j], 64)
		}
		before, after := float64s(befores[i]), float64s(p.W.Data)
		u := w.dir[w.index[p]]
		nw, nu := norm(before), norm(u)
		if got[0] != nw || got[1] != nu || !(math.Abs(got[2]-dot(before, u)/(nw*nu)) <= 1e-15) {
			t.Errorf("%s: ‖w‖ %v, ‖u‖ %v, cos %v; want %v, %v and %v", names[i], got[0], got[1], got[2], nw, nu, dot(before, u)/(nw*nu))
		}
		ww, wa, aa := dot(before, before), dot(before, after), dot(after, after)
		turn := math.Atan2(math.Sqrt(max(0, ww*aa-wa*wa)), wa)
		if tol := 4*u32*nw/(eta*nu)*got[3] + 1e-12; !(math.Abs(got[3]-turn) <= tol) {
			t.Errorf("%s: angle %.6g, the weights turned by %.6g, want within %.3g", names[i], got[3], turn, tol)
		}
	}
	after := flatten(Heads(m))
	for i, p := range pairs {
		d0 := p.Balance()
		if !slices.Equal(w.Start()[i], d0) {
			t.Errorf("pair %d: Start is not the balance before the step", i)
		}
		s := w.Sums()[i]
		if res := norm(minus(minus(after[i].Balance(), d0), s.Sum())); !(res <= s.Floor) {
			t.Errorf("pair %d: ‖D' − D_0 − Σ parts‖ = %.3g, want ≤ %.3g", i, res, s.Floor)
		}
	}
}

// TestWatchState: Watch's state is its Adam's, both ways, so a checkpoint
// resumes a run under either.
func TestWatchState(t *testing.T) {
	c := models[0]
	m := newModel(c, 1)
	m.ZeroGrad()
	m.LossGrad(randomIDs(4*c.T, c.V, 6), []int{c.T, 3 * c.T})
	adam := optim.NewAdamW(m.Params(), optim.AdamBeta1, 0.95, 0.1)
	w := NewWatch(adam, m, nil)
	w.Step(1e-3)
	a, _ := adam.MarshalBinary()
	b, _ := w.MarshalBinary()
	if !bytes.Equal(a, b) {
		t.Error("Watch's state differs from its Adam's")
	}
	other := optim.NewAdamW(m.Params(), optim.AdamBeta1, 0.95, 0.1)
	if err := NewWatch(other, m, nil).UnmarshalBinary(a); err != nil {
		t.Fatal(err)
	}
	if b, _ := other.MarshalBinary(); !bytes.Equal(a, b) || other.Steps() != 1 {
		t.Errorf("UnmarshalBinary of Watch did not set its Adam's state: %d steps", other.Steps())
	}
}

// TestWatchWriteError: a Watch whose writer fails keeps the first error,
// stops writing, and still takes the Adam's steps: its weights are those of
// the Adam alone after the same two steps.
func TestWatchWriteError(t *testing.T) {
	c := models[0]
	var ws [][][]float32
	for _, watch := range []bool{false, true} {
		m := newModel(c, 1)
		m.ZeroGrad()
		m.LossGrad(randomIDs(4*c.T, c.V, 6), []int{c.T, 3 * c.T})
		adam := optim.NewAdamW(m.Params(), optim.AdamBeta1, 0.95, 0.1)
		var opt optim.Optimizer = adam
		fail := &testutil.FailAfter{N: 1} // the header, then the first row fails
		if watch {
			opt = NewWatch(adam, m, fail)
		}
		opt.Step(1e-3)
		opt.Step(1e-3)
		if w, ok := opt.(*Watch); ok && (!errors.Is(w.Err(), testutil.ErrWrite) || fail.Calls != 2) {
			t.Errorf("Err %v after %d writes, want testutil.ErrWrite after 2", w.Err(), fail.Calls)
		}
		ws = append(ws, weightsCopy(m))
	}
	for k := range ws[0] {
		if !slices.Equal(ws[0][k], ws[1][k]) {
			t.Errorf("parameter %d differs under a Watch that cannot write", k)
		}
	}
}

// TestWatchPanics: NewWatch refuses a model without heads of its own (GQA,
// LoRA) and an Adam that does not train every matrix and every Proj's bias.
func TestWatchPanics(t *testing.T) {
	gqa := config(false, "", 0)
	gqa.KVHeads = 2
	m := newModel(models[0], 1)
	for _, tt := range []struct {
		name   string
		m      *gpt.Model
		params func(*gpt.Model) []*nn.Param
	}{
		{"GQA", newModel(gqa, 1), (*gpt.Model).Params},
		{"LoRA", newModel(config(false, "", 4), 1), (*gpt.Model).Params},
		{"no C", m, func(m *gpt.Model) []*nn.Param { return m.Params()[1:] }},
		{"no Proj's bias", m, func(m *gpt.Model) []*nn.Param {
			return slices.DeleteFunc(slices.Clone(m.Params()), func(p *nn.Param) bool { return p == m.Blocks[1].Attn.Proj.B })
		}},
	} {
		testutil.MustPanicWith(t, tt.name, "symmetry: ", func() {
			NewWatch(optim.NewAdamW(tt.params(tt.m), optim.AdamBeta1, 0.95, 0.1), tt.m, nil)
		})
	}
}
