package trainer

import (
	"bytes"
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"

	"tolk/internal/mlp"
	"tolk/internal/optim"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// snapshot is a run at a point, kept in memory as a checkpoint keeps it (D12 of
// tasks/08-tinystories.md): the State that Save was given, the weights and the
// optimizer's state.
type snapshot struct {
	state   State
	weights [][]float32
	opt     []byte
}

// TestRunResumes (done-when 4 and derivation 7 of tasks/08-tinystories.md): a run
// resumed from the State of any point that Save was given, with the weights and
// the optimizer's state of that point in a model and an optimizer built afresh,
// returns the log of the run straight through to the bit, and ends with its
// weights. The run is phase 5's deep MLP under AdamW, clipped, in 2
// micro-batches, with a random train sample, which a resumed run draws as the
// first did, before its batches; for 40 steps with a point every 10, and for 35,
// whose last point is not on a multiple of Every; and for 40 by epochs (D8 of
// tasks/12-finetune.md), whose 320 positions over a train of 247 resume
// inside the first epoch at steps 10 and 20, and at step 30 before the
// step that starts the second. Save is called at every point,
// step 0 included, with the log through it and the batches' generator there; a
// resumed run calls it at the points after its own, with the whole log, and
// reports only those.
func TestRunResumes(t *testing.T) {
	cfg := mlp.Config{V: 7, Context: 3, Emb: 4, Hidden: 8, Layers: 2, Act: "gelu", Norm: "layer", Residual: true}
	ids := testutil.RandomText(tensor.NewRNG(7), 300, cfg.V)
	train, val := testutil.SpanRanges(3, 250), testutil.Span(250, 300)
	for _, tt := range []struct {
		steps  int
		epochs bool
	}{{40, false}, {35, false}, {40, true}} {
		steps := tt.steps
		t.Run(fmt.Sprint(steps, " steps, epochs ", tt.epochs), func(t *testing.T) {
			tc := Config{Batch: 8, Accum: 2, Steps: steps, Every: 10, LR: optim.WarmupCosine(3e-3, 3e-4, 5, steps), Clip: 0.5, Seed: 9, Epochs: tt.epochs}
			build := func(seed uint64) (*mlp.Model, *optim.Adam) {
				m := mlp.New(cfg, tensor.NewRNG(seed))
				return m, optim.NewAdamW(m.Params(), optim.AdamBeta1, 0.95, 0.1)
			}
			straight, opt := build(1)
			var snaps []snapshot
			tc.Save = func(st State) error {
				b, _ := opt.MarshalBinary()
				var ws [][]float32
				for _, p := range straight.Params() {
					ws = append(ws, slices.Clone(p.W.Data))
				}
				snaps = append(snaps, snapshot{st, ws, b})
				return nil
			}
			want := Run(straight, ids, train, val, opt, tc)
			wantSteps := []int{0, 10, 20, 30, steps}
			if got := snapSteps(snaps); !slices.Equal(got, wantSteps) {
				t.Fatalf("Save was called at steps %v, want %v", got, wantSteps)
			}
			for k, s := range snaps {
				if !sameLog(s.state.Log, want[:k+1]) {
					t.Errorf("the state at step %d has the log %v, want %v", s.state.Step, s.state.Log, want[:k+1])
				}
			}

			for k, s := range snaps {
				m, opt := build(2) // other weights, which the snapshot's replace
				for i, p := range m.Params() {
					copy(p.W.Data, s.weights[i])
				}
				if err := opt.UnmarshalBinary(s.opt); err != nil {
					t.Fatal(err)
				}
				resumed, reported := tc, []int(nil)
				resumed.From = &s.state
				var saved []snapshot
				resumed.Save = func(st State) error { saved = append(saved, snapshot{state: st}); return nil }
				resumed.Report = func(p Point) { reported = append(reported, p.Step) }
				got := Run(m, ids, train, val, opt, resumed)
				if !sameLog(got, want) || !sameParams(m, straight) {
					t.Errorf("resumed at step %d: the log %v, want %v, and the weights of the run straight through", s.state.Step, got, want)
				}
				if !slices.Equal(reported, wantSteps[k+1:]) || !slices.Equal(snapSteps(saved), wantSteps[k+1:]) {
					t.Errorf("resumed at step %d: reported %v and saved %v, want %v", s.state.Step, reported, snapSteps(saved), wantSteps[k+1:])
				}
				if n := len(saved); n > 0 && !sameLog(saved[n-1].state.Log, want) {
					t.Errorf("resumed at step %d: the last state's log %v, want the whole log", s.state.Step, saved[n-1].state.Log)
				}
			}
		})
	}
}

// snapSteps returns the steps of the states of snaps.
func snapSteps(snaps []snapshot) []int {
	var steps []int
	for _, s := range snaps {
		steps = append(steps, s.state.Step)
	}
	return steps
}

// TestRunSave: Save is called at every point, step 0 and the last included. An
// error of Save stops the run after that point, as a closed Done would: at step
// 0 before any step, at step 20 of 40 after its 20th, where the log ends. A stop
// at a loss that is not finite is logged but not saved, and the point of a Done
// is saved like any other.
func TestRunSave(t *testing.T) {
	cfg := small("tanh")
	ids := testutil.RandomText(tensor.NewRNG(7), 200, cfg.V)
	train, val := testutil.SpanRanges(3, 150), testutil.Span(150, 200)
	errSave := errors.New("disk full")
	// run trains 40 steps with a point every 10, Save failing at step fail and
	// Done closed in the tick of step done (−1: never), on a model that diverges
	// if diverge; it returns the log, the steps saved and the steps ticked.
	run := func(fail, done int, diverge bool) (log []Point, saved []int, ticks int) {
		m := mlp.New(cfg, tensor.NewRNG(8))
		if diverge {
			m.Out.B.W.Data[0] = float32(math.Inf(-1))
		}
		stop := make(chan struct{})
		tc := Config{Batch: 4, Steps: 40, Every: 10, LR: optim.Constant(0.3), Seed: 9, Done: stop}
		tc.Tick = func(k Tick) {
			if ticks++; k.Step == done {
				close(stop)
			}
		}
		tc.Save = func(st State) error {
			saved = append(saved, st.Step)
			if st.Step == fail {
				return errSave
			}
			return nil
		}
		log = Run(m, ids, train, val, optim.NewSGD(m.Params(), 0, 0), tc)
		return log, saved, ticks
	}
	for _, tt := range []struct {
		name       string
		fail, done int
		saved      []int
		end, ticks int
	}{
		{"every point", -1, -1, []int{0, 10, 20, 30, 40}, 40, 40},
		{"Save fails at step 0", 0, -1, []int{0}, 0, 0},
		{"Save fails at step 20", 20, -1, []int{0, 10, 20}, 20, 20},
		{"Done at step 15", -1, 15, []int{0, 10, 15}, 15, 15},
	} {
		log, saved, ticks := run(tt.fail, tt.done, false)
		if end := log[len(log)-1].Step; !slices.Equal(saved, tt.saved) || end != tt.end || ticks != tt.ticks {
			t.Errorf("%s: saved at %v, the log ends at step %d after %d ticks; want %v, %d and %d",
				tt.name, saved, end, ticks, tt.saved, tt.end, tt.ticks)
		}
	}
	log, saved, _ := run(-1, -1, true)
	if last := log[len(log)-1]; !last.Stopped() || len(saved) != len(log)-1 || slices.Contains(saved, last.Step) {
		t.Errorf("a stop at step %d: saved at %v, want every point but the stop's", last.Step, saved)
	} else {
		t.Logf("a stop at step %d: saved at %v", last.Step, saved)
	}
}

// TestStateCheck: a state resumes a run of steps steps only from a step in [0,
// steps], with a log whose last point is at that step and went on, and an RNG
// that tensor.RNG reads. Check says what is wrong, and Run panics with it,
// before anything changes.
func TestStateCheck(t *testing.T) {
	rng, _ := tensor.NewRNG(1).MarshalBinary()
	at := func(step int) []Point { return []Point{{Step: 0, Batch: math.NaN()}, {Step: step, Batch: 2}} }
	good := State{Step: 10, RNG: rng, Log: at(10)}
	if err := good.Check(40); err != nil {
		t.Errorf("Check of a good state: %v", err)
	}
	if err := (State{Step: 40, RNG: rng, Log: at(40)}).Check(40); err != nil {
		t.Errorf("Check of a state at the last step: %v", err)
	}
	cfg := small("tanh")
	ids := testutil.RandomText(tensor.NewRNG(7), 50, cfg.V)
	for _, tt := range []struct {
		name  string
		state State
		want  string
	}{
		{"step −1", State{Step: -1, RNG: rng, Log: at(-1)}, "the state is at step -1, want 0 to 40"},
		{"step 41", State{Step: 41, RNG: rng, Log: at(41)}, "the state is at step 41, want 0 to 40"},
		{"no log", State{Step: 10, RNG: rng}, "the state has no log"},
		{"a log of another step", State{Step: 20, RNG: rng, Log: at(10)}, "the log of the state ends at step 10 (stopped: false), want a point at step 20"},
		{"a stop", State{Step: 10, RNG: rng, Log: []Point{{Step: 10, Batch: math.Inf(1)}}}, "ends at step 10 (stopped: true)"},
		{"no RNG", State{Step: 10, Log: at(10)}, "tensor: RNG: 0 bytes of state"},
	} {
		err := tt.state.Check(40)
		if err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("%s: Check = %v, want an error containing %q", tt.name, err, tt.want)
			continue
		}
		m := mlp.New(cfg, tensor.NewRNG(1))
		start := mlp.New(cfg, tensor.NewRNG(1))
		func() {
			defer func() {
				if r := recover(); fmt.Sprint(r) != "trainer: Run: From: "+err.Error() {
					t.Errorf("%s: Run panics with %v, want Check's error", tt.name, r)
				}
			}()
			Run(m, ids, testutil.SpanRanges(3, 40), testutil.Span(40, 50), optim.NewSGD(m.Params(), 0, 0),
				Config{Batch: 4, Steps: 40, Every: 10, LR: optim.Constant(0.3), From: &tt.state})
		}()
		if !sameParams(m, start) {
			t.Errorf("%s: a Run that panicked changed the model", tt.name)
		}
	}
}

// TestReadCSV: ReadCSV reads what WriteCSV wrote back to the bit, NaN and ±Inf
// included, so writing it again gives the same bytes; an empty log too. Another
// header, a row of another length and a field that is not a number are errors,
// the last naming its line and column.
func TestReadCSV(t *testing.T) {
	nan, inf := math.NaN(), math.Inf(1)
	for _, log := range [][]Point{
		{
			{0, nan, 4.174387269895637, 4.174387269895637, nan, nan, 0},
			{2500, 2.0123456789012345, 1.9876543210987654, 2.000000000000001, 1.0987654321098765, 3.75, 2500},
			{2501, inf, nan, -inf, nan, inf, 1},
		},
		{},
	} {
		var b bytes.Buffer
		if err := WriteCSV(&b, log); err != nil {
			t.Fatal(err)
		}
		got, err := ReadCSV(bytes.NewReader(b.Bytes()))
		if err != nil || !sameLog(got, log) {
			t.Errorf("ReadCSV = %v, %v; want %v", got, err, log)
		}
		var again bytes.Buffer
		if WriteCSV(&again, got); !bytes.Equal(again.Bytes(), b.Bytes()) {
			t.Errorf("written again:\n%s\nwant\n%s", again.String(), b.String())
		}
	}
	const header = "step,batch,train,val,norm,max_norm,clipped\n"
	for _, tt := range []struct{ csv, want string }{
		{"", "does not start with step,batch,train,val,norm,max_norm,clipped"},
		{"step,batch,train,val\n0,1,2,3\n", "does not start with"},
		{header + "0,NaN,1,1,NaN,NaN\n", "wrong number of fields"},
		{header + "0,NaN,1,1,NaN,NaN,0\n10,x,1,1,1,1,0\n", "line 3, column batch"},
		{header + "1.5,NaN,1,1,NaN,NaN,0\n", "line 2, column step"},
		{header + "0,NaN,1,1,NaN,NaN,0.5\n", "line 2, column clipped"},
	} {
		if _, err := ReadCSV(strings.NewReader(tt.csv)); err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("ReadCSV(%q) = %v, want an error containing %q", tt.csv, err, tt.want)
		}
	}
}
