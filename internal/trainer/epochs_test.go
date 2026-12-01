package trainer

import (
	"fmt"
	"slices"
	"testing"

	"tolk/internal/dataset"
	"tolk/internal/optim"
	"tolk/internal/tensor"
)

// The tests of Config.Epochs (D8 and derivation 5 of tasks/12-finetune.md).

// flat returns the positions of every LossGrad of f, in order: q-th, the q-th
// position of the run.
func flat(f *fake) []int { return slices.Concat(f.batches...) }

// TestRunEpochs: with Epochs, the 3·7 positions of 7 steps of 3 over a train
// of 7 positions in two runs are three epochs, each a permutation of train,
// position q being element q mod 7 of epoch ⌊q/7⌋'s permutation; steps 2 and
// 4 span two epochs. The epochs differ, and so does another seed's first.
// Accum's parts are the same positions, and so is a run of 5 steps, which ends
// inside the third epoch.
func TestRunEpochs(t *testing.T) {
	train, val := dataset.NewRanges(dataset.Range{Lo: 100, Hi: 104}, dataset.Range{Lo: 200, Hi: 203}), []int{500}
	c := Config{Batch: 3, Steps: 7, Every: 7, LR: optim.Constant(0.1), Seed: 9, Epochs: true}
	f := newFake()
	Run(f, nil, train, val, f, c)
	got, all := flat(f), train.List()
	if len(got) != 21 {
		t.Fatalf("%d positions, want 21", len(got))
	}
	var epochs [3][]int
	for e := range epochs {
		epochs[e] = got[7*e : 7*(e+1)]
		if s := slices.Sorted(slices.Values(epochs[e])); !slices.Equal(s, all) {
			t.Errorf("epoch %d is %v, want a permutation of %v", e, epochs[e], all)
		}
		order := permutation(tensor.NewRNG(epochSeed(c.Seed, e)), 7, nil)
		for i, p := range epochs[e] {
			if p != train.At(order[i]) {
				t.Errorf("position %d of the run is %d, want element %d of epoch %d's permutation, %d", 7*e+i, p, i, e, train.At(order[i]))
			}
		}
	}
	if slices.Equal(epochs[0], epochs[1]) && slices.Equal(epochs[1], epochs[2]) {
		t.Errorf("the three epochs are all %v", epochs[0])
	}
	other := newFake()
	c2 := c
	c2.Seed = 10
	Run(other, nil, train, val, other, c2)
	if slices.Equal(flat(other)[:7], epochs[0]) {
		t.Errorf("seeds 9 and 10 give the same first epoch %v", epochs[0])
	}

	parts := newFake()
	c3 := c
	c3.Accum = 3
	Run(parts, nil, train, val, parts, c3)
	if !slices.Equal(flat(parts), got) || len(parts.batches) != 21 {
		t.Errorf("in 3 micro-batches the positions are %v in %d parts, want %v in 21", flat(parts), len(parts.batches), got)
	}
	short := newFake()
	c4 := c
	c4.Steps = 5
	Run(short, nil, train, val, short, c4)
	if !slices.Equal(flat(short), got[:15]) {
		t.Errorf("5 steps give %v, want the first 15 positions of 7 steps, %v", flat(short), got[:15])
	}
}

// TestRunEpochsSample: the train sample of a run with Epochs is the one
// without, drawn first from the run's own generator (D8: "drawn as before");
// the epochs' generators are others, so the first epoch does not start with
// the sample, as it would if it shuffled with the run's generator.
func TestRunEpochsSample(t *testing.T) {
	train, val := dataset.NewRanges(dataset.Range{Lo: 0, Hi: 40}), []int{100, 101, 102, 103, 104}
	c := Config{Batch: 5, Steps: 8, Every: 8, LR: optim.Constant(0.1), Seed: 3}
	drawn := newFake()
	Run(drawn, nil, train, val, drawn, c)
	c.Epochs = true
	by := newFake()
	Run(by, nil, train, val, by, c)
	if sample := c.Sample(train, val); !slices.Equal(by.scored[0], sample) || !slices.Equal(drawn.scored[0], sample) {
		t.Errorf("the train samples are %v with Epochs and %v without, want both %v", by.scored[0], drawn.scored[0], sample)
	}
	if first := slices.Sorted(slices.Values(flat(by)[:5])); slices.Equal(first, by.scored[0]) {
		t.Errorf("the first batch of the first epoch is the train sample, %v", first)
	}
	if slices.Equal(flat(by), flat(drawn)) {
		t.Error("the batches with Epochs are those drawn with replacement")
	}
}

// TestRunEpochsResume: with Epochs, a run resumed from the state of each point
// of a run of 7 steps of 3 over 7 positions takes the positions of the run
// straight through from there, in epochs it resumes inside (steps 2, 4 and 6),
// and returns its log; the fake's losses are the means of its positions, so
// the log is too.
func TestRunEpochsResume(t *testing.T) {
	train, val := dataset.NewRanges(dataset.Range{Lo: 10, Hi: 17}), []int{50}
	c := Config{Batch: 3, Steps: 7, Every: 2, LR: optim.Constant(0.1), Seed: 4, Epochs: true}
	var states []State
	c.Save = func(st State) error { states = append(states, st); return nil }
	f := newFake()
	want := Run(f, nil, train, val, f, c)
	if steps := snapSteps(wrap(states)); !slices.Equal(steps, []int{0, 2, 4, 6, 7}) {
		t.Fatalf("Save was called at steps %v, want 0, 2, 4, 6 and 7", steps)
	}
	for _, st := range states {
		g := newFake()
		resumed := c
		resumed.From, resumed.Save = &st, nil
		got := Run(g, nil, train, val, g, resumed)
		if !sameLog(got, want) || !slices.Equal(flat(g), flat(f)[3*st.Step:]) {
			t.Errorf("resumed at step %d: positions %v and the log %v, want %v and %v", st.Step, flat(g), got, flat(f)[3*st.Step:], want)
		}
	}
}

// wrap returns the states as snapshots of no weights, for snapSteps.
func wrap(states []State) []snapshot {
	var snaps []snapshot
	for _, st := range states {
		snaps = append(snaps, snapshot{state: st})
	}
	return snaps
}

// TestPermutation: permutation gives every order of 3 about as often over
// 6,000 seeds, each count within five standard deviations of 1,000 (σ = √(6000
// · 1/6 · 5/6) ≈ 28.9), and a permutation of 0, 1 and 10 numbers in dst's
// memory when it fits.
func TestPermutation(t *testing.T) {
	counts := map[[3]int]int{}
	for s := range uint64(6000) {
		p := permutation(tensor.NewRNG(s), 3, nil)
		counts[[3]int(p)]++
	}
	if len(counts) != 6 {
		t.Errorf("%d orders of 3, want 6: %v", len(counts), counts)
	}
	for order, n := range counts {
		if n < 1000-5*29 || n > 1000+5*29 {
			t.Errorf("the order %v came %d times of 6000, want about 1000", order, n)
		}
	}
	dst := make([]int, 0, 10)
	for _, n := range []int{0, 1, 10} {
		p := permutation(tensor.NewRNG(1), n, dst)
		if s := slices.Sorted(slices.Values(p)); len(p) != n || n > 0 && (s[0] != 0 || s[n-1] != n-1) || n > 0 && &p[0] != &dst[:1][0] {
			t.Errorf("permutation of %d is %v, or in other memory", n, p)
		}
	}
}

// TestEpochSeed: the seeds of epochs 0 to 9 of the batches' seeds 0 to 9 are
// 100 distinct numbers, none of them a batches' seed, which the run's own
// generator takes; splitmix gives SplitMix64's reference outputs, and is one
// to one on a sample.
func TestEpochSeed(t *testing.T) {
	seen := map[uint64]string{}
	for s := range uint64(10) {
		for e := range 10 {
			z := epochSeed(s, e)
			if was, ok := seen[z]; ok {
				t.Errorf("epoch %d of seed %d has the seed of %s", e, s, was)
			}
			seen[z] = fmt.Sprintf("epoch %d of seed %d", e, s)
		}
	}
	for s := range uint64(10) {
		if was, ok := seen[s]; ok {
			t.Errorf("%s has the seed %d, a run's own", was, s)
		}
	}
	// SplitMix64's first outputs from the state 0, as Vigna's splitmix64.c
	// gives them: splitmix(k·γ), each step adding γ to the state.
	for k, want := range []uint64{0xe220a8397b1dcdaf, 0x6e789e6aa1b965f4, 0x06c45d188009454f} {
		if got := splitmix(uint64(k) * 0x9e3779b97f4a7c15); got != want {
			t.Errorf("SplitMix64's output %d is %#016x, want %#016x", k, got, want)
		}
	}
	mixed := map[uint64]bool{}
	for z := range uint64(1 << 16) {
		mixed[splitmix(z)] = true
	}
	if len(mixed) != 1<<16 {
		t.Errorf("splitmix maps 65536 numbers to %d", len(mixed))
	}
}
