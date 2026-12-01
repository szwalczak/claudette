package bigram

import (
	"encoding/csv"
	"errors"
	"math"
	"slices"
	"strconv"
	"strings"
	"testing"

	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// everyPairText is 2,000 ids drawn from a fixed 4×4 chain with no zero, so
// that every one of the 16 pairs occurs (the test checks it): the counting
// model then has no zero, and gradient descent can reach it (derivation 8).
func everyPairText(t *testing.T) (ids []int, c *Counts) {
	t.Helper()
	chain := tensor.FromSlice([]float32{
		0.1, 0.2, 0.3, 0.4,
		0.4, 0.3, 0.2, 0.1,
		0.25, 0.25, 0.25, 0.25,
		0.7, 0.1, 0.1, 0.1,
	}, 4, 4)
	ids = walkOf(chain, 1, 0, 1999)
	c = Count(ids, 4)
	if slices.Contains(c.C, 0) {
		t.Fatalf("a pair does not occur: counts %v", c.C)
	}
	return ids, c
}

// rowShares returns Nᵢ/N for every row of c.
func rowShares(c *Counts) []float64 {
	shares := make([]float64, c.V)
	var n float64
	for i := range c.V {
		for _, count := range c.C[i*c.V : (i+1)*c.V] {
			shares[i] += float64(count)
		}
		n += shares[i]
	}
	for i := range shares {
		shares[i] /= n
	}
	return shares
}

// descentBound is derivation 8's guarantee: gradient descent does not raise the
// loss for lr < 4/maxᵢ(Nᵢ/N).
func descentBound(c *Counts) float64 { return 4 / slices.Max(rowShares(c)) }

// rises returns the steps of a log at which the train loss went up by more
// than the rounding of a loss over n pairs: a float64 sum of n terms is off by
// at most n·2⁻⁵³ times the sum, and the loss is at most its first value, ln V.
// Near the minimum W is float32 and cannot stand still: the steps move it by
// an ulp to and fro, and the loss jitters at that level. A NaN loss counts as
// a rise, and so does the step after it.
func rises(log []Point, n int) []int {
	tol := float64(n) * 0x1p-53 * log[0].Train
	var up []int
	for k := 1; k < len(log); k++ {
		if !(log[k].Train-log[k-1].Train <= tol) {
			up = append(up, log[k].Step)
		}
	}
	return up
}

// TestTrainReachesCounting: on a text where every pair occurs, gradient descent
// from W = 0 ends at the counting model (done-when item 2): the same
// probabilities to 10⁻⁴.
func TestTrainReachesCounting(t *testing.T) {
	ids, c := everyPairText(t)
	m := NewModel(4)
	lr := float32(0.9 * descentBound(c))
	log := m.Train(AllPairs(ids), Pairs{}, lr, 300, 300)
	want := c.Probs(0)
	var worst float64
	for i, p := range m.Probs().Data {
		worst = max(worst, math.Abs(float64(p-want.Data[i])))
	}
	t.Logf("lr %.2f, 300 steps: loss %.8f, counting %.8f; largest probability error %.1e",
		lr, log[1].Train, NLL(want, ids), worst)
	if !(worst <= 1e-4) {
		t.Errorf("the probabilities are %v from the counting ones, want ≤ 10⁻⁴", worst)
	}
}

// TestTrainLossDoesNotRise (derivation 8): below 4/maxᵢ(Nᵢ/N) the train loss
// does not rise, up to rounding, in 500 steps; it reaches its float32 floor,
// 10⁻⁸ above the counting loss, in about 40 of them, and jitters there by
// 10⁻¹⁴. The check can fail: at 100 times that rate the loss does rise.
func TestTrainLossDoesNotRise(t *testing.T) {
	ids, c := everyPairText(t)
	p := AllPairs(ids)
	bound := descentBound(c)
	if up := rises(NewModel(4).Train(p, Pairs{}, float32(0.99*bound), 500, 1), len(p.Y)); len(up) > 0 {
		t.Errorf("lr = 0.99 × %.2f: the loss rose at steps %v", bound, up)
	}
	if up := rises(NewModel(4).Train(p, Pairs{}, float32(100*bound), 500, 1), len(p.Y)); len(up) == 0 {
		t.Errorf("lr = 100 × %.2f: the loss never rose; the check is not checking", bound)
	}
	if up := rises([]Point{{0, 1, 0}, {1, math.NaN(), 0}, {2, 0.5, 0}}, 1); !slices.Equal(up, []int{1, 2}) {
		t.Errorf("a NaN loss at step 1 gives rises at %v, want [1 2]", up)
	}
}

// TestTrainStep: one step is W ← W − lr·∂L/∂W, from the gradient at the old W;
// the log has the loss of W before the step and after it; Grad ends at the
// gradient of the final W.
func TestTrainStep(t *testing.T) {
	a := newAbra(t)
	p := AllPairs(a.ids)
	m := randomModel(5, a.tok.Size())
	before := &Model{V: m.V, W: tensor.FromSlice(slices.Clone(m.W.Data), m.V, m.V), Grad: tensor.New(m.V, m.V)}
	loss0 := before.LossGrad(p)
	want := slices.Clone(before.W.Data)
	for i, g := range before.Grad.Data {
		want[i] -= 0.5 * g
	}

	log := m.Train(p, Pairs{}, 0.5, 1, 1)
	if !slices.Equal(m.W.Data, want) {
		t.Errorf("W after one step = %v, want W − 0.5·∂L/∂W = %v", m.W.Data, want)
	}
	if log[0].Train != loss0 {
		t.Errorf("the loss at step 0 is %v, want the loss of the old W, %v", log[0].Train, loss0)
	}
	grad := slices.Clone(m.Grad.Data)
	if loss1 := m.LossGrad(p); log[1].Train != loss1 || !slices.Equal(grad, m.Grad.Data) {
		t.Errorf("after the step: logged loss %v, Grad %v; want the loss %v and gradient %v of the new W",
			log[1].Train, grad, loss1, m.Grad.Data)
	}
}

// TestTrainLog: the steps that get a point, the val loss, and ln V at step 0.
func TestTrainLog(t *testing.T) {
	a := newAbra(t)
	v := a.tok.Size()
	train, val := AllPairs(a.ids[:8]), AllPairs(a.ids[7:])
	tests := []struct {
		steps, every int
		want         []int
	}{
		{0, 1, []int{0}},
		{3, 1, []int{0, 1, 2, 3}},
		{5, 2, []int{0, 2, 4, 5}},
		{4, 2, []int{0, 2, 4}},
		{2, 10, []int{0, 2}},
	}
	for _, tt := range tests {
		m := NewModel(v)
		log := m.Train(train, val, 1, tt.steps, tt.every)
		var steps []int
		for _, p := range log {
			steps = append(steps, p.Step)
		}
		if !slices.Equal(steps, tt.want) {
			t.Errorf("steps %d, every %d: points at %v, want %v", tt.steps, tt.every, steps, tt.want)
		}
		if last := log[len(log)-1]; last.Val != m.Loss(val) {
			t.Errorf("steps %d: logged val %v, want the val loss of the final W, %v", tt.steps, last.Val, m.Loss(val))
		}
		if !(math.Abs(log[0].Train-math.Log(float64(v))) <= 1e-15) {
			t.Errorf("the loss at step 0 is %v, want ln V", log[0].Train)
		}
	}
	if noVal := NewModel(v).Train(train, Pairs{}, 1, 1, 1); !math.IsNaN(noVal[0].Val) || !math.IsNaN(noVal[1].Val) {
		t.Errorf("no val pairs: logged val %v, want NaN", noVal)
	}
	one := AllPairs(a.ids[:2])
	m := NewModel(v)
	if log := m.Train(train, one, 1, 1, 1); log[1].Val != m.Loss(one) {
		t.Errorf("a single val pair: logged val %v, want %v", log[1].Val, m.Loss(one))
	}
}

// TestTrainIsDeterministic: no RNG and sums in a fixed order, so two runs give
// the same bits.
func TestTrainIsDeterministic(t *testing.T) {
	ids, c := everyPairText(t)
	val := Count(ids[1500:], 4).Pairs()
	first := NewModel(4).Train(c.Pairs(), val, 10, 50, 1)
	second := NewModel(4).Train(c.Pairs(), val, 10, 50, 1)
	if !slices.Equal(first, second) {
		t.Errorf("two runs differ:\n%v\n%v", first, second)
	}
}

func TestTrainBadArgumentsPanic(t *testing.T) {
	p := AllPairs([]int{0, 1, 0})
	testutil.MustPanic(t, "Train with steps < 0", func() { NewModel(2).Train(p, Pairs{}, 1, -1, 1) })
	testutil.MustPanic(t, "Train with every = 0", func() { NewModel(2).Train(p, Pairs{}, 1, 1, 0) })
	for _, lr := range []float32{0, -1, float32(math.NaN()), float32(math.Inf(1))} {
		testutil.MustPanic(t, "Train with a bad lr", func() { NewModel(2).Train(p, Pairs{}, lr, 1, 1) })
	}
}

// TestWriteCSV: a header, one row per point, and numbers that read back as the
// same float64, NaN included.
func TestWriteCSV(t *testing.T) {
	log := []Point{{0, math.Log(65), 4.25}, {100, 2.0 / 3, math.NaN()}}
	var b strings.Builder
	if err := WriteCSV(&b, log); err != nil {
		t.Fatal(err)
	}
	records, err := csv.NewReader(strings.NewReader(b.String())).ReadAll()
	if err != nil {
		t.Fatal(err)
	}
	if len(records) != 3 || !slices.Equal(records[0], []string{"step", "train", "val"}) {
		t.Fatalf("CSV:\n%s", b.String())
	}
	for k, p := range log {
		step, _ := strconv.Atoi(records[k+1][0])
		train, _ := strconv.ParseFloat(records[k+1][1], 64)
		val, _ := strconv.ParseFloat(records[k+1][2], 64)
		if step != p.Step || train != p.Train || !(val == p.Val || math.IsNaN(val) && math.IsNaN(p.Val)) {
			t.Errorf("row %d reads back as %v, %v, %v; want %+v", k, step, train, val, p)
		}
	}
	if err := WriteCSV(failingWriter{}, log); !errors.Is(err, errWrite) {
		t.Errorf("WriteCSV to a failing writer = %v, want its error", err)
	}
}

var errWrite = errors.New("write failed")

type failingWriter struct{}

func (failingWriter) Write([]byte) (int, error) { return 0, errWrite }
