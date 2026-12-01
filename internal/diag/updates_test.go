package diag

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"

	"tolk/internal/nn"
	"tolk/internal/optim"
	"tolk/internal/plot"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// param returns a Param of the shape with W drawn from N(0, w²) and Grad from
// N(0, g²), with rng.
func param(rng *tensor.RNG, w, g float32, shape ...int) *nn.Param {
	p := nn.NewParam(tensor.Randn(rng, shape...).Scale(w))
	copy(p.Grad.Data, tensor.Randn(rng, shape...).Scale(g).Data)
	return p
}

// std64 returns the standard deviation of xs, computed here apart from the
// package's: the mean of the squares less the square of the mean, in float64.
func std64(xs []float32) float64 {
	var s, s2 float64
	for _, x := range xs {
		s, s2 = s+float64(x), s2+float64(x)*float64(x)
	}
	n := float64(len(xs))
	return math.Sqrt(s2/n - (s/n)*(s/n))
}

// TestUpdatesWithSGD (derivation 13): under SGD without L2, ΔW = −η·g, so the
// recorded log₁₀ r is log₁₀(η·std(g)/std(W)) for the W and g before the step,
// to 10⁻⁴: ΔW is a difference of float32 weights, rounded. Over 7 steps of
// different rates and gradients, every 3 records the steps 0, 3 and 6, of
// the two matrices given and not of the bias that SGD also updates.
func TestUpdatesWithSGD(t *testing.T) {
	rng := tensor.NewRNG(1)
	a, b, bias := param(rng, 0.1, 0.01, 32, 16), param(rng, 1, 0.3, 16, 4), param(rng, 0.1, 0.01, 16)
	u := NewUpdates(optim.NewSGD([]*nn.Param{a, bias, b}, 0, 0), []string{"A", "B"}, []*nn.Param{a, b}, 3)
	var want [2][]float64
	for s := range 7 {
		lr := float32(0.05 * float64(s+1))
		if s%3 == 0 {
			for k, p := range []*nn.Param{a, b} {
				want[k] = append(want[k], math.Log10(float64(lr)*std64(p.Grad.Data)/std64(p.W.Data)))
			}
		}
		u.Step(lr)
		for _, p := range []*nn.Param{a, b, bias} {
			copy(p.Grad.Data, tensor.Randn(rng, p.Grad.Shape...).Scale(0.01).Data)
		}
	}
	if !slices.Equal(u.Steps, []int{0, 3, 6}) {
		t.Errorf("steps %v recorded, want [0 3 6]", u.Steps)
	}
	if len(u.Ratios) != 2 {
		t.Fatalf("%d series of ratios, want 2", len(u.Ratios))
	}
	for k, name := range u.Names {
		for i, got := range u.Ratios[k] {
			if !(math.Abs(got-want[k][i]) <= 1e-4) {
				t.Errorf("%s at step %d: log₁₀ r = %v, want log₁₀(η·std(g)/std(W)) = %v", name, u.Steps[i], got, want[k][i])
			}
		}
		t.Logf("%s: log₁₀ r %v, by hand %v", name, u.Ratios[k], want[k])
	}
}

// TestUpdatesLeaveTheStep: two copies of the same parameters, one updated by
// SGD with L2 and the other by the same SGD wrapped in Updates, recording at
// every step or every other, are equal to the bit after 5 steps; neither
// wrapper changed a gradient.
func TestUpdatesLeaveTheStep(t *testing.T) {
	for _, every := range []int{1, 2} {
		bare, wrapped := params(1), params(1)
		var opt optim.Optimizer = optim.NewSGD(bare, 0, 0.1)
		var through optim.Optimizer = NewUpdates(optim.NewSGD(wrapped, 0, 0.1), []string{"W"}, wrapped[:1], every)
		for s := range 5 {
			opt.Step(0.3)
			through.Step(0.3)
			for i, p := range bare {
				if !testutil.SameBits(p.W.Data, wrapped[i].W.Data) || !testutil.SameBits(p.Grad.Data, wrapped[i].Grad.Data) {
					t.Fatalf("every %d, step %d: parameter %d differs from the bare optimizer's", every, s, i)
				}
			}
		}
	}
}

// params returns a 6×5 matrix and a vector of 5, from seed.
func params(seed uint64) []*nn.Param {
	rng := tensor.NewRNG(seed)
	return []*nn.Param{param(rng, 0.5, 0.2, 6, 5), param(rng, 0.5, 0.2, 5)}
}

// TestUpdatesNotFinite: W before the step is 0 and the step moves it, so r is
// +Inf (W_out at the start, D3); W is not 0 and the step does not move it,
// so log₁₀ r is −Inf; W is 0 and stays 0, so r = 0/0 is NaN.
func TestUpdatesNotFinite(t *testing.T) {
	rng := tensor.NewRNG(2)
	out, still, zero := param(rng, 0, 1, 3, 2), param(rng, 1, 0, 3, 2), param(rng, 0, 0, 3, 2)
	ps := []*nn.Param{out, still, zero}
	u := NewUpdates(optim.NewSGD(ps, 0, 0), []string{"out", "still", "zero"}, ps, 1)
	u.Step(0.1)
	want := []float64{math.Inf(1), math.Inf(-1), math.NaN()}
	for k, w := range want {
		if got := u.Ratios[k][0]; !testutil.Same(got, w) {
			t.Errorf("%s: log₁₀ r = %v, want %v", u.Names[k], got, w)
		}
	}
}

// TestUpdatesWriteCSV: the header step and the names, then a row per
// recorded step, which plot.ReadCSV (and so cmd/plot) reads back exactly,
// ±Inf and NaN included. No step gives the header alone. A failed write is
// the error.
func TestUpdatesWriteCSV(t *testing.T) {
	u := &Updates{
		Names:  []string{"C", "W₁"},
		Steps:  []int{0, 100, 200},
		Ratios: [][]float64{{-2.0123456789012345, math.Inf(-1), -3}, {math.Inf(1), math.NaN(), -2.5}},
	}
	var b strings.Builder
	if err := u.WriteCSV(&b); err != nil {
		t.Fatal(err)
	}
	header, cols, err := plot.ReadCSV(strings.NewReader(b.String()))
	if err != nil {
		t.Fatal(err)
	}
	if want := []string{"step", "C", "W₁"}; !slices.Equal(header, want) {
		t.Errorf("header %v, want %v", header, want)
	}
	if !slices.Equal(cols[0], []float64{0, 100, 200}) {
		t.Errorf("steps %v read back, want [0 100 200]:\n%s", cols[0], b.String())
	}
	for k, r := range u.Ratios {
		if !slices.EqualFunc(cols[k+1], r, testutil.Same) {
			t.Errorf("%s: %v read back, want %v:\n%s", u.Names[k], cols[k+1], r, b.String())
		}
	}

	var empty strings.Builder
	if err := (&Updates{Names: []string{"C"}, Ratios: [][]float64{nil}}).WriteCSV(&empty); err != nil || empty.String() != "step,C\n" {
		t.Errorf("WriteCSV of no step = %q, %v; want the header alone", empty.String(), err)
	}
	if err := u.WriteCSV(failingWriter{}); !errors.Is(err, errBoom) {
		t.Errorf("WriteCSV = %v, want the write error", err)
	}
}

var errBoom = errors.New("boom")

type failingWriter struct{}

func (failingWriter) Write([]byte) (int, error) { return 0, errBoom }

// TestTenths: ratios recorded at steps 0, 10, …, 90 of a run of 100 steps,
// one per tenth, are their own means; of a run of 200 steps, two per tenth until
// step 100, and none after. +Inf, −Inf and NaN are left out, so at 100 steps
// each leaves its tenth with no mean. A step outside the run panics with Tenths'
// own message: the last at 90 of 90 steps or of none, and one below 0.
func TestTenths(t *testing.T) {
	u := &Updates{Names: []string{"W"}, Ratios: [][]float64{nil}}
	for s := 0; s < 100; s += 10 {
		u.Steps = append(u.Steps, s)
		u.Ratios[0] = append(u.Ratios[0], float64(-s))
	}
	nan := math.NaN()
	u.Ratios[0][0], u.Ratios[0][3], u.Ratios[0][7] = math.Inf(1), math.Inf(-1), nan
	tests := []struct {
		steps int
		want  []float64
	}{
		{100, []float64{nan, -10, -20, nan, -40, -50, -60, nan, -80, -90}},
		{200, []float64{-10, -20, -45, -60, -85, nan, nan, nan, nan, nan}},
	}
	for _, tt := range tests {
		if got := u.Tenths(tt.steps)[0]; !slices.EqualFunc(got, tt.want, testutil.Same) {
			t.Errorf("Tenths of %d steps = %v, want %v", tt.steps, got, tt.want)
		}
	}
	below := &Updates{Names: []string{"W"}, Steps: []int{-1}, Ratios: [][]float64{{0}}}
	for _, tt := range []struct {
		u     *Updates
		steps int
	}{{u, 90}, {u, 0}, {below, 10}} {
		func() {
			defer func() {
				if r := recover(); !strings.HasPrefix(fmt.Sprint(r), "diag: Tenths") {
					t.Errorf("Tenths of %d steps with steps %d to %d recorded: panic %v, want Tenths' own",
						tt.steps, tt.u.Steps[0], tt.u.Steps[len(tt.u.Steps)-1], r)
				}
			}()
			tt.u.Tenths(tt.steps)
		}()
	}
}

// TestNewUpdatesPanics: no optimizer, a name too few or too many, and every
// below 1.
func TestNewUpdatesPanics(t *testing.T) {
	ps := params(3)
	sgd := optim.NewSGD(ps, 0, 0)
	testutil.MustPanic(t, "a nil optimizer", func() { NewUpdates(nil, []string{"W", "b"}, ps, 1) })
	testutil.MustPanic(t, "a name too few", func() { NewUpdates(sgd, []string{"W"}, ps, 1) })
	testutil.MustPanic(t, "a name too many", func() { NewUpdates(sgd, []string{"W", "b", "c"}, ps, 1) })
	testutil.MustPanic(t, "every 0", func() { NewUpdates(sgd, []string{"W", "b"}, ps, 0) })
	testutil.MustPanic(t, "every −1", func() { NewUpdates(sgd, []string{"W", "b"}, ps, -1) })
	empty := nn.NewParam(tensor.New(0, 4))
	testutil.MustPanicWith(t, "an empty matrix", "diag: NewUpdates: matrix e is empty", func() { NewUpdates(sgd, []string{"W", "e"}, []*nn.Param{ps[0], empty}, 1) })
}

// TestUpdatesOneCopy: recording keeps one copy of the matrices, made at the
// first recorded step and reused: a later recorded step allocates under a
// tenth of a copy's bytes (the appends to Steps and Ratios), where a copy of
// its own would cost the 256 kB of the matrix.
func TestUpdatesOneCopy(t *testing.T) {
	a := param(tensor.NewRNG(1), 0.1, 0.01, 256, 256)
	u := NewUpdates(optim.NewSGD([]*nn.Param{a}, 0, 0), []string{"A"}, []*nn.Param{a}, 1)
	u.Step(0.01)
	_, bytes := testutil.Allocated(10, func() { u.Step(0.01) })
	if size := float64(4 * len(a.W.Data)); !(bytes < size/10) {
		t.Errorf("a recorded step allocates %.0f bytes, want under a tenth of the copy's %.0f", bytes, size)
	}
}
