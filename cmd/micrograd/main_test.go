package main

import (
	"errors"
	"fmt"
	"io"
	"slices"
	"strings"
	"testing"

	"llm/internal/micrograd"
	"llm/internal/tensor"
)

// TestParseWidths checks the -hidden values: positive integers separated by
// commas, spaces allowed around them, and "" or only spaces for no hidden
// layer.
func TestParseWidths(t *testing.T) {
	tests := []struct {
		s    string
		want []int
		err  bool
	}{
		{"16,16", []int{16, 16}, false},
		{" 4 , 8 ", []int{4, 8}, false},
		{"3", []int{3}, false},
		{"", nil, false},
		{"  ", nil, false},
		{"4,0", nil, true},
		{"-1", nil, true},
		{"4,,4", nil, true},
		{"x", nil, true},
	}
	for _, tt := range tests {
		got, err := parseWidths(tt.s)
		if !slices.Equal(got, tt.want) || (err != nil) != tt.err {
			t.Errorf("parseWidths(%q) = %v, %v; want %v, error %v", tt.s, got, err, tt.want, tt.err)
		}
	}
}

// TestBoundary checks the drawing for the score s = x − 1.25·y + 1.0625 on
// five points, with every number exact in float64. The box [0, 5]×[0, 2.5],
// widened by a tenth, is [−0.5, 5.5]×[−0.25, 2.75]; 12 columns of width 0.5
// and 12·3/6/2 = 3 rows of height 1 put the cell centres at
// x = −0.25 + 0.5k and y = 2.25, 1.25, 0.25, where s = 0.5k − 2, 0.5k − 0.75
// and 0.5k + 0.5. So the rows have 5, 2 and no '.', the centre with s = 0
// (row 0, k = 4) must be '.', and the one with s = 0.25 (row 1, k = 2) ' ',
// which a grid shifted by half a cell would get wrong. (0, 0) with label −1
// has s > 0 and (2.0625, 2.5) with label +1 has s = 0 exactly: both are
// wrong, so drawn in upper case.
func TestBoundary(t *testing.T) {
	m := &micrograd.MLP{Layers: []*micrograd.Layer{{Neurons: []*micrograd.Neuron{
		{W: micrograd.Leaves([]float64{1, -1.25}), B: micrograd.New(1.0625)}, // Linear
	}}}}
	xs := [][]float64{{0, 0}, {5, 0}, {0, 2.5}, {5, 2.5}, {2.0625, 2.5}}
	ys := []float64{-1, 1, -1, 1, 1}
	scores := make([]*micrograd.Value, len(xs))
	for i, x := range xs {
		scores[i] = m.Forward(micrograd.Leaves(x))[0]
	}
	want := ".o...X     x\n" +
		"..          \n" +
		" O         x\n"
	if got := boundary(m, xs, ys, scores, 12); got != want {
		t.Errorf("got\n%s\nwant\n%s", got, want)
	}
}

// failWriter is an io.Writer whose first ok writes succeed and every later
// one fails with errWrite. It counts the writes.
type failWriter struct{ ok, writes int }

func (f *failWriter) Write(p []byte) (int, error) {
	f.writes++
	if f.writes > f.ok {
		return 0, errWrite
	}
	return len(p), nil
}

var errWrite = errors.New("write failed")

// stats returns the end of run's progress line for m on (xs, ys): the loss
// and the accuracy, computed here independently of run.
func stats(m *micrograd.MLP, xs [][]float64, ys []float64, loss func([]*micrograd.Value, []float64) *micrograd.Value) string {
	scores := make([]*micrograd.Value, len(xs))
	for i, x := range xs {
		scores[i] = m.Forward(micrograd.Leaves(x))[0]
	}
	return fmt.Sprintf("loss %.4f  accuracy %5.1f%%", loss(scores, ys).Data, 100*micrograd.Accuracy(scores, ys))
}

// TestRun runs the program in its two tasks. The header and the progress
// line of step 0 must describe the MLP, data and loss that run documents,
// built here: XOR with the MSE; the moons, drawn from the seed before the
// weights, with the hinge loss. A 2-4-1 tanh MLP trained on XOR for 300 steps
// must print 11 progress lines, one every 30 steps, end at 100% accuracy,
// and draw all four points in lower case, two of each class. Invalid flag
// values must give an error, and so must a failed write, of the header, a
// progress line or the drawing, after which run must not write again.
func TestRun(t *testing.T) {
	xor := config{task: "xor", hidden: "4", act: "tanh", lr: 0.1, steps: 300, seed: 1}
	var b strings.Builder
	if err := run(&b, xor); err != nil {
		t.Fatal(err)
	}
	progress, drawing, _ := strings.Cut(b.String(), "\n\n")
	lines := strings.Split(progress, "\n")
	xs, ys := micrograd.XOR()
	m := micrograd.NewMLP(tensor.NewRNG(1), 2, []int{4, 1}, micrograd.Tanh)
	if lines[0] != "xor: 4 points; MLP 2-4-1, tanh hidden units, 17 parameters; lr 0.1" ||
		lines[1] != "step   0  "+stats(m, xs, ys, micrograd.MSE) || len(lines) != 12 ||
		lines[11] != "step 300  loss 0.0000  accuracy 100.0%" {
		t.Errorf("XOR progress\n%s\nwant the header, the MSE at step 0 and 11 lines up to 100%% at step 300", progress)
	}
	for _, mark := range []string{"o", "x", "O", "X"} {
		want := 2
		if mark == "O" || mark == "X" {
			want = 0
		}
		if got := strings.Count(drawing, mark); got != want {
			t.Errorf("%d marks %q in the drawing, want %d:\n%s", got, mark, want, drawing)
		}
	}

	moons := config{task: "moons", hidden: "16,16", act: "relu", lr: 0.3, steps: 0, seed: 1}
	b.Reset()
	if err := run(&b, moons); err != nil {
		t.Fatal(err)
	}
	r := tensor.NewRNG(1)
	xs, ys = micrograd.Moons(r, 100, 0.1)
	m = micrograd.NewMLP(r, 2, []int{16, 16, 1}, micrograd.ReLU)
	want := "moons: 100 points; MLP 2-16-16-1, relu hidden units, 337 parameters; lr 0.3\n" +
		"step 0  " + stats(m, xs, ys, micrograd.Hinge) + "\n\n"
	if got := b.String(); !strings.HasPrefix(got, want) {
		t.Errorf("moons output starts\n%s\nwant\n%s", got[:len(want)], want)
	}

	tests := []struct {
		name   string
		change func(*config)
	}{
		{"task spiral", func(c *config) { c.task = "spiral" }},
		{"act sigmoid", func(c *config) { c.act = "sigmoid" }},
		{"hidden 4,0", func(c *config) { c.hidden = "4,0" }},
		{"steps -1", func(c *config) { c.steps = -1 }},
	}
	for _, tt := range tests {
		cfg := xor
		tt.change(&cfg)
		if err := run(io.Discard, cfg); err == nil {
			t.Errorf("%s: no error", tt.name)
		}
	}

	// With 1 step, run writes the header, the lines for steps 0 and 1, and
	// the drawing.
	xor.steps = 1
	for _, ok := range []int{0, 1, 3} {
		w := &failWriter{ok: ok}
		if err := run(w, xor); !errors.Is(err, errWrite) || w.writes != ok+1 {
			t.Errorf("write %d fails: error %v after %d writes, want %v after %d", ok+1, err, w.writes, errWrite, ok+1)
		}
	}
}
