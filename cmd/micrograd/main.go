// Command micrograd trains a small MLP built on package micrograd, on XOR or
// on the two moons, by full-batch gradient descent, and draws what it learned.
//
// Usage:
//
//	go run ./cmd/micrograd [flags]
//
// It prints the loss (to 4 significant digits) and the training accuracy at
// the start and after every tenth of the steps, then the decision boundary as
// ASCII art: '.' where the MLP's score is negative or zero (class −1), ' '
// where it is positive (+1), and the training points on top, 'o' for label −1
// and 'x' for +1, in upper case where the MLP gets them wrong. XOR is trained
// on the MSE, the moons (100 points, noise 0.1) on the hinge loss (decision
// D8 in tasks/02-micrograd.md). For example:
//
//	go run ./cmd/micrograd -act tanh
//	go run ./cmd/micrograd -task xor -hidden 4 -act tanh -lr 0.1 -steps 300
//	go run ./cmd/micrograd -hidden ''   # no hidden layer: a linear classifier
package main

import (
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"strconv"
	"strings"

	"tolk/internal/micrograd"
	"tolk/internal/tensor"
)

// config holds the flag values.
type config struct {
	task   string // "xor" or "moons"
	hidden string // hidden layer widths, e.g. "16,16"; "" for none
	act    string // hidden activation: "relu", "tanh" or "linear"
	lr     float64
	steps  int
	seed   uint64 // seeds the moons data, then the initial weights
}

func main() {
	var cfg config
	flag.StringVar(&cfg.task, "task", "moons", "data set: xor or moons")
	flag.StringVar(&cfg.hidden, "hidden", "16,16", "hidden layer widths, comma-separated")
	flag.StringVar(&cfg.act, "act", "relu", "hidden activation: relu, tanh or linear")
	flag.Float64Var(&cfg.lr, "lr", 0.3, "learning rate")
	flag.IntVar(&cfg.steps, "steps", 100, "number of gradient descent steps")
	flag.Uint64Var(&cfg.seed, "seed", 1, "random seed for the data and the initial weights")
	flag.Parse()
	if err := run(os.Stdout, cfg); err != nil {
		fmt.Fprintln(os.Stderr, "micrograd:", err)
		os.Exit(2)
	}
}

// activations maps the -act values to activations.
var activations = map[string]micrograd.Activation{
	"linear": micrograd.Linear,
	"tanh":   micrograd.Tanh,
	"relu":   micrograd.ReLU,
}

// run trains the MLP that cfg describes, writing the progress to w as it
// goes and then the decision boundary. The training loop is written out (D8):
// forward on all points, ZeroGrad, Backward, and θ ← θ − lr·∂L/∂θ for every
// parameter. It returns an error for an invalid cfg, or the first failed
// write, at which it stops.
func run(w io.Writer, cfg config) error {
	widths, err := parseWidths(cfg.hidden)
	if err != nil {
		return err
	}
	act, ok := activations[cfg.act]
	if !ok {
		return fmt.Errorf("unknown activation %q: want relu, tanh or linear", cfg.act)
	}
	if cfg.steps < 0 {
		return fmt.Errorf("negative number of steps %d", cfg.steps)
	}
	r := tensor.NewRNG(cfg.seed)
	var xs [][]float64
	var ys []float64
	var lossOf func(scores []*micrograd.Value, ys []float64) *micrograd.Value
	switch cfg.task {
	case "xor":
		xs, ys = micrograd.XOR()
		lossOf = micrograd.MSE
	case "moons":
		xs, ys = micrograd.Moons(r, 100, 0.1)
		lossOf = micrograd.Hinge
	default:
		return fmt.Errorf("unknown task %q: want xor or moons", cfg.task)
	}
	m := micrograd.NewMLP(r, 2, append(widths, 1), act)
	params := m.Parameters()

	shape := "2"
	for _, l := range m.Layers {
		shape += "-" + strconv.Itoa(len(l.Neurons))
	}
	if _, err := fmt.Fprintf(w, "%s: %d points; MLP %s, %s hidden units, %d parameters; lr %v\n",
		cfg.task, len(xs), shape, cfg.act, len(params), cfg.lr); err != nil {
		return err
	}
	digits := len(strconv.Itoa(cfg.steps))
	every := max(1, cfg.steps/10)
	var scores []*micrograd.Value
	for step := 0; ; step++ {
		scores = scoresOf(m, xs)
		loss := lossOf(scores, ys)
		if step%every == 0 || step == cfg.steps {
			if _, err := fmt.Fprintf(w, "step %*d  loss %-9.4g  accuracy %5.1f%%\n",
				digits, step, loss.Data, 100*micrograd.Accuracy(scores, ys)); err != nil {
				return err
			}
		}
		if step == cfg.steps {
			break
		}
		micrograd.ZeroGrad(params)
		loss.Backward()
		for _, p := range params {
			p.Data -= cfg.lr * p.Grad
		}
	}
	_, err = io.WriteString(w, "\n"+boundary(m, xs, ys, scores, 64))
	return err
}

// scoresOf returns m's score, its first output, on each point of xs, each
// as a new graph.
func scoresOf(m *micrograd.MLP, xs [][]float64) []*micrograd.Value {
	scores := make([]*micrograd.Value, len(xs))
	for i, x := range xs {
		scores[i] = m.Forward(micrograd.Leaves(x))[0]
	}
	return scores
}

// parseWidths parses comma-separated positive layer widths such as "16,16",
// allowing spaces around each; "" or only spaces gives no widths at all.
func parseWidths(s string) ([]int, error) {
	if strings.TrimSpace(s) == "" {
		return nil, nil
	}
	var widths []int
	for f := range strings.SplitSeq(s, ",") {
		n, err := strconv.Atoi(strings.TrimSpace(f))
		if err != nil || n < 1 {
			return nil, fmt.Errorf("bad hidden layer width %q in %q: want a positive integer", f, s)
		}
		widths = append(widths, n)
	}
	return widths, nil
}

// boundary draws the sign of m's score over the bounding box of xs, widened
// by a tenth on each side, in cols columns and as many rows as keep the
// picture's proportions with characters twice as tall as wide: '.' where the
// score at a cell's centre is ≤ 0 (class −1, as in Accuracy), ' ' where it
// is > 0 or NaN (after training diverged). Each point of xs is drawn on top
// in the cell it falls in, 'o' for label −1 and 'x' for +1, in upper case if
// its score in scores has the wrong sign. Every row ends in a newline. The
// points must not all share an x or a y coordinate, or the box would have no
// width or height.
func boundary(m *micrograd.MLP, xs [][]float64, ys []float64, scores []*micrograd.Value, cols int) string {
	lo := []float64{math.Inf(1), math.Inf(1)}
	hi := []float64{math.Inf(-1), math.Inf(-1)}
	for _, x := range xs {
		for j := range 2 {
			lo[j], hi[j] = min(lo[j], x[j]), max(hi[j], x[j])
		}
	}
	for j := range 2 {
		pad := (hi[j] - lo[j]) / 10
		lo[j], hi[j] = lo[j]-pad, hi[j]+pad
	}
	width, height := hi[0]-lo[0], hi[1]-lo[1]
	rows := max(1, int(math.Round(float64(cols)*height/width/2)))

	grid := make([][]byte, rows)
	for row := range grid {
		grid[row] = make([]byte, cols)
		y := hi[1] - (float64(row)+0.5)*height/float64(rows)
		for col := range grid[row] {
			x := lo[0] + (float64(col)+0.5)*width/float64(cols)
			grid[row][col] = ' '
			if m.Forward(micrograd.Leaves([]float64{x, y}))[0].Data <= 0 {
				grid[row][col] = '.'
			}
		}
	}
	for i, x := range xs {
		col := min(cols-1, int((x[0]-lo[0])/width*float64(cols)))
		row := min(rows-1, int((hi[1]-x[1])/height*float64(rows)))
		mark := byte('o')
		if ys[i] > 0 {
			mark = 'x'
		}
		if !(ys[i]*scores[i].Data > 0) {
			mark -= 'a' - 'A'
		}
		grid[row][col] = mark
	}
	var b strings.Builder
	for _, line := range grid {
		b.Write(line)
		b.WriteByte('\n')
	}
	return b.String()
}
