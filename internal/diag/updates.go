package diag

import (
	"encoding/csv"
	"fmt"
	"io"
	"math"
	"strconv"

	"tolk/internal/nn"
	"tolk/internal/optim"
)

// Updates is an optim.Optimizer that wraps another and records, for chosen
// weight matrices, the update-to-weight ratio of derivation 13 of
// tasks/05-deep.md,
//
//	r = std(ΔW)/std(W),   ΔW = W after the step − W before it
//
// as log₁₀ r, at the steps s = 0, every, 2·every, … that it is asked to
// take, counted from 0 as a Schedule counts them (D4). W is the matrix before
// the step, so W_out = 0 at the start gives +Inf; a matrix that the step does
// not move gives −Inf, or NaN if it is 0. A chart leaves all three out.
//
// The training loop does not know it is there: Step calls the wrapped
// optimizer's Step once with the same rate, and on a recorded step only
// copies the matrices before it and reads them after, so the update is the
// wrapped optimizer's to the bit. ΔW is the difference of two float32
// weights, rounded to float32: exact when a step changes a weight by at most
// half of it (Sterbenz's lemma), and otherwise within 2⁻²⁴ of the exact
// difference, relatively.
//
// The copy is made at the first recorded step and reused at every later one,
// and ΔW is written over it once std(W) is read, so recording holds one copy
// of the matrices: at GPT-2's 124M weights it is 0.5 GB, which the shared
// memory of a fine-tune on the GPU has to spare once, not at every record
// (step 9 of tasks/12-finetune.md).
type Updates struct {
	Names  []string    // the matrices' names, as given
	Steps  []int       // the steps recorded, counted from 0
	Ratios [][]float64 // Ratios[k][i]: log₁₀ r of matrix k at step Steps[i]
	opt    optim.Optimizer
	ws     []*nn.Param
	every  int
	step   int         // the number of the next step, from 0
	before [][]float32 // the matrices before a recorded step, then their ΔW
}

// NewUpdates returns an Updates that wraps opt and records the matrices ws,
// named names, every every steps. The params are kept, not copied: they are
// the model's own, which opt updates.
//
// Panics if opt is nil, unless names and ws have the same length, unless
// every ≥ 1, or if a matrix is empty, whose std has no value.
func NewUpdates(opt optim.Optimizer, names []string, ws []*nn.Param, every int) *Updates {
	if opt == nil || len(names) != len(ws) || every < 1 {
		panic(fmt.Sprintf("diag: NewUpdates: optimizer %T, %d names for %d matrices, every %d; want an optimizer, a name per matrix and every ≥ 1",
			opt, len(names), len(ws), every))
	}
	for k, w := range ws {
		if len(w.W.Data) == 0 {
			panic(fmt.Sprintf("diag: NewUpdates: matrix %s is empty, want numbers", names[k]))
		}
	}
	return &Updates{Names: names, Ratios: make([][]float64, len(ws)), opt: opt, ws: ws, every: every}
}

// Step takes one step of the wrapped optimizer at the rate lr, and on every
// every-th step, from the first, records the ratio of every matrix.
func (u *Updates) Step(lr float32) {
	s := u.step
	u.step++
	if s%u.every != 0 {
		u.opt.Step(lr)
		return
	}
	if u.before == nil {
		u.before = make([][]float32, len(u.ws))
	}
	for k, w := range u.ws {
		u.before[k] = append(u.before[k][:0], w.W.Data...)
	}
	u.opt.Step(lr)
	u.Steps = append(u.Steps, s)
	for k, w := range u.ws {
		before := u.before[k]
		sd := std(before, mean(before)) // Ratio's denominator, before ΔW takes its place
		for i, x := range w.W.Data {
			before[i] = x - before[i]
		}
		u.Ratios[k] = append(u.Ratios[k], math.Log10(std(before, mean(before))/sd))
	}
}

// Tenths returns the mean log₁₀ r of every matrix over each tenth of a run of
// steps steps: means[k][j] averages Ratios[k] over the recorded steps s with
// ⌊10·s/steps⌋ = j, leaving out the values that are not finite (a matrix at 0
// at step 0 gives +Inf), and is NaN where none is left. A mean of logarithms is
// the logarithm of the geometric mean of the ratios.
//
// Panics unless every recorded step is in [0, steps): a step past the run has
// no tenth.
func (u *Updates) Tenths(steps int) [][]float64 {
	for _, s := range u.Steps {
		if s < 0 || s >= steps {
			panic(fmt.Sprintf("diag: Tenths: step %d recorded, want every step in [0, %d)", s, steps))
		}
	}
	means := make([][]float64, len(u.Ratios))
	for k, rs := range u.Ratios {
		var sum [10]float64
		var count [10]int
		for i, s := range u.Steps {
			if j := 10 * s / steps; !math.IsInf(rs[i], 0) && !math.IsNaN(rs[i]) {
				sum[j], count[j] = sum[j]+rs[i], count[j]+1
			}
		}
		means[k] = make([]float64, 10)
		for j := range means[k] {
			means[k][j] = sum[j] / float64(count[j]) // 0/0 is NaN
		}
	}
	return means
}

// WriteCSV writes the log as CSV: the header step and the names, then one row
// per recorded step, each log₁₀ r in the shortest form that reads back as the
// same float64 (+Inf, -Inf and NaN as such), as trainer.WriteCSV writes a
// training log. It returns the first error of w.
func (u *Updates) WriteCSV(w io.Writer) error {
	records := [][]string{append([]string{"step"}, u.Names...)}
	for i, s := range u.Steps {
		row := []string{strconv.Itoa(s)}
		for _, r := range u.Ratios {
			row = append(row, strconv.FormatFloat(r[i], 'g', -1, 64))
		}
		records = append(records, row)
	}
	return csv.NewWriter(w).WriteAll(records)
}
