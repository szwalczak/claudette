package diag

import (
	"encoding/csv"
	"fmt"
	"io"
	"math"
	"slices"
	"strconv"

	"llm/internal/nn"
	"llm/internal/optim"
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
type Updates struct {
	Names  []string    // the matrices' names, as given
	Steps  []int       // the steps recorded, counted from 0
	Ratios [][]float64 // Ratios[k][i]: log₁₀ r of matrix k at step Steps[i]
	opt    optim.Optimizer
	ws     []*nn.Param
	every  int
	step   int // the number of the next step, from 0
}

// NewUpdates returns an Updates that wraps opt and records the matrices ws,
// named names, every every steps. The params are kept, not copied: they are
// the model's own, which opt updates.
//
// Panics if opt is nil, unless names and ws have the same length, or unless
// every ≥ 1.
func NewUpdates(opt optim.Optimizer, names []string, ws []*nn.Param, every int) *Updates {
	if opt == nil || len(names) != len(ws) || every < 1 {
		panic(fmt.Sprintf("diag: NewUpdates: optimizer %T, %d names for %d matrices, every %d; want an optimizer, a name per matrix and every ≥ 1",
			opt, len(names), len(ws), every))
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
	before := make([][]float32, len(u.ws))
	for k, w := range u.ws {
		before[k] = slices.Clone(w.W.Data)
	}
	u.opt.Step(lr)
	u.Steps = append(u.Steps, s)
	for k, w := range u.ws {
		delta := make([]float32, len(before[k]))
		for i, x := range w.W.Data {
			delta[i] = x - before[k][i]
		}
		u.Ratios[k] = append(u.Ratios[k], math.Log10(Ratio(delta, before[k])))
	}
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
