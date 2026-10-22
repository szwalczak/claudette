package bigram

import (
	"encoding/csv"
	"fmt"
	"io"
	"math"
	"strconv"
)

// Point is one row of a training log: the losses of W after Step updates.
type Point struct {
	Step       int
	Train, Val float64 // Val is NaN when there are no val pairs
}

// Train runs steps updates of plain full-batch gradient descent with the fixed
// learning rate lr on the pairs train, starting from the current W (D7,
// derivation 8). Each step is the loop of phase 2 written out:
//
//	L, ∂L/∂W = LossGrad(train)        forward and gradient
//	W ← W − lr·∂L/∂W                   update, elementwise in float32
//
// It logs the train loss of W and its loss on val at step 0, at every multiple
// of every, and after the last step, and returns the log; a logged point costs
// one Loss on val more. On return Grad holds the gradient at the final W.
//
// Contract:
//   - nothing is random and every sum runs in a fixed order, so two runs from
//     the same W give the same bits
//   - for lr below the bound of derivation 8, 4/maxᵢ(Nᵢ/N), the train loss does
//     not rise (up to rounding)
//   - val = Pairs{} (no pairs) logs Val = NaN
//
// Panics unless lr is positive and finite, steps ≥ 0 and every ≥ 1, and as
// LossGrad does.
func (m *Model) Train(train, val Pairs, lr float32, steps, every int) []Point {
	if !(lr > 0 && !math.IsInf(float64(lr), 1)) || steps < 0 || every < 1 { // NaN fails lr > 0
		panic(fmt.Sprintf("bigram: Train: lr = %v, steps = %d, every = %d; want lr > 0 and finite, steps ≥ 0, every ≥ 1",
			lr, steps, every))
	}
	var log []Point
	for t := 0; ; t++ {
		loss := m.LossGrad(train)
		if t%every == 0 || t == steps {
			valLoss := math.NaN()
			if len(val.Y) > 0 {
				valLoss = m.Loss(val)
			}
			log = append(log, Point{t, loss, valLoss})
		}
		if t == steps {
			return log
		}
		for i, g := range m.Grad.Data {
			m.W.Data[i] -= lr * g
		}
	}
}

// WriteCSV writes a training log as CSV: the header step,train,val, then one
// row per point, the losses in the shortest form that reads back as the same
// float64 (NaN as NaN). It returns the first error of w.
func WriteCSV(w io.Writer, log []Point) error {
	format := func(x float64) string { return strconv.FormatFloat(x, 'g', -1, 64) }
	records := [][]string{{"step", "train", "val"}}
	for _, p := range log {
		records = append(records, []string{strconv.Itoa(p.Step), format(p.Train), format(p.Val)})
	}
	return csv.NewWriter(w).WriteAll(records)
}
