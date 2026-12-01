package studio

import (
	"encoding/json"
	"math"

	"tolk/internal/trainer"
)

// The JSON of the API (D10). JSON has no NaN and no ±Inf, and a status holds
// them where a number is unknown: Left before the first step, a point's
// minibatch loss and norms at step 0, the losses of a model that diverged,
// among them the val loss of a run that diverged (RunSummary) and those of a
// text that it scores, and its bits per byte (Score).
// So each field that may hold one has the type number, which JSON writes as
// null and reads back as NaN.

// number is a float64 whose JSON is null when it is NaN or ±Inf.
type number float64

// MarshalJSON writes x as encoding/json writes a float64, or null if x is NaN
// or ±Inf.
func (x number) MarshalJSON() ([]byte, error) {
	if f := float64(x); math.IsNaN(f) || math.IsInf(f, 0) {
		return []byte("null"), nil
	}
	return json.Marshal(float64(x))
}

// UnmarshalJSON reads what MarshalJSON writes: null as NaN.
func (x *number) UnmarshalJSON(b []byte) error {
	if string(b) == "null" {
		*x = number(math.NaN())
		return nil
	}
	return json.Unmarshal(b, (*float64)(x))
}

// point is a trainer.Point in JSON, NaN at step 0 (Point's contract).
type point struct {
	Step    int    `json:"step"`
	Batch   number `json:"batch"`
	Train   number `json:"train"`
	Val     number `json:"val"`
	Norm    number `json:"norm"`
	MaxNorm number `json:"maxNorm"`
	Clipped int    `json:"clipped"`
}

// newPoint returns p as a point, and nil for nil.
func newPoint(p *trainer.Point) *point {
	if p == nil {
		return nil
	}
	return &point{p.Step, number(p.Batch), number(p.Train), number(p.Val), number(p.Norm), number(p.MaxNorm), p.Clipped}
}

// trainer returns p as a trainer.Point, and nil for nil.
func (p *point) trainer() *trainer.Point {
	if p == nil {
		return nil
	}
	return &trainer.Point{Step: p.Step, Batch: float64(p.Batch), Train: float64(p.Train), Val: float64(p.Val),
		Norm: float64(p.Norm), MaxNorm: float64(p.MaxNorm), Clipped: p.Clipped}
}

// plainStatus is Status without its methods, so that encoding it does not
// call Status.MarshalJSON again.
type plainStatus Status

// statusJSON is Status in JSON: the fields of Status under their tags, and
// those tagged "-" here as numbers and a point.
type statusJSON struct {
	plainStatus
	Last       *point `json:"last"`
	Elapsed    number `json:"elapsed"`
	PerSec     number `json:"perSec"`
	Left       number `json:"left"`
	Evaluating number `json:"evaluating"`
	Baseline   number `json:"baseline"`
}

// MarshalJSON writes st as statusJSON: a NaN or ±Inf as null.
func (st Status) MarshalJSON() ([]byte, error) {
	return json.Marshal(statusJSON{plainStatus(st), newPoint(st.Last),
		number(st.Elapsed), number(st.PerSec), number(st.Left), number(st.Evaluating), number(st.Baseline)})
}

// UnmarshalJSON reads what MarshalJSON writes: the same status, but for a
// null, which it reads as NaN, ±Inf included.
func (st *Status) UnmarshalJSON(b []byte) error {
	var j statusJSON
	if err := json.Unmarshal(b, &j); err != nil {
		return err
	}
	*st = Status(j.plainStatus)
	st.Last, st.Elapsed, st.PerSec, st.Left, st.Evaluating, st.Baseline = j.Last.trainer(),
		float64(j.Elapsed), float64(j.PerSec), float64(j.Left), float64(j.Evaluating), float64(j.Baseline)
	return nil
}

// plainRun is RunSummary without its methods, as plainStatus is Status.
type plainRun RunSummary

// runJSON is RunSummary in JSON: the fields of RunSummary under their tags,
// and Val as a number.
type runJSON struct {
	plainRun
	Val number `json:"val"`
}

// MarshalJSON writes r as runJSON: a Val that is NaN or ±Inf as null.
func (r RunSummary) MarshalJSON() ([]byte, error) {
	return json.Marshal(runJSON{plainRun(r), number(r.Val)})
}

// UnmarshalJSON reads what MarshalJSON writes: the same summary, but for a
// null Val, which it reads as NaN, ±Inf included.
func (r *RunSummary) UnmarshalJSON(b []byte) error {
	var j runJSON
	if err := json.Unmarshal(b, &j); err != nil {
		return err
	}
	*r = RunSummary(j.plainRun)
	r.Val = float64(j.Val)
	return nil
}

// plainScore is Score without its methods, as plainStatus is Status.
type plainScore Score

// scoreJSON is Score in JSON: the fields of Score under their tags, Losses
// as "loss", a list of numbers, and Mean and Bits as numbers.
type scoreJSON struct {
	plainScore
	Loss []number `json:"loss"`
	Mean number   `json:"mean"`
	Bits number   `json:"bits"`
}

// MarshalJSON writes sc as scoreJSON: a loss, a Mean or Bits that is NaN or
// ±Inf as null.
func (sc Score) MarshalJSON() ([]byte, error) {
	loss := make([]number, len(sc.Losses))
	for i, l := range sc.Losses {
		loss[i] = number(l)
	}
	return json.Marshal(scoreJSON{plainScore(sc), loss, number(sc.Mean), number(sc.Bits)})
}

// UnmarshalJSON reads what MarshalJSON writes: the same score, but for a
// null, which it reads as NaN, ±Inf included.
func (sc *Score) UnmarshalJSON(b []byte) error {
	var j scoreJSON
	if err := json.Unmarshal(b, &j); err != nil {
		return err
	}
	*sc = Score(j.plainScore)
	sc.Losses = make([]float64, len(j.Loss))
	for i, l := range j.Loss {
		sc.Losses[i] = float64(l)
	}
	sc.Mean, sc.Bits = float64(j.Mean), float64(j.Bits)
	return nil
}
