package symmetry

import (
	"encoding/csv"
	"fmt"
	"io"
	"math"
	"strconv"

	"tolk/internal/gpt"
	"tolk/internal/nn"
	"tolk/internal/optim"
	"tolk/internal/tensor"
)

// Watch is an optim.Optimizer that takes an Adam's steps unchanged and
// measures each one, before the weights move (D5 of tasks/12c-symmetry.md):
// Step is Adam's Moments, the measurement, and Apply of every parameter
// with Moments' direction, so a run under Watch has the bits of a run under
// the Adam alone (optim.Adam.Moments). It measures:
//
//   - every matrix of the model (Matrices): its norm ‖w‖, its direction's
//     norm ‖u‖, their cosine cos(w, u), and the angle by which the step turns
//     it, between w and w' = w − η·(u + λ·w) in exact arithmetic,
//
//     angle = atan2(η‖u‖·sin, ‖w‖·(1 − ηλ) − η‖u‖·cos),   sin = √(1 − cos²)
//
//     (derivation 5);
//
//   - every head's two pairs (Heads): the step's three parts of the change
//     of the balance (Pair.BalanceStep with U = Adam's direction and λ its
//     decay of a matrix), summed over the steps watched, with their Floors,
//     and D after the step, so that D_{t+1} − D_0 = Σ Optimizer + Σ Decay +
//     Σ Finite within Σ Floor (derivation 2). D_0 is the balance before the
//     first step that Watch takes: a run's init, or the point it resumed at;
//
//   - every head's two pairs again: what the step puts along the leaf
//     through each (Pair.Drift of Adam's direction and its first moment m,
//     step 2 of tasks/12c-symmetry.md).
//
// Each step writes one CSV row: step, the step's index from 0 as a Schedule
// counts it; lr; then for each matrix name.norm, name.u, name.cos and
// name.angle, of the weights before the step; then for each pair name.dD,
// ‖D_{t+1} − D_0‖, name.opt, name.decay and name.finite, the Frobenius norms
// of the three sums through this step, name.res, ‖D_{t+1} − D_0 − Σ parts‖,
// name.floor, Σ Floor through this step, and name.share, name.first and
// name.sin2, the step's Drift at the weights before it. The pairs are named
// values.l.h and scores.l.h, the matrices as Matrices names them. Every
// number is written in the shortest form that reads back as the same
// float64.
//
// Its state is the Adam's: MarshalBinary and UnmarshalBinary are the Adam's,
// so a checkpoint resumes a run under Watch or under the Adam alone, either
// way.
type Watch struct {
	adam   *optim.Adam
	model  *gpt.Model
	lambda float64           // the Adam's decay of a matrix: AdamW's λ, 0 for Adam
	dir    [][]float64       // Moments' direction, one per parameter of the Adam
	index  map[*nn.Param]int // a parameter's place in the Adam's
	mats   []int             // the places of the matrices measured, in Matrices order
	names  []string          // their names
	d0     [][]float64       // D_0 of every pair: a head's values, then its scores
	sums   []Parts           // Σ of each part of every pair, and Σ Floor
	out    *csv.Writer       // nil: no CSV
	err    error             // the first error of writing
	step   int               // the index of the next step, from 0
}

// NewWatch returns a Watch over a, an Adam built from m's parameters (or
// some of them, each of m's), which writes its CSV into w, the header at the
// first step, or writes nothing if w is nil. The Adam is kept, as is m: Step
// moves m's weights through it.
//
// Panics for a model whose heads Heads refuses (GQA, LoRA), and unless every
// matrix of Matrices and every Proj's bias is among a's parameters: the
// heads' pairs are read from them.
func NewWatch(a *optim.Adam, m *gpt.Model, w io.Writer) *Watch {
	layoutOf("NewWatch", m) // GQA and LoRA panic here
	x := &Watch{adam: a, model: m}
	x.index, x.dir = places(a.Params())
	names, mats := Matrices(m)
	for i, p := range mats {
		k, ok := x.index[p]
		if !ok {
			panic(fmt.Sprintf("symmetry: NewWatch: matrix %s is not one of the Adam's parameters", names[i]))
		}
		x.mats, x.names = append(x.mats, k), append(x.names, names[i])
	}
	for l, b := range m.Blocks {
		if _, ok := x.index[b.Attn.Proj.B]; !ok {
			panic(fmt.Sprintf("symmetry: NewWatch: the bias of block %d's Proj is not one of the Adam's parameters", l))
		}
	}
	x.lambda = a.WeightDecay(m.Blocks[0].Attn.Proj.W)
	if w != nil {
		x.out = csv.NewWriter(w)
	}
	return x
}

// places returns the place of each of ps among them, and a zero direction
// of each one's size: an Adam's parameters, and Moments' buffers for them.
func places(ps []*nn.Param) (map[*nn.Param]int, [][]float64) {
	index, dir := make(map[*nn.Param]int, len(ps)), make([][]float64, len(ps))
	for k, p := range ps {
		index[p], dir[k] = k, make([]float64, len(p.W.Data))
	}
	return index, dir
}

// Matrices returns the weight matrices of m that Watch measures, and their
// names: C, P unless the model has RoPE, then each block's Proj, Out, Fc₁
// and Fc₂ as proj.l, out.l, fc1.l and fc2.l, and the untied head H as head.
// They are every parameter that AdamW decays (optim.Decayed) but LoRA's.
func Matrices(m *gpt.Model) (names []string, ws []*nn.Param) {
	names, ws = []string{"C"}, []*nn.Param{m.Tok.Table}
	if m.Pos != nil {
		names, ws = append(names, "P"), append(ws, m.Pos.Table)
	}
	for l, b := range m.Blocks {
		for _, w := range []struct {
			name string
			p    *nn.Param
		}{{"proj", b.Attn.Proj.W}, {"out", b.Attn.Out.W}, {"fc1", b.Fc1.W}, {"fc2", b.Fc2.W}} {
			names, ws = append(names, fmt.Sprintf("%s.%d", w.name, l)), append(ws, w.p)
		}
	}
	if m.Config.Untied {
		names, ws = append(names, "head"), append(ws, m.Head)
	}
	return names, ws
}

// flatten returns the pairs of hs, each head's values and then its scores.
func flatten(hs []Head) (ps []Pair) {
	for _, h := range hs {
		ps = append(ps, h.Values, h.Scores)
	}
	return ps
}

// HeadPairs returns the pairs of hs in the order of Watch's columns, Start
// and Sums, each head's values and then its scores, and their names,
// values.l.h and scores.l.h for the head h of block l.
func HeadPairs(hs []Head) (ps []Pair, names []string) {
	for _, h := range hs {
		names = append(names, fmt.Sprintf("values.%d.%d", h.Layer, h.Index), fmt.Sprintf("scores.%d.%d", h.Layer, h.Index))
	}
	return flatten(hs), names
}

// pairs returns the pairs of the model's weights, in Start's order.
func (x *Watch) pairs() []Pair { return flatten(Heads(x.model)) }

// direction returns Moments' direction of the parameter p, one of the Adam's.
func (x *Watch) direction(p *nn.Param) []float64 { return x.dir[x.index[p]] }

// first returns the first moment m of the parameter p, one of the Adam's.
func (x *Watch) first(p *nn.Param) []float32 { return x.adam.FirstMoment(x.index[p]) }

// Step takes the Adam's step at the rate lr, measuring it before the
// weights move, and writes its row.
func (x *Watch) Step(lr float32) {
	before := x.pairs()
	x.adam.Moments(x.dir)
	if x.d0 == nil {
		x.start(before)
	}
	eta := float64(lr)
	parts := make([]Parts, len(before))
	drifts := make([]Drift, len(before))
	dirs, firsts := flatten(heads(x.model, x.direction)), flatten(heads(x.model, x.first))
	tensor.ParallelFor(len(before), func(i int) {
		parts[i] = before[i].BalanceStep(dirs[i].X, dirs[i].Y, eta, x.lambda)
		drifts[i] = before[i].Drift(dirs[i].X, dirs[i].Y, firsts[i].X, firsts[i].Y)
	})
	row := []string{strconv.Itoa(x.step), format(eta)}
	ps := x.adam.Params()
	for _, k := range x.mats {
		row = append(row, x.matrix(ps[k].W.Data, x.dir[k], eta)...)
	}
	for k := range ps {
		x.adam.Apply(k, lr, x.dir[k])
	}
	after := x.pairs()
	stats := make([][]string, len(after))
	tensor.ParallelFor(len(after), func(i int) {
		d := drifts[i]
		stats[i] = append(x.add(i, parts[i], after[i]), format(d.Share), format(d.First), format(d.Sin2))
	})
	for _, s := range stats {
		row = append(row, s...)
	}
	x.write(row)
	x.step++
}

// add adds the parts p of pair i's step to its sums, and returns its six
// columns after the step, whose pair is after: ‖D' − D_0‖, the norms of the
// three sums, ‖D' − D_0 − Σ parts‖ and Σ Floor.
func (x *Watch) add(i int, p Parts, after Pair) []string {
	s := &x.sums[i]
	for j := range s.Optimizer {
		s.Optimizer[j] += p.Optimizer[j]
		s.Decay[j] += p.Decay[j]
		s.Finite[j] += p.Finite[j]
	}
	s.Floor += p.Floor
	dd, res := after.Balance(), s.Sum()
	for j := range dd {
		dd[j] -= x.d0[i][j]
		res[j] = dd[j] - res[j]
	}
	return []string{format(norm(dd)), format(norm(s.Optimizer)), format(norm(s.Decay)), format(norm(s.Finite)), format(norm(res)), format(s.Floor)}
}

// start keeps D_0 of the pairs before the first step and zeroes their sums,
// and writes the CSV's header.
func (x *Watch) start(before []Pair) {
	x.d0, x.sums = make([][]float64, len(before)), make([]Parts, len(before))
	for i, p := range before {
		x.d0[i] = p.Balance()
		kk := p.K * p.K
		x.sums[i] = Parts{Optimizer: make([]float64, kk), Decay: make([]float64, kk), Finite: make([]float64, kk)}
	}
	header := []string{"step", "lr"}
	for _, n := range x.names {
		header = append(header, n+".norm", n+".u", n+".cos", n+".angle")
	}
	_, names := HeadPairs(Heads(x.model))
	for _, n := range names {
		header = append(header, n+".dD", n+".opt", n+".decay", n+".finite", n+".res", n+".floor", n+".share", n+".first", n+".sin2")
	}
	x.write(header)
}

// matrix returns the four columns of a matrix w with the direction u at the
// rate η: ‖w‖, ‖u‖, cos(w, u) and the angle of the step.
func (x *Watch) matrix(w []float32, u []float64, eta float64) []string {
	var ww, uu, wu float64
	for i, v := range w {
		f := float64(v)
		ww += f * f
		uu += u[i] * u[i]
		wu += f * u[i]
	}
	nw, nu := math.Sqrt(ww), math.Sqrt(uu)
	cos := wu / (nw * nu)
	sin := math.Sqrt(max(0, 1-cos*cos))
	angle := math.Atan2(eta*nu*sin, nw*(1-eta*x.lambda)-eta*nu*cos)
	return []string{format(nw), format(nu), format(cos), format(angle)}
}

// write writes one row, keeping the first error, and flushes it, so that a
// run's CSV is whole up to its last step.
func (x *Watch) write(row []string) {
	if x.out == nil || x.err != nil {
		return
	}
	x.out.Write(row)
	x.out.Flush()
	x.err = x.out.Error()
}

// Err returns the first error of writing the CSV, nil if none.
func (x *Watch) Err() error { return x.err }

// Start returns D_0 of every pair, a head's values and then its scores in
// the order of Heads, and Sums the three parts of each summed over the steps
// taken, with Σ Floor; nil before a step. They are Watch's own: the caller
// must not change them.
func (x *Watch) Start() [][]float64 { return x.d0 }

// Sums returns the parts summed; see Start.
func (x *Watch) Sums() []Parts { return x.sums }

// MarshalBinary returns the Adam's state (optim.Adam.MarshalBinary).
func (x *Watch) MarshalBinary() ([]byte, error) { return x.adam.MarshalBinary() }

// UnmarshalBinary sets the Adam's state (optim.Adam.UnmarshalBinary).
func (x *Watch) UnmarshalBinary(b []byte) error { return x.adam.UnmarshalBinary(b) }

// format writes v as Watch's CSV writes every number.
func format(v float64) string { return strconv.FormatFloat(v, 'g', -1, 64) }
