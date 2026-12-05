package symmetry

import (
	"encoding/csv"
	"fmt"
	"io"
	"strconv"

	"tolk/internal/gpt"
	"tolk/internal/nn"
	"tolk/internal/optim"
)

// split is an Adam's step taken in its two halves over a model with heads, so
// that something happens to the direction between them (D5 of
// tasks/12c-symmetry.md): optim.Adam.Moments writes the direction of every
// parameter into dir, and apply moves each parameter along it. Watch measures
// the direction there and leaves it, Horizontal takes its part along the
// leaves out of it, and Rotated turns it back from a basis of its own.
//
// Its state is the Adam's: MarshalBinary and UnmarshalBinary are the Adam's,
// so a checkpoint of a run under any of the three resumes it.
type split struct {
	adam  *optim.Adam
	model *gpt.Model
	dir   [][]float64       // Moments' direction, one per parameter of the Adam
	index map[*nn.Param]int // a parameter's place in the Adam's
}

// newSplit returns the split of a, an Adam built from m's parameters (or some
// of them, each of m's), over m; what names the caller for a panic.
//
// Panics for a model whose heads Heads refuses (GQA, LoRA), and unless the
// parameters that the heads' pairs live in, every block's Proj's W and bias
// and Out's W, are among a's.
func newSplit(what string, a *optim.Adam, m *gpt.Model) split {
	layoutOf(what, m) // GQA and LoRA panic here
	s := split{adam: a, model: m}
	s.index, s.dir = places(a.Params())
	for l, b := range m.Blocks {
		for _, p := range []struct {
			name string
			p    *nn.Param
		}{{"Proj's W", b.Attn.Proj.W}, {"Proj's bias", b.Attn.Proj.B}, {"Out's W", b.Attn.Out.W}} {
			if _, ok := s.index[p.p]; !ok {
				panic(fmt.Sprintf("symmetry: %s: block %d's %s is not one of the Adam's parameters", what, l, p.name))
			}
		}
	}
	return s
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

// direction returns Moments' direction of the parameter p, one of the
// Adam's: the slice that apply reads.
func (s *split) direction(p *nn.Param) []float64 { return s.dir[s.index[p]] }

// apply moves every parameter of the Adam along its direction in dir at the
// rate lr (optim.Adam.Apply), the second half of the step.
func (s *split) apply(lr float32) {
	for k, u := range s.dir {
		s.adam.Apply(k, lr, u)
	}
}

// MarshalBinary returns the Adam's state (optim.Adam.MarshalBinary).
func (s *split) MarshalBinary() ([]byte, error) { return s.adam.MarshalBinary() }

// UnmarshalBinary sets the Adam's state (optim.Adam.UnmarshalBinary).
func (s *split) UnmarshalBinary(b []byte) error { return s.adam.UnmarshalBinary(b) }

// rows is the CSV of a row a step that Watch, Horizontal and Rotated write:
// nothing if it has no writer, and nothing after its first error, which it
// keeps. Each row is flushed, so that a run's CSV is whole up to its last
// step.
type rows struct {
	out   *csv.Writer // nil: no CSV
	err   error       // the first error of writing
	begun bool        // whether the header is written
}

// newRows returns the rows written into w, or none if w is nil.
func newRows(w io.Writer) rows {
	if w == nil {
		return rows{}
	}
	return rows{out: csv.NewWriter(w)}
}

// write writes one row, keeping the first error.
func (r *rows) write(row []string) {
	if r.out == nil || r.err != nil {
		return
	}
	r.out.Write(row)
	r.out.Flush()
	r.err = r.out.Error()
}

// Err returns the first error of writing the CSV, nil if none.
func (r *rows) Err() error { return r.err }

// format writes v as the CSVs write every number: in the shortest form that
// reads back as the same float64.
func format(v float64) string { return strconv.FormatFloat(v, 'g', -1, 64) }
