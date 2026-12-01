package recipe

import (
	"bufio"
	"bytes"
	"encoding"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"slices"
	"strings"

	"tolk/internal/cli"
	"tolk/internal/nn"
	"tolk/internal/tensor"
	"tolk/internal/trainer"
)

// ckptMagic starts a checkpoint file; its digit is the format's version.
const ckptMagic = "LLMCKPT1\n"

// ckptHeader is the JSON of a checkpoint's header (D12 of
// tasks/08-tinystories.md): what fixes the run and the state of its loop, with
// the shapes of what the data holds. A []byte is base64 in JSON.
type ckptHeader struct {
	Recipe  Recipe  `json:"recipe"`
	Step    int     `json:"step"`              // the steps done
	Log     string  `json:"log"`               // the log through the point at Step, as trainer.WriteCSV writes it
	Shapes  [][]int `json:"shapes"`            // the shape of every parameter, in Params order
	Running []int   `json:"running,omitempty"` // the length of each running average of an MLP's BatchNorms, in Running order
	Batches []byte  `json:"batches"`           // the batches' generator, as tensor.RNG's MarshalBinary writes it
	Masks   []byte  `json:"masks,omitempty"`   // a GPT's generator of masks at p > 0, the same way
}

// stateful is what a checkpoint asks of an optimizer: its state as bytes.
// optim.Adam, optim.SGD and optim.BF16, whose state is its Adam's, which New
// builds, have it.
type stateful interface {
	encoding.BinaryMarshaler
	encoding.BinaryUnmarshaler
}

// masks returns the generator of the masks of m if it has one, as a GPT at
// p > 0 does (gpt.Model.Masks), and nil otherwise.
func masks(m Model) *tensor.RNG {
	if g, ok := m.(interface{ Masks() *tensor.RNG }); ok {
		return g.Masks()
	}
	return nil
}

// running returns the running averages of m if it has any, as an MLP with
// BatchNorm does (mlp.Model.Running), and nil otherwise.
func running(m Model) [][]float64 {
	if n, ok := m.(interface{ Running() [][]float64 }); ok {
		return n.Running()
	}
	return nil
}

// layout returns what a checkpoint's header says of the data: the shape of
// every parameter of params and the length of every running average of avgs.
func layout(params []*nn.Param, avgs [][]float64) (shapes [][]int, lengths []int) {
	for _, p := range params {
		shapes = append(shapes, p.W.Shape)
	}
	for _, a := range avgs {
		lengths = append(lengths, len(a))
	}
	return shapes, lengths
}

// WriteCheckpoint writes the checkpoint of x at the point st, the State that
// trainer.Run passes to Config.Save, into the file path (D12 and derivation 7 of
// tasks/08-tinystories.md):
//
//	magic   "LLMCKPT1\n"
//	header  its length in bytes as a uint32, then JSON: the recipe, the step, the
//	        log through it as trainer.WriteCSV writes it, the shapes of the
//	        parameters, the lengths of an MLP's running averages, the batches'
//	        generator and a GPT's generator of masks
//	data    every parameter's W in Params order, float32; an MLP's running
//	        averages in Running order, float64; then to the end of the file the
//	        optimizer's state, as its MarshalBinary writes it
//
// all little-endian. Everything else that a run reads is drawn from the recipe's
// seeds again, by New. It writes path + ".part" and renames it to path once
// written and closed (cli.ReplaceFile), so that a run killed while writing keeps
// the checkpoint before. An error is that of writing, closing or renaming, and
// then path is as it was.
func (x *Run) WriteCheckpoint(path string, st trainer.State) error {
	var log strings.Builder
	trainer.WriteCSV(&log, st.Log) // a Builder never fails
	params, avgs, gen := x.Model.Params(), running(x.Model), masks(x.Model)
	h := ckptHeader{Recipe: x.Recipe, Step: st.Step, Log: log.String(), Batches: st.RNG}
	h.Shapes, h.Running = layout(params, avgs)
	if gen != nil {
		h.Masks, _ = gen.MarshalBinary() // which never fails
	}
	head, err := json.MarshalIndent(h, "", "  ")
	if err != nil { // a NaN in the recipe, which Check refuses
		return err
	}
	opt, _ := x.Opt.(stateful).MarshalBinary() // Adam's and SGD's never fail
	return cli.ReplaceFile(path, func(w io.Writer) error {
		bw := bufio.NewWriter(w) // which keeps its first error, for Flush to return
		bw.WriteString(ckptMagic)
		binary.Write(bw, binary.LittleEndian, uint32(len(head)))
		bw.Write(head)
		for _, p := range params {
			binary.Write(bw, binary.LittleEndian, p.W.Data)
		}
		for _, a := range avgs {
			binary.Write(bw, binary.LittleEndian, a)
		}
		bw.Write(opt)
		return bw.Flush()
	})
}

// Resume returns the run of the checkpoint that WriteCheckpoint wrote into the
// file path, on its recipe's corpus, loaded from dir (D12 of
// tasks/08-tinystories.md): New's run of the recipe, whose model holds the
// checkpoint's weights, running averages and generator of masks, whose
// optimizer holds its state, and whose TC.From is the state of its loop. So
// trainer.Run of it, or TrainAndReport, continues the run as if it had never
// stopped, and returns its whole log (done-when 4 there). It reads path alone,
// never the path + ".part" that a run killed while writing leaves.
//
// It returns an error for a file that cannot be read, one that does not start
// with the magic, a header cut short or not a checkpoint's JSON, a recipe that
// fails Check, a corpus that Load refuses, shapes of parameters or lengths of
// running averages that are not those of the recipe's model, a generator of
// masks for a model that draws none or none for one that does, data cut short
// or longer than its parts, a state of the optimizer or of a generator that it
// refuses, a log that trainer.ReadCSV refuses, and a state that fails
// trainer.State.Check. An error names path, but those of the recipe's corpus,
// which are Load's.
func Resume(path, dir string) (*Run, *Corpus, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, nil, err
	}
	h, data, err := readHeader(b)
	if err != nil {
		return nil, nil, fmt.Errorf("%s: %w", path, err)
	}
	if err := h.Recipe.Check(); err != nil {
		return nil, nil, fmt.Errorf("%s: the checkpoint's recipe: %w", path, err)
	}
	c, err := Load(dir, h.Recipe)
	if err != nil {
		return nil, nil, err
	}
	x := New(h.Recipe, c)
	if err := x.restore(h, data); err != nil {
		return nil, nil, fmt.Errorf("%s: %w", path, err)
	}
	return x, c, nil
}

// readHeader returns the header of the checkpoint b and the data after it, or
// an error for another magic, a header cut short, or one that is not JSON of a
// ckptHeader.
func readHeader(b []byte) (ckptHeader, []byte, error) {
	var h ckptHeader
	rest, ok := bytes.CutPrefix(b, []byte(ckptMagic))
	if !ok {
		return h, nil, fmt.Errorf("not a checkpoint: it does not start with %q", ckptMagic)
	}
	if len(rest) < 4 || uint64(len(rest)-4) < uint64(binary.LittleEndian.Uint32(rest)) {
		return h, nil, errors.New("the checkpoint's header is cut short")
	}
	n := 4 + int(binary.LittleEndian.Uint32(rest))
	if err := json.Unmarshal(rest[4:n], &h); err != nil {
		return h, nil, fmt.Errorf("the checkpoint's header: %w", err)
	}
	return h, rest[n:], nil
}

// restore sets x, New's run of h.Recipe, to the checkpoint of the header h and
// the data that follows it, and returns an error for what Resume refuses of
// them. After an error x is part restored, part not.
func (x *Run) restore(h ckptHeader, data []byte) error {
	params, avgs, gen := x.Model.Params(), running(x.Model), masks(x.Model)
	shapes, lengths := layout(params, avgs)
	switch {
	case !slices.EqualFunc(h.Shapes, shapes, slices.Equal):
		return fmt.Errorf("the checkpoint's parameters have the shapes %v, and the recipe's model %v", h.Shapes, shapes)
	case !slices.Equal(h.Running, lengths):
		return fmt.Errorf("the checkpoint has running averages of the lengths %v, and the recipe's model %v", h.Running, lengths)
	case (h.Masks == nil) != (gen == nil):
		return fmt.Errorf("the checkpoint has a generator of masks: %v, and the recipe's model draws masks: %v", h.Masks != nil, gen != nil)
	}
	r := bytes.NewReader(data)
	for _, p := range params {
		if err := binary.Read(r, binary.LittleEndian, p.W.Data); err != nil {
			return fmt.Errorf("the checkpoint's weights are cut short: %w", err)
		}
	}
	for _, a := range avgs {
		if err := binary.Read(r, binary.LittleEndian, a); err != nil {
			return fmt.Errorf("the checkpoint's running averages are cut short: %w", err)
		}
	}
	if err := x.Opt.(stateful).UnmarshalBinary(data[len(data)-r.Len():]); err != nil {
		return fmt.Errorf("the checkpoint's optimizer: %w", err)
	}
	if gen != nil {
		if err := gen.UnmarshalBinary(h.Masks); err != nil {
			return fmt.Errorf("the checkpoint's masks: %w", err)
		}
	}
	log, err := trainer.ReadCSV(strings.NewReader(h.Log))
	if err != nil {
		return fmt.Errorf("the checkpoint's log: %w", err)
	}
	st := trainer.State{Step: h.Step, RNG: h.Batches, Log: log}
	if err := st.Check(x.TC.Steps); err != nil {
		return fmt.Errorf("the checkpoint's loop: %w", err)
	}
	x.TC.From = &st
	return nil
}
