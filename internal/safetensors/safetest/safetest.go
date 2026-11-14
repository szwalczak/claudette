// Package safetest encodes safetensors files for tests (D3 of
// tasks/10-gpt2.md): the tests of safetensors, and those of the packages that
// read GPT-2's weights, as tokenizer/tokentest writes the files of
// cmd/tokenize. The module itself never writes this format.
//
// It does not import safetensors, so that safetensors' own tests can use it.
package safetest

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"strings"
)

// Tensor is one tensor to encode: its name, its dtype as the header writes it,
// its shape (empty for a scalar), and its bytes.
type Tensor struct {
	Name, DType string
	Shape       []int
	Data        []byte
}

// Encode returns a safetensors file that holds tensors and metadata.
//
// Contract:
//   - the header lists "__metadata__" first unless metadata is nil, then
//     tensors in their order; their data follows in the same order, each
//     tensor's from where the one before it ended
//   - pad spaces follow the header's object. safetensors' own writer pads the
//     header to a multiple of 8 bytes; pad = 0 leaves it unpadded, as GPT-2's
//     file is
//   - nothing is checked: a Data whose length is not that of its dtype and
//     shape, or two tensors of one name, make a file that safetensors.Read
//     refuses, which a test may want
func Encode(tensors []Tensor, metadata map[string]string, pad int) []byte {
	var h bytes.Buffer
	h.WriteByte('{')
	sep := ""
	if metadata != nil {
		fmt.Fprintf(&h, `"__metadata__":%s`, marshal(metadata))
		sep = ","
	}
	end := 0
	for _, t := range tensors {
		begin := end
		end += len(t.Data)
		fmt.Fprintf(&h, `%s%s:{"dtype":%s,"shape":%s,"data_offsets":[%d,%d]}`,
			sep, marshal(t.Name), marshal(t.DType), marshal(append([]int{}, t.Shape...)), begin, end)
		sep = ","
	}
	h.WriteByte('}')
	h.WriteString(strings.Repeat(" ", pad))

	file := binary.LittleEndian.AppendUint64(nil, uint64(h.Len()))
	file = append(file, h.Bytes()...)
	for _, t := range tensors {
		file = append(file, t.Data...)
	}
	return file
}

// marshal returns v as JSON: a string, a map of strings or a slice of ints,
// none of which can fail to marshal. A slice that is not nil is written []
// when empty.
func marshal(v any) []byte {
	b, _ := json.Marshal(v)
	return b
}
