package optim

import (
	"bytes"
	"encoding/binary"
	"fmt"

	"tolk/internal/nn"
)

// The bytes of an optimizer's state (D12 of tasks/08-tinystories.md), which
// Adam's and SGD's MarshalBinary write and UnmarshalBinary read: a prefix that
// names the optimizer, then its numbers, little-endian.

// stateData returns what follows prefix in b, the state of an optimizer called
// what, or an error unless b starts with prefix and n bytes follow it.
func stateData(what, prefix string, b []byte, n int) ([]byte, error) {
	data, ok := bytes.CutPrefix(b, []byte(prefix))
	if !ok {
		return nil, fmt.Errorf("optim: %s: the state does not start with %q", what, prefix)
	}
	if len(data) != n {
		return nil, fmt.Errorf("optim: %s: %d bytes of state after %q, want %d for these parameters", what, len(data), prefix, n)
	}
	return data, nil
}

// count returns the number of elements of params, Σ |W|.
func count(params []*nn.Param) int {
	n := 0
	for _, p := range params {
		n += len(p.W.Data)
	}
	return n
}

// appendFloats appends to b every slice of s in order, as float32
// little-endian, and returns the extended slice.
func appendFloats(b []byte, s [][]float32) []byte {
	for _, x := range s {
		b, _ = binary.Append(b, binary.LittleEndian, x) // a []float32 always encodes
	}
	return b
}

// readFloats fills every slice of s in order from the float32 little-endian
// numbers at the start of b, which holds at least that many, and returns the
// rest of b.
func readFloats(b []byte, s [][]float32) []byte {
	for _, x := range s {
		n, _ := binary.Decode(b, binary.LittleEndian, x) // b holds them, as the caller has checked
		b = b[n:]
	}
	return b
}
