package safetest

import (
	"bytes"
	"encoding/binary"
	"testing"
)

// TestEncode: the bytes of two small files, written out by hand: N, the header
// with its padding, and the data, with metadata and without.
func TestEncode(t *testing.T) {
	tensors := []Tensor{
		{Name: "a", DType: "U8", Shape: []int{2}, Data: []byte{7, 9}},
		{Name: "s", DType: "F32", Data: []byte{0, 0, 0x80, 0x3f}}, // a scalar, 1
	}
	for _, tt := range []struct {
		name     string
		metadata map[string]string
		pad      int
		header   string
	}{
		{"metadata, padded", map[string]string{"format": "pt"}, 3,
			`{"__metadata__":{"format":"pt"},"a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},` +
				`"s":{"dtype":"F32","shape":[],"data_offsets":[2,6]}}   `},
		{"no metadata, unpadded", nil, 0,
			`{"a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},"s":{"dtype":"F32","shape":[],"data_offsets":[2,6]}}`},
	} {
		t.Run(tt.name, func(t *testing.T) {
			want := binary.LittleEndian.AppendUint64(nil, uint64(len(tt.header)))
			want = append(want, tt.header...)
			want = append(want, 7, 9, 0, 0, 0x80, 0x3f)
			if got := Encode(tensors, tt.metadata, tt.pad); !bytes.Equal(got, want) {
				t.Errorf("Encode = %q,\nwant %q", got, want)
			}
		})
	}
}
