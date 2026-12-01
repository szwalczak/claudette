package parquet

import (
	"slices"
	"strings"
	"testing"

	"tolk/internal/tensor"
)

// TestHybridTable decodes runs written by hand: the example of Parquet's
// documentation, 0 … 7 bit-packed at width 3, a run of one value, a mix, and
// the errors.
func TestHybridTable(t *testing.T) {
	tests := []struct {
		name  string
		b     []byte
		width int
		n     int
		want  []uint32
		err   string
	}{
		{name: "bit-packed 0 … 7 at width 3", b: []byte{3, 0x88, 0xc6, 0xfa}, width: 3, n: 8, want: []uint32{0, 1, 2, 3, 4, 5, 6, 7}},
		{name: "padding past n is dropped", b: []byte{3, 0x88, 0xc6, 0xfa}, width: 3, n: 5, want: []uint32{0, 1, 2, 3, 4}},
		{name: "a run, value in 2 bytes", b: []byte{6, 0x34, 0x12}, width: 9, n: 3, want: []uint32{0x1234, 0x1234, 0x1234}},
		{name: "a run cut at n", b: []byte{200, 1, 1}, width: 1, n: 4, want: []uint32{1, 1, 1, 1}},
		{name: "a run, then bit-packed", b: []byte{4, 1, 3, 0xaa}, width: 1, n: 10, want: []uint32{1, 1, 0, 1, 0, 1, 0, 1, 0, 1}},
		{name: "width 0", b: []byte{3, 4, 0}, width: 0, n: 10, want: make([]uint32, 10)},
		{name: "width 32", b: []byte{2, 0xff, 0xff, 0xff, 0xff}, width: 32, n: 1, want: []uint32{0xffffffff}},
		{name: "nothing wanted", b: nil, width: 1, n: 0, want: []uint32{}},
		{name: "width 33", b: []byte{2, 1, 0, 0, 0, 0}, width: 33, n: 1, err: "a bit width of 33"},
		{name: "runs end before n", b: []byte{4, 1}, width: 1, n: 3, err: "a bad run header after 2 of 3"},
		{name: "a run's value cut short", b: []byte{4, 1}, width: 9, n: 2, err: "unexpected end"},
		{name: "groups past the data", b: []byte{5, 0xff}, width: 1, n: 16, err: "2 groups of 1 bits in 1 bytes"},
		{name: "a group past the data at width 3", b: []byte{3, 0xff, 0xff}, width: 3, n: 8, err: "1 groups of 3 bits in 2 bytes"},
		{name: "a header of 11 bytes", b: slices.Repeat([]byte{0x81}, 11), width: 1, n: 1, err: "a bad run header"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := hybrid(tt.b, tt.width, tt.n)
			switch {
			case tt.err != "" && (err == nil || !strings.Contains(err.Error(), tt.err)):
				t.Errorf("err %v, want one with %q", err, tt.err)
			case tt.err == "" && (err != nil || !slices.Equal(got, tt.want)):
				t.Errorf("%v, err %v; want %v", got, err, tt.want)
			}
		})
	}
}

// TestHybridRoundTrip decodes what encodeHybrid encodes at every width from 0
// to 20 and at 32: random values, runs, and runs between random values, of
// lengths that are and are not multiples of 8.
func TestHybridRoundTrip(t *testing.T) {
	rng := tensor.NewRNG(1)
	widths := []int{32}
	for w := range 21 {
		widths = append(widths, w)
	}
	for _, w := range widths {
		draw := func() uint32 { return uint32(rng.IntN(1 << w)) }
		var mixed []uint32
		for range 20 {
			v, r := draw(), rng.IntN(20)
			for range r {
				mixed = append(mixed, v)
			}
			for range rng.IntN(10) {
				mixed = append(mixed, draw())
			}
		}
		for _, n := range []int{1, 7, 8, 9, 100} {
			random := make([]uint32, n)
			for i := range random {
				random[i] = draw()
			}
			for name, vals := range map[string][]uint32{
				"random": random, "run": slices.Repeat([]uint32{draw()}, n), "mixed": mixed[:min(len(mixed), n*3)],
			} {
				got, err := hybrid(encodeHybrid(vals, w), w, len(vals))
				if err != nil || !slices.Equal(got, vals) {
					t.Errorf("width %d, %s of %d: %v, err %v; want %v", w, name, len(vals), got, err, vals)
				}
			}
		}
	}
}
