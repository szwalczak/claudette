package parquet

import (
	"encoding/binary"
	"fmt"
)

// hybrid decodes n values of width bits from b, in Parquet's hybrid of
// run-length and bit-packed runs (derivation 9 of tasks/08-tinystories.md).
// Definition levels and dictionary indices are stored this way.
//
// A varint header h starts each run:
//   - h & 1 = 0: a run of h >> 1 copies of one value, stored in ⌈width/8⌉
//     bytes, little-endian;
//   - h & 1 = 1: h >> 1 groups of 8 values, packed width bits each, least
//     significant bit first, in (h >> 1)·width bytes.
//
// Contract:
//   - returns exactly n values; a run that reaches past the n-th value is cut
//     there, as a writer pads the last group of 8 to its end
//   - bytes left after the n-th value are ignored
//   - errors: width outside [0, 32], a bad header, and runs that end before n
//     values
//   - allocates n values and no more, whatever b claims: the caller checks n
func hybrid(b []byte, width, n int) ([]uint32, error) {
	if width < 0 || width > 32 {
		return nil, fmt.Errorf("a bit width of %d, want 0 to 32", width)
	}
	out := make([]uint32, 0, n)
	for len(out) < n {
		h, k := binary.Uvarint(b)
		if k <= 0 {
			return nil, fmt.Errorf("a bad run header after %d of %d values", len(out), n)
		}
		b = b[k:]
		left := uint64(n - len(out)) // the values still wanted
		if h&1 == 0 {
			size := (width + 7) / 8
			if len(b) < size {
				return nil, errEnd
			}
			var v uint32
			for i, c := range b[:size] {
				v |= uint32(c) << (8 * i)
			}
			b = b[size:]
			for range min(h>>1, left) {
				out = append(out, v)
			}
			continue
		}
		groups := h >> 1
		if width == 0 { // every value is 0 and takes no bytes
			for range min(min(groups, left)*8, left) {
				out = append(out, 0)
			}
			continue
		}
		if groups > uint64(len(b)/width) {
			return nil, fmt.Errorf("%d groups of %d bits in %d bytes", groups, width, len(b))
		}
		packed := b[:int(groups)*width]
		b = b[len(packed):]
		var acc uint64 // the bits read and not yet taken, the next value's lowest
		bits := 0      // how many: below width + 8 ≤ 40
		for _, c := range packed {
			acc |= uint64(c) << bits
			bits += 8
			for ; bits >= width && len(out) < n; bits -= width {
				out = append(out, uint32(acc&(1<<width-1)))
				acc >>= width
			}
		}
	}
	return out, nil
}
