package parquet

import (
	"encoding/binary"
	"fmt"
)

// snappy decodes a block of Snappy compression, as Parquet stores a page
// (derivation 9 of tasks/08-tinystories.md). A varint gives the decoded
// length. Elements follow, each a tag byte whose low two bits are its kind:
//   - 00, a literal: (tag >> 2) + 1 bytes follow; for tag >> 2 = 60 … 63 the
//     length − 1 is in the next 1 … 4 bytes, little-endian, and the bytes
//     after them;
//   - 01, a copy of ((tag >> 2) & 7) + 4 bytes from an offset of 11 bits,
//     (tag >> 5) << 8 | the next byte;
//   - 10 and 11, a copy of (tag >> 2) + 1 bytes from an offset in the next 2
//     or 4 bytes, little-endian.
//
// A copy repeats the bytes that start offset bytes back in what is decoded so
// far. It runs byte by byte, so an offset below the length repeats bytes it
// has just written: an offset of 1 makes a run of one byte.
//
// Contract:
//   - returns the decoded bytes, exactly as many as the varint says
//   - errors, never a panic: a length past the input, a copy from before the
//     start or with an offset of 0, output beyond the declared length, and
//     less than it at the end
//   - allocates the declared length, and only after checking it against the
//     input: an element of k bytes decodes to at most 64k/3 bytes (a copy of
//     64 in 3 bytes; a literal of L takes L + 1 bytes, a copy of 11 takes 2,
//     a copy of 64 in 5), so a longer declared length is an error
func snappy(src []byte) ([]byte, error) {
	n, k := binary.Uvarint(src)
	if k <= 0 {
		return nil, fmt.Errorf("snappy: a bad length")
	}
	src = src[k:]
	if n > uint64(len(src))*64/3 {
		return nil, fmt.Errorf("snappy: %d bytes from %d", n, len(src))
	}
	dst := make([]byte, 0, n)
	for len(src) > 0 {
		tag := src[0]
		var length, offset, size int // size: the bytes of the element
		switch tag & 3 {
		case 0:
			length, size = int(tag>>2)+1, 1
			if extra := int(tag>>2) - 59; extra > 0 { // the length − 1 in 1 … 4 bytes
				if len(src) < 1+extra {
					return nil, fmt.Errorf("snappy: %w", errEnd)
				}
				length = 0
				for i, c := range src[1 : 1+extra] {
					length |= int(c) << (8 * i)
				}
				length, size = length+1, 1+extra
			}
			if length > len(src)-size || length > cap(dst)-len(dst) {
				return nil, fmt.Errorf("snappy: a literal of %d bytes, with %d left to read and %d to write", length, len(src)-size, cap(dst)-len(dst))
			}
			dst = append(dst, src[size:size+length]...)
			src = src[size+length:]
			continue
		case 1:
			size = 2
			if len(src) >= size {
				length, offset = int(tag>>2&7)+4, int(tag>>5)<<8|int(src[1])
			}
		case 2:
			size = 3
			if len(src) >= size {
				length, offset = int(tag>>2)+1, int(binary.LittleEndian.Uint16(src[1:]))
			}
		case 3:
			size = 5
			if len(src) >= size {
				length, offset = int(tag>>2)+1, int(binary.LittleEndian.Uint32(src[1:]))
			}
		}
		switch {
		case len(src) < size:
			return nil, fmt.Errorf("snappy: %w", errEnd)
		case offset == 0 || offset > len(dst):
			return nil, fmt.Errorf("snappy: a copy from offset %d after %d bytes", offset, len(dst))
		case length > cap(dst)-len(dst):
			return nil, fmt.Errorf("snappy: a copy of %d bytes with %d left to write", length, cap(dst)-len(dst))
		}
		src = src[size:]
		for range length {
			dst = append(dst, dst[len(dst)-offset])
		}
	}
	if uint64(len(dst)) != n {
		return nil, fmt.Errorf("snappy: %d bytes, want %d", len(dst), n)
	}
	return dst, nil
}
