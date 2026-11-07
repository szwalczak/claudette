package parquet

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
)

// The types of Thrift's compact protocol (derivation 9 of
// tasks/08-tinystories.md). A field's header carries its type in its low four
// bits; a bool field carries its value there too, 1 for true and 2 for false.
const (
	typeStop   = 0
	typeTrue   = 1
	typeFalse  = 2
	typeByte   = 3
	typeI16    = 4
	typeI32    = 5
	typeI64    = 6
	typeDouble = 7
	typeBinary = 8
	typeList   = 9
	typeSet    = 10
	typeMap    = 11
	typeStruct = 12
)

// maxDepth bounds how deeply structs and containers may nest. Parquet's
// footer nests five deep; a file that nests deeper is refused, so that a
// crafted one cannot recurse until the stack runs out, which no recover
// catches.
const maxDepth = 32

// errEnd is the error of a read past the end of the bytes.
var errEnd = errors.New("unexpected end of data")

// decoder reads Thrift's compact protocol from b (derivation 9 of
// tasks/08-tinystories.md).
//
// Contract:
//   - every read takes its bytes from the front of b; nothing is read past
//     its end, and no length or count from b allocates before it is checked
//     against what remains of b
//   - the first error is kept in err and b is emptied, so every later read
//     fails too and returns a zero value: a caller reads a whole struct and
//     checks err once
//   - a value of a type other than the one the caller expects is an error,
//     as is an integer outside the range of its type
type decoder struct {
	b     []byte
	depth int // the structs and containers open at the position
	err   error
}

// fail keeps the first error and empties b.
func (d *decoder) fail(err error) {
	if d.err == nil {
		d.err = err
	}
	d.b = nil
}

// failf is fail of a formatted message.
func (d *decoder) failf(format string, a ...any) { d.fail(fmt.Errorf(format, a...)) }

// next returns the next byte, or 0 at the end.
func (d *decoder) next() byte {
	if len(d.b) == 0 {
		d.fail(errEnd)
		return 0
	}
	c := d.b[0]
	d.b = d.b[1:]
	return c
}

// bytes returns the next n bytes, a slice of b, or nil if fewer remain.
func (d *decoder) bytes(n uint64) []byte {
	if n > uint64(len(d.b)) {
		d.fail(errEnd)
		return nil
	}
	s := d.b[:n]
	d.b = d.b[n:]
	return s
}

// uvarint reads an unsigned ULEB128 varint: seven bits a byte, the least
// significant first, while the top bit is set. More than 64 bits is an error.
func (d *decoder) uvarint() uint64 {
	v, n := binary.Uvarint(d.b)
	if n <= 0 {
		d.failf("bad varint")
		return 0
	}
	d.b = d.b[n:]
	return v
}

// varint reads a signed varint in zigzag form: u = (n << 1) ^ (n >> 63), so
// n = (u >> 1) ^ −(u & 1), and small magnitudes of either sign take few bytes.
func (d *decoder) varint() int64 {
	u := d.uvarint()
	return int64(u>>1) ^ -int64(u&1)
}

// integer reads a value of the integer type typ (byte, i16, i32 or i64) and
// checks that it lies in [lo, hi]: the range of the type the caller expects.
func (d *decoder) integer(typ byte, lo, hi int64) int64 {
	var v int64
	switch typ {
	case typeByte:
		v = int64(int8(d.next()))
	case typeI16, typeI32, typeI64:
		v = d.varint()
	default:
		d.failf("an integer of type %d", typ)
		return 0
	}
	if d.err == nil && (v < lo || v > hi) {
		d.failf("%d outside [%d, %d]", v, lo, hi)
		return 0
	}
	return v
}

// i32s reads field id of type typ into fields[id], as an integer that Parquet
// declares i32, if fields has a place for it, and reports whether it did. A
// struct's reader hands it the integer fields it keeps, and leaves the rest to
// skip. The range matters: the sum of two sizes of a page header cannot
// overflow.
func (d *decoder) i32s(id int, typ byte, fields map[int]*int64) bool {
	return d.into(id, typ, fields, math.MinInt32, math.MaxInt32)
}

// i64s is i32s for the fields that Parquet declares i64.
func (d *decoder) i64s(id int, typ byte, fields map[int]*int64) bool {
	return d.into(id, typ, fields, math.MinInt64, math.MaxInt64)
}

func (d *decoder) into(id int, typ byte, fields map[int]*int64, lo, hi int64) bool {
	p, ok := fields[id]
	if ok {
		*p = d.integer(typ, lo, hi)
	}
	return ok
}

// boolean reads a bool field, whose value is its type: 1 true, 2 false.
func (d *decoder) boolean(typ byte) bool {
	if typ != typeTrue && typ != typeFalse {
		d.failf("a bool of type %d", typ)
	}
	return typ == typeTrue
}

// binary reads a binary (or string) value: a varint length and its bytes.
func (d *decoder) binary(typ byte) []byte {
	if typ != typeBinary {
		d.failf("a binary of type %d", typ)
		return nil
	}
	return d.bytes(d.uvarint())
}

// list reads the header of a list (or set) whose elements have type elem and
// returns its size. The elements follow, read by the caller.
func (d *decoder) list(typ, elem byte) int {
	n, got := d.listHeader(typ)
	if d.err == nil && got != elem {
		d.failf("a list of type %d, want %d", got, elem)
		return 0
	}
	return n
}

// listHeader reads the header of a list (or set) and returns its size and the
// type of its elements: a byte of (size << 4 | element type), or 0xF in the
// size's place and the size as a varint after it. Each element takes at least
// a byte, so a size above the bytes that remain is an error.
func (d *decoder) listHeader(typ byte) (n int, elem byte) {
	if typ != typeList && typ != typeSet {
		d.failf("a list of type %d", typ)
		return 0, 0
	}
	h := d.next()
	size := uint64(h >> 4)
	if size == 15 {
		size = d.uvarint()
	}
	switch {
	case d.err != nil:
		return 0, 0
	case size > uint64(len(d.b)):
		d.failf("a list of %d elements in %d bytes", size, len(d.b))
		return 0, 0
	}
	return int(size), h & 0xf
}

// isBool reports whether typ is a bool's: in a container either 1 or 2 may
// name it.
func isBool(typ byte) bool { return typ == typeTrue || typ == typeFalse }

// fields reads a struct of type typ: its fields up to the stop byte. For each
// it calls f with the field's id and type; f reads the value and returns true,
// or returns false and the value is skipped. A header of (Δ << 4 | type)
// gives the id as the last one's plus Δ; with Δ = 0, the id follows as a
// zigzag varint i16.
func (d *decoder) fields(typ byte, f func(id int, typ byte) bool) {
	if typ != typeStruct {
		d.failf("a struct of type %d", typ)
		return
	}
	if !d.enter() {
		return
	}
	defer d.leave()
	last := 0
	for d.err == nil {
		h := d.next()
		if h == typeStop {
			return
		}
		id := last + int(h>>4)
		if h>>4 == 0 {
			id = int(d.integer(typeI16, math.MinInt16, math.MaxInt16))
		}
		last = id
		if t := h & 0xf; !f(id, t) {
			d.skip(t)
		}
	}
}

// enter opens a struct or container, or fails if maxDepth are open already.
func (d *decoder) enter() bool {
	if d.depth == maxDepth {
		d.failf("nested more than %d deep", maxDepth)
		return false
	}
	d.depth++
	return true
}

func (d *decoder) leave() { d.depth-- }

// skip reads a field's value of type typ and drops it: an unknown field, or
// one this reader does not need. A bool field has no bytes past its header.
func (d *decoder) skip(typ byte) {
	switch typ {
	case typeTrue, typeFalse:
	case typeByte:
		d.next()
	case typeI16, typeI32, typeI64:
		d.uvarint()
	case typeDouble:
		d.bytes(8)
	case typeBinary:
		d.binary(typ)
	case typeList, typeSet:
		d.elements(d.listHeader(typ))
	case typeMap:
		n := d.uvarint()
		if n == 0 || d.err != nil {
			return
		}
		kv := d.next()
		if n > uint64(len(d.b)) {
			d.failf("a map of %d entries in %d bytes", n, len(d.b))
			return
		}
		for range n {
			if d.err != nil {
				return
			}
			d.elements(1, kv>>4)
			d.elements(1, kv&0xf)
		}
	case typeStruct:
		d.fields(typ, func(int, byte) bool { return false })
	default:
		d.failf("unknown type %d", typ)
	}
}

// elements skips n elements of a container of type typ. In a container a
// bool takes one byte.
func (d *decoder) elements(n int, typ byte) {
	if !d.enter() {
		return
	}
	defer d.leave()
	for range n {
		if d.err != nil {
			return
		}
		if isBool(typ) {
			d.next()
		} else {
			d.skip(typ)
		}
	}
}
