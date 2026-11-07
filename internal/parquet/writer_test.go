package parquet

import (
	"encoding/binary"
	"slices"
)

// This file writes what the reader reads, for the tests: Thrift's compact
// protocol, Snappy, the hybrid, and whole Parquet files. Each is written from
// the format's description (derivation 9 of tasks/08-tinystories.md), not from
// the reader, and the real file of PolishStories, which Arrow wrote, checks
// the two against a third party (real_test.go).

// compactWriter writes Thrift's compact protocol.
type compactWriter struct {
	b    []byte
	last []int // the last field id of each open struct
}

func (w *compactWriter) uvarint(u uint64) { w.b = binary.AppendUvarint(w.b, u) }
func (w *compactWriter) varint(n int64)   { w.uvarint(uint64(n<<1) ^ uint64(n>>63)) }

// field writes a field's header: its id as a delta of 1 to 15 from the last
// one's, or else in the long form, a zigzag varint after the type.
func (w *compactWriter) field(id int, typ byte) {
	k := len(w.last) - 1
	if delta := id - w.last[k]; delta > 0 && delta <= 15 {
		w.b = append(w.b, byte(delta)<<4|typ)
	} else {
		w.b = append(w.b, typ)
		w.varint(int64(id))
	}
	w.last[k] = id
}

// begin opens a struct, as a value of a field or of a list; end closes it.
func (w *compactWriter) begin() { w.last = append(w.last, 0) }
func (w *compactWriter) end() {
	w.b = append(w.b, typeStop)
	w.last = w.last[:len(w.last)-1]
}

func (w *compactWriter) i32(id int, v int64) { w.field(id, typeI32); w.varint(v) }
func (w *compactWriter) i64(id int, v int64) { w.field(id, typeI64); w.varint(v) }
func (w *compactWriter) str(s string)        { w.uvarint(uint64(len(s))); w.b = append(w.b, s...) }
func (w *compactWriter) binary(id int, s string) {
	w.field(id, typeBinary)
	w.str(s)
}
func (w *compactWriter) boolean(id int, v bool) {
	if v {
		w.field(id, typeTrue)
	} else {
		w.field(id, typeFalse)
	}
}

// structField opens a struct as the value of field id.
func (w *compactWriter) structField(id int) { w.field(id, typeStruct); w.begin() }

// list writes the header of a list of n elements of type elem as field id:
// the short form below 15 elements, the long form from 15 on.
func (w *compactWriter) list(id int, elem byte, n int) {
	w.field(id, typeList)
	w.listHeader(elem, n)
}

func (w *compactWriter) listHeader(elem byte, n int) {
	if n < 15 {
		w.b = append(w.b, byte(n)<<4|elem)
		return
	}
	w.b = append(w.b, 0xf0|elem)
	w.uvarint(uint64(n))
}

// compress encodes src as a block of Snappy: a literal for what does not
// repeat, and for a repeat of 4 bytes or more that starts at most 2³² − 1
// bytes back, copies of at most 64 bytes each. used counts the elements of
// each kind: literals, then copies with 1, 2 and 4 bytes of offset.
func compress(src []byte) (block []byte, used [4]int) {
	block = binary.AppendUvarint(nil, uint64(len(src)))
	last := map[uint32]int{} // where each 4 bytes were last seen
	lit := 0                 // where the pending literal starts
	for i := 0; i+4 <= len(src); {
		key := binary.LittleEndian.Uint32(src[i:])
		j, seen := last[key]
		last[key] = i
		if !seen {
			i++
			continue
		}
		n := 4 // the match may run into the bytes it repeats: an overlapping copy
		for i+n < len(src) && src[j+n] == src[i+n] {
			n++
		}
		if i > lit {
			block = literal(block, src[lit:i])
			used[0]++
		}
		for left := n; left > 0; {
			l := min(left, 64)
			var kind int
			block, kind = copyElement(block, i-j, l)
			used[kind]++
			left -= l
		}
		i += n
		lit = i
	}
	if lit < len(src) {
		block = literal(block, src[lit:])
		used[0]++
	}
	return block, used
}

// literal appends a literal element of the bytes lit: the length − 1 in the
// tag below 60, else in the 1 to 4 bytes after a tag of 60 to 63.
func literal(block, lit []byte) []byte {
	n := len(lit) - 1
	switch {
	case n < 60:
		block = append(block, byte(n)<<2)
	case n < 1<<8:
		block = append(block, 60<<2, byte(n))
	case n < 1<<16:
		block = append(block, 61<<2, byte(n), byte(n>>8))
	case n < 1<<24:
		block = append(block, 62<<2, byte(n), byte(n>>8), byte(n>>16))
	default:
		block = append(block, 63<<2, byte(n), byte(n>>8), byte(n>>16), byte(n>>24))
	}
	return append(block, lit...)
}

// copyElement appends a copy of length 1 to 64 from offset, in the shortest
// kind that holds both, and returns its kind, the tag's low two bits: 1 for 4
// to 11 bytes from below 2048, 2 for an offset below 65,536, and 3, an offset
// of 4 bytes, otherwise.
func copyElement(block []byte, offset, length int) ([]byte, int) {
	switch {
	case length >= 4 && length <= 11 && offset < 2048:
		return append(block, byte(offset>>8)<<5|byte(length-4)<<2|1, byte(offset)), 1
	case offset < 1<<16:
		return append(block, byte(length-1)<<2|2, byte(offset), byte(offset>>8)), 2
	}
	return append(block, byte(length-1)<<2|3, byte(offset), byte(offset>>8), byte(offset>>16), byte(offset>>24)), 3
}

// encodeHybrid encodes vals at width: 8 or more equal values in a row as a
// run, the rest bit-packed in groups of 8, the last group padded with zeros.
// A run is shortened at its start to fill a pending group, so groups never
// need padding before the end.
func encodeHybrid(vals []uint32, width int) []byte {
	var b []byte
	var packed []uint32 // values waiting to be bit-packed
	flush := func() {
		if len(packed) == 0 {
			return
		}
		groups := (len(packed) + 7) / 8
		b = binary.AppendUvarint(b, uint64(groups)<<1|1)
		var acc uint64 // bits not yet written, the lowest first
		bits := 0
		for i := range groups * 8 {
			if i < len(packed) {
				acc |= uint64(packed[i]) << bits
			}
			for bits += width; bits >= 8; bits -= 8 {
				b = append(b, byte(acc))
				acc >>= 8
			}
		}
		packed = packed[:0]
	}
	for i := 0; i < len(vals); {
		r := 1
		for i+r < len(vals) && vals[i+r] == vals[i] {
			r++
		}
		fill := (8 - len(packed)%8) % 8 // what the pending group lacks
		if r-fill < 8 {
			packed = append(packed, vals[i:i+r]...)
			i += r
			continue
		}
		packed = append(packed, vals[i:i+fill]...)
		flush()
		b = binary.AppendUvarint(b, uint64(r-fill)<<1)
		for k := range (width + 7) / 8 {
			b = append(b, byte(vals[i]>>(8*k)))
		}
		i += r
	}
	flush()
	return b
}

// plainBytes encodes vals PLAIN: each a length of 4 bytes and its bytes.
func plainBytes(vals []string) []byte {
	var b []byte
	for _, s := range vals {
		b = binary.LittleEndian.AppendUint32(b, uint32(len(s)))
		b = append(b, s...)
	}
	return b
}

// testColumn is a column of strings for writeFile: a null where null is true.
type testColumn struct {
	name     string
	vals     []string
	null     []bool // nil: no nulls
	optional bool
}

// layout is how writeFile stores its columns.
type layout struct {
	groupRows, pageRows int  // rows in a row group and in a data page
	dict                bool // a dictionary page, and pages of indices into it
	mixed               bool // with dict: every second data page PLAIN, as Arrow falls back
	snappy              bool
	v2                  bool // data pages of version 2
	v2Raw               bool // with v2: values not compressed
}

// build writes the pages of cols in layout l after "PAR1", and returns them
// with the footer that describes them, which a test may change before
// assemble encodes it.
func build(cols []testColumn, l layout) ([]byte, *fileMeta) {
	b := []byte(magic)
	rows := len(cols[0].vals)
	m := &fileMeta{rows: int64(rows), schema: []element{{name: "schema", typ: -1, children: int64(len(cols))}}}
	for _, c := range cols {
		rep := int64(required)
		if c.optional {
			rep = optional
		}
		m.schema = append(m.schema, element{name: c.name, typ: byteArray, repetition: rep})
	}
	codec := int64(codecNone)
	if l.snappy {
		codec = codecSnappy
	}
	for start := 0; start < rows || start == 0; start += l.groupRows {
		end := min(start+l.groupRows, rows)
		g := rowGroup{rows: int64(end - start)}
		for _, c := range cols {
			ch := chunk{meta: true, typ: byteArray, codec: codec, path: []string{c.name}, values: int64(end - start)}
			first := len(b)
			index := map[string]uint32{}
			var dict []string
			if l.dict {
				for r := start; r < end; r++ {
					if _, ok := index[c.vals[r]]; !ok && !(c.null != nil && c.null[r]) {
						index[c.vals[r]] = uint32(len(dict))
						dict = append(dict, c.vals[r])
					}
				}
				ch.dict = int64(len(b))
				b = page(b, pageDictionary, len(dict), encodingPlain, nil, plainBytes(dict), l)
			}
			ch.data = int64(len(b))
			for p, k := start, 0; p < end; p, k = p+l.pageRows, k+1 {
				q := min(p+l.pageRows, end)
				var levels, present []uint32
				var vals []string
				for r := p; r < q; r++ {
					null := c.null != nil && c.null[r]
					if c.optional && null {
						levels = append(levels, 0)
					} else if c.optional {
						levels = append(levels, 1)
					}
					if !null {
						vals = append(vals, c.vals[r])
						present = append(present, index[c.vals[r]])
					}
				}
				enc, body := int64(encodingPlain), plainBytes(vals)
				if l.dict && !(l.mixed && k%2 == 1) {
					width := 0
					for len(dict) > 1<<width {
						width++
					}
					enc, body = encodingRLEDictionary, append([]byte{byte(width)}, encodeHybrid(present, width)...)
				}
				var lv []byte
				if c.optional {
					lv = encodeHybrid(levels, 1)
				}
				typ := int64(pageData)
				if l.v2 {
					typ = pageDataV2
				}
				b = page(b, typ, q-p, enc, lv, body, l)
			}
			ch.size = int64(len(b) - first)
			g.chunks = append(g.chunks, ch)
		}
		m.groups = append(m.groups, g)
		if rows == 0 {
			break
		}
	}
	return b, m
}

// page appends a page of type typ to b: its header, then its levels and body
// as the type stores them (dataPage's contract), compressed as l says.
func page(b []byte, typ int64, values int, enc int64, levels, body []byte, l layout) []byte {
	pack := func(p []byte) []byte {
		if l.snappy {
			p, _ = compress(p)
		}
		return p
	}
	var data []byte
	var uncompressed int
	switch {
	case typ == pageDataV2:
		vals := body
		if !l.v2Raw {
			vals = pack(body)
		}
		data, uncompressed = append(slices.Clone(levels), vals...), len(levels)+len(body)
	case levels != nil:
		raw := append(binary.LittleEndian.AppendUint32(nil, uint32(len(levels))), levels...)
		raw = append(raw, body...)
		data, uncompressed = pack(raw), len(raw)
	default:
		data, uncompressed = pack(body), len(body)
	}
	w := compactWriter{}
	w.begin()
	w.i32(1, typ)
	w.i32(2, int64(uncompressed))
	w.i32(3, int64(len(data)))
	switch typ {
	case pageData:
		w.structField(5)
		w.i32(1, int64(values))
		w.i32(2, enc)
		w.i32(3, encodingRLE)
		w.i32(4, encodingRLE)
		w.end()
	case pageDictionary:
		w.structField(7)
		w.i32(1, int64(values))
		w.i32(2, enc)
		w.boolean(3, false) // is_sorted
		w.end()
	case pageDataV2:
		w.structField(8)
		w.i32(1, int64(values))
		w.i32(2, 0) // num_nulls, which the reader does not need
		w.i32(3, int64(values))
		w.i32(4, enc)
		w.i32(5, int64(len(levels)))
		w.i32(6, 0)
		if l.v2Raw { // is_compressed: true is its default, so only false is written
			w.boolean(7, false)
		}
		w.end()
	}
	w.end()
	return append(append(b, w.b...), data...)
}

// assemble returns the file of pages and footer m: the pages, the footer in
// the compact protocol, its length, and "PAR1". The footer holds the fields
// that the reader skips too: a version, the encodings, sizes and statistics
// of each chunk, key-value metadata and created_by, and a field of an id from
// a later version of the format.
func assemble(pages []byte, m *fileMeta) []byte {
	w := compactWriter{}
	w.begin()
	w.i32(1, 2) // version
	w.list(2, typeStruct, len(m.schema))
	for i, e := range m.schema {
		w.begin()
		if e.typ >= 0 {
			w.i32(1, e.typ)
		}
		if i > 0 { // the root has no repetition
			w.i32(3, e.repetition)
		}
		w.binary(4, e.name)
		if e.children > 0 {
			w.i32(5, e.children)
		}
		w.end()
	}
	w.i64(3, m.rows)
	w.list(4, typeStruct, len(m.groups))
	for _, g := range m.groups {
		w.begin()
		w.list(1, typeStruct, len(g.chunks))
		for _, c := range g.chunks {
			w.begin()
			if c.external {
				w.binary(1, "elsewhere.parquet")
			}
			w.i64(2, c.data) // file_offset, deprecated
			if c.meta {
				w.structField(3)
				w.i32(1, c.typ)
				w.list(2, typeI32, 3) // encodings
				w.varint(encodingPlain)
				w.varint(encodingRLE)
				w.varint(encodingRLEDictionary)
				w.list(3, typeBinary, len(c.path))
				for _, p := range c.path {
					w.str(p)
				}
				w.i32(4, c.codec)
				w.i64(5, c.values)
				w.i64(6, c.size) // total_uncompressed_size, which the reader does not need
				w.i64(7, c.size)
				w.i64(9, c.data)
				if c.dict > 0 {
					w.i64(11, c.dict)
				}
				w.structField(12) // statistics
				w.binary(5, "max")
				w.binary(6, "min")
				w.end()
				w.end()
			}
			w.end()
		}
		w.i64(2, 0) // total_byte_size
		w.i64(3, g.rows)
		w.end()
	}
	w.list(5, typeStruct, 1) // key_value_metadata
	w.begin()
	w.binary(1, "ARROW:schema")
	w.binary(2, "…")
	w.end()
	w.binary(6, "llm test writer")
	w.field(40, typeMap) // a field of a later version: a map of 2 entries, string to list of i32
	w.uvarint(2)
	w.b = append(w.b, typeBinary<<4|typeList)
	for _, k := range []string{"a", "b"} {
		w.str(k)
		w.listHeader(typeI32, 1)
		w.varint(7)
	}
	w.end()
	file := append(slices.Clone(pages), w.b...)
	file = binary.LittleEndian.AppendUint32(file, uint32(len(w.b)))
	return append(file, magic...)
}

// writeFile returns the Parquet file of cols in layout l.
func writeFile(cols []testColumn, l layout) []byte { return assemble(build(cols, l)) }
