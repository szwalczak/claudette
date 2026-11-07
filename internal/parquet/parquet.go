// Package parquet reads one column of strings from a Parquet file: as much of
// the format as the one file of PolishStories needs (D2 and derivation 9 of
// tasks/08-tinystories.md). That is a flat schema, its footer and page headers
// in Thrift's compact protocol (thrift.go), pages compressed by Snappy
// (snappy.go) or not at all, dictionary pages and data pages of versions 1 and
// 2, PLAIN and dictionary-encoded values, and definition levels and indices in
// the hybrid of run-length and bit-packed runs (hybrid.go).
//
// A file to read comes from the network, so every length, count and offset in
// it is checked before it is used: any bytes give strings or an error, never a
// panic, and nothing is allocated beyond a bound that the file's size sets.
package parquet

import (
	"encoding/binary"
	"fmt"
	"io"
	"slices"
)

// magic starts and ends every Parquet file.
const magic = "PAR1"

// Parquet's enums, as far as this reader needs them.
const (
	byteArray = 6 // the physical type of a string

	required, optional = 0, 1 // the repetition of a column; 2, repeated, is not flat

	codecNone, codecSnappy = 0, 1

	pageData, pageDictionary, pageDataV2 = 0, 2, 3

	encodingPlain, encodingPlainDictionary, encodingRLE, encodingRLEDictionary = 0, 2, 3, 8
)

// maxRowsPerByte bounds the rows a file may claim, so that what a read
// allocates is bounded by the file's size: a row costs a string header of 16
// bytes, and a crafted run of the hybrid could claim 2⁶³ nulls in a few bytes.
// A file of n bytes may hold 8n rows, as many as a column of one bit a row;
// only runs of one repeated value or of nulls hold more, and a column of text
// is not that.
const maxRowsPerByte = 8

// ReadStrings returns the values of the column named column in the Parquet
// file r of size bytes: one string per row, in the file's order, a null as "".
//
// Contract:
//   - the column is a leaf of a flat schema, of the physical type BYTE_ARRAY,
//     required or optional
//   - every row group's chunk of the column is read, uncompressed or Snappy;
//     no other column's bytes are read
//   - the rows are checked against the footer: the row groups sum to the file's
//     rows, each chunk holds a value or a null for each row of its group, and
//     the pages of a chunk hold exactly its values
//   - the strings are not checked: a value need not be valid UTF-8
//   - the strings of a page share one copy of its bytes, and those of a
//     dictionary page are shared by every row that refers to them
//   - errors, never a panic: a file that is not Parquet, what this reader does
//     not support (a nested schema, another codec or encoding, a chunk in
//     another file), a footer or page that does not parse, and any length,
//     offset or count that points outside the file or disagrees with another;
//     each error starts with "parquet: "
//   - allocates at most a few hundred times size, whatever the file claims
//     (maxRowsPerByte, and the checks of snappy and hybrid)
func ReadStrings(r io.ReaderAt, size int64, column string) ([]string, error) {
	out, err := readStrings(r, size, column)
	if err != nil {
		return nil, fmt.Errorf("parquet: %w", err)
	}
	return out, nil
}

func readStrings(r io.ReaderAt, size int64, column string) ([]string, error) {
	m, err := readFooter(r, size)
	if err != nil {
		return nil, err
	}
	leaf, maxDef, err := m.column(column)
	if err != nil {
		return nil, err
	}
	out := make([]string, 0, m.rows)
	for g, rg := range m.groups {
		if leaf >= len(rg.chunks) {
			return nil, fmt.Errorf("row group %d has %d columns, want at least %d", g, len(rg.chunks), leaf+1)
		}
		c := rg.chunks[leaf]
		switch {
		case c.external || !c.meta:
			return nil, fmt.Errorf("row group %d: column %q is in another file, or has no metadata", g, column)
		case !slices.Equal(c.path, []string{column}) || c.typ != byteArray:
			return nil, fmt.Errorf("row group %d: the chunk of column %q is of %q and of type %d", g, column, c.path, c.typ)
		case rg.rows < 0 || c.values != rg.rows || c.values > m.rows-int64(len(out)):
			return nil, fmt.Errorf("row group %d: %d values in %d rows, with %d of the file's %d left", g, c.values, rg.rows, m.rows-int64(len(out)), m.rows)
		}
		b, err := c.bytes(r, m.dataEnd)
		if err != nil {
			return nil, fmt.Errorf("row group %d: %w", g, err)
		}
		if out, err = readPages(out, b, c, maxDef); err != nil {
			return nil, fmt.Errorf("row group %d: %w", g, err)
		}
	}
	if int64(len(out)) != m.rows {
		return nil, fmt.Errorf("%d rows in the row groups, %d in the footer", len(out), m.rows)
	}
	return out, nil
}

// fileMeta is what this reader takes from a file's footer, its FileMetaData.
type fileMeta struct {
	rows    int64
	schema  []element
	groups  []rowGroup
	dataEnd int64 // where the footer starts: every page lies before it
}

// element is a SchemaElement: one node of the schema's tree, in depth-first
// order, the root first.
type element struct {
	name                      string
	typ, repetition, children int64
}

// rowGroup is a RowGroup: its rows, and a chunk of each column.
type rowGroup struct {
	rows   int64
	chunks []chunk
}

// chunk is a ColumnChunk with its ColumnMetaData: where its pages are, and
// how they are stored.
type chunk struct {
	external   bool // the pages are in another file (file_path)
	meta       bool // the ColumnMetaData is there
	typ, codec int64
	path       []string // the column's names from the root, one for a flat schema
	values     int64    // values and nulls
	size       int64    // the bytes of every page with its header
	data, dict int64    // the offsets of the first data page, and of the dictionary page or 0
}

// readFooter reads and parses the footer of the file r of size bytes: "PAR1",
// the pages, the footer, its length as 4 bytes little-endian, and "PAR1".
func readFooter(r io.ReaderAt, size int64) (*fileMeta, error) {
	if size < 2*int64(len(magic))+4 {
		return nil, fmt.Errorf("%d bytes is too short for a Parquet file", size)
	}
	var head [4]byte
	var tail [8]byte
	if err := readAt(r, head[:], 0); err != nil {
		return nil, err
	}
	if err := readAt(r, tail[:], size-8); err != nil {
		return nil, err
	}
	if string(head[:]) != magic || string(tail[4:]) != magic {
		return nil, fmt.Errorf("not a Parquet file: it starts with %q and ends with %q", head, tail[4:])
	}
	n := int64(binary.LittleEndian.Uint32(tail[:4]))
	if n > size-12 {
		return nil, fmt.Errorf("a footer of %d bytes in a file of %d", n, size)
	}
	m := &fileMeta{dataEnd: size - 8 - n}
	b := make([]byte, n)
	if err := readAt(r, b, m.dataEnd); err != nil {
		return nil, err
	}
	d := decoder{b: b}
	d.fields(typeStruct, func(id int, typ byte) bool {
		switch id {
		case 2:
			for range d.list(typ, typeStruct) {
				m.schema = append(m.schema, d.element())
			}
		case 4:
			for range d.list(typ, typeStruct) {
				m.groups = append(m.groups, d.rowGroup())
			}
		default:
			return d.i64s(id, typ, map[int]*int64{3: &m.rows})
		}
		return true
	})
	switch {
	case d.err != nil:
		return nil, fmt.Errorf("footer: %w", d.err)
	case m.rows < 0 || m.rows > maxRowsPerByte*size:
		return nil, fmt.Errorf("%d rows in a file of %d bytes, want at most %d a byte", m.rows, size, maxRowsPerByte)
	}
	return m, nil
}

// readAt reads len(b) bytes of r at off: an error unless it reads them all.
// io.ReaderAt may return io.EOF with every byte read, at the end of r.
func readAt(r io.ReaderAt, b []byte, off int64) error {
	n, err := r.ReadAt(b, off)
	switch {
	case n == len(b):
		return nil
	case err == nil || err == io.EOF:
		return io.ErrUnexpectedEOF
	}
	return err
}

// The readers of the structs of the footer and of a page header take the
// fields this reader needs and leave the rest to skip. The field ids are
// those of parquet.thrift, in the format's repository.

func (d *decoder) element() element {
	e := element{typ: -1} // a node without a type is a group
	d.fields(typeStruct, func(id int, typ byte) bool {
		if id == 4 {
			e.name = string(d.binary(typ))
			return true
		}
		return d.i32s(id, typ, map[int]*int64{1: &e.typ, 3: &e.repetition, 5: &e.children})
	})
	return e
}

func (d *decoder) rowGroup() rowGroup {
	var g rowGroup
	d.fields(typeStruct, func(id int, typ byte) bool {
		if id == 1 {
			for range d.list(typ, typeStruct) {
				g.chunks = append(g.chunks, d.chunk())
			}
			return true
		}
		return d.i64s(id, typ, map[int]*int64{3: &g.rows})
	})
	return g
}

func (d *decoder) chunk() chunk {
	var c chunk
	d.fields(typeStruct, func(id int, typ byte) bool {
		switch id {
		case 1: // file_path, whose value is skipped
			c.external = true
		case 3: // meta_data, a ColumnMetaData
			c.meta = true
			d.fields(typ, func(id int, typ byte) bool {
				if id == 3 {
					for range d.list(typ, typeBinary) {
						c.path = append(c.path, string(d.binary(typeBinary)))
					}
					return true
				}
				return d.i32s(id, typ, map[int]*int64{1: &c.typ, 4: &c.codec}) ||
					d.i64s(id, typ, map[int]*int64{5: &c.values, 7: &c.size, 9: &c.data, 11: &c.dict})
			})
			return true
		}
		return false
	})
	return c
}

// column returns the index of the column named name among the leaves of a
// flat schema, and its greatest definition level: 0 if it is required, 1 if it
// is optional, so that a level of 0 is a null.
func (m *fileMeta) column(name string) (leaf, maxDef int, err error) {
	if len(m.schema) == 0 || m.schema[0].children != int64(len(m.schema)-1) {
		return 0, 0, fmt.Errorf("the schema is not flat")
	}
	for _, e := range m.schema[1:] {
		if e.children != 0 {
			return 0, 0, fmt.Errorf("the schema is not flat: %q has %d children", e.name, e.children)
		}
	}
	for i, e := range m.schema[1:] {
		switch {
		case e.name != name:
			continue
		case e.typ != byteArray:
			return 0, 0, fmt.Errorf("column %q is of type %d, not BYTE_ARRAY", name, e.typ)
		case e.repetition == required:
			return i, 0, nil
		case e.repetition == optional:
			return i, 1, nil
		}
		return 0, 0, fmt.Errorf("column %q is repeated", name)
	}
	return 0, 0, fmt.Errorf("no column %q", name)
}

// bytes reads the pages of c from r, each with its header: c.size bytes from
// its dictionary page, or its first data page if it has none. They must lie
// between the first "PAR1" and end, the start of the footer.
func (c chunk) bytes(r io.ReaderAt, end int64) ([]byte, error) {
	start := c.data
	if c.dict > 0 && c.dict < start {
		start = c.dict
	}
	if start < int64(len(magic)) || c.size < 0 || c.size > end-start {
		return nil, fmt.Errorf("%d bytes of pages at %d, outside the pages' [4, %d)", c.size, start, end)
	}
	b := make([]byte, c.size)
	return b, readAt(r, b, start)
}

// pageHeader is a PageHeader, with the fields this reader needs of its
// DataPageHeader, DictionaryPageHeader or DataPageHeaderV2.
type pageHeader struct {
	typ                      int64
	uncompressed, compressed int64 // the page's bytes, without its header
	values                   int64 // values and nulls, or a dictionary's values
	encoding                 int64 // of the values
	levelEncoding            int64 // of the definition levels, version 1
	defBytes, repBytes       int64 // the levels' bytes, version 2
	compressedV2             bool  // whether the values are compressed, version 2
}

func (d *decoder) pageHeader() pageHeader {
	h := pageHeader{typ: -1, compressedV2: true}
	headers := map[int]map[int]*int64{ // the integer fields of the header of each type of page
		5: {1: &h.values, 2: &h.encoding, 3: &h.levelEncoding},            // DataPageHeader
		7: {1: &h.values, 2: &h.encoding},                                 // DictionaryPageHeader
		8: {1: &h.values, 4: &h.encoding, 5: &h.defBytes, 6: &h.repBytes}, // DataPageHeaderV2
	}
	d.fields(typeStruct, func(id int, typ byte) bool {
		fields, ok := headers[id]
		if !ok {
			return d.i32s(id, typ, map[int]*int64{1: &h.typ, 2: &h.uncompressed, 3: &h.compressed})
		}
		d.fields(typ, func(sub int, typ byte) bool {
			if id == 8 && sub == 7 { // is_compressed
				h.compressedV2 = d.boolean(typ)
				return true
			}
			return d.i32s(sub, typ, fields)
		})
		return true
	})
	return h
}

// readPages appends to out the values of the chunk c whose pages are b: a
// dictionary page perhaps, then data pages until they hold c.values values and
// nulls. Bytes after them are ignored. maxDef is the column's greatest
// definition level.
func readPages(out []string, b []byte, c chunk, maxDef int) ([]string, error) {
	var dict []string
	hasDict := false
	for p, read := 0, int64(0); read < c.values; p++ {
		d := decoder{b: b}
		h := d.pageHeader()
		if h.compressed < 0 { // a negative h.uncompressed fails decompress's check
			d.failf("a page of %d bytes", h.compressed)
		}
		page := d.bytes(uint64(h.compressed))
		if d.err != nil {
			return nil, fmt.Errorf("page %d: %w", p, d.err)
		}
		b = d.b
		var err error
		switch h.typ {
		case pageDictionary:
			if hasDict || read > 0 {
				return nil, fmt.Errorf("page %d: a dictionary page after the first page", p)
			}
			if h.encoding != encodingPlain && h.encoding != encodingPlainDictionary { // the second, deprecated, means PLAIN here
				return nil, fmt.Errorf("page %d: a dictionary in encoding %d, want PLAIN", p, h.encoding)
			}
			var data []byte
			if data, err = decompress(c.codec, page, h.uncompressed); err == nil {
				dict, err = plain(data, h.values)
			}
			hasDict = true
		case pageData, pageDataV2:
			if h.values <= 0 || h.values > c.values-read {
				return nil, fmt.Errorf("page %d: %d values, with %d of the chunk's %d left", p, h.values, c.values-read, c.values)
			}
			out, err = dataPage(out, page, h, c.codec, maxDef, dict, hasDict)
			read += h.values
		default:
			err = fmt.Errorf("a page of type %d", h.typ)
		}
		if err != nil {
			return nil, fmt.Errorf("page %d: %w", p, err)
		}
	}
	return out, nil
}

// dataPage appends to out the h.values values and nulls of a data page:
//   - version 1: the page is compressed whole, and holds the definition levels
//     behind a length of 4 bytes, little-endian, then the values;
//   - version 2: the repetition and definition levels come first,
//     uncompressed, in h.repBytes and h.defBytes bytes, and then the values,
//     compressed unless h.compressedV2 is false.
//
// A column without nulls (maxDef = 0) stores no definition levels, and a flat
// one no repetition levels: version 2 skips any it finds.
func dataPage(out []string, page []byte, h pageHeader, codec int64, maxDef int, dict []string, hasDict bool) ([]string, error) {
	var levels, data []byte // the definition levels, if maxDef > 0, and the values
	var err error
	if h.typ == pageData {
		if data, err = decompress(codec, page, h.uncompressed); err != nil {
			return nil, err
		}
		if maxDef > 0 {
			if h.levelEncoding != encodingRLE {
				return nil, fmt.Errorf("definition levels in encoding %d, want RLE (%d)", h.levelEncoding, encodingRLE)
			}
			if len(data) < 4 || int64(binary.LittleEndian.Uint32(data)) > int64(len(data)-4) {
				return nil, fmt.Errorf("definition levels: %w", errEnd)
			}
			n := 4 + int(binary.LittleEndian.Uint32(data))
			levels, data = data[4:n], data[n:]
		}
	} else {
		levelBytes := h.repBytes + h.defBytes
		if h.repBytes < 0 || h.defBytes < 0 || levelBytes > int64(len(page)) {
			return nil, fmt.Errorf("levels of %d and %d bytes in a page of %d", h.repBytes, h.defBytes, len(page))
		}
		if maxDef > 0 {
			levels = page[h.repBytes:levelBytes]
		}
		if !h.compressedV2 {
			codec = codecNone
		}
		if data, err = decompress(codec, page[levelBytes:], h.uncompressed-levelBytes); err != nil {
			return nil, err
		}
	}

	present := int(h.values) // the values that are not null
	var defs []uint32
	if maxDef > 0 {
		if defs, err = hybrid(levels, 1, int(h.values)); err != nil {
			return nil, fmt.Errorf("definition levels: %w", err)
		}
		present = 0
		for _, l := range defs {
			if l > 1 {
				return nil, fmt.Errorf("a definition level of %d, want at most 1", l)
			}
			present += int(l)
		}
	}
	vals, err := values(data, h.encoding, present, dict, hasDict)
	if err != nil {
		return nil, err
	}
	if maxDef == 0 {
		return append(out, vals...), nil
	}
	for _, l := range defs {
		s := "" // a null
		if l == 1 {
			s, vals = vals[0], vals[1:]
		}
		out = append(out, s)
	}
	return out, nil
}

// decompress returns the n bytes that page holds under codec: the page itself
// uncompressed, or decoded by snappy.
func decompress(codec int64, page []byte, n int64) ([]byte, error) {
	data := page
	switch codec {
	case codecNone:
	case codecSnappy:
		var err error
		if data, err = snappy(page); err != nil {
			return nil, err
		}
	default:
		return nil, fmt.Errorf("codec %d, want none (%d) or Snappy (%d)", codec, codecNone, codecSnappy)
	}
	if int64(len(data)) != n {
		return nil, fmt.Errorf("a page of %d bytes, want %d", len(data), n)
	}
	return data, nil
}

// values decodes the n values of a page from data, in encoding:
//   - PLAIN, by plain;
//   - PLAIN_DICTIONARY or RLE_DICTIONARY: a byte of bit width, then n indices
//     into the chunk's dictionary in the hybrid.
func values(data []byte, encoding int64, n int, dict []string, hasDict bool) ([]string, error) {
	switch encoding {
	case encodingPlain:
		return plain(data, int64(n))
	case encodingPlainDictionary, encodingRLEDictionary:
		if !hasDict {
			return nil, fmt.Errorf("a page in encoding %d without a dictionary", encoding)
		}
		if len(data) == 0 {
			return nil, fmt.Errorf("indices: %w", errEnd)
		}
		idx, err := hybrid(data[1:], int(data[0]), n)
		if err != nil {
			return nil, fmt.Errorf("indices: %w", err)
		}
		vals := make([]string, n)
		for i, k := range idx {
			if int64(k) >= int64(len(dict)) {
				return nil, fmt.Errorf("index %d into a dictionary of %d", k, len(dict))
			}
			vals[i] = dict[k]
		}
		return vals, nil
	}
	return nil, fmt.Errorf("values in encoding %d, want PLAIN or a dictionary's", encoding)
}

// plain reads n PLAIN strings, which data must hold exactly: each a length of 4
// bytes, little-endian, and its bytes. The strings share one copy of data.
func plain(data []byte, n int64) ([]string, error) {
	if n < 0 || n > int64(len(data)/4) {
		return nil, fmt.Errorf("%d strings in %d bytes", n, len(data))
	}
	s := string(data)
	out := make([]string, n)
	off := 0
	for i := range out {
		if len(s)-off < 4 {
			return nil, fmt.Errorf("string %d of %d: %w", i, n, errEnd)
		}
		l := int64(binary.LittleEndian.Uint32(data[off:]))
		off += 4
		if l > int64(len(s)-off) {
			return nil, fmt.Errorf("string %d of %d: %d bytes with %d left", i, n, l, len(s)-off)
		}
		out[i], off = s[off:off+int(l)], off+int(l)
	}
	if off != len(s) {
		return nil, fmt.Errorf("%d bytes after %d strings", len(s)-off, n)
	}
	return out, nil
}
