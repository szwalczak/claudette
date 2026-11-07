package parquet

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"maps"
	"slices"
	"strings"
	"testing"
)

// columns returns the two columns of a file shaped like PolishStories': a
// Prompt and a Story for each of n rows, optional, with a null Story in every
// seventh row if nulls is true, and the values repeating so that a dictionary
// has something to share. stories is what ReadStrings should give of Story.
func columns(n int, nulls bool) (cols []testColumn, stories []string) {
	prompt := testColumn{name: "Prompt", optional: true}
	story := testColumn{name: "Story", optional: true, null: make([]bool, n)}
	for r := range n {
		prompt.vals = append(prompt.vals, fmt.Sprintf("napisz bajkę %d", r))
		s := fmt.Sprintf("Dawno, dawno temu żył smok numer %d. 🌸", r%5)
		if r%11 == 3 {
			s = "" // an empty story, which is not a null
		}
		story.vals = append(story.vals, s)
		story.null[r] = nulls && r%7 == 6
		if story.null[r] {
			s = ""
		}
		stories = append(stories, s)
	}
	return []testColumn{prompt, story}, stories
}

// layouts are the shapes of file that the tests and the fuzz seeds write.
var layouts = map[string]layout{
	"one group, one page":             {groupRows: 100, pageRows: 100},
	"groups and pages":                {groupRows: 10, pageRows: 3},
	"dictionary":                      {groupRows: 10, pageRows: 4, dict: true},
	"dictionary, then plain":          {groupRows: 20, pageRows: 3, dict: true, mixed: true},
	"snappy":                          {groupRows: 10, pageRows: 4, snappy: true},
	"snappy, dictionary":              {groupRows: 1000, pageRows: 1000, snappy: true, dict: true},
	"v2":                              {groupRows: 10, pageRows: 4, v2: true},
	"v2, snappy, dictionary":          {groupRows: 10, pageRows: 4, v2: true, snappy: true, dict: true},
	"v2, snappy, values uncompressed": {groupRows: 10, pageRows: 4, v2: true, snappy: true, v2Raw: true},
}

// TestReadStrings reads both columns of a file in every layout, with and
// without nulls, and a required column, and files of one row and of none.
func TestReadStrings(t *testing.T) {
	for name, l := range layouts {
		for _, nulls := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s, nulls %v", name, nulls), func(t *testing.T) {
				cols, stories := columns(23, nulls)
				file := writeFile(cols, l)
				for _, c := range []struct {
					name string
					want []string
				}{{"Story", stories}, {"Prompt", cols[0].vals}} {
					got, err := ReadStrings(bytes.NewReader(file), int64(len(file)), c.name)
					if err != nil || !slices.Equal(got, c.want) {
						t.Errorf("%s: %q, err %v; want %q", c.name, got, err, c.want)
					}
				}
			})
		}
	}
	for _, n := range []int{0, 1} {
		cols, stories := columns(n, false)
		cols[1].optional = false
		for name, l := range map[string]layout{"plain": layouts["groups and pages"], "dictionary": layouts["v2, snappy, dictionary"]} {
			file := writeFile(cols, l)
			got, err := ReadStrings(bytes.NewReader(file), int64(len(file)), "Story")
			if err != nil || !slices.Equal(got, stories) {
				t.Errorf("%s, %d rows, required: %q, err %v; want %q", name, n, got, err, stories)
			}
		}
	}
}

// TestReadStringsErrors: what this reader does not read, and footers that
// disagree with themselves or with the pages, are errors that say so.
func TestReadStringsErrors(t *testing.T) {
	cols, _ := columns(23, true)
	tests := []struct {
		name   string
		l      layout
		column string
		change func(pages []byte, m *fileMeta) []byte // the pages to write, perhaps changed
		want   string
	}{
		{name: "no such column", column: "Title", want: "no column \"Title\""},
		{name: "not a string", change: func(p []byte, m *fileMeta) []byte { m.schema[2].typ = 1; return p }, want: "of type 1, not BYTE_ARRAY"},
		{name: "repeated", change: func(p []byte, m *fileMeta) []byte { m.schema[2].repetition = 2; return p }, want: "is repeated"},
		{name: "a group in the schema", change: func(p []byte, m *fileMeta) []byte { m.schema[1].children = 1; return p }, want: "not flat"},
		{name: "a root with fewer children", change: func(p []byte, m *fileMeta) []byte { m.schema[0].children = 1; return p }, want: "not flat"},
		{name: "a root with more children", change: func(p []byte, m *fileMeta) []byte { m.schema[0].children = 3; return p }, want: "not flat"},
		{name: "rows of the footer", change: func(p []byte, m *fileMeta) []byte { m.rows++; return p }, want: "23 rows in the row groups, 24 in the footer"},
		{name: "rows of a group", change: func(p []byte, m *fileMeta) []byte { m.groups[1].rows--; return p }, want: "row group 1: 10 values in 9 rows"},
		{name: "more rows in the groups than the file", change: func(p []byte, m *fileMeta) []byte {
			m.groups[2].rows += 100
			m.groups[2].chunks[1].values += 100
			return p
		}, want: "row group 2: 103 values in 103 rows, with 3 of the file's 23 left"},
		{name: "values of a chunk", change: func(p []byte, m *fileMeta) []byte { m.groups[0].chunks[1].values--; return p }, want: "row group 0: 9 values in 10 rows"},
		{name: "more rows than a byte holds", change: func(p []byte, m *fileMeta) []byte { m.rows = 1 << 40; return p }, want: "want at most 8 a byte"},
		{name: "a chunk in another file", change: func(p []byte, m *fileMeta) []byte { m.groups[2].chunks[1].external = true; return p }, want: "in another file"},
		{name: "a chunk without metadata", change: func(p []byte, m *fileMeta) []byte { m.groups[2].chunks[1].meta = false; return p }, want: "no metadata"},
		{name: "a chunk of another column", change: func(p []byte, m *fileMeta) []byte { m.groups[0].chunks[1].path = []string{"Prompt"}; return p }, want: "is of [\"Prompt\"]"},
		{name: "a group without the column", change: func(p []byte, m *fileMeta) []byte { m.groups[0].chunks = m.groups[0].chunks[:1]; return p }, want: "has 1 columns"},
		{name: "another codec", change: func(p []byte, m *fileMeta) []byte { m.groups[0].chunks[1].codec = 2; return p }, want: "codec 2"},
		{name: "pages past the footer", change: func(p []byte, m *fileMeta) []byte { m.groups[0].chunks[1].size = int64(len(p)); return p }, want: "outside the pages"},
		{name: "pages in the magic", change: func(p []byte, m *fileMeta) []byte { m.groups[0].chunks[1].data = 2; return p }, want: "outside the pages"},
		{name: "a page cut short", change: func(p []byte, m *fileMeta) []byte { m.groups[0].chunks[1].size -= 3; return p }, want: "page 2: unexpected end"},
		{
			name: "a page of another type", l: layout{groupRows: 10, pageRows: 4},
			change: func(p []byte, m *fileMeta) []byte {
				p[m.groups[0].chunks[1].data+1] = 2 // the page type, the first field's value, 1 in zigzag form: an index page
				return p
			},
			want: "page 0: a page of type 1",
		},
		{name: "not Parquet at the start", change: func(p []byte, m *fileMeta) []byte { p[0] = 'X'; return p }, want: "not a Parquet file"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			l := tt.l
			if l.groupRows == 0 {
				l = layout{groupRows: 10, pageRows: 4}
			}
			pages, m := build(cols, l)
			if tt.change != nil {
				pages = tt.change(pages, m)
			}
			file := assemble(pages, m)
			column := tt.column
			if column == "" {
				column = "Story"
			}
			got, err := ReadStrings(bytes.NewReader(file), int64(len(file)), column)
			if err == nil || !strings.HasPrefix(err.Error(), "parquet: ") || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("%q, err %v; want an error with %q", got, err, tt.want)
			}
		})
	}
}

// TestReadStringsDamaged: a file cut anywhere is an error, and a file with any
// one byte changed is an error or strings, never a panic.
func TestReadStringsDamaged(t *testing.T) {
	cols, _ := columns(23, true)
	for name, l := range layouts {
		file := writeFile(cols, l)
		for n := range len(file) {
			if _, err := ReadStrings(bytes.NewReader(file[:n]), int64(n), "Story"); err == nil {
				t.Errorf("%s: the first %d of %d bytes read without an error", name, n, len(file))
			}
		}
		for i := range file {
			b := slices.Clone(file)
			b[i] ^= 0x55
			ReadStrings(bytes.NewReader(b), int64(len(b)), "Story")
		}
	}
}

// TestReadStringsFrame: the frame of a file, "PAR1", the pages, the footer, its
// length and "PAR1", is checked before the footer is parsed.
func TestReadStringsFrame(t *testing.T) {
	for _, tt := range []struct{ file, want string }{
		{"PAR1\x00\x00\x00PAR1", "11 bytes is too short"},
		{"PAR1\x00\x00\x00\x00PAR2", "not a Parquet file"},
		{"PAR1\x00\x00\x00\x00PAR1", "footer: unexpected end"},
		{"PAR1\x01\x00\x00\x00PAR1", "a footer of 1 bytes in a file of 12"},
	} {
		got, err := ReadStrings(strings.NewReader(tt.file), int64(len(tt.file)), "Story")
		if err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("%q: %q, err %v; want an error with %q", tt.file, got, err, tt.want)
		}
	}
}

// TestDataPageV2RepetitionLevels: a page of version 2 with repetition levels
// before its definition levels, which a flat column does not need, is read past
// them.
func TestDataPageV2RepetitionLevels(t *testing.T) {
	rep, def := []byte{0xff, 0xff}, encodeHybrid([]uint32{1, 0, 1}, 1)
	page := slices.Concat(rep, def, plainBytes([]string{"a", "c"}))
	h := pageHeader{typ: pageDataV2, values: 3, repBytes: 2, defBytes: int64(len(def)), uncompressed: int64(len(page)), compressedV2: true}
	got, err := dataPage(nil, page, h, codecNone, 1, nil, false)
	if want := []string{"a", "", "c"}; err != nil || !slices.Equal(got, want) {
		t.Errorf("%q, err %v; want %q", got, err, want)
	}
}

// TestReadStringsReader: a reader shorter than the size it is given, and one
// that fails, are errors that wrap what the reader said.
func TestReadStringsReader(t *testing.T) {
	cols, _ := columns(23, true)
	file := writeFile(cols, layouts["groups and pages"])
	errRead := errors.New("a disk that fails")
	for _, tt := range []struct {
		name string
		r    io.ReaderAt
		size int64
		want error
	}{
		{"shorter than its size", bytes.NewReader(file), int64(len(file)) + 1, io.ErrUnexpectedEOF},
		{"a reader that fails", failingReader{errRead}, int64(len(file)), errRead},
	} {
		if got, err := ReadStrings(tt.r, tt.size, "Story"); !errors.Is(err, tt.want) {
			t.Errorf("%s: %q, err %v; want %v", tt.name, got, err, tt.want)
		}
	}
}

// failingReader is a reader whose every read fails with err.
type failingReader struct{ err error }

func (r failingReader) ReadAt([]byte, int64) (int, error) { return 0, r.err }

// TestPageErrors: pages whose levels, indices or strings are wrong.
func TestPageErrors(t *testing.T) {
	plainABC := plainBytes([]string{"a", "b", "c"})
	levels := func(ls ...uint32) []byte {
		body := encodeHybrid(ls, 1)
		return append([]byte{byte(len(body)), 0, 0, 0}, body...)
	}
	v1 := pageHeader{typ: pageData, values: 3, levelEncoding: encodingRLE}
	tests := []struct {
		name    string
		page    []byte
		h       pageHeader
		maxDef  int
		dict    []string
		hasDict bool
		want    string
	}{
		{name: "a level of 2", page: append([]byte{2, 0, 0, 0, 3 << 1, 2}, plainABC...), h: v1, maxDef: 1, want: "a definition level of 2"},
		{name: "levels in BIT_PACKED", page: append(levels(1, 1, 1), plainABC...), h: pageHeader{typ: pageData, values: 3, levelEncoding: 4}, maxDef: 1, want: "encoding 4, want RLE"},
		{name: "levels past the page", page: []byte{2, 0, 0, 0, 1}, h: v1, maxDef: 1, want: "definition levels: unexpected end"},
		{name: "fewer strings than levels", page: append(levels(1, 1, 1), plainBytes([]string{"abcdefgh", "b"})...), h: v1, maxDef: 1, want: "string 2 of 3"},
		{name: "bytes after the strings", page: append(plainABC, 0), h: v1, want: "1 bytes after 3 strings"},
		{name: "a string past the page", page: []byte{9, 0, 0, 0, 'a', 0, 0, 0, 0, 0, 0, 0}, h: v1, want: "9 bytes with 8 left"},
		{name: "indices without a dictionary", page: []byte{1, 6, 0}, h: pageHeader{typ: pageData, values: 3, encoding: encodingRLEDictionary}, want: "without a dictionary"},
		{name: "an index past the dictionary", page: []byte{2, 6, 2}, h: pageHeader{typ: pageData, values: 3, encoding: encodingRLEDictionary}, dict: []string{"a", "b"}, hasDict: true, want: "index 2 into a dictionary of 2"},
		{name: "no bit width", page: nil, h: pageHeader{typ: pageData, values: 3, encoding: encodingPlainDictionary}, hasDict: true, want: "indices: unexpected end"},
		{name: "another encoding", page: plainABC, h: pageHeader{typ: pageData, values: 3, encoding: 7}, want: "encoding 7, want PLAIN"},
		{name: "v2 levels past the page", page: plainABC, h: pageHeader{typ: pageDataV2, values: 3, defBytes: 16, uncompressed: 200}, maxDef: 1, want: "levels of 0 and 16 bytes in a page of 15"},
		{name: "v2 levels past the uncompressed size", page: plainABC, h: pageHeader{typ: pageDataV2, values: 3, defBytes: 3, uncompressed: 2}, maxDef: 1, want: "a page of 12 bytes, want -1"},
		{name: "v2 negative levels", page: plainABC, h: pageHeader{typ: pageDataV2, values: 3, repBytes: -1}, want: "levels of -1 and 0 bytes"},
		{name: "a page of another size", page: plainABC, h: pageHeader{typ: pageDataV2, values: 3, uncompressed: 99, compressedV2: true}, want: "a page of 15 bytes, want 99"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if tt.h.typ == pageData {
				tt.h.uncompressed = int64(len(tt.page))
			}
			_, err := dataPage(nil, tt.page, tt.h, codecNone, tt.maxDef, tt.dict, tt.hasDict)
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("err %v, want one with %q", err, tt.want)
			}
		})
	}
	if _, err := plain(make([]byte, 7), 2); err == nil || !strings.Contains(err.Error(), "2 strings in 7 bytes") {
		t.Errorf("two strings in 7 bytes: err %v", err)
	}
}

// FuzzReadStrings: any bytes give strings, at most 8 a byte, or an error,
// never a panic, and allocate no more than a fixed multiple of their length.
func FuzzReadStrings(f *testing.F) {
	cols, _ := columns(23, true)
	for _, name := range slices.Sorted(maps.Keys(layouts)) {
		f.Add(writeFile(cols, layouts[name]))
	}
	f.Fuzz(func(t *testing.T, file []byte) {
		read := func() ([]string, error) { return ReadStrings(bytes.NewReader(file), int64(len(file)), "Story") }
		got, err := read()
		if err == nil && len(got) > maxRowsPerByte*len(file) {
			t.Errorf("%d strings from %d bytes", len(got), len(file))
		}
		if _, b := allocated(func() { read() }); b > float64(1024*len(file)+1<<20) {
			t.Errorf("%.0f bytes allocated for a file of %d", b, len(file))
		}
	})
}

// TestReadPages: the order and counts of a chunk's pages. A dictionary comes
// first or not at all, and the data pages hold the chunk's values exactly.
func TestReadPages(t *testing.T) {
	var l layout
	abc := plainBytes([]string{"a", "b", "c"})
	data := page(nil, pageData, 3, encodingPlain, nil, abc, l)
	dict := page(nil, pageDictionary, 3, encodingPlain, nil, abc, l)
	oldDict := page(nil, pageDictionary, 3, encodingPlainDictionary, nil, abc, l)                 // PLAIN, as format 1 named it
	indices := page(nil, pageData, 3, encodingRLEDictionary, nil, []byte{2, 3, 0b00_01_10, 0}, l) // 2, 1, 0 and padding, at width 2
	join := func(pages ...[]byte) []byte { return slices.Concat(pages...) }
	tests := []struct {
		name   string
		b      []byte
		values int64
		want   string // the error, or "" for the values: a b c repeated, or c b a from indices
	}{
		{name: "a dictionary, then indices", b: join(dict, indices), values: 3},
		{name: "a dictionary in PLAIN_DICTIONARY", b: join(oldDict, indices), values: 3},
		{name: "a dictionary in another encoding", b: join(page(nil, pageDictionary, 3, encodingRLEDictionary, nil, abc, l), indices), values: 3, want: "page 0: a dictionary in encoding 8, want PLAIN"},
		{name: "plain pages", b: join(data, data), values: 6},
		{name: "bytes after the last page", b: join(data, []byte{0xff}), values: 3},
		{name: "a dictionary after a data page", b: join(data, dict, indices), values: 6, want: "page 1: a dictionary page after the first page"},
		{name: "two dictionaries", b: join(dict, dict, indices), values: 3, want: "page 1: a dictionary page after the first page"},
		{name: "more values than the chunk", b: join(data, data), values: 4, want: "page 1: 3 values, with 1 of the chunk's 4 left"},
		{name: "fewer values than the chunk", b: data, values: 4, want: "page 1: unexpected end"},
		{name: "a page of no values", b: page(nil, pageData, 0, encodingPlain, nil, nil, l), values: 1, want: "page 0: 0 values"},
		{name: "a negative size", b: []byte{0x15, 0, 0x15, 2, 0x15, 1, 0}, values: 1, want: "page 0: a page of -1 bytes"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := readPages(nil, tt.b, chunk{values: tt.values}, 0)
			if tt.want != "" {
				if err == nil || !strings.Contains(err.Error(), tt.want) {
					t.Errorf("%q, err %v; want an error with %q", got, err, tt.want)
				}
				return
			}
			want := slices.Repeat([]string{"a", "b", "c"}, int(tt.values)/3)
			if bytes.HasSuffix(tt.b, indices) {
				want = []string{"c", "b", "a"}
			}
			if err != nil || !slices.Equal(got, want) {
				t.Errorf("%q, err %v; want %q", got, err, want)
			}
		})
	}
}
