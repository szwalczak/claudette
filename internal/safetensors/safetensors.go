// Package safetensors reads a file of tensors in the safetensors format, the
// format in which Hugging Face publishes GPT-2's weights (D3 and derivation 1
// of tasks/10-gpt2.md). A file is three parts:
//
//	[ N: 8 bytes, uint64 little-endian ][ header: N bytes of JSON ][ data ]
//
// The header maps the name of each tensor to {"dtype", "shape",
// "data_offsets"}, its offsets counted from the start of the data, and may hold
// "__metadata__", a map of strings to strings. Read reads N and the header, and
// refuses a file that breaks any rule of the format. Float32s then copies one
// tensor at a time through the file's io.ReaderAt, so a load never holds the
// whole file. The data is copied, not mapped: GPT-2's file starts its data at
// byte 14,291, which is 3 mod 4, so no float32 of it is aligned in memory.
//
// The tests write their files with safetest.Encode. The module itself never
// writes this format.
package safetensors

import (
	"bytes"
	"cmp"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"slices"
	"strconv"
	"strings"
	"unicode/utf8"
)

// Tensor is one entry of a header.
type Tensor struct {
	Name       string
	DType      string // as the header writes it: "F32", "F16", "BF16", "I64", …
	Shape      []int  // empty for a scalar
	Begin, End int64  // its bytes, [Begin, End) from the start of the data
}

// File is the header of a safetensors file, and the means to read its tensors.
type File struct {
	Tensors  []Tensor          // in the order of their data: by Begin, then End, then Name
	Metadata map[string]string // __metadata__; nil without one

	r    io.ReaderAt
	base int64 // where the data starts in r: 8 + N
}

// maxHeader is the largest N that Read accepts, the reference implementation's
// limit, so that a corrupt N cannot make Read allocate gigabytes. N is also
// bounded by the file.
const maxHeader = 100_000_000

// metadataKey is the key of the header that holds the metadata, not a tensor.
const metadataKey = "__metadata__"

// bits holds the width in bits of an element of each dtype of the
// specification: the reference implementation's Dtype (huggingface/safetensors,
// read on 2026-11-14). F4 and the two F6 are narrower than a byte.
var bits = map[string]int64{
	"BOOL": 8, "F4": 4, "F6_E2M3": 6, "F6_E3M2": 6, "U8": 8, "I8": 8,
	"F8_E5M2": 8, "F8_E4M3": 8, "F8_E8M0": 8, "F8_E4M3FNUZ": 8, "F8_E5M2FNUZ": 8,
	"I16": 16, "U16": 16, "F16": 16, "BF16": 16,
	"I32": 32, "U32": 32, "F32": 32,
	"C64": 64, "F64": 64, "I64": 64, "U64": 64,
}

// Read reads the header of the safetensors file r, of size bytes, and checks
// it against the rules of derivation 1.
//
// Contract:
//   - reads N and the header, the bytes [0, 8 + N) of r, and nothing of the data
//   - returns the header's tensors, sorted by their data, and its metadata
//   - the values are not looked at: NaN and ±Inf pass, as the specification says
//   - the File reads its tensors through r, which must stay open while it does
//
// Errors, each naming the rule that the file breaks:
//   - r is shorter than 8 bytes; N is over 100,000,000, or past the end of r
//   - the header is not UTF-8, does not start with '{', is not JSON, or has a
//     byte other than a space after its object
//   - a key appears twice in an object of the header, once escaped or not
//   - __metadata__ is not an object whose values are strings
//   - a tensor is not an object of exactly dtype, shape and data_offsets; its
//     dtype is not the specification's; a dimension or an offset is not a
//     non-negative integer; it has not two offsets, or they are reversed; its
//     bits overflow an int64 or fill no whole number of bytes; its bytes,
//     End − Begin, are not those of its dtype and shape
//   - the tensors do not cover the data exactly: a gap, an overlap, a tensor
//     past the end of the data, or data past the last tensor
//   - reading r fails
func Read(r io.ReaderAt, size int64) (*File, error) {
	f, err := readHeader(r, size)
	if err != nil {
		return nil, fmt.Errorf("safetensors: %w", err)
	}
	return f, nil
}

// readHeader is Read, with errors that do not yet name the package.
func readHeader(r io.ReaderAt, size int64) (*File, error) {
	if size < 8 {
		return nil, fmt.Errorf("a file of %d bytes, shorter than the 8 bytes of N", size)
	}
	var nb [8]byte
	if err := readAt(r, nb[:], 0); err != nil {
		return nil, err
	}
	n := binary.LittleEndian.Uint64(nb[:])
	if n > maxHeader {
		return nil, fmt.Errorf("N = %d is over the limit of %d", n, maxHeader)
	}
	if int64(n) > size-8 {
		return nil, fmt.Errorf("N = %d runs past the end of a file of %d bytes", n, size)
	}
	h := make([]byte, n)
	if err := readAt(r, h, 8); err != nil {
		return nil, err
	}
	f := &File{r: r, base: 8 + int64(n)}
	var err error
	if f.Tensors, f.Metadata, err = parse(h); err != nil {
		return nil, err
	}
	slices.SortFunc(f.Tensors, func(a, b Tensor) int {
		return cmp.Or(cmp.Compare(a.Begin, b.Begin), cmp.Compare(a.End, b.End), strings.Compare(a.Name, b.Name))
	})
	if err := covers(f.Tensors, size-f.base); err != nil {
		return nil, err
	}
	return f, nil
}

// Lookup returns the tensor of f named name.
func (f *File) Lookup(name string) (Tensor, bool) {
	for _, t := range f.Tensors {
		if t.Name == name {
			return t, true
		}
	}
	return Tensor{}, false
}

// Float32s copies the numbers of t, a tensor of f, into dst.
//
// Contract:
//   - dst[i] = element i of t in row-major order, decoded from 4 little-endian
//     bytes with its bits kept, NaN's and −0's included
//   - reads t's bytes, and only them, through f's ReaderAt, into a buffer of
//     their size: the memory of one tensor, wherever its data starts
//   - errors: t's dtype is not F32; dst does not hold as many numbers as t's
//     bytes, (End − Begin)/4, which for a tensor of f is Π t.Shape; the read
//     fails
func (f *File) Float32s(t Tensor, dst []float32) error {
	if t.DType != "F32" {
		return fmt.Errorf("safetensors: tensor %q is %s, not F32", t.Name, t.DType)
	}
	if t.End-t.Begin != 4*int64(len(dst)) {
		return fmt.Errorf("safetensors: tensor %q holds %d numbers, not the %d of dst", t.Name, (t.End-t.Begin)/4, len(dst))
	}
	b := make([]byte, t.End-t.Begin)
	if err := readAt(f.r, b, f.base+t.Begin); err != nil {
		return fmt.Errorf("safetensors: tensor %q: %w", t.Name, err)
	}
	for i := range dst {
		dst[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return nil
}

// readAt fills p from r at off. An io.ReaderAt may return io.EOF with all of p
// when p ends its input, which is no error here.
func readAt(r io.ReaderAt, p []byte, off int64) error {
	n, err := r.ReadAt(p, off)
	if n == len(p) {
		return nil
	}
	return err
}

// covers checks that tensors, sorted by their data, cover its n bytes exactly:
// the first starts at 0, each starts where the one before ended, and the last
// ends at n. So no byte is outside a tensor, and none is in two. Tensors of no
// bytes may share an offset.
func covers(tensors []Tensor, n int64) error {
	var end int64
	var last string
	for _, t := range tensors {
		switch {
		case t.Begin > end:
			return fmt.Errorf("a gap: bytes [%d, %d) of the data are in no tensor", end, t.Begin)
		case t.Begin < end:
			return fmt.Errorf("tensor %q overlaps tensor %q", t.Name, last)
		}
		end, last = t.End, t.Name
	}
	switch {
	case end > n:
		return fmt.Errorf("tensor %q ends at byte %d, past the end of the data's %d bytes", last, end, n)
	case end < n:
		return fmt.Errorf("data past the last tensor: bytes [%d, %d) of the data", end, n)
	}
	return nil
}

// parse reads the header h: its tensors, in the header's order, and its
// metadata, nil without one. It walks h token by token, so that it sees every
// key: encoding/json's Decode keeps the last of two equal keys, and takes a
// missing field for its zero value.
func parse(h []byte) ([]Tensor, map[string]string, error) {
	if !utf8.Valid(h) {
		return nil, nil, fmt.Errorf("the header is not valid UTF-8")
	}
	if len(h) == 0 || h[0] != '{' {
		return nil, nil, fmt.Errorf("the header does not start with '{'")
	}
	dec := json.NewDecoder(bytes.NewReader(h))
	dec.UseNumber()
	var tensors []Tensor
	var meta map[string]string
	err := object(dec, "the header", func(key string) (err error) {
		if key == metadataKey {
			meta, err = metadata(dec)
			return err
		}
		t, err := tensor(dec, key)
		tensors = append(tensors, t)
		return err
	})
	if err != nil {
		return nil, nil, err
	}
	if rest := bytes.TrimLeft(h[dec.InputOffset():], " "); len(rest) > 0 {
		return nil, nil, fmt.Errorf("the header has %q after its object, where only spaces may pad it", rest[0])
	}
	return tensors, meta, nil
}

// object reads a JSON object from dec, calling each with every key while dec
// stands before the key's value, which each must read. what names the object
// in errors. A key given twice is an error.
func object(dec *json.Decoder, what string, each func(key string) error) error {
	if err := delim(dec, '{', what, "an object"); err != nil {
		return err
	}
	seen := map[string]bool{}
	for dec.More() {
		tok, err := token(dec)
		if err != nil {
			return err
		}
		key := tok.(string) // the decoder gives every key of an object as a string
		if seen[key] {
			return fmt.Errorf("%s: the key %q given twice", what, key)
		}
		seen[key] = true
		if err := each(key); err != nil {
			return err
		}
	}
	_, err := token(dec) // the '}', which the decoder matched
	return err
}

// metadata reads the value of __metadata__: an object of strings.
func metadata(dec *json.Decoder) (map[string]string, error) {
	m := map[string]string{}
	err := object(dec, metadataKey, func(key string) (err error) {
		m[key], err = str(dec, fmt.Sprintf("%s: the value of %q", metadataKey, key))
		return err
	})
	return m, err
}

// tensor reads the value of the key name, a tensor's entry, and checks it.
func tensor(dec *json.Decoder, name string) (Tensor, error) {
	what := fmt.Sprintf("tensor %q", name)
	t := Tensor{Name: name}
	var shape, offsets []int64
	fields := 0
	err := object(dec, what, func(key string) (err error) {
		fields++
		switch key {
		case "dtype":
			t.DType, err = str(dec, what+": dtype")
		case "shape":
			shape, err = ints(dec, what+": shape", strconv.IntSize)
		case "data_offsets":
			offsets, err = ints(dec, what+": data_offsets", 64)
		default:
			err = fmt.Errorf("%s: unknown field %q", what, key)
		}
		return err
	})
	if err != nil {
		return t, err
	}
	if fields != 3 {
		return t, fmt.Errorf("%s: %d of its fields, want all of dtype, shape and data_offsets", what, fields)
	}
	width, ok := bits[t.DType]
	if !ok {
		return t, fmt.Errorf("%s: unknown dtype %q", what, t.DType)
	}
	if len(offsets) != 2 {
		return t, fmt.Errorf("%s: data_offsets holds %d numbers, want 2", what, len(offsets))
	}
	t.Begin, t.End = offsets[0], offsets[1]
	if t.Begin > t.End {
		return t, fmt.Errorf("%s: data_offsets [%d, %d] are reversed", what, t.Begin, t.End)
	}
	t.Shape = make([]int, len(shape))
	for i, d := range shape {
		t.Shape[i] = int(d)
	}
	n, ok := bitsOf(width, shape)
	if !ok {
		return t, fmt.Errorf("%s: a shape %v of %s holds more bits than an int64 counts", what, t.Shape, t.DType)
	}
	if n%8 != 0 {
		return t, fmt.Errorf("%s: a shape %v of %s holds %d bits, which fill no whole number of bytes", what, t.Shape, t.DType, n)
	}
	if t.End-t.Begin != n/8 {
		return t, fmt.Errorf("%s: data_offsets [%d, %d] hold %d bytes, where a shape %v of %s holds %d",
			what, t.Begin, t.End, t.End-t.Begin, t.Shape, t.DType, n/8)
	}
	return t, nil
}

// bitsOf returns the bits of a tensor of shape whose elements are width bits
// wide, width · Π shape, and false if width times the dimensions other than 0
// overflows an int64. As in the reference implementation, a dimension of 0 makes
// the tensor empty but does not stop the others from being checked.
func bitsOf(width int64, shape []int64) (int64, bool) {
	n := width
	for _, d := range shape {
		if d == 0 {
			continue
		}
		if n > math.MaxInt64/d {
			return 0, false
		}
		n *= d
	}
	if slices.Contains(shape, 0) {
		return 0, true
	}
	return n, true
}

// ints reads a JSON array of non-negative integers of bitSize bits from dec.
// A minus sign is refused even on 0: the reference implementation's JSON reads
// -0 as a float.
func ints(dec *json.Decoder, what string, bitSize int) ([]int64, error) {
	if err := delim(dec, '[', what, "an array"); err != nil {
		return nil, err
	}
	var xs []int64
	for dec.More() {
		tok, err := token(dec)
		if err != nil {
			return nil, err
		}
		num, ok := tok.(json.Number)
		if !ok {
			return nil, fmt.Errorf("%s: a %T where a number should be", what, tok)
		}
		x, err := strconv.ParseInt(string(num), 10, bitSize)
		if err != nil || strings.HasPrefix(string(num), "-") {
			return nil, fmt.Errorf("%s: %s is not a non-negative integer of %d bits", what, num, bitSize)
		}
		xs = append(xs, x)
	}
	_, err := token(dec) // the ']'
	return xs, err
}

// str reads a JSON string from dec.
func str(dec *json.Decoder, what string) (string, error) {
	tok, err := token(dec)
	if err != nil {
		return "", err
	}
	s, ok := tok.(string)
	if !ok {
		return "", fmt.Errorf("%s is not a string", what)
	}
	return s, nil
}

// delim reads the token d from dec, the start of what, which is kind.
func delim(dec *json.Decoder, d json.Delim, what, kind string) error {
	tok, err := token(dec)
	if err != nil {
		return err
	}
	if tok != d {
		return fmt.Errorf("%s is not %s", what, kind)
	}
	return nil
}

// token reads the next token from dec. Every error of the decoder is one of
// JSON's syntax.
func token(dec *json.Decoder) (json.Token, error) {
	tok, err := dec.Token()
	if err != nil {
		return nil, fmt.Errorf("the header is not JSON: %w", err)
	}
	return tok, nil
}
