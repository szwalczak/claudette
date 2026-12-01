package safetensors

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"maps"
	"math"
	"math/rand/v2"
	"reflect"
	"slices"
	"strings"
	"testing"

	"tolk/internal/safetensors/safetest"
)

// readBytes reads file with Read.
func readBytes(file []byte) (*File, error) {
	return Read(bytes.NewReader(file), int64(len(file)))
}

// raw returns a file of the header h, as written, and data.
func raw(h string, data []byte) []byte {
	return withN(uint64(len(h)), h, data)
}

// withN returns a file that claims a header of n bytes, followed by h and data.
func withN(n uint64, h string, data []byte) []byte {
	return slices.Concat(binary.LittleEndian.AppendUint64(nil, n), []byte(h), data)
}

// entry is the header's value for a tensor of dtype, shape (as JSON) and
// offsets [b, e].
func entry(dtype, shape string, b, e int) string {
	return fmt.Sprintf(`{"dtype":%q,"shape":%s,"data_offsets":[%d,%d]}`, dtype, shape, b, e)
}

// eofAtEnd is a ReaderAt that returns io.EOF with the last bytes of its input,
// as io.ReaderAt allows, where bytes.Reader returns nil.
type eofAtEnd []byte

func (b eofAtEnd) ReadAt(p []byte, off int64) (int, error) {
	n, err := bytes.NewReader(b).ReadAt(p, off)
	if err == nil && off+int64(n) == int64(len(b)) {
		err = io.EOF
	}
	return n, err
}

// headerOnly is a ReaderAt of a file's first n bytes, which fails every read
// past them.
type headerOnly struct {
	file []byte
	n    int64
}

var errPastHeader = errors.New("a read past the header")

func (h headerOnly) ReadAt(p []byte, off int64) (int, error) {
	if off+int64(len(p)) > h.n {
		return 0, errPastHeader
	}
	return copy(p, h.file[off:]), nil
}

// roundTrip returns tensors of every dtype of the specification, of shape
// [2, 4], whose 8 elements fill whole bytes even at F4's 4 bits; scalars; and
// tensors with a dimension of 0, of no bytes, beside each other.
func roundTrip(rng *rand.Rand) []safetest.Tensor {
	random := func(n int64) []byte {
		b := make([]byte, n)
		for i := range b {
			b[i] = byte(rng.Uint32())
		}
		return b
	}
	var ts []safetest.Tensor
	for _, dtype := range slices.Sorted(maps.Keys(bits)) {
		ts = append(ts, safetest.Tensor{Name: dtype + ".m", DType: dtype, Shape: []int{2, 4}, Data: random(bits[dtype])})
	}
	return append(ts,
		safetest.Tensor{Name: "scalar.u8", DType: "U8", Shape: []int{}, Data: random(1)},
		safetest.Tensor{Name: "scalar.f64", DType: "F64", Shape: []int{}, Data: random(8)},
		safetest.Tensor{Name: "zero.a", DType: "F32", Shape: []int{0, 3}, Data: nil},
		safetest.Tensor{Name: "zero.b", DType: "BF16", Shape: []int{4, 0, 2}, Data: nil},
		safetest.Tensor{Name: "zero.c", DType: "F4", Shape: []int{0}, Data: nil},
		safetest.Tensor{Name: "after", DType: "I16", Shape: []int{3}, Data: random(6)},
	)
}

// TestRoundTrip: Read gives back what Encode wrote, at every dtype of the
// specification, padded and unpadded, with scalars, dimensions of 0, and
// metadata nil, empty or not; and each tensor's offsets name its bytes.
func TestRoundTrip(t *testing.T) {
	ts := roundTrip(rand.New(rand.NewPCG(1, 2)))
	var want []Tensor
	var end int64
	for _, x := range ts {
		want = append(want, Tensor{Name: x.Name, DType: x.DType, Shape: x.Shape, Begin: end, End: end + int64(len(x.Data))})
		end += int64(len(x.Data))
	}
	for _, pad := range []int{0, 1, 5, 8} {
		for _, meta := range []map[string]string{nil, {}, {"format": "pt", "π": "3.14", "quote": `"\`}} {
			t.Run(fmt.Sprintf("pad %d, metadata %v", pad, meta), func(t *testing.T) {
				file := safetest.Encode(ts, meta, pad)
				f, err := readBytes(file)
				if err != nil {
					t.Fatal(err)
				}
				if !reflect.DeepEqual(f.Tensors, want) {
					t.Errorf("Tensors = %v,\nwant %v", f.Tensors, want)
				}
				if !reflect.DeepEqual(f.Metadata, meta) {
					t.Errorf("Metadata = %#v, want %#v", f.Metadata, meta)
				}
				if f.base+end != int64(len(file)) {
					t.Errorf("the data starts at %d, want %d", f.base, int64(len(file))-end)
				}
				for i, x := range f.Tensors {
					if got := file[f.base+x.Begin : f.base+x.End]; !bytes.Equal(got, ts[i].Data) {
						t.Errorf("%s: bytes %v, want %v", x.Name, got, ts[i].Data)
					}
				}
			})
		}
	}
}

// TestReadOrder: the tensors come in the order of their data, whatever the
// header's order, and tensors of no bytes at one offset by their names.
func TestReadOrder(t *testing.T) {
	h := `{"b":` + entry("U8", "[1]", 1, 2) + `,"z":` + entry("U8", "[0]", 2, 2) +
		`,"a":` + entry("U8", "[1]", 0, 1) + `,"y":` + entry("F32", "[2,0]", 2, 2) + `}`
	f, err := readBytes(raw(h, []byte{1, 2}))
	if err != nil {
		t.Fatal(err)
	}
	var names []string
	for _, x := range f.Tensors {
		names = append(names, x.Name)
	}
	if want := []string{"a", "b", "y", "z"}; !slices.Equal(names, want) {
		t.Errorf("tensors %v, want %v", names, want)
	}
	if x, ok := f.Lookup("b"); !ok || x.Begin != 1 || x.End != 2 {
		t.Errorf("Lookup(b) = %v, %v; want b at [1, 2)", x, ok)
	}
	if x, ok := f.Lookup("c"); ok {
		t.Errorf("Lookup(c) = %v, true; want false", x)
	}
}

// TestReadAccepts: files at the edges of the rules, which Read accepts.
func TestReadAccepts(t *testing.T) {
	for _, tt := range []struct {
		name    string
		file    []byte
		tensors int
	}{
		{"no tensors and no data", raw("{}", nil), 0},
		{"no tensors, padded", raw("{}        ", nil), 0},
		{"spaces and newlines inside the object", raw("{\n \"a\" :\t"+entry("U8", "[ 2 ]", 0, 2)+"\n}", []byte{1, 2}), 1},
		{"an escaped name", raw(`{"é\n":`+entry("U8", "[2]", 0, 2)+`}`, []byte{1, 2}), 1},
		{"F4, 2 numbers in a byte", raw(`{"a":`+entry("F4", "[2]", 0, 1)+`}`, []byte{0x21}), 1},
		{"F6, 4 numbers in 3 bytes", raw(`{"a":`+entry("F6_E2M3", "[4]", 0, 3)+`}`, []byte{1, 2, 3}), 1},
	} {
		t.Run(tt.name, func(t *testing.T) {
			f, err := readBytes(tt.file)
			if err != nil {
				t.Fatal(err)
			}
			if len(f.Tensors) != tt.tensors {
				t.Errorf("%d tensors, want %d", len(f.Tensors), tt.tensors)
			}
		})
	}
}

// TestReadErrors: each malformed file of derivation 1 is refused, with an
// error that names its rule.
func TestReadErrors(t *testing.T) {
	u8 := func(name string, b, e int) string {
		return fmt.Sprintf(`%q:%s`, name, entry("U8", fmt.Sprintf("[%d]", e-b), b, e))
	}
	four := []byte{1, 2, 3, 4}
	one := func(value string, data []byte) []byte { return raw(`{"a":`+value+`}`, data) }
	tests := []struct {
		name string
		file []byte
		want string
	}{
		{"shorter than N", []byte{2, 0, 0, 0}, "shorter than the 8 bytes of N"},
		{"N past the end", withN(3, "{}", nil), "past the end of a file of 10 bytes"},
		{"N at the limit, past the end", withN(maxHeader, "{}", nil), "past the end"},
		{"N over the limit", withN(maxHeader+1, "{}", nil), "over the limit of 100000000"},
		{"N of 2⁶⁴ − 1", withN(math.MaxUint64, "{}", nil), "over the limit"},
		{"not UTF-8", raw("{\"\xff\":{}}", nil), "not valid UTF-8"},
		{"an empty header", raw("", nil), "does not start with '{'"},
		{"a space before the object", raw(" {}", nil), "does not start with '{'"},
		{"an array", raw("[]", nil), "does not start with '{'"},
		{"not JSON", raw(`{"a"}`, nil), "not JSON"},
		{"cut short", raw(`{"a":{"dtype":"U8"`, nil), "not JSON"},
		{"bad JSON at a dtype", one(`{"dtype":x}`, nil), "not JSON"},
		{"bad JSON in a shape", one(`{"dtype":"U8","shape":[4 x],"data_offsets":[0,4]}`, four), "not JSON"},
		{"a trailing comma", raw(`{"a":`+entry("U8", "[4]", 0, 4)+`,}`, four), "not JSON"},
		{"a newline after the object", raw("{}\n", nil), `'\n' after its object`},
		{"a second object", raw("{} {}", nil), "'{' after its object"},
		{"a NUL as padding", raw("{}\x00", nil), "after its object"},
		{"a tensor twice", raw("{"+u8("a", 0, 4)+","+u8("a", 0, 4)+"}", four), `the header: the key "a" given twice`},
		{"a tensor twice, once escaped", raw("{"+u8("a", 0, 4)+`,"a":`+entry("U8", "[4]", 0, 4)+"}", four), "given twice"},
		{"a field twice", one(`{"dtype":"U8","dtype":"I8","shape":[4],"data_offsets":[0,4]}`, four), `tensor "a": the key "dtype" given twice`},
		{"metadata twice", raw(`{"__metadata__":{},"__metadata__":{}}`, nil), "given twice"},
		{"a key of the metadata twice", raw(`{"__metadata__":{"k":"1","k":"2"}}`, nil), `__metadata__: the key "k" given twice`},
		{"metadata not an object", raw(`{"__metadata__":"pt"}`, nil), "__metadata__ is not an object"},
		{"a value of the metadata not a string", raw(`{"__metadata__":{"format":1}}`, nil), `the value of "format" is not a string`},
		{"a value of the metadata null", raw(`{"__metadata__":{"format":null}}`, nil), "is not a string"},
		{"a tensor not an object", one(`4`, nil), `tensor "a" is not an object`},
		{"an unknown field", one(`{"dtype":"U8","shape":[4],"data_offsets":[0,4],"x":1}`, four), `unknown field "x"`},
		{"no shape", one(`{"dtype":"U8","data_offsets":[0,4]}`, four), "2 of its fields, want all of dtype, shape and data_offsets"},
		{"no fields", one(`{}`, nil), "0 of its fields"},
		{"a dtype not a string", one(`{"dtype":8,"shape":[4],"data_offsets":[0,4]}`, four), "dtype is not a string"},
		{"an unknown dtype", one(entry("F33", "[1]", 0, 4), four), `unknown dtype "F33"`},
		{"a dtype in lower case", one(entry("f32", "[1]", 0, 4), four), `unknown dtype "f32"`},
		{"a shape not an array", one(entry("U8", "4", 0, 4), four), "shape is not an array"},
		{"a negative dimension", one(entry("U8", "[-4]", 0, 4), four), "shape: -4 is not a non-negative integer"},
		{"a dimension of -0", one(entry("U8", "[-0]", 0, 0), nil), "shape: -0 is not a non-negative integer"},
		{"a fractional dimension", one(entry("U8", "[1.5]", 0, 4), four), "1.5 is not a non-negative integer"},
		{"a dimension with an exponent", one(entry("U8", "[4e0]", 0, 4), four), "4e0 is not a non-negative integer"},
		{"a dimension past an int", one(entry("U8", "[9223372036854775808]", 0, 4), four), "is not a non-negative integer"},
		{"a dimension as a string", one(entry("U8", `["4"]`, 0, 4), four), "a string where a number should be"},
		{"a shape in a shape", one(entry("U8", "[[4]]", 0, 4), four), "where a number should be"},
		{"offsets not an array", one(`{"dtype":"U8","shape":[4],"data_offsets":4}`, four), "data_offsets is not an array"},
		{"offsets reversed", one(entry("U8", "[4]", 4, 0), four), "data_offsets [4, 0] are reversed"},
		{"one offset", one(`{"dtype":"U8","shape":[4],"data_offsets":[4]}`, four), "data_offsets holds 1 numbers, want 2"},
		{"three offsets", one(`{"dtype":"U8","shape":[4],"data_offsets":[0,4,4]}`, four), "holds 3 numbers"},
		{"a negative offset", one(`{"dtype":"U8","shape":[4],"data_offsets":[-4,0]}`, four), "data_offsets: -4 is not a non-negative integer"},
		{"bits past an int64", one(entry("F32", "[4294967296,4294967296]", 0, 4), four), "more bits than an int64 counts"},
		{"bits past an int64 beside a 0", one(entry("F32", "[0,4294967296,4294967296]", 0, 0), nil), "more bits than an int64 counts"},
		{"U8, 2⁶⁰ numbers: 2⁶³ bits", one(entry("U8", "[1152921504606846976]", 0, 4), four), "more bits than an int64 counts"},
		{"U8, 2⁶⁰ − 1 numbers: no overflow", one(entry("U8", "[1152921504606846975]", 0, 4), four), "hold 4 bytes, where a shape [1152921504606846975] of U8 holds 1152921504606846975"},
		{"F4 in half a byte", one(entry("F4", "[3]", 0, 2), []byte{1, 2}), "holds 12 bits, which fill no whole number of bytes"},
		{"F6 in 6 bits", one(entry("F6_E3M2", "[1]", 0, 1), []byte{1}), "holds 6 bits"},
		{"bytes not the shape's", one(entry("F32", "[2]", 0, 4), four), "data_offsets [0, 4] hold 4 bytes, where a shape [2] of F32 holds 8"},
		{"a gap at the start", raw("{"+u8("a", 2, 4)+"}", four), "a gap: bytes [0, 2) of the data are in no tensor"},
		{"a gap between", raw("{"+u8("a", 0, 1)+","+u8("b", 2, 4)+"}", four), "a gap: bytes [1, 2)"},
		{"an overlap", raw("{"+u8("a", 0, 3)+","+u8("b", 2, 4)+"}", four), `tensor "b" overlaps tensor "a"`},
		{"a tensor of no bytes inside another", raw("{"+u8("a", 0, 4)+","+u8("z", 2, 2)+"}", four), `tensor "z" overlaps tensor "a"`},
		{"a tensor past the data", raw("{"+u8("a", 0, 4)+"}", four[:3]), `tensor "a" ends at byte 4, past the end of the data's 3 bytes`},
		{"data past the last tensor", raw("{"+u8("a", 0, 3)+"}", four), "data past the last tensor: bytes [3, 4)"},
		{"data and no tensor", raw("{}", four), "data past the last tensor: bytes [0, 4)"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			f, err := readBytes(tt.file)
			if err == nil || !strings.HasPrefix(err.Error(), "safetensors: ") || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("Read = %v, %v; want an error with %q", f, err, tt.want)
			}
		})
	}
}

// TestReadIO: Read reads N and the header and nothing of the data, accepts
// io.EOF with the last bytes of a read, and returns the errors of reading.
func TestReadIO(t *testing.T) {
	file := safetest.Encode([]safetest.Tensor{{Name: "a", DType: "F32", Shape: []int{1}, Data: []byte{0, 0, 0x80, 0x3f}}}, nil, 0)
	size := int64(len(file))
	f, err := Read(headerOnly{file, size - 4}, size)
	if err != nil {
		t.Fatalf("Read of the header alone: %v", err)
	}
	a, _ := f.Lookup("a")
	if err := f.Float32s(a, make([]float32, 1)); !errors.Is(err, errPastHeader) {
		t.Errorf("Float32s past the header: %v, want %v", err, errPastHeader)
	}
	if _, err := Read(eofAtEnd(raw("{}", nil)), 10); err != nil {
		t.Errorf("Read of a header that ends the file, with io.EOF: %v", err)
	}
	for _, n := range []int64{0, 8} {
		if _, err := Read(headerOnly{file, n}, size); !errors.Is(err, errPastHeader) {
			t.Errorf("Read failing after %d bytes: %v, want %v", n, err, errPastHeader)
		}
	}
}

// TestFloat32s: the numbers of hand-written little-endian bytes, their bits
// kept, after a tensor of another dtype, at every alignment of the data's start
// mod 4, through a reader that returns io.EOF with the file's last bytes.
func TestFloat32s(t *testing.T) {
	data := []byte{
		0x00, 0x00, 0x80, 0x3f, // 1
		0x00, 0x00, 0x00, 0xc0, // −2
		0x00, 0x00, 0x00, 0x80, // −0
		0x01, 0x00, 0x00, 0x00, // 2⁻¹⁴⁹, the least subnormal
		0x00, 0x00, 0x80, 0x7f, // +Inf
		0x01, 0x00, 0xc0, 0x7f, // a quiet NaN with a payload
	}
	want := []uint32{0x3f800000, 0xc0000000, 0x80000000, 0x00000001, 0x7f800000, 0x7fc00001}
	starts := map[int64]bool{}
	for pad := range 4 {
		file := safetest.Encode([]safetest.Tensor{
			{Name: "first", DType: "U8", Shape: []int{3}, Data: []byte{0x3f, 0x80, 0}},
			{Name: "x", DType: "F32", Shape: []int{2, 3}, Data: data},
		}, nil, pad)
		f, err := Read(eofAtEnd(file), int64(len(file)))
		if err != nil {
			t.Fatal(err)
		}
		starts[f.base%4] = true
		x, _ := f.Lookup("x")
		got := make([]float32, 6)
		if err := f.Float32s(x, got); err != nil {
			t.Fatal(err)
		}
		for i, g := range got {
			if math.Float32bits(g) != want[i] {
				t.Errorf("pad %d: number %d has the bits %#08x, want %#08x", pad, i, math.Float32bits(g), want[i])
			}
		}
	}
	if len(starts) != 4 {
		t.Errorf("the data started at %v mod 4, want all four", starts)
	}
}

// TestFloat32sErrors: a tensor that is not F32, and a dst of another length.
func TestFloat32sErrors(t *testing.T) {
	file := safetest.Encode([]safetest.Tensor{
		{Name: "h", DType: "F16", Shape: []int{2}, Data: []byte{0, 0x3c, 0, 0x3c}},
		{Name: "x", DType: "F32", Shape: []int{2}, Data: make([]byte, 8)},
	}, nil, 0)
	f, err := readBytes(file)
	if err != nil {
		t.Fatal(err)
	}
	h, _ := f.Lookup("h")
	x, _ := f.Lookup("x")
	for _, tt := range []struct {
		name string
		t    Tensor
		n    int
		want string
	}{
		{"F16", h, 1, `safetensors: tensor "h" is F16, not F32`},
		{"a dst too short", x, 1, `safetensors: tensor "x" holds 2 numbers, not the 1 of dst`},
		{"a dst too long", x, 3, "holds 2 numbers, not the 3 of dst"},
	} {
		if err := f.Float32s(tt.t, make([]float32, tt.n)); err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("%s: Float32s = %v, want an error with %q", tt.name, err, tt.want)
		}
	}
}

// FuzzRead: any bytes give a *File or an error, never a panic. A *File's F32
// tensors all read, and the File, encoded again unpadded, reads back equal.
func FuzzRead(f *testing.F) {
	ts := roundTrip(rand.New(rand.NewPCG(3, 4)))
	f.Add(safetest.Encode(ts, map[string]string{"format": "pt"}, 0))
	f.Add(safetest.Encode(ts[:3], nil, 5))
	f.Add(raw(`{"b":`+entry("U8", "[1]", 1, 2)+`,"z":`+entry("U8", "[0]", 2, 2)+`,"a":`+entry("U8", "[1]", 0, 1)+`}`, []byte{1, 2}))
	f.Add(raw(`{"__metadata__":{"k":"v"},"x":`+entry("F32", "[1]", 0, 4)+`}  `, []byte{0, 0, 0x80, 0x3f}))
	f.Add([]byte{})
	f.Fuzz(func(t *testing.T, file []byte) {
		got, err := readBytes(file)
		if err != nil {
			return
		}
		var again []safetest.Tensor
		for _, x := range got.Tensors {
			again = append(again, safetest.Tensor{Name: x.Name, DType: x.DType, Shape: x.Shape, Data: file[got.base+x.Begin : got.base+x.End]})
			if x.DType == "F32" {
				if err := got.Float32s(x, make([]float32, (x.End-x.Begin)/4)); err != nil {
					t.Errorf("Float32s(%s): %v", x.Name, err)
				}
			}
		}
		back, err := readBytes(safetest.Encode(again, got.Metadata, 0))
		if err != nil {
			t.Fatalf("Read of the file encoded again: %v", err)
		}
		if !reflect.DeepEqual(back.Tensors, got.Tensors) || !reflect.DeepEqual(back.Metadata, got.Metadata) {
			t.Errorf("encoded again: %v %v,\nwant %v %v", back.Tensors, back.Metadata, got.Tensors, got.Metadata)
		}
	})
}
