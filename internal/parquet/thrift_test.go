package parquet

import (
	"bytes"
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"
)

// everyType returns a struct with a field of every type of the compact
// protocol, and in it a list in the long form and a field id in the long form.
func everyType() []byte {
	w := compactWriter{}
	w.begin()
	w.boolean(1, true)
	w.boolean(2, false)
	w.field(3, typeByte)
	w.b = append(w.b, 0xfe) // −2
	w.field(4, typeI16)
	w.varint(-300)
	w.i32(5, math.MinInt32)
	w.i64(6, math.MaxInt64)
	w.field(7, typeDouble)
	w.b = append(w.b, 0, 0, 0, 0, 0, 0, 0xf8, 0x3f) // 1.5
	w.binary(8, "Zażółć")
	w.list(9, typeI32, 20) // the long form: 15 or more elements
	for i := range 20 {
		w.varint(int64(-i))
	}
	w.field(10, typeSet)
	w.listHeader(typeTrue, 2) // bools in a container: one byte each
	w.b = append(w.b, 1, 2)
	w.field(11, typeMap)
	w.uvarint(1)
	w.b = append(w.b, typeI32<<4|typeStruct)
	w.varint(42)
	w.begin()
	w.binary(1, "inner")
	w.end()
	w.structField(12)
	w.i32(1, 7)
	w.end()
	w.field(13, typeMap) // an empty map: its size, 0, and no byte of types
	w.uvarint(0)
	w.i32(300, 9) // an id 287 past the last: the long form
	w.end()
	return w.b
}

// TestDecoderTypes reads a field of every type, and then skips every field of
// the same struct, which must leave nothing behind.
func TestDecoderTypes(t *testing.T) {
	d := decoder{b: everyType()}
	var got []string
	d.fields(typeStruct, func(id int, typ byte) bool {
		var v any
		var x int64
		switch id {
		case 1, 2:
			v = d.boolean(typ)
		case 3, 4, 5, 300:
			d.i32s(id, typ, map[int]*int64{id: &x})
			v = x
		case 6:
			d.i64s(id, typ, map[int]*int64{id: &x})
			v = x
		case 8:
			v = string(d.binary(typ))
		case 9:
			var xs []int64
			for range d.list(typ, typeI32) {
				xs = append(xs, d.integer(typeI32, math.MinInt32, math.MaxInt32))
			}
			v = xs
		case 12:
			d.fields(typ, func(id int, typ byte) bool {
				d.i32s(id, typ, map[int]*int64{id: &x})
				v = x
				return true
			})
		default:
			return false // 7, 10, 11 and 13: a double, a set and two maps, skipped
		}
		got = append(got, fmt.Sprintf("%d=%v", id, v))
		return true
	})
	if d.err != nil || len(d.b) != 0 {
		t.Fatalf("err %v, %d bytes left", d.err, len(d.b))
	}
	want := []string{
		"1=true", "2=false", "3=-2", "4=-300", "5=-2147483648", "6=9223372036854775807", "8=Zażółć",
		"9=[0 -1 -2 -3 -4 -5 -6 -7 -8 -9 -10 -11 -12 -13 -14 -15 -16 -17 -18 -19]", "12=7", "300=9",
	}
	if !slices.Equal(got, want) {
		t.Errorf("read\n%q\nwant\n%q", got, want)
	}

	d = decoder{b: everyType()}
	d.skip(typeStruct)
	if d.err != nil || len(d.b) != 0 {
		t.Errorf("skipping the struct: err %v, %d bytes left", d.err, len(d.b))
	}
}

// TestDecoderErrors: every prefix of a valid struct is an error, and so is
// each malformed value, never a panic.
func TestDecoderErrors(t *testing.T) {
	whole := everyType()
	for n := range len(whole) {
		d := decoder{b: whole[:n]}
		d.skip(typeStruct)
		if d.err == nil {
			t.Errorf("the first %d of %d bytes skip without an error", n, len(whole))
		}
	}

	nested := func(depth int) []byte {
		w := compactWriter{}
		w.begin()
		for range depth - 1 {
			w.structField(1)
		}
		for range depth {
			w.end()
		}
		return w.b
	}
	tests := []struct {
		name string
		b    []byte
		read func(d *decoder)
		want string // in the error; "" for none
	}{
		{"varint of 11 bytes", bytes.Repeat([]byte{0x80}, 11), func(d *decoder) { d.uvarint() }, "bad varint"},
		{"varint cut short", []byte{0x80}, func(d *decoder) { d.uvarint() }, "bad varint"},
		{"i32 above its range", []byte{0x80, 0x80, 0x80, 0x80, 0x10}, func(d *decoder) { d.i32s(1, typeI32, map[int]*int64{1: new(int64)}) }, "2147483648 outside"},
		{"i32 below its range", []byte{0x81, 0x80, 0x80, 0x80, 0x10}, func(d *decoder) { d.i32s(1, typeI32, map[int]*int64{1: new(int64)}) }, "-2147483649 outside"},
		{"i32 read as binary", []byte{2}, func(d *decoder) { d.binary(typeI32) }, "a binary of type 5"},
		{"binary read as i32", []byte{2}, func(d *decoder) { d.i32s(1, typeBinary, map[int]*int64{1: new(int64)}) }, "an integer of type 8"},
		{"binary longer than the data", []byte{5, 'a', 'b'}, func(d *decoder) { d.binary(typeBinary) }, "unexpected end"},
		{"list longer than the data", []byte{0xf5, 0x80, 0x80, 0x04}, func(d *decoder) { d.list(typeList, typeI32) }, "65536 elements"},
		{"list one longer than the data", []byte{0x25, 0}, func(d *decoder) { d.list(typeList, typeI32) }, "2 elements in 1 bytes"},
		{"list of another type", []byte{0x18, 0}, func(d *decoder) { d.list(typeList, typeI32) }, "a list of type 8, want 5"},
		{"list read as a struct", []byte{0x15, 0}, func(d *decoder) { d.fields(typeList, nil) }, "a struct of type 9"},
		{"bool read as i64", nil, func(d *decoder) { d.boolean(typeI64) }, "a bool of type 6"},
		{"map longer than the data", []byte{0x80, 0x01, 0x55}, func(d *decoder) { d.skip(typeMap) }, "128 entries"},
		{"unknown type", []byte{0x0d, 0}, func(d *decoder) { d.skip(typeStruct) }, "unknown type 13"},
		{"nested to the limit", nested(maxDepth), func(d *decoder) { d.skip(typeStruct) }, ""},
		{"nested past the limit", nested(maxDepth + 1), func(d *decoder) { d.skip(typeStruct) }, "nested more than"},
		{"lists nested past the limit", slices.Repeat([]byte{0x19}, 100), func(d *decoder) { d.skip(typeList) }, "nested more than"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			d := decoder{b: tt.b}
			tt.read(&d)
			switch {
			case tt.want == "" && d.err != nil:
				t.Errorf("err %v, want none", d.err)
			case tt.want != "" && (d.err == nil || !strings.Contains(d.err.Error(), tt.want)):
				t.Errorf("err %v, want one with %q", d.err, tt.want)
			case tt.want != "" && d.b != nil:
				t.Errorf("after the error %d bytes remain, want none", len(d.b))
			}
		})
	}
}
