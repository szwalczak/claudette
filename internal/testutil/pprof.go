package testutil

import (
	"cmp"
	"compress/gzip"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"maps"
	"slices"
	"time"
)

// Profile is what ReadProfile reads of a CPU profile (D1 of
// tasks/08-tinystories.md): the CPU time of all its samples, which go tool pprof
// reports as "Total samples", and how much of it each function had as its
// innermost frame, pprof's flat time.
type Profile struct {
	Total time.Duration
	Flat  map[string]time.Duration // by the function's full name, such as "runtime.usleep"
}

// Top returns the names of the n functions with the most flat time, the most
// first and those of equal time by name: the first n lines of go tool pprof
// -top, for n ≥ 0. Fewer if the profile has fewer functions.
func (p Profile) Top(n int) []string {
	names := slices.SortedFunc(maps.Keys(p.Flat), func(a, b string) int {
		return cmp.Or(cmp.Compare(p.Flat[b], p.Flat[a]), cmp.Compare(a, b))
	})
	return names[:min(n, len(names))]
}

// ReadProfile reads a CPU profile as runtime/pprof writes it: gzip around one
// Profile message of pprof's profile.proto, in protobuf's wire format. The
// standard library writes the format and has no reader of it, so this is the
// least of one that sums a CPU profile.
//
// What it reads of the message, by field number:
//
//	Profile   1 sample_type: ValueType {1 type, 2 unit}, string indices
//	          2 sample: Sample {1 location_id, 2 value}, repeated varints,
//	                    and {3 label: Label {1 key, 2 str}}, string indices
//	                    that ReadLabeledProfile reads
//	          4 location: Location {1 id, 4 line: Line {1 function_id}}
//	          5 function: Function {1 id, 2 name}, a string index
//	          6 string_table: strings, of which index 0 is ""
//
// The values of a sample are one per sample type, and a CPU profile has the
// type "cpu" in "nanoseconds", the time the sample stands for. A sample's
// first location is its innermost frame. Where functions were inlined into one
// another, a location has a line for each, the innermost first, so the time
// goes to the function of the first line: the one whose code ran. A sample
// with no location, or one whose function the profile does not name, counts
// under "?". Every other field is skipped by its wire type.
//
// Contract:
//   - Total is the sum of the cpu values of every sample, and Flat sums them by
//     function, so the values of Flat add up to Total
//   - a repeated varint may come one per field or packed into one field, as
//     runtime/pprof writes it when there are more than two
//   - an input that is not gzip, a message cut short, a group (wire types 3 and
//     4), a string, a message or repeated varints of the wrong wire type, a
//     string index outside the table, no sample type "cpu" in "nanoseconds", and
//     a sample with too few values are errors, never a panic
//   - a single varint of the wrong wire type, such as a function's name, is
//     skipped, as if it were not there (pbLast)
func ReadProfile(r io.Reader) (Profile, error) { return readProfile(r, nil) }

// ReadLabeledProfile is ReadProfile of the samples that carry the label
// key = value alone: those taken while a function that pprof.Do labeled so
// was running, on its goroutine or on one that it started (step 6 of
// tasks/09-inference.md). The rest of the work is then left out, such as what
// a test runs to set a step up.
//
// A sample's labels are its fields 3: Label {1 key, 2 str}, string indices,
// which ReadProfile skips. A label of a number, whose str is 0, the empty
// string, matches only an empty value. A label that is not a message, or
// whose key or str is outside the string table, is an error, never a panic.
func ReadLabeledProfile(r io.Reader, key, value string) (Profile, error) {
	return readProfile(r, &[2]string{key, value})
}

// readProfile is ReadProfile of every sample for a nil label, and of the
// samples that carry the label {key, value} otherwise.
func readProfile(r io.Reader, label *[2]string) (Profile, error) {
	z, err := gzip.NewReader(r)
	if err != nil {
		return Profile{}, err
	}
	data, err := io.ReadAll(z)
	if err != nil {
		return Profile{}, err
	}
	fields, err := pbFields(data)
	if err != nil {
		return Profile{}, err
	}
	type sample struct {
		locs, values []uint64
		labels       [][2]uint64 // the string indices of each label's key and str
	}
	var (
		types   [][2]uint64 // the string indices of each sample type and its unit
		samples []sample
		strs    []string
		leaf    = map[uint64]uint64{} // a location's id → the id of its innermost function
		name    = map[uint64]uint64{} // a function's id → the string index of its name
	)
	for _, f := range fields {
		if f.num == 6 {
			if f.wire != 2 {
				return Profile{}, fmt.Errorf("pprof: field 6 has wire type %d, want 2", f.wire)
			}
			strs = append(strs, string(f.b))
			continue
		}
		if f.num != 1 && f.num != 2 && f.num != 4 && f.num != 5 {
			continue
		}
		sub, err := pbMessage(f)
		if err != nil {
			return Profile{}, err
		}
		switch f.num {
		case 1:
			types = append(types, [2]uint64{pbLast(sub, 1), pbLast(sub, 2)})
		case 2:
			var s sample
			if s.locs, err = pbRepeated(sub, 1); err != nil {
				return Profile{}, err
			}
			if s.values, err = pbRepeated(sub, 2); err != nil {
				return Profile{}, err
			}
			for _, l := range sub {
				if l.num != 3 || label == nil {
					continue
				}
				lab, err := pbMessage(l)
				if err != nil {
					return Profile{}, err
				}
				s.labels = append(s.labels, [2]uint64{pbLast(lab, 1), pbLast(lab, 2)})
			}
			samples = append(samples, s)
		case 4:
			for _, l := range sub {
				if l.num == 4 { // the first line is the innermost
					line, err := pbMessage(l)
					if err != nil {
						return Profile{}, err
					}
					leaf[pbLast(sub, 1)] = pbLast(line, 1)
					break
				}
			}
		case 5:
			name[pbLast(sub, 1)] = pbLast(sub, 2)
		}
	}
	str := func(i uint64) (string, error) {
		if i >= uint64(len(strs)) {
			return "", fmt.Errorf("pprof: string index %d in a table of %d", i, len(strs))
		}
		return strs[i], nil
	}
	cpu := -1
	for k, vt := range types {
		typ, err := str(vt[0])
		if err != nil {
			return Profile{}, err
		}
		unit, err := str(vt[1])
		if err != nil {
			return Profile{}, err
		}
		if typ == "cpu" && unit == "nanoseconds" {
			cpu = k
		}
	}
	if cpu < 0 {
		return Profile{}, errors.New("pprof: no sample type cpu in nanoseconds: not a CPU profile")
	}
	p := Profile{Flat: map[string]time.Duration{}}
	for _, s := range samples {
		if cpu >= len(s.values) {
			return Profile{}, fmt.Errorf("pprof: a sample has %d values, want %d", len(s.values), len(types))
		}
		if label != nil {
			ok, err := labeled(s.labels, *label, str)
			if err != nil {
				return Profile{}, err
			}
			if !ok {
				continue
			}
		}
		fn := "?"
		if len(s.locs) > 0 {
			if f, ok := leaf[s.locs[0]]; ok {
				if i, ok := name[f]; ok {
					if fn, err = str(i); err != nil {
						return Profile{}, err
					}
				}
			}
		}
		d := time.Duration(s.values[cpu])
		p.Total += d
		p.Flat[fn] += d
	}
	return p, nil
}

// labeled reports whether one of a sample's labels, their key's and str's
// indices, is want, a key and a value; str turns an index into its string.
func labeled(labels [][2]uint64, want [2]string, str func(uint64) (string, error)) (bool, error) {
	for _, l := range labels {
		key, err := str(l[0])
		if err != nil {
			return false, err
		}
		value, err := str(l[1])
		if err != nil {
			return false, err
		}
		if key == want[0] && value == want[1] {
			return true, nil
		}
	}
	return false, nil
}

// pbField is one field of a protobuf message: its number, its wire type, and
// its value, a varint v (wire type 0) or bytes b (1: 8 bytes, 2: a length and
// its bytes, 5: 4 bytes).
type pbField struct {
	num, wire int
	v         uint64
	b         []byte
}

// pbFields returns the fields of the message data in order. Each starts with a
// varint key, num << 3 | wire. A value that runs past the end, a varint that
// does not end and the groups of wire types 3 and 4 are errors.
func pbFields(data []byte) ([]pbField, error) {
	var fields []pbField
	for len(data) > 0 {
		key, n := binary.Uvarint(data)
		if n <= 0 {
			return nil, errors.New("pprof: a field's key is cut short")
		}
		data = data[n:]
		f := pbField{num: int(key >> 3), wire: int(key & 7)}
		switch f.wire {
		case 0:
			if f.v, n = binary.Uvarint(data); n <= 0 {
				return nil, fmt.Errorf("pprof: the varint of field %d is cut short", f.num)
			}
		case 1, 5:
			n = 8
			if f.wire == 5 {
				n = 4
			}
			if n > len(data) {
				return nil, fmt.Errorf("pprof: the value of field %d runs past the end", f.num)
			}
			f.b = data[:n]
		case 2:
			length, k := binary.Uvarint(data)
			if k <= 0 || length > uint64(len(data)-k) {
				return nil, fmt.Errorf("pprof: the bytes of field %d run past the end", f.num)
			}
			data, n = data[k:], int(length)
			f.b = data[:n]
		default:
			return nil, fmt.Errorf("pprof: field %d has wire type %d", f.num, f.wire)
		}
		data = data[n:]
		fields = append(fields, f)
	}
	return fields, nil
}

// pbMessage returns the fields of the message that f holds, which must be
// length-delimited.
func pbMessage(f pbField) ([]pbField, error) {
	if f.wire != 2 {
		return nil, fmt.Errorf("pprof: field %d has wire type %d, want a message", f.num, f.wire)
	}
	return pbFields(f.b)
}

// pbLast returns the varint of the last field num of fields, 0 if there is
// none: protobuf's default, and its rule that the last of a repeated scalar
// wins. A field num of another wire type holds no varint and is skipped.
func pbLast(fields []pbField, num int) uint64 {
	var v uint64
	for _, f := range fields {
		if f.num == num && f.wire == 0 {
			v = f.v
		}
	}
	return v
}

// pbRepeated returns every varint of the fields num, in order, each one a
// field of its own or a packed field of varints one after the other.
func pbRepeated(fields []pbField, num int) ([]uint64, error) {
	var vs []uint64
	for _, f := range fields {
		if f.num != num {
			continue
		}
		switch f.wire {
		case 0:
			vs = append(vs, f.v)
		case 2:
			for b := f.b; len(b) > 0; {
				v, n := binary.Uvarint(b)
				if n <= 0 {
					return nil, fmt.Errorf("pprof: a packed varint of field %d is cut short", num)
				}
				vs, b = append(vs, v), b[n:]
			}
		default:
			return nil, fmt.Errorf("pprof: field %d has wire type %d, want varints", num, f.wire)
		}
	}
	return vs, nil
}
