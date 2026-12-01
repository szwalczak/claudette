package plot

import (
	"encoding/csv"
	"errors"
	"math"
	"slices"
	"strings"
	"testing"

	"tolk/internal/bigram"
)

// sameFloats reports whether a and b hold the same numbers to the bit, NaN
// equal to NaN.
func sameFloats(a, b []float64) bool {
	return slices.EqualFunc(a, b, func(x, y float64) bool { return math.Float64bits(x) == math.Float64bits(y) })
}

// TestReadCSV: a header and one column per name; NaN and ±Inf in every
// spelling strconv takes; quoted fields, CRLF and blank lines as encoding/csv
// reads them; a header alone gives empty columns.
func TestReadCSV(t *testing.T) {
	tests := []struct {
		name   string
		in     string
		header []string
		cols   [][]float64
	}{
		{"a log", "step,train,val\n0,4.17,4.18\n10,2.5,2.6\n",
			[]string{"step", "train", "val"}, [][]float64{{0, 10}, {4.17, 2.5}, {4.18, 2.6}}},
		{"NaN and ±Inf", "x,y\n1,NaN\n2,+Inf\n3,-Inf\n4,inf\n",
			[]string{"x", "y"}, [][]float64{{1, 2, 3, 4}, {nan, inf, -inf, inf}}},
		{"quotes, CRLF, a blank line", "\"a,b\",c\r\n\r\n\"1\",2e-3\r\n",
			[]string{"a,b", "c"}, [][]float64{{1}, {0.002}}},
		{"one column", "step\n0\n1\n", []string{"step"}, [][]float64{{0, 1}}},
		{"a header alone", "step,loss\n", []string{"step", "loss"}, [][]float64{nil, nil}},
	}
	for _, tt := range tests {
		header, cols, err := ReadCSV(strings.NewReader(tt.in))
		if err != nil {
			t.Errorf("%s: %v", tt.name, err)
			continue
		}
		if !slices.Equal(header, tt.header) || !slices.EqualFunc(cols, tt.cols, sameFloats) {
			t.Errorf("%s: ReadCSV = %q, %v, want %q, %v", tt.name, header, cols, tt.header, tt.cols)
		}
	}
}

// TestReadCSVErrors: an empty input, a field that is not a number (named by
// line and column), a ragged row, and a malformed CSV.
func TestReadCSVErrors(t *testing.T) {
	tests := []struct {
		name string
		in   string
		want string // a substring of the error
	}{
		{"empty", "", "empty CSV"},
		{"only blank lines", "\n\n", "empty CSV"},
		{"a word", "step,loss\n0,1\n1,abc\n", `line 3, column "loss"`},
		{"an empty field", "step,loss\n0,\n", `line 2, column "loss"`},
		{"out of range", "step,loss\n0,1e400\n", "value out of range"},
		{"a short row", "step,train,val\n0,1,2\n1,2\n", "wrong number of fields"},
		{"a long row", "step,loss\n0,1,2\n", "wrong number of fields"},
		{"a bare quote", "step,loss\n0,1\"\n", "bare \""},
		{"an unclosed quote in the header", "\"step,loss\n", "quoted-field"},
	}
	for _, tt := range tests {
		header, cols, err := ReadCSV(strings.NewReader(tt.in))
		if err == nil || !strings.Contains(err.Error(), tt.want) || header != nil || cols != nil {
			t.Errorf("%s: ReadCSV = %q, %v, %v; want an error containing %q", tt.name, header, cols, err, tt.want)
		}
	}
	_, _, err := ReadCSV(strings.NewReader("a,b\n1\n"))
	if !errors.Is(err, csv.ErrFieldCount) {
		t.Errorf("a ragged row: ReadCSV = %v, want csv.ErrFieldCount", err)
	}
}

// TestReadCSVOfALog: the CSV that bigram.WriteCSV writes reads back to the
// bit, its NaN val loss included.
func TestReadCSVOfALog(t *testing.T) {
	log := []bigram.Point{{Step: 0, Train: math.Log(65), Val: math.Pi}, {Step: 30, Train: 1.0 / 3, Val: nan}, {Step: 60, Train: 2.4519, Val: inf}}
	var b strings.Builder
	if err := bigram.WriteCSV(&b, log); err != nil {
		t.Fatal(err)
	}
	header, cols, err := ReadCSV(strings.NewReader(b.String()))
	if err != nil {
		t.Fatal(err)
	}
	want := make([][]float64, 3)
	for _, p := range log {
		want[0], want[1], want[2] = append(want[0], float64(p.Step)), append(want[1], p.Train), append(want[2], p.Val)
	}
	if !slices.Equal(header, []string{"step", "train", "val"}) || !slices.EqualFunc(cols, want, sameFloats) {
		t.Errorf("ReadCSV of\n%s= %q, %v, want step,train,val and %v", b.String(), header, cols, want)
	}
}
