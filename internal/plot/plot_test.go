package plot

import (
	"bytes"
	"encoding/xml"
	"errors"
	"flag"
	"io"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"testing"

	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

var update = flag.Bool("update", false, "rewrite the golden files in testdata")

var nan, inf = math.NaN(), math.Inf(1)

// labels returns the ticks of [lo, hi] as an axis prints them.
func labels(lo, hi float64, most int) []string {
	ts, decimals := ticks(lo, hi, most)
	a := axis{decimals: decimals}
	var s []string
	for _, t := range ts {
		s = append(s, a.label(t))
	}
	return s
}

// checkTicks fails t unless ticks(lo, hi, most) has derivation 12's
// properties: at most most ticks, and at least ⌊(most − 1)/2.5⌋, since the
// step is at most 2.5 times the raw step (the test needs two, so most ≥ 6);
// a step of 1, 2 or 5 × 10ᵏ between every two; every tick in [lo, hi], to
// the slack, and none missing at either end; labels that differ, read back
// as their ticks, and never "-0". "Equal" allows 10⁻⁹ steps, and the
// rounding of a tick far from 0 (10⁻¹⁴ of |lo| or |hi|).
func checkTicks(t *testing.T, lo, hi float64, most int) {
	t.Helper()
	ts, _ := ticks(lo, hi, most)
	ls := labels(lo, hi, most)
	name := strconv.Quote(strings.Join(ls, " "))
	if fewest := max(2, (most-1)*2/5); len(ts) > most || len(ts) < fewest {
		t.Fatalf("ticks(%v, %v, %d) = %s: %d ticks, want %d to %d", lo, hi, most, name, len(ts), fewest, most)
	}
	step := ts[1] - ts[0]
	tol := 1e-9*step + 1e-14*max(math.Abs(lo), math.Abs(hi))
	p := math.Pow10(int(math.Floor(math.Log10(step))))
	if !slices.ContainsFunc([]float64{1, 2, 5, 10}, func(r float64) bool { return math.Abs(step-r*p) <= 2*tol }) {
		t.Errorf("ticks(%v, %v, %d) = %s: step %v is not 1, 2 or 5 × 10ᵏ", lo, hi, most, name, step)
	}
	for i, v := range ts {
		if !(math.Abs(v-(ts[0]+float64(i)*step)) <= tol) {
			t.Errorf("ticks(%v, %v, %d) = %s: tick %d is %v, not evenly spaced", lo, hi, most, name, i, v)
		}
	}
	if !(ts[0] >= lo-slack*step-tol && ts[len(ts)-1] <= hi+slack*step+tol) {
		t.Errorf("ticks(%v, %v, %d) = %s: outside the range", lo, hi, most, name)
	}
	if !(ts[0]-step < lo && ts[len(ts)-1]+step > hi) {
		t.Errorf("ticks(%v, %v, %d) = %s: a tick is missing at an end", lo, hi, most, name)
	}
	for i, l := range ls {
		v, err := strconv.ParseFloat(l, 64)
		if err != nil || !(math.Abs(v-ts[i]) <= tol) || strings.HasPrefix(l, "-0") && v == 0 {
			t.Errorf("ticks(%v, %v, %d): label %q for the tick %v", lo, hi, most, l, ts[i])
		}
		if i > 0 && l == ls[i-1] {
			t.Errorf("ticks(%v, %v, %d): two ticks labelled %q", lo, hi, most, l)
		}
	}
}

// TestTicks: derivation 12 on a table of ranges, by hand, then on random
// ranges from 10⁻⁶ to 10⁶ wide with offsets up to about 10⁶, and 6 to 10
// ticks (the axes ask for 6 and 8). A random range that is not wide is
// replaced by one just wide enough, 1 to 100 times minWidth of |lo|, where
// the ticks are 10¹⁰ steps from 0 and rounding is at its worst.
func TestTicks(t *testing.T) {
	tests := []struct {
		lo, hi float64
		most   int
		want   []string
	}{
		{2.05, 4.17, 6, []string{"2.5", "3.0", "3.5", "4.0"}}, // derivation 12's example
		{0, 1, 6, []string{"0.0", "0.2", "0.4", "0.6", "0.8", "1.0"}},
		{0, 3000, 8, []string{"0", "500", "1000", "1500", "2000", "2500", "3000"}},
		{0, 50000, 8, []string{"0", "10000", "20000", "30000", "40000", "50000"}}, // m = 7.1 rounds up to 10
		{-0.5, 0.5, 6, []string{"-0.4", "-0.2", "0.0", "0.2", "0.4"}},
		{-0.1, 1, 6, []string{"0.0", "0.5", "1.0"}}, // ⌈−0.2⌉ = −0, printed 0.0, not -0.0
		{-7, -3, 6, []string{"-7", "-6", "-5", "-4", "-3"}},
		{0.3, 0.6, 4, []string{"0.3", "0.4", "0.5", "0.6"}}, // both ends on a tick despite 0.3/0.1 < 3
		{1e-4, 3e-4, 5, []string{"0.00010", "0.00015", "0.00020", "0.00025", "0.00030"}},
		{12345, 12346, 6, []string{"12345.0", "12345.2", "12345.4", "12345.6", "12345.8", "12346.0"}},
		{0, 1, 2, []string{"0", "1"}},
		{0, 25, 6, []string{"0", "5", "10", "15", "20", "25"}},                                                           // r = 5 exactly: m stays 5
		{0.07, 0.1, 5, []string{"0.07", "0.08", "0.09", "0.10"}},                                                         // 0.07/0.01 = 7.000000000000001
		{1e6, 1e6 + 2.2e-3, 6, []string{"1000000.0000", "1000000.0005", "1000000.0010", "1000000.0015", "1000000.0020"}}, // just wide enough
		// hi/step = 2000000004.9999998: the last tick needs more slack than 10⁻⁹ steps.
		{1000000.0003, 1000000.0025, 6, []string{"1000000.0005", "1000000.0010", "1000000.0015", "1000000.0020", "1000000.0025"}},
	}
	for _, tt := range tests {
		if got := labels(tt.lo, tt.hi, tt.most); !slices.Equal(got, tt.want) {
			t.Errorf("ticks(%v, %v, %d) = %q, want %q", tt.lo, tt.hi, tt.most, got, tt.want)
		}
		checkTicks(t, tt.lo, tt.hi, tt.most)
	}
	rng := tensor.NewRNG(1)
	for range 2000 {
		lo := rng.Normal() * math.Pow(10, 12*rng.Float64()-6)
		hi := lo + math.Pow(10, 12*rng.Float64()-6)
		if !wide(lo, hi) {
			hi = lo + minWidth*math.Abs(lo)*math.Pow(10, 0.01+2*rng.Float64())
		}
		checkTicks(t, lo, hi, 6+int(5*rng.Float64()))
	}
}

func TestTicksPanics(t *testing.T) {
	for _, tt := range []struct {
		lo, hi float64
		most   int
	}{
		{1, 1, 6}, {2, 1, 6}, {nan, 1, 6}, {0, nan, 6}, {-math.MaxFloat64, math.MaxFloat64, 6}, {0, inf, 6}, {0, 1, 1},
		{1, math.Nextafter(1, 2), 6}, {1e6, 1e6 + 1e-4, 6}, {0, 1e-100, 6}, // not wide: i++ would stall, or the step underflow
	} {
		testutil.MustPanic(t, "ticks of a bad range", func() { ticks(tt.lo, tt.hi, tt.most) })
	}
}

// TestSpan: NaN, ±Inf and values beyond ±10³⁰⁰ are left out; a constant, or
// a range that is not wide, gets its middle ± 1, or ± |middle|/10 if that is
// larger; no drawable number at all gets 0 … 1. Every range is wide.
func TestSpan(t *testing.T) {
	tests := []struct {
		name   string
		values [][]float64
		lo, hi float64
	}{
		{"min and max over slices", [][]float64{{3, 1}, {}, {2, 5}}, 1, 5},
		{"NaN and ±Inf left out", [][]float64{{nan, 2, -inf}, {inf, 4}}, 2, 4},
		{"beyond ±1e300 left out", [][]float64{{-1e308, 2, math.Nextafter(1e300, inf)}, {4}}, 2, 4},
		{"±1e300 kept", [][]float64{{-1e300, 1e300}}, -1e300, 1e300},
		{"a constant", [][]float64{{2.5, 2.5}, {nan}}, 1.5, 3.5},
		{"a large constant", [][]float64{{-50}}, -55, -45},
		{"one ulp apart", [][]float64{{1, math.Nextafter(1, 2)}}, 0, 2},
		{"2⁻⁴⁰ apart", [][]float64{{0.75, 0.75 + 0x1p-40}}, -0.25 + 0x1p-41, 1.75 + 0x1p-41}, // about its middle
		{"10⁻⁸ of the values apart", [][]float64{{1e6, 1e6 + 1e-2}}, 1e6, 1e6 + 1e-2},
		{"next to 0, too narrow", [][]float64{{0, 2e-100}}, 1e-100 - 1, 1e-100 + 1},
		{"next to 0, wide", [][]float64{{0, 1e-80}}, 0, 1e-80},
		{"no drawable number", [][]float64{{nan, inf, 1e301}}, 0, 1},
		{"nothing", nil, 0, 1},
	}
	for _, tt := range tests {
		lo, hi := span(tt.values)
		if lo != tt.lo || hi != tt.hi {
			t.Errorf("%s: span = %v, %v, want %v, %v", tt.name, lo, hi, tt.lo, tt.hi)
		}
		if !wide(lo, hi) {
			t.Errorf("%s: span = %v, %v is not wide", tt.name, lo, hi)
		}
	}
}

// elem is an element of an SVG document: its name, its attributes, and the
// text directly inside it.
type elem struct {
	name  string
	attrs map[string]string
	text  string
}

// parseSVG fails t unless svg is well-formed XML whose root is an svg element
// of the SVG namespace, and returns its elements in document order.
func parseSVG(t *testing.T, svg []byte) []elem {
	t.Helper()
	var elems []elem
	var open []int // the indices in elems of the elements not yet closed
	d := xml.NewDecoder(bytes.NewReader(svg))
	for {
		tok, err := d.Token()
		if err == io.EOF {
			break
		}
		if err != nil {
			t.Fatalf("not XML: %v\n%s", err, svg)
		}
		switch tok := tok.(type) {
		case xml.StartElement:
			e := elem{name: tok.Name.Local, attrs: map[string]string{}}
			for _, a := range tok.Attr {
				e.attrs[a.Name.Local] = a.Value
			}
			if len(elems) == 0 && (e.name != "svg" || tok.Name.Space != "http://www.w3.org/2000/svg") {
				t.Fatalf("the root is %v, want svg of the SVG namespace", tok.Name)
			}
			open = append(open, len(elems))
			elems = append(elems, e)
		case xml.EndElement:
			open = open[:len(open)-1]
		case xml.CharData:
			if len(open) > 0 {
				elems[open[len(open)-1]].text += string(tok)
			}
		}
	}
	return elems
}

// texts returns the text of every text element of elems.
func texts(elems []elem) []string {
	var s []string
	for _, e := range elems {
		if e.name == "text" {
			s = append(s, e.text)
		}
	}
	return s
}

// lines returns the paths drawn in a series color: the lines of the series.
func lines(elems []elem) []elem {
	var ls []elem
	for _, e := range elems {
		if e.name == "path" && slices.Contains(palette[:], e.attrs["stroke"]) {
			ls = append(ls, e)
		}
	}
	return ls
}

func drawLines(t *testing.T, title, xLabel, yLabel string, x []float64, series []Series) []byte {
	t.Helper()
	var b bytes.Buffer
	if err := Lines(&b, title, xLabel, yLabel, x, series); err != nil {
		t.Fatal(err)
	}
	return b.Bytes()
}

// The data of the golden line chart: a loss curve and a second one with a NaN
// (x = 500), a +Inf (700) and a −Inf (1000), which leave the point at 600
// alone between two breaks.
var (
	goldenX     = []float64{0, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000}
	goldenTrain = []float64{4.17, 3.10, 2.71, 2.55, 2.48, 2.44, 2.41, 2.39, 2.38, 2.37, 2.36}
	goldenVal   = []float64{4.17, 3.12, 2.74, 2.59, 2.53, nan, 2.50, inf, 2.49, 2.49, -inf}
)

// TestLines: the chart is well-formed SVG with one path per series, in the
// palette's order; text is escaped, and the characters XML does not allow
// become U+FFFD; a legend names the series only when there are two or more;
// an empty label is left out.
func TestLines(t *testing.T) {
	odd := `a < b & "c" 'd' > e` + "\x00"
	elems := parseSVG(t, drawLines(t, odd, "step", odd, goldenX, []Series{{Name: odd, Y: goldenTrain}, {Name: "val", Y: goldenVal}}))
	got := texts(elems)
	want := strings.ReplaceAll(odd, "\x00", "�")
	if n := slices.Index(got, want); n < 0 || !slices.Contains(got[n+1:], "step") {
		t.Errorf("texts %q, want the title %q and the x label", got, want)
	}
	if c := strings.Count(strings.Join(got, "\n"), want); c != 3 {
		t.Errorf("%q appears %d times, want 3 (title, y label, legend)", want, c)
	}
	if !slices.Contains(got, "val") {
		t.Errorf("texts %q, want the legend's val", got)
	}
	var strokes []string
	for _, e := range lines(elems) {
		strokes = append(strokes, e.attrs["stroke"])
	}
	if !slices.Equal(strokes, palette[:2]) {
		t.Errorf("series drawn in %v, want %v", strokes, palette[:2])
	}

	one := parseSVG(t, drawLines(t, "", "", "", goldenX, []Series{{Name: "train", Y: goldenTrain}}))
	if got := texts(one); slices.Contains(got, "train") || len(lines(one)) != 1 {
		t.Errorf("one series: texts %q and %d lines, want no legend and one line", got, len(lines(one)))
	}
	empty := parseSVG(t, drawLines(t, "", "", "", nil, nil))
	if len(lines(empty)) != 0 {
		t.Errorf("no series: %d lines", len(lines(empty)))
	}
}

// TestLinesRising: the chart of Lines, but for the place of its legend, which
// starts at the left edge of the plot, in the order of the series. With one
// series there is no legend, so the two charts are the same.
func TestLinesRising(t *testing.T) {
	series := []Series{{Name: "train", Y: goldenTrain}, {Name: "val", Y: goldenVal}}
	var rising bytes.Buffer
	if err := LinesRising(&rising, "title", "step", "loss", goldenX, series); err != nil {
		t.Fatal(err)
	}
	got, want := parseSVG(t, rising.Bytes()), parseSVG(t, drawLines(t, "title", "step", "loss", goldenX, series))
	if len(got) != len(want) {
		t.Fatalf("%d elements, want the %d of Lines", len(got), len(want))
	}
	legend := 0
	for i := 0; i < len(got); i++ {
		e := got[i]
		if e.name != "line" || !slices.Contains(palette[:], e.attrs["stroke"]) {
			if !reflect.DeepEqual(e, want[i]) {
				t.Errorf("element %d is %v, want %v", i, e, want[i])
			}
			continue
		}
		// A row of the legend: its stroke, and then its name.
		if e.attrs["x1"] != strconv.Itoa(left+8) || e.attrs["x2"] != strconv.Itoa(left+28) {
			t.Errorf("the stroke of row %d spans x = %s … %s, want %d … %d", legend, e.attrs["x1"], e.attrs["x2"], left+8, left+28)
		}
		if e.attrs["y1"] != want[i].attrs["y1"] || e.attrs["stroke"] != want[i].attrs["stroke"] {
			t.Errorf("row %d is the stroke %v, want the height and the color of %v", legend, e, want[i])
		}
		i++
		name := got[i]
		if name.attrs["x"] != strconv.Itoa(left+36) || name.attrs["text-anchor"] != "start" {
			t.Errorf("the name of row %d is %v, want it to start at x = %d", legend, name, left+36)
		}
		if name.attrs["y"] != want[i].attrs["y"] || name.text != series[legend].Name {
			t.Errorf("the name of row %d is %v, want %q at the height of %v", legend, name, series[legend].Name, want[i])
		}
		legend++
	}
	if legend != len(series) {
		t.Errorf("%d rows in the legend, want %d", legend, len(series))
	}

	one := series[:1]
	var b bytes.Buffer
	if err := LinesRising(&b, "", "", "", goldenX, one); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(b.Bytes(), drawLines(t, "", "", "", goldenX, one)) {
		t.Error("with one series, LinesRising differs from Lines")
	}
	tooMany := make([]Series, len(palette)+1)
	if err := LinesRising(&b, "", "", "", nil, tooMany); err == nil {
		t.Error("LinesRising accepts more series than the palette has colors")
	}
}

// TestLinesBreaks: a NaN or ±Inf ends a segment of the line, a single point
// between two breaks is a dot (a line of length 0), and ±Inf or a value
// beyond ±10³⁰⁰ does not stretch the axis: the chart is the same as with NaN
// in its place.
func TestLinesBreaks(t *testing.T) {
	d := lines(parseSVG(t, drawLines(t, "", "", "", goldenX, []Series{{Name: "val", Y: goldenVal}})))[0].attrs["d"]
	if m, dots := strings.Count(d, "M"), strings.Count(d, "l0 0"); m != 3 || dots != 1 {
		t.Errorf("d = %q: %d segments and %d dots, want 3 (x = 0–400, 600, 800–900) and 1", d, m, dots)
	}
	withNaN := slices.Clone(goldenVal)
	for i, v := range withNaN {
		if math.IsInf(v, 0) {
			withNaN[i] = nan
		}
	}
	want := drawLines(t, "", "", "", goldenX, []Series{{Name: "val", Y: withNaN}})
	for _, v := range []float64{inf, -inf, 1e301, -math.MaxFloat64} {
		y := slices.Clone(withNaN)
		y[7], y[10] = v, v
		if got := drawLines(t, "", "", "", goldenX, []Series{{Name: "val", Y: y}}); !bytes.Equal(got, want) {
			t.Errorf("%v changed the chart, against NaN in its place", v)
		}
	}
	// A NaN x breaks the line too, and a lone point at the end is a dot.
	d = lines(parseSVG(t, drawLines(t, "", "", "", []float64{0, nan, 2}, []Series{{Name: "y", Y: []float64{1, 2, 3}}})))[0].attrs["d"]
	if strings.Count(d, "M") != 2 || strings.Count(d, "l0 0") != 2 {
		t.Errorf("d = %q, want two dots", d)
	}
}

// TestLinesConstant: a constant series gets the axis lo ± 1 (span), with
// round ticks around its value; so does a series one ulp from constant,
// whose own range would have made ticks loop forever. (The x ticks are 0, 5,
// …, 20, which no y tick can be mistaken for.)
func TestLinesConstant(t *testing.T) {
	for _, y := range [][]float64{{2.5, 2.5, 2.5}, {2.5, math.Nextafter(2.5, 3), 2.5}} {
		got := texts(parseSVG(t, drawLines(t, "", "", "", []float64{0, 10, 20}, []Series{{Name: "y", Y: y}})))
		for _, want := range []string{"1.5", "2.0", "2.5", "3.0", "3.5"} {
			if !slices.Contains(got, want) {
				t.Errorf("y = %v: ticks %q, want %s", y, got, want)
			}
		}
	}
}

// TestLinesOwnX: a series drawn against an X of its own is the chart whose x
// is that X, to the byte, its breaks included (D9 of tasks/05b-studio.md):
// with every series's X given and no x, and with the first series's X given
// and the others drawn against x. An empty X is a series of no points, not
// the chart's x.
func TestLinesOwnX(t *testing.T) {
	tests := []struct {
		x  []float64
		ys [][]float64
	}{
		{goldenX, [][]float64{goldenTrain, goldenVal}},
		{[]float64{0, nan, 2}, [][]float64{{1, 2, 3}, {3, 2, 1}}}, // a NaN x: two dots per line
	}
	for _, tt := range tests {
		var shared, own []Series
		for k, y := range tt.ys {
			shared = append(shared, Series{Name: strconv.Itoa(k), Y: y})
			own = append(own, Series{Name: strconv.Itoa(k), X: tt.x, Y: y})
		}
		mixed := slices.Clone(shared)
		mixed[0].X = tt.x
		want := drawLines(t, "title", "x", "y", tt.x, shared)
		if got := drawLines(t, "title", "x", "y", nil, own); !bytes.Equal(got, want) {
			t.Errorf("x = %v: every series against its own X, got\n%s\nwant\n%s", tt.x, got, want)
		}
		if got := drawLines(t, "title", "x", "y", tt.x, mixed); !bytes.Equal(got, want) {
			t.Errorf("x = %v: the first series against its own X, got\n%s\nwant\n%s", tt.x, got, want)
		}
	}
	ls := lines(parseSVG(t, drawLines(t, "", "", "", goldenX, []Series{{Name: "train", Y: goldenTrain}, {Name: "none", X: []float64{}}})))
	if len(ls) != 2 || ls[1].attrs["d"] != "" {
		t.Errorf("an empty X: lines %v, want 2, the last with no points", ls)
	}
}

// TestLinesXSpan: the x axis spans x and the X of every series, so that no
// series is cut off. Each row spans −5 … 20, whose ticks are 5 apart: the
// ends come from the X of two series, from x and the X of a series, or from
// an x that no series is drawn against.
func TestLinesXSpan(t *testing.T) {
	five, two := []float64{0, 5, 10, 15, 20}, []float64{-5, 3}
	y5, y2 := []float64{2, 3, 4, 3, 2}, []float64{1, 5}
	tests := []struct {
		name   string
		x      []float64
		series []Series
	}{
		{"the X of two series", nil, []Series{{Name: "a", X: five, Y: y5}, {Name: "b", X: two, Y: y2}}},
		{"x and the X of a series", five, []Series{{Name: "a", Y: y5}, {Name: "b", X: two, Y: y2}}},
		{"an x that no series is drawn against", two, []Series{{Name: "a", X: five, Y: y5}}},
	}
	want := []string{"-5", "0", "5", "10", "15", "20"}
	for _, tt := range tests {
		var got []string
		for _, e := range parseSVG(t, drawLines(t, "", "", "", tt.x, tt.series)) {
			if e.name == "text" && e.attrs["y"] == strconv.Itoa(bottom+20) { // a label of the x axis
				got = append(got, e.text)
			}
		}
		if !slices.Equal(got, want) {
			t.Errorf("%s: the x axis is labelled %q, want %q", tt.name, got, want)
		}
	}
}

var errWrite = errors.New("write failed")

type failingWriter struct{}

func (failingWriter) Write([]byte) (int, error) { return 0, errWrite }

func TestLinesErrors(t *testing.T) {
	x := []float64{0, 1}
	tests := []struct {
		name   string
		series []Series
		want   string // a substring of the error
	}{
		{"a short series", []Series{{Name: "a", Y: x}, {Name: "b", Y: []float64{1}}}, `"b" has 1 values for 2`},
		// b has as many values as x, but not as its own X.
		{"an X of another length", []Series{{Name: "a", Y: x}, {Name: "b", X: []float64{0, 1, 2}, Y: x}}, `"b" has 2 values for 3 x values`},
		{"more series than colors", slices.Repeat([]Series{{Name: "a", Y: x}}, len(palette)+1), "at most 8"},
	}
	for _, tt := range tests {
		var b bytes.Buffer
		if err := Lines(&b, "", "", "", x, tt.series); err == nil || !strings.Contains(err.Error(), tt.want) || b.Len() != 0 {
			t.Errorf("%s: Lines = %v, wrote %d bytes; want an error containing %q and nothing written", tt.name, err, b.Len(), tt.want)
		}
	}
	if err := Lines(failingWriter{}, "", "", "", x, []Series{{Name: "a", Y: x}}); !errors.Is(err, errWrite) {
		t.Errorf("Lines to a failing writer = %v, want its error", err)
	}
}

// goldenPoints are labels at 2-D points, as step 9(d) will draw the
// embeddings of a d = 2 model: two that XML must escape, one beyond the
// ASCII, and two left out, for a NaN X and an infinite Y.
var goldenPoints = []Point{
	{0.5, 1.2, "a"}, {0.6, 1.0, "e"}, {0.55, 1.1, "ą"},
	{-1.2, -0.3, "<"}, {-1.0, -0.5, "&"}, {0.1, -1.4, "␣"}, {nan, 0, "x"}, {0, inf, "y"},
}

// scatter draws points by Scatter and returns the elements of the chart, and
// the centres of its dots.
func scatter(t *testing.T, points []Point) (elems []elem, dots [][2]float64) {
	t.Helper()
	return drawPoints(t, func(w io.Writer) error { return Scatter(w, "Embeddings, d = 2", points) })
}

// drawPoints returns the elements of the chart that draw draws, and the
// centres of its dots.
func drawPoints(t *testing.T, draw func(io.Writer) error) (elems []elem, dots [][2]float64) {
	t.Helper()
	var b bytes.Buffer
	if err := draw(&b); err != nil {
		t.Fatal(err)
	}
	elems = parseSVG(t, b.Bytes())
	for _, e := range elems {
		if e.name == "circle" {
			cx, _ := strconv.ParseFloat(e.attrs["cx"], 64)
			cy, _ := strconv.ParseFloat(e.attrs["cy"], 64)
			dots = append(dots, [2]float64{cx, cy})
		}
	}
	return elems, dots
}

// TestScatter: a dot and a label per drawable point, the labels escaped, and
// one scale for both axes: from the dot of "a" to that of "&", the pixels
// per unit are the same across as up (to the 0.1 px of the coordinates),
// whether the y range sets the scale (the golden points) or the x range
// (their X stretched 4 times).
func TestScatter(t *testing.T) {
	elems, _ := scatter(t, goldenPoints)
	got := texts(elems)
	for _, stretch := range []float64{1, 4} {
		points := slices.Clone(goldenPoints)
		for i := range points {
			points[i].X *= stretch
		}
		_, dots := scatter(t, points)
		if len(dots) != 6 {
			t.Fatalf("X × %v: %d dots, want 6", stretch, len(dots))
		}
		a, amp := points[0], points[4]
		across := (dots[0][0] - dots[4][0]) / (a.X - amp.X)
		up := (dots[4][1] - dots[0][1]) / (a.Y - amp.Y)
		if !(math.Abs(across/up-1) <= 0.002) {
			t.Errorf("X × %v: %.2f px per unit across, %.2f up, want one scale", stretch, across, up)
		}
	}
	if slices.Contains(got, "x") || slices.Contains(got, "y") {
		t.Errorf("texts %q, want no label x or y", got)
	}
	for _, p := range goldenPoints[:6] {
		if !slices.Contains(got, p.Label) {
			t.Errorf("texts %q, want the label %q", got, p.Label)
		}
	}
	if err := Scatter(failingWriter{}, "", goldenPoints); !errors.Is(err, errWrite) {
		t.Errorf("Scatter to a failing writer = %v, want its error", err)
	}
}

// TestPoints: Scatter's dots and labels, but each axis spans its own values,
// so X stretched 4 times leaves every dot where it was, and the axes have their
// labels. Each axis has its own ticks: the X stretched gives other labels on x
// and the same on y.
func TestPoints(t *testing.T) {
	draw := func(points []Point) ([]elem, [][2]float64) {
		return drawPoints(t, func(w io.Writer) error { return Points(w, "Proxies", "repeated (%)", "unseen (%)", points) })
	}
	elems, dots := draw(goldenPoints)
	stretched := slices.Clone(goldenPoints)
	for i := range stretched {
		stretched[i].X *= 4
	}
	elems4, dots4 := draw(stretched)
	if len(dots) != 6 || !slices.Equal(dots, dots4) {
		t.Errorf("dots %v, and with X × 4 %v, want the same 6", dots, dots4)
	}
	got := texts(elems)
	for _, want := range []string{"Proxies", "repeated (%)", "unseen (%)", "a", "&", "␣"} {
		if !slices.Contains(got, want) {
			t.Errorf("texts %q, want %q", got, want)
		}
	}
	if slices.Contains(got, "x") || slices.Contains(got, "y") {
		t.Errorf("texts %q, want no label x or y", got)
	}
	ticks := func(elems []elem, anchor string) []string { // the tick labels of one axis
		var s []string
		for _, e := range elems {
			if e.name == "text" && e.attrs["text-anchor"] == anchor && e.attrs["fill"] == inkSoft && !strings.Contains(e.text, "(%)") {
				s = append(s, e.text)
			}
		}
		return s
	}
	if x, x4 := ticks(elems, "middle"), ticks(elems4, "middle"); slices.Equal(x, x4) {
		t.Errorf("x ticks %q, and %q with X × 4, want others", x, x4)
	}
	if y, y4 := ticks(elems, "end"), ticks(elems4, "end"); !slices.Equal(y, y4) {
		t.Errorf("y ticks %q, and %q with X × 4, want the same", y, y4)
	}
	if err := Points(failingWriter{}, "", "", "", goldenPoints); !errors.Is(err, errWrite) {
		t.Errorf("Points to a failing writer = %v, want its error", err)
	}
}

// TestGolden compares the charts with the files in testdata, which a browser
// shows as they are. To change the drawing, run
// go test ./internal/plot -run TestGolden -update and look at the files.
func TestGolden(t *testing.T) {
	tests := []struct {
		file string
		draw func(io.Writer) error
	}{
		{"lines.svg", func(w io.Writer) error {
			return Lines(w, "A loss curve, broken by NaN and ±Inf", "step", "loss (nats)", goldenX,
				[]Series{{Name: "train", Y: goldenTrain}, {Name: "val", Y: goldenVal}})
		}},
		{"scatter.svg", func(w io.Writer) error { return Scatter(w, "Embeddings, d = 2", goldenPoints) }},
		{"points.svg", func(w io.Writer) error {
			return Points(w, "Two quantities", "repeated word 4-grams (%)", "unseen words (%)", goldenPoints)
		}},
	}
	for _, tt := range tests {
		var got bytes.Buffer
		if err := tt.draw(&got); err != nil {
			t.Fatalf("%s: %v", tt.file, err)
		}
		path := filepath.Join("testdata", tt.file)
		if *update {
			if err := os.WriteFile(path, got.Bytes(), 0o644); err != nil {
				t.Fatal(err)
			}
			continue
		}
		want, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(got.Bytes(), want) {
			t.Errorf("%s: got\n%s\nwant\n%s", tt.file, got.Bytes(), want)
		}
	}
}
