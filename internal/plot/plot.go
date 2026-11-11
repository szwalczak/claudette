// Package plot draws charts as SVG written by hand: line charts of the columns
// of a CSV log (the loss curves) and labelled scatter plots (the embeddings of
// a d = 2 model). The output is plain SVG 1.1 with no scripts and no external
// fonts, readable in any browser and in the IDE. Axes have round ticks
// (derivation 12). See tasks/04-mlp.md, D10; a series with x values of its
// own, for the studio's charts, is D9 of tasks/05b-studio.md, a chart of
// lines that rise is step 7 of tasks/06-bpe.md, and labelled points on axes of
// their own are step 10 of tasks/09-inference.md.
package plot

import (
	"encoding/xml"
	"fmt"
	"io"
	"math"
	"strconv"
	"strings"
)

// The page: its size in pixels, and the plot area inside it, which the
// margins leave for the title, the ticks and the axis labels.
const (
	width, height = 720, 450
	left, right   = 72, width - 24
	top, bottom   = 48, height - 56
	// xTicks and yTicks are the most ticks of each axis (derivation 12).
	xTicks, yTicks = 8, 6
	// pad is the share of the data's range added on each side of an axis, so
	// that no mark touches the frame.
	pad = 0.05
	// maxValue is the largest |value| drawn (drawable): beyond it a value is
	// left out like ±Inf, since the padded range of two such values could
	// overflow.
	maxValue = 1e300
	// minWidth is the narrowest range an axis spans, relative to its largest
	// |value| (wide).
	minWidth = 1e-9
	// slack is how far outside [lo, hi], in steps, a tick may lie and still be
	// kept (ticks).
	slack = 1e-5
)

// The colors. palette holds the series colors in the fixed order in which
// they are given out: 8 hues whose neighbours stay apart under the common
// kinds of color blindness (the categorical palette of Claude's data
// visualization guidance). A chart with more series is an error, not a cycle
// of the same colors. Text is ink, never a series color.
var palette = [...]string{"#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"}

const (
	surface   = "#fcfcfb" // the background
	ink       = "#0b0b0b" // the title and the legend
	inkSoft   = "#52514e" // the ticks and the axis labels
	gridColor = "#e1e0d9"
	axisColor = "#c3c2b7"
)

// Series is one line of a line chart: its name, for the legend, its x values,
// and a y value per x. A nil X stands for the chart's x. A series with an X of
// its own is drawn against it (D9 of tasks/05b-studio.md), so that one chart
// can hold lines whose points are at different x: the ticks of a run, its
// points, and a constant line of two points. An empty X that is not nil is a
// series of no points.
type Series struct {
	Name string
	X    []float64
	Y    []float64
}

// Lines writes an SVG line chart to w: each series's Y against its X, or
// against x if its X is nil, one color per series in the order given, a
// legend in the top right corner when there are two series or more. A series
// has as many values as its x. The x axis spans x and the X of every series. A
// point with an x or y that is NaN, ±Inf or beyond ±maxValue is left out, and
// breaks its line there instead of stretching the axis; a point between two
// such breaks is drawn as a dot. Values that agree to 9 digits are drawn as a
// constant (span). title, xLabel and yLabel may be empty, and are then left
// out. It returns an error for a series of another length than its x, more
// series than the palette has colors, or a failed write to w (the chart is
// written in one Write).
func Lines(w io.Writer, title, xLabel, yLabel string, x []float64, series []Series) error {
	return lineChart(w, false, title, xLabel, yLabel, x, series)
}

// LinesRising is Lines with the legend in the top left corner, for lines that
// rise: they end where Lines has its legend, and leave this corner free, as a
// falling loss leaves the other. The corner is chosen by the caller and not from
// the data, so that it stays put on a chart redrawn as a run goes on.
func LinesRising(w io.Writer, title, xLabel, yLabel string, x []float64, series []Series) error {
	return lineChart(w, true, title, xLabel, yLabel, x, series)
}

// lineChart writes the chart of Lines, its legend at the left if legendLeft.
func lineChart(w io.Writer, legendLeft bool, title, xLabel, yLabel string, x []float64, series []Series) error {
	if len(series) > len(palette) {
		return fmt.Errorf("plot: %d series, at most %d (one color each)", len(series), len(palette))
	}
	xs, ys := make([][]float64, len(series)), make([][]float64, len(series)) // each series's x and y
	for k, s := range series {
		xs[k], ys[k] = s.X, s.Y
		if s.X == nil {
			xs[k] = x
		}
		if len(s.Y) != len(xs[k]) {
			return fmt.Errorf("plot: series %q has %d values for %d x values", s.Name, len(s.Y), len(xs[k]))
		}
	}
	xlo, xhi := padded(append(xs, x))
	ylo, yhi := padded(ys)
	c := newChart(title, xLabel, yLabel, newAxis(xlo, xhi, left, right, xTicks), newAxis(ylo, yhi, bottom, top, yTicks))
	for k, s := range series {
		c.add(`<path d="%s" fill="none" stroke="%s" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>`,
			c.path(xs[k], s.Y), palette[k])
	}
	if len(series) >= 2 {
		// The legend, in a top corner: a row of 18 px per series, a 20 px stroke
		// of its color at the edge of the plot, and its name inside of that.
		strokeX, nameX, anchor := right-28, right-36, "end"
		if legendLeft {
			strokeX, nameX, anchor = left+8, left+36, "start"
		}
		for k, s := range series {
			y := top + 14 + 18*k
			c.add(`<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="%s" stroke-width="2" stroke-linecap="round"/>`,
				strokeX, y-4, strokeX+20, y-4, palette[k])
			c.add(`<text x="%d" y="%d" text-anchor="%s" fill="%s">%s</text>`, nameX, y, anchor, ink, escape(s.Name))
		}
	}
	return c.end(w)
}

// Point is one point of a scatter plot, drawn with its label to the right.
type Point struct {
	X, Y  float64
	Label string
}

// Scatter writes an SVG scatter plot of points to w: a dot per point, in the
// first series color with a ring of the background so that overlapping dots
// stay apart, and its label beside it. Both axes have the same scale, so
// that distances on the page are distances between the points: the axis
// with more units per pixel keeps its range, and the other is widened about
// its middle. A point with an X or Y that is NaN, ±Inf or beyond ±maxValue
// is left out. It returns the error of the one Write to w.
func Scatter(w io.Writer, title string, points []Point) error {
	return pointChart(w, true, title, "", "", points)
}

// Points is Scatter with axes of their own, for points whose X and Y are
// different quantities (step 10 of tasks/09-inference.md): each axis spans its
// own values, padded as a line chart's are, and has the label xLabel or yLabel,
// left out if empty.
func Points(w io.Writer, title, xLabel, yLabel string, points []Point) error {
	return pointChart(w, false, title, xLabel, yLabel, points)
}

// pointChart writes the chart of Scatter if oneScale, and of Points if not.
func pointChart(w io.Writer, oneScale bool, title, xLabel, yLabel string, points []Point) error {
	xs, ys := make([]float64, len(points)), make([]float64, len(points))
	for i, p := range points {
		xs[i], ys[i] = p.X, p.Y
	}
	xlo, xhi := padded([][]float64{xs})
	ylo, yhi := padded([][]float64{ys})
	if oneScale {
		unit := max((xhi-xlo)/(right-left), (yhi-ylo)/(bottom-top)) // per pixel
		xlo, xhi = centered(xlo, xhi, unit*(right-left))
		ylo, yhi = centered(ylo, yhi, unit*(bottom-top))
	}
	c := newChart(title, xLabel, yLabel, newAxis(xlo, xhi, left, right, xTicks), newAxis(ylo, yhi, bottom, top, yTicks))
	for _, p := range points {
		if !drawable(p.X) || !drawable(p.Y) {
			continue
		}
		px, py := c.x.pixel(p.X), c.y.pixel(p.Y)
		c.add(`<circle cx="%.1f" cy="%.1f" r="4" fill="%s" stroke="%s" stroke-width="2"/>`, px, py, palette[0], surface)
		c.add(`<text x="%.1f" y="%.1f" fill="%s">%s</text>`, px+7, py+4, ink, escape(p.Label))
	}
	return c.end(w)
}

// centered returns the range of the given width that has the middle of lo … hi.
func centered(lo, hi, width float64) (float64, float64) {
	mid := (lo + hi) / 2
	return mid - width/2, mid + width/2
}

// axis maps the data values lo … hi onto the pixels from … to (from > to for
// a y axis, whose pixels grow downwards), and has ticks at round values.
type axis struct {
	lo, hi   float64
	from, to float64
	ticks    []float64
	decimals int // printed after the decimal point of every tick
}

// newAxis returns the axis that maps lo … hi onto from … to, with at most
// most ticks.
func newAxis(lo, hi, from, to float64, most int) axis {
	ticks, decimals := ticks(lo, hi, most)
	return axis{lo: lo, hi: hi, from: from, to: to, ticks: ticks, decimals: decimals}
}

// padded returns the range of the drawable numbers in values (span), widened
// by pad on each side.
func padded(values [][]float64) (lo, hi float64) {
	lo, hi = span(values)
	return lo - pad*(hi-lo), hi + pad*(hi-lo)
}

// pixel returns the pixel of the value v: from at lo, to at hi, linear between.
func (a axis) pixel(v float64) float64 {
	return a.from + (v-a.lo)/(a.hi-a.lo)*(a.to-a.from)
}

// label returns the tick v as text, with the axis's decimals.
func (a axis) label(v float64) string {
	return strconv.FormatFloat(v, 'f', a.decimals, 64)
}

// span returns the smallest and the largest drawable number in values: NaN,
// ±Inf and values beyond ±maxValue are left out, so that they do not stretch
// the axis. No drawable number at all gets the range 0 … 1. A constant, and
// any range that is not wide, gets its middle ± max(1, |middle|/10)
// (derivation 12). So the range is always wide.
func span(values [][]float64) (lo, hi float64) {
	lo, hi = math.Inf(1), math.Inf(-1)
	for _, vs := range values {
		for _, v := range vs {
			if drawable(v) {
				lo, hi = min(lo, v), max(hi, v)
			}
		}
	}
	switch {
	case lo > hi:
		return 0, 1
	case !wide(lo, hi):
		mid := (lo + hi) / 2
		d := max(1, math.Abs(mid)/10)
		return mid - d, mid + d
	}
	return lo, hi
}

// wide reports whether hi − lo is more than minWidth = 10⁻⁹ of the largest
// |value| of the range, or of 10⁻⁹⁰ for a range nearer 0. A float64 holds
// about 16 digits. In a narrower range, say 1 … 1 + 2⁻⁵², the tick indices
// i ≈ lo/step would pass 2⁵³, where i++ no longer changes i and the loop of
// ticks never ends; and next to 0 the step would underflow.
func wide(lo, hi float64) bool {
	return hi-lo > minWidth*max(math.Abs(lo), math.Abs(hi), 1e-90)
}

// ticks returns at most most round ticks in [lo, hi] (derivation 12): the raw
// step s = (hi − lo)/(most − 1), written m·10ᵉ with 1 ≤ m < 10, has m rounded
// up to 1, 2, 5 or 10; the ticks are the multiples i·step in [lo, hi], each
// computed from i rather than by adding the step up, which drifts. decimals
// is how many digits after the decimal point the step needs. A tick up to
// slack = 10⁻⁵ steps outside [lo, hi] is kept, so that a range ending on a
// multiple of the step gets that tick despite rounding: 0.3/0.1 =
// 2.9999999999999996, and in a range just wide enough i reaches 10¹⁰, where
// lo/step can be off by 10⁻⁶. It panics unless lo … hi is wide (so lo < hi),
// hi − lo is finite and most ≥ 2.
func ticks(lo, hi float64, most int) (ts []float64, decimals int) {
	if !wide(lo, hi) || math.IsInf(hi-lo, 0) || most < 2 {
		panic(fmt.Sprintf("plot: ticks(%v, %v, %d), want a wide, finite range and most ≥ 2", lo, hi, most))
	}
	s := (hi - lo) / float64(most-1)
	e := int(math.Floor(math.Log10(s)))
	var m float64
	switch r := s / math.Pow10(e); {
	case r <= 1:
		m = 1
	case r <= 2:
		m = 2
	case r <= 5:
		m = 5
	default:
		m, e = 1, e+1
	}
	step := m * math.Pow10(e)
	for i := math.Ceil(lo/step - slack); i <= math.Floor(hi/step+slack); i++ {
		t := i * step
		if t == 0 {
			t = 0 // −0, from i = −0, would print as "-0"
		}
		ts = append(ts, t)
	}
	return ts, -min(e, 0)
}

// chart is an SVG document being written: the page, the grid, the ticks and
// the text, to which Lines and Scatter add their marks before end.
type chart struct {
	b    strings.Builder
	x, y axis
}

// newChart starts a chart with the axes x and y: the background, a grid line
// and a label at every tick, the frame's left and bottom edges, and the title
// and the axis labels that are not empty.
func newChart(title, xLabel, yLabel string, x, y axis) *chart {
	c := &chart{x: x, y: y}
	c.add(`<svg xmlns="http://www.w3.org/2000/svg" version="1.1" width="%d" height="%d" viewBox="0 0 %d %d" font-family="system-ui, sans-serif" font-size="12">`,
		width, height, width, height)
	c.add(`<rect width="%d" height="%d" fill="%s"/>`, width, height, surface)
	for _, t := range x.ticks {
		px := x.pixel(t)
		c.add(`<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="%s" stroke-width="1"/>`, px, top, px, bottom, gridColor)
		c.add(`<text x="%.1f" y="%d" text-anchor="middle" fill="%s">%s</text>`, px, bottom+20, inkSoft, x.label(t))
	}
	for _, t := range y.ticks {
		py := y.pixel(t)
		c.add(`<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="%s" stroke-width="1"/>`, left, py, right, py, gridColor)
		c.add(`<text x="%d" y="%.1f" text-anchor="end" fill="%s">%s</text>`, left-8, py+4, inkSoft, y.label(t))
	}
	c.add(`<path d="M%d %dV%dH%d" fill="none" stroke="%s" stroke-width="1"/>`, left, top, bottom, right, axisColor)
	if title != "" {
		c.add(`<text x="%d" y="28" font-size="16" font-weight="600" fill="%s">%s</text>`, left, ink, escape(title))
	}
	if xLabel != "" {
		c.add(`<text x="%d" y="%d" text-anchor="middle" fill="%s">%s</text>`, (left+right)/2, height-14, inkSoft, escape(xLabel))
	}
	if yLabel != "" {
		c.add(`<text transform="translate(20 %d) rotate(-90)" text-anchor="middle" fill="%s">%s</text>`, (top+bottom)/2, inkSoft, escape(yLabel))
	}
	return c
}

// add appends one element of the document, formatted, on a line of its own.
func (c *chart) add(format string, args ...any) {
	fmt.Fprintf(&c.b, format+"\n", args...)
}

// path returns the SVG path data of the line through the points (x[i], y[i]):
// a point with a coordinate that is not drawable is left out and ends a
// segment, the next drawable point starts one ("M"), and a segment of a single
// point is a line of length 0 to itself, which the round cap draws as a dot.
func (c *chart) path(x, y []float64) string {
	var d strings.Builder
	n := 0 // points in the current segment
	for i := range x {
		if !drawable(x[i]) || !drawable(y[i]) {
			if n == 1 {
				d.WriteString("l0 0")
			}
			n = 0
			continue
		}
		cmd := "L"
		if n == 0 {
			cmd = "M"
		}
		fmt.Fprintf(&d, "%s%.1f %.1f", cmd, c.x.pixel(x[i]), c.y.pixel(y[i]))
		n++
	}
	if n == 1 {
		d.WriteString("l0 0")
	}
	return d.String()
}

// end closes the document and writes it to w in one Write.
func (c *chart) end(w io.Writer) error {
	c.add("</svg>")
	_, err := io.WriteString(w, c.b.String())
	return err
}

// escape returns s as XML text, valid in an element and in an attribute: <,
// >, &, quotes and the control characters escaped, and the characters that
// XML 1.0 does not allow replaced by U+FFFD.
func escape(s string) string {
	var b strings.Builder
	xml.EscapeText(&b, []byte(s)) // a strings.Builder never fails
	return b.String()
}

// drawable reports whether v is a number within ±maxValue: false for NaN, for
// ±Inf, and for values so large that a range of them could overflow.
func drawable(v float64) bool { return math.Abs(v) <= maxValue }
