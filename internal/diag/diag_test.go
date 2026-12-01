package diag

import (
	"math"
	"slices"
	"testing"

	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// nan and inf are float32 NaN and +Inf, for the tables.
var (
	nan = float32(math.NaN())
	inf = float32(math.Inf(1))
)

// TestSummarize: 1, 2, 3, 4 have the mean 2.5 and the deviations ±1.5 and
// ±0.5, so Std = √1.25; equal numbers give a Std of exactly 0, also for a
// number that is not exact in binary, since the two passes subtract the mean
// that the first computed; one number is its own mean and range; a NaN makes
// all four NaN, wherever it is; +Inf makes Std NaN (∞ − ∞).
func TestSummarize(t *testing.T) {
	tests := []struct {
		name string
		xs   []float32
		want Summary
	}{
		{"1 to 4", []float32{3, 1, 4, 2}, Summary{2.5, math.Sqrt(1.25), 1, 4}},
		{"equal", []float32{0.1, 0.1, 0.1}, Summary{float64(float32(0.1)), 0, float64(float32(0.1)), float64(float32(0.1))}},
		{"one number", []float32{-7}, Summary{-7, 0, -7, -7}},
		{"NaN first", []float32{nan, 1, 2}, Summary{math.NaN(), math.NaN(), math.NaN(), math.NaN()}},
		{"NaN last", []float32{1, 2, nan}, Summary{math.NaN(), math.NaN(), math.NaN(), math.NaN()}},
		{"+Inf", []float32{1, inf}, Summary{math.Inf(1), math.NaN(), 1, math.Inf(1)}},
	}
	for _, tt := range tests {
		got := Summarize(tt.xs)
		if !testutil.Same(got.Mean, tt.want.Mean) || !testutil.Same(got.Min, tt.want.Min) || !testutil.Same(got.Max, tt.want.Max) ||
			!(testutil.Same(got.Std, tt.want.Std) || math.Abs(got.Std-tt.want.Std) <= 1e-15) {
			t.Errorf("%s: Summarize(%v) = %+v, want %+v", tt.name, tt.xs, got, tt.want)
		}
	}
}

// TestSaturated: the share of |x| > beyond, each sign counted, a value equal
// to beyond not counted, and a NaN not saturated but counted in the
// denominator. (The float32 nearest 0.99 is above 0.99, so the table uses
// 0.75, which is exact.)
func TestSaturated(t *testing.T) {
	tests := []struct {
		xs   []float32
		want float64
	}{
		{[]float32{-1, -0.8, 0, 0.5, 0.75, 0.76}, 3.0 / 6},
		{[]float32{0.1, -0.2}, 0},
		{[]float32{-inf, inf}, 1},
		{[]float32{nan, 1, 0, 0}, 1.0 / 4},
	}
	for _, tt := range tests {
		if got := Saturated(tt.xs, 0.75); got != tt.want {
			t.Errorf("Saturated(%v, 0.75) = %v, want %v", tt.xs, got, tt.want)
		}
	}
}

// TestSpread: a row of equal numbers has a spread of exactly 0, also when the
// rows differ from each other (a constant initialization); the rows (0, 2),
// (1, 1) and (4, 4) have standard deviations 1, 0 and 0, so a spread of 1/3,
// the mean over the 3 rows and not the 2 units; a transposed view is read as
// the matrix it shows, rows (0, 0) and (2, 2) with a spread of 0, where its
// data read row by row, (0, 2) and (0, 2), would give 1; a NaN gives NaN.
func TestSpread(t *testing.T) {
	m := func(b, h int, xs ...float32) *tensor.Tensor { return tensor.FromSlice(xs, b, h) }
	tests := []struct {
		name string
		x    *tensor.Tensor
		want float64
	}{
		{"one constant row", m(1, 3, 0.3, 0.3, 0.3), 0},
		{"constant rows that differ", m(3, 4, 0.1, 0.1, 0.1, 0.1, -2, -2, -2, -2, 7, 7, 7, 7), 0},
		{"0 2, 1 1 and 4 4", m(3, 2, 0, 2, 1, 1, 4, 4), 1.0 / 3},
		{"a transposed view", m(2, 2, 0, 2, 0, 2).Transpose(0, 1), 0},
		{"one unit", m(2, 1, 3, 5), 0},
		{"NaN", m(2, 2, 0, 2, nan, 1), math.NaN()},
	}
	for _, tt := range tests {
		if got := Spread(tt.x); !testutil.Same(got, tt.want) {
			t.Errorf("%s: Spread = %v, want %v", tt.name, got, tt.want)
		}
	}
}

// TestHistogramFlat: a uniform grid of k values in each of the bins of
// [lo, hi], at the centres of k sub-bins, gives every bin the density
// 1/(hi − lo), and the densities times the width of a bin sum to 1; the
// centres are lo + (i + ½)·w.
func TestHistogramFlat(t *testing.T) {
	const lo, hi, bins, k = -1.5, 2.5, 8, 5
	var xs []float32
	for j := range bins * k {
		xs = append(xs, float32(lo+(float64(j)+0.5)*(hi-lo)/(bins*k)))
	}
	centres, density, nans := Histogram(xs, lo, hi, bins)
	w := (hi - lo) / float64(bins)
	var total float64
	for i := range bins {
		if want := lo + (float64(i)+0.5)*w; !(math.Abs(centres[i]-want) <= 1e-15) {
			t.Errorf("centre %d = %v, want %v", i, centres[i], want)
		}
		if want := 1 / (hi - lo); !(math.Abs(density[i]-want) <= 1e-15) {
			t.Errorf("density %d = %v, want 1/(hi − lo) = %v", i, density[i], want)
		}
		total += density[i] * w
	}
	if !(math.Abs(total-1) <= 1e-15) {
		t.Errorf("Σ density·w = %v, want 1", total)
	}
	if nans != 0 {
		t.Errorf("%d NaN reported, want 0", nans)
	}
}

// TestHistogramEnds: in four bins of [0, 4], values below 0 (−Inf too) and 0
// itself count in the first bin, values above 4 (+Inf too) and 4 itself in
// the last, and each value inside in the bin of its integer part. A NaN is
// counted nowhere: the densities are those of the other values, and the
// number of NaN is reported. Every value NaN gives densities of 0.
func TestHistogramEnds(t *testing.T) {
	tests := []struct {
		name   string
		xs     []float32
		counts []float64 // per bin
		nans   int
	}{
		{"inside", []float32{0.5, 1, 1.5, 2.999, 3.25}, []float64{1, 2, 1, 1}, 0},
		{"the ends", []float32{-inf, -3, 0, 4, 9, inf}, []float64{3, 0, 0, 3}, 0},
		{"NaN", []float32{nan, 0.5, nan, 3.5}, []float64{1, 0, 0, 1}, 2},
		{"every value NaN", []float32{nan, nan}, []float64{0, 0, 0, 0}, 2},
	}
	for _, tt := range tests {
		_, density, nans := Histogram(tt.xs, 0, 4, 4)
		counted := float64(len(tt.xs) - tt.nans)
		for i, c := range tt.counts {
			want := 0.0
			if counted > 0 {
				want = c / counted // a bin is 1 wide
			}
			if density[i] != want {
				t.Errorf("%s: density %v, want the counts %v over %v", tt.name, density, tt.counts, counted)
				break
			}
		}
		if nans != tt.nans {
			t.Errorf("%s: %d NaN reported, want %d", tt.name, nans, tt.nans)
		}
	}
}

// TestRatio: a set of twice the spread of another, shifted, has the ratio 2;
// a den of equal numbers gives +Inf, and NaN when num's are equal too.
func TestRatio(t *testing.T) {
	tests := []struct {
		name     string
		num, den []float32
		want     float64
	}{
		{"twice", []float32{10, 14, 12}, []float32{-1, 1, 0}, 2},
		{"over equal numbers", []float32{1, 2}, []float32{0, 0}, math.Inf(1)},
		{"equal over equal", []float32{3, 3}, []float32{0, 0}, math.NaN()},
	}
	for _, tt := range tests {
		if got := Ratio(tt.num, tt.den); !testutil.Same(got, tt.want) {
			t.Errorf("%s: Ratio(%v, %v) = %v, want %v", tt.name, tt.num, tt.den, got, tt.want)
		}
	}
}

// TestPanics: an empty input, a matrix with no row or no column or a tensor of
// another rank, a bad range or no bins, and sets of different sizes.
func TestPanics(t *testing.T) {
	one := []float32{1}
	tests := []struct {
		name string
		f    func()
	}{
		{"Summarize of nothing", func() { Summarize(nil) }},
		{"Saturated of nothing", func() { Saturated(nil, 0.99) }},
		{"Spread of a vector", func() { Spread(tensor.New(3)) }},
		{"Spread of 0×3", func() { Spread(tensor.New(0, 3)) }},
		{"Spread of 3×0", func() { Spread(tensor.New(3, 0)) }},
		{"Spread of rank 3", func() { Spread(tensor.New(2, 2, 2)) }},
		{"Histogram of nothing", func() { Histogram(nil, 0, 1, 4) }},
		{"Histogram with lo = hi", func() { Histogram(one, 1, 1, 4) }},
		{"Histogram with lo > hi", func() { Histogram(one, 2, 1, 4) }},
		{"Histogram with lo NaN", func() { Histogram(one, math.NaN(), 1, 4) }},
		{"Histogram with hi NaN", func() { Histogram(one, 0, math.NaN(), 4) }},
		{"Histogram with lo −Inf", func() { Histogram(one, math.Inf(-1), 1, 4) }},
		{"Histogram with hi +Inf", func() { Histogram(one, 0, math.Inf(1), 4) }},
		{"Histogram in 0 bins", func() { Histogram([]float32{nan}, 0, 1, 0) }}, // a NaN reaches no bin, so only the check panics
		{"Ratio of nothing", func() { Ratio(nil, nil) }},
		{"Ratio of different sizes", func() { Ratio(one, []float32{1, 2}) }},
	}
	for _, tt := range tests {
		testutil.MustPanic(t, tt.name, tt.f)
	}
}

// TestHistogramOfOneBin: one bin holds every value that is not NaN, with the
// density 1/(hi − lo), wherever the values are.
func TestHistogramOfOneBin(t *testing.T) {
	centres, density, _ := Histogram([]float32{-5, 0.5, 9, nan}, 0, 2, 1)
	if !slices.Equal(centres, []float64{1}) || !slices.Equal(density, []float64{0.5}) {
		t.Errorf("Histogram in one bin of [0, 2] = %v, %v; want [1], [0.5]", centres, density)
	}
}

// TestHistogramJustBelowHi: a value below hi whose bin index rounds up to
// bins lands in the last bin. In 4 bins of [−10¹⁰, 1], the float32 just below
// 1, 1 − 2⁻²⁴, is 10¹⁰ + 1 − 2⁻²⁴ above lo, which rounds to 10¹⁰ + 1 = hi − lo
// in float64 (whose spacing there is 2⁻¹⁹), so the index is exactly 4.
func TestHistogramJustBelowHi(t *testing.T) {
	_, density, _ := Histogram([]float32{math.Nextafter32(1, 0)}, -1e10, 1, 4)
	if !(density[3] > 0) {
		t.Errorf("Histogram of 1 − 2⁻²⁴ in 4 bins of [−10¹⁰, 1] = %v, want it in the last bin", density)
	}
}
