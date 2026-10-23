package testutil

import (
	"fmt"
	"maps"
	"math"
	"slices"
	"testing"
)

func TestRuneCounts(t *testing.T) {
	tests := []struct {
		name string
		s    string
		want map[rune]int
	}{
		{"empty", "", map[rune]int{}},
		{"repeats", "abca", map[rune]int{'a': 2, 'b': 1, 'c': 1}},
		{"counts characters, not bytes", "żż", map[rune]int{'ż': 2}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := RuneCounts(tt.s); !maps.Equal(got, tt.want) {
				t.Errorf("RuneCounts(%q) = %v, want %v", tt.s, got, tt.want)
			}
		})
	}
}

// Corpus loads a real corpus, or skips this test if data/ is missing.
func TestCorpus(t *testing.T) {
	if text := Corpus(t, "shakespeare"); len(text) != 1115394 {
		t.Errorf("Tiny Shakespeare has %d bytes, want 1115394", len(text))
	}
}

// TestOneHot: row k has a single 1, in column x[k]; an id outside [0, v)
// panics.
func TestOneHot(t *testing.T) {
	got := OneHot([]int{2, 0, 2}, 3)
	want := []float32{0, 0, 1, 1, 0, 0, 0, 0, 1}
	if !slices.Equal(got.Shape, []int{3, 3}) || !slices.Equal(got.Data, want) {
		t.Errorf("OneHot([2 0 2], 3) = %v, want [3 3] %v", got, want)
	}
	for _, id := range []int{-1, 3} {
		MustPanic(t, fmt.Sprintf("OneHot of id %d over 3", id), func() { OneHot([]int{0, id}, 3) })
	}
}

// TestIsZero: true for no numbers and for zeros of either sign, false for any
// other number, NaN included.
func TestIsZero(t *testing.T) {
	nan := float32(math.NaN())
	tests := []struct {
		xs   []float32
		want bool
	}{
		{nil, true},
		{[]float32{0, float32(math.Copysign(0, -1)), 0}, true},
		{[]float32{0, 0, 1e-30}, false},
		{[]float32{-2, 0}, false},
		{[]float32{nan}, false},
	}
	for _, tt := range tests {
		if got := IsZero(tt.xs); got != tt.want {
			t.Errorf("IsZero(%v) = %v, want %v", tt.xs, got, tt.want)
		}
	}
}

// recorder is a testing.TB that records failures instead of failing the test.
type recorder struct {
	testing.TB
	failed bool
}

func (r *recorder) Helper()               {}
func (r *recorder) Errorf(string, ...any) { r.failed = true }

func TestMustPanic(t *testing.T) {
	var r recorder
	MustPanic(&r, "a panic", func() { panic("boom") })
	if r.failed {
		t.Error("MustPanic failed a function that panics")
	}
	MustPanic(&r, "no panic", func() {})
	if !r.failed {
		t.Error("MustPanic did not fail a function that returns normally")
	}
}

// TestLongExperiment: without LLM_LONG=1 a long experiment skips, with it
// it runs (unless -short, which skips every experiment).
func TestLongExperiment(t *testing.T) {
	for _, tt := range []struct {
		env  string
		runs bool
	}{{"", false}, {"0", false}, {"true", false}, {"1", !testing.Short()}} {
		t.Run("LLM_LONG="+tt.env, func(t *testing.T) {
			t.Setenv("LLM_LONG", tt.env)
			ran := false
			t.Run("experiment", func(t *testing.T) {
				LongExperiment(t)
				ran = true
			})
			if ran != tt.runs {
				t.Errorf("the experiment ran: %v, want %v", ran, tt.runs)
			}
		})
	}
}
