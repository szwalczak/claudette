package testutil

import (
	"maps"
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
