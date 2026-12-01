package dataset_test

import (
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"unicode/utf8"

	"tolk/internal/dataset"
	"tolk/internal/fetch"
	"tolk/internal/testutil"
)

// TestRealCorpora checks the cleaned corpora against the figures of D1.
func TestRealCorpora(t *testing.T) {
	tests := []struct {
		name        string
		chars       int // runes after cleaning
		distinct    int
		start       string
		end         string
		contains    []string
		notContains []string
		digits      string // the digits that are left
		rare        map[rune]int
		removed     []rune // runes of the raw file that the cleaning removes, sorted
	}{
		{
			name: "shakespeare", chars: 1115394, distinct: 65,
			start: "First Citizen:\n", end: "Whiles thou art waking.\n",
			contains:    []string{"Now is the winter of our discontent"},
			notContains: []string{"\r"},
		},
		{
			name: "pan-tadeusz", chars: 445642, distinct: 87,
			start: "Księga pierwsza\n", end: "zielonej ruty…\n\n\n\n\n",
			contains:    []string{"Litwo! Ojczyzno moja!"},
			notContains: []string{"http", "ISBN", "Wolne Lektury", "\r"},
			digits:      "128", // "Rok 1812"
			rare:        map[rune]int{'æ': 2, 'à': 1},
			removed:     []rune("\r0345679"),
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			text := testutil.Corpus(t, tt.name)
			counts := testutil.RuneCounts(text)
			if got := utf8.RuneCountInString(text); got != tt.chars {
				t.Errorf("%d characters, want %d", got, tt.chars)
			}
			if len(counts) != tt.distinct {
				t.Errorf("%d distinct characters, want %d", len(counts), tt.distinct)
			}
			if !strings.HasPrefix(text, tt.start) {
				t.Errorf("text starts with %q, want %q", text[:min(len(text), len(tt.start)+10)], tt.start)
			}
			if !strings.HasSuffix(text, tt.end) {
				t.Errorf("text ends with %q, want %q", text[max(len(text)-len(tt.end)-10, 0):], tt.end)
			}
			for _, s := range tt.contains {
				if !strings.Contains(text, s) {
					t.Errorf("text does not contain %q", s)
				}
			}
			for _, s := range tt.notContains {
				if strings.Contains(text, s) {
					t.Errorf("text contains %q", s)
				}
			}
			for r, n := range tt.rare {
				if counts[r] != n {
					t.Errorf("%q occurs %d times, want %d", r, counts[r], n)
				}
			}
			if tt.digits != "" {
				var got []rune
				for r := '0'; r <= '9'; r++ {
					if counts[r] > 0 {
						got = append(got, r)
					}
				}
				if string(got) != tt.digits {
					t.Errorf("digits left: %q, want %q", got, tt.digits)
				}
			}

			// What the cleaning removes, character by character.
			src, _ := fetch.Lookup(tt.name)
			raw, err := os.ReadFile(filepath.Join(testutil.DataDir, src.File))
			if err != nil {
				t.Fatal(err)
			}
			var removed []rune
			for _, r := range slices.Sorted(maps.Keys(testutil.RuneCounts(string(raw)))) {
				if counts[r] == 0 {
					removed = append(removed, r)
				}
			}
			if !slices.Equal(removed, slices.Sorted(slices.Values(tt.removed))) {
				t.Errorf("cleaning removes the characters %q, want %q", removed, tt.removed)
			}
			if tt.name == "shakespeare" && text != string(raw) {
				t.Error("Tiny Shakespeare was changed")
			}
		})
	}
}

// TestCorpusSegments cuts both corpora into phase 4's chunks of 1,000
// characters (D12 of tasks/06-bpe.md): 1,116 and 446 of them, the last of 394
// and 642 characters, and none cuts a character.
func TestCorpusSegments(t *testing.T) {
	tests := []struct {
		name       string
		segs, last int
	}{{"shakespeare", 1116, 394}, {"pan-tadeusz", 446, 642}}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			text := testutil.Corpus(t, tt.name)
			segs := dataset.Segments(text, dataset.Chunk)
			checkSegments(t, segs, text, dataset.Chunk)
			if last := utf8.RuneCountInString(segs[len(segs)-1]); len(segs) != tt.segs || last != tt.last {
				t.Errorf("%d segments, the last of %d characters, want %d and %d", len(segs), last, tt.segs, tt.last)
			}
		})
	}
}

// TestCharFrequencies prints the character frequency table of both corpora:
// the ten most frequent characters and the ten rarest, and the context of every
// character that occurs at most three times, to see what the tail of the
// vocabulary is.
func TestCharFrequencies(t *testing.T) {
	testutil.Experiment(t)
	for _, name := range []string{"shakespeare", "pan-tadeusz"} {
		t.Run(name, func(t *testing.T) {
			text := testutil.Corpus(t, name)
			counts := testutil.RuneCounts(text)
			chars := slices.SortedFunc(maps.Keys(counts), func(a, b rune) int {
				if counts[a] != counts[b] {
					return counts[b] - counts[a] // most frequent first
				}
				return int(a - b)
			})
			total := utf8.RuneCountInString(text)
			t.Logf("%s: %d characters, %d distinct", name, total, len(chars))
			row := func(r rune) string {
				return fmt.Sprintf("%-8q %8d  %6.3f%%", r, counts[r], 100*float64(counts[r])/float64(total))
			}
			for _, r := range chars[:10] {
				t.Logf("  top   %s", row(r))
			}
			for _, r := range chars[len(chars)-10:] {
				t.Logf("  rare  %s", row(r))
			}
			runes := []rune(text)
			for _, r := range chars {
				if counts[r] <= 3 {
					i := slices.Index(runes, r)
					t.Logf("  %q (%d×) first in: %q", r, counts[r], string(runes[max(i-25, 0):min(i+25, len(runes))]))
				}
			}
		})
	}
}
