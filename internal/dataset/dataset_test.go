package dataset

import (
	"errors"
	"fmt"
	"io/fs"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"unicode/utf8"

	"llm/internal/fetch"
)

// realData is the data directory, seen from this package. It is not in git, so
// tests that need it skip when it is missing.
const realData = "../../data"

// experiment skips t under go test -short. Experiments log the numbers for the
// Results of tasks/03-bigram.md.
func experiment(t *testing.T) {
	t.Helper()
	if testing.Short() {
		t.Skip("experiment; run without -short")
	}
}

// loadReal loads and cleans a real corpus, or skips t if it was not fetched.
func loadReal(t *testing.T, name string) string {
	t.Helper()
	text, err := Load(realData, name)
	if errors.Is(err, fs.ErrNotExist) {
		t.Skipf("%v; run go run ./cmd/fetch", err)
	}
	if err != nil {
		t.Fatal(err)
	}
	return text
}

func runeCounts(s string) map[rune]int {
	counts := map[rune]int{}
	for _, r := range s {
		counts[r]++
	}
	return counts
}

func TestCleanPanTadeusz(t *testing.T) {
	tests := []struct {
		name string
		raw  string
		want string
	}{
		{"CRLF becomes LF", "Księga pierwsza\r\nLitwo!\r\n", "Księga pierwsza\nLitwo!\n"},
		{
			"header and footer are cut, the first and last lines stay",
			"Adam Mickiewicz\r\nPan Tadeusz\r\nISBN 978\r\n\r\n\r\nKsięga pierwsza\r\n\r\nLitwo! Ojczyzno moja!\r\n" +
				"zielonej ruty…\r\n\r\n-----\r\nTa lektura, http://wolnelektury.pl\r\n",
			"Księga pierwsza\n\nLitwo! Ojczyzno moja!\nzielonej ruty…\n\n",
		},
		{"no header marker: the footer is still cut", "a\r\nb\r\n-----\r\nfooter", "a\nb\n"},
		{"no footer marker: the header is still cut", "Title\nKsięga pierwsza\nx", "Księga pierwsza\nx"},
		{"neither marker: only CRLF changes", "a\r\nb", "a\nb"},
		{"empty text", "", ""},
		{"a footer rule at the very end, without a newline", "Księga pierwsza\nx\n-----", "Księga pierwsza\nx\n"},
		{
			"only whole lines are markers",
			"intro Księga pierwsza\nKsięga pierwsza\nx\n------\n-----x\n----- \ny",
			"Księga pierwsza\nx\n------\n-----x\n----- \ny",
		},
		{"a lone CR stays, only CRLF changes", "a\rb\r\nc", "a\rb\nc"},
		{"a longer line that starts with the header is not the header", "Księga pierwsza, spis\nKsięga pierwsza\nx", "Księga pierwsza\nx"},
		{
			"the first header line and the last rule line count",
			"Księga pierwsza\na\nKsięga pierwsza\n-----\nb\n-----\nc",
			"Księga pierwsza\na\nKsięga pierwsza\n-----\nb\n",
		},
		{"a rule at the first line is not a footer", "-----\nfoo", "-----\nfoo"},
		{"a rule before the header goes with the header", "-----\nKsięga pierwsza\nx", "Księga pierwsza\nx"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := Clean("pan-tadeusz", tt.raw); got != tt.want {
				t.Errorf("Clean(%q) = %q, want %q", tt.raw, got, tt.want)
			}
		})
	}
}

func TestCleanShakespeare(t *testing.T) {
	// No rule of Pan Tadeusz applies: not CRLF, not the markers.
	raw := "First Citizen:\r\nKsięga pierwsza\n-----\nBefore we proceed\n"
	if got := Clean("shakespeare", raw); got != raw {
		t.Errorf("Clean(shakespeare) = %q, want the text unchanged", got)
	}
}

func TestCleanUnknownCorpusPanics(t *testing.T) {
	mustPanic(t, "Clean of a corpus without a rule", func() { Clean("no-such-corpus", "text") })
}

func TestLoad(t *testing.T) {
	shakespeare, _ := fetch.Lookup("shakespeare")
	panTadeusz, _ := fetch.Lookup("pan-tadeusz")

	// A source that fetch knows but dataset has no rule for.
	oldSources := fetch.Sources
	fetch.Sources = append(slices.Clone(oldSources), fetch.Source{Name: "no-rule", File: "no-rule.txt"})
	t.Cleanup(func() { fetch.Sources = oldSources })

	tests := []struct {
		name    string
		corpus  string
		file    string // file name in the data directory; "" writes nothing
		content string
		want    string
		wantErr string // a substring of the error message; "" means no error
		wantIs  error  // if not nil, the error must wrap it
	}{
		{name: "shakespeare as it is", corpus: "shakespeare", file: shakespeare.File,
			content: "First Citizen:\nBefore we proceed\n", want: "First Citizen:\nBefore we proceed\n"},
		{name: "pan tadeusz is cleaned", corpus: "pan-tadeusz", file: panTadeusz.File,
			content: "ISBN\r\nKsięga pierwsza\r\nLitwo!\r\n-----\r\nlicense\r\n", want: "Księga pierwsza\nLitwo!\n"},
		{name: "file not fetched", corpus: "shakespeare", wantErr: "dataset: open", wantIs: fs.ErrNotExist},
		{name: "not a fetch source", corpus: "no-such-corpus", wantErr: "is not a fetch source"},
		{name: "fetch source without a rule", corpus: "no-rule", file: "no-rule.txt", content: "x", wantErr: "no cleaning rule"},
		{name: "invalid UTF-8", corpus: "shakespeare", file: shakespeare.File, content: "a\xffb", wantErr: "not valid UTF-8"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dir := t.TempDir()
			if tt.file != "" {
				if err := os.WriteFile(filepath.Join(dir, tt.file), []byte(tt.content), 0o644); err != nil {
					t.Fatal(err)
				}
			}
			got, err := Load(dir, tt.corpus)
			if tt.wantErr == "" {
				if err != nil {
					t.Fatalf("Load: unexpected error %v", err)
				}
				if got != tt.want {
					t.Errorf("Load = %q, want %q", got, tt.want)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
				t.Fatalf("Load error = %v, want one containing %q", err, tt.wantErr)
			}
			if tt.wantIs != nil && !errors.Is(err, tt.wantIs) {
				t.Errorf("Load error = %v, want one wrapping %v", err, tt.wantIs)
			}
		})
	}
}

// mustPanic fails t unless f panics.
func mustPanic(t *testing.T, what string, f func()) {
	t.Helper()
	defer func() {
		if recover() == nil {
			t.Errorf("%s did not panic", what)
		}
	}()
	f()
}

func TestSplit(t *testing.T) {
	tests := []struct {
		name    string
		n       int
		valFrac float64
		wantCut int // len(train)
	}{
		{name: "10% of 10", n: 10, valFrac: 0.1, wantCut: 9},
		{name: "20% of 10", n: 10, valFrac: 0.2, wantCut: 8},
		{name: "train size is rounded down", n: 5, valFrac: 0.5, wantCut: 2},
		{name: "a tiny text is all val", n: 1, valFrac: 0.1, wantCut: 0},
		{name: "empty", n: 0, valFrac: 0.1, wantCut: 0},
		{name: "valFrac 0: no val", n: 10, valFrac: 0, wantCut: 10},
		{name: "valFrac 1: no train", n: 10, valFrac: 1, wantCut: 0},
		{name: "Tiny Shakespeare size", n: 1115394, valFrac: 0.1, wantCut: 1003854},
		{name: "Pan Tadeusz size", n: 445642, valFrac: 0.1, wantCut: 401077},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ids := make([]int, tt.n)
			for i := range ids {
				ids[i] = i
			}
			train, val := Split(ids, tt.valFrac)
			if len(train) != tt.wantCut || len(val) != tt.n-tt.wantCut {
				t.Fatalf("sizes = %d + %d, want %d + %d", len(train), len(val), tt.wantCut, tt.n-tt.wantCut)
			}
			// train ++ val = ids, in order: the cut is contiguous and val is the end.
			if !slices.Equal(slices.Concat(train, val), ids) {
				t.Error("train ++ val is not ids")
			}
		})
	}
}

// TestSplitExactForDecimalFractions compares the cut with integer arithmetic
// for valFrac = k/10. Without the nudge in Split, valFrac 0.3 fails first at
// n = 90 (62 instead of 63).
func TestSplitExactForDecimalFractions(t *testing.T) {
	for k := 0; k <= 10; k++ {
		valFrac := float64(k) / 10
		for n := 0; n <= 3000; n++ {
			train, _ := Split(make([]int, n), valFrac)
			if want := n * (10 - k) / 10; len(train) != want {
				t.Fatalf("n = %d, valFrac = %v: len(train) = %d, want %d", n, valFrac, len(train), want)
			}
		}
	}
}

func TestSplitAppendCannotOverwriteVal(t *testing.T) {
	train, val := Split([]int{0, 1, 2, 3}, 0.5)
	_ = append(train, -1, -2)
	if !slices.Equal(val, []int{2, 3}) {
		t.Errorf("val = %v after append(train, …), want [2 3]", val)
	}
}

func TestSplitBadFractionPanics(t *testing.T) {
	for _, f := range []float64{-0.1, 1.1, math.NaN(), math.Inf(1)} {
		mustPanic(t, fmt.Sprintf("Split with valFrac = %v", f), func() { Split([]int{1, 2, 3}, f) })
	}
}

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
			text := loadReal(t, tt.name)
			counts := runeCounts(text)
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
			raw, err := os.ReadFile(filepath.Join(realData, src.File))
			if err != nil {
				t.Fatal(err)
			}
			var removed []rune
			for _, r := range slices.Sorted(maps.Keys(runeCounts(string(raw)))) {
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

// TestCharFrequencies prints the character frequency table of both corpora:
// the ten most frequent characters and the ten rarest, and the context of every
// character that occurs at most three times, to see what the tail of the
// vocabulary is.
func TestCharFrequencies(t *testing.T) {
	experiment(t)
	for _, name := range []string{"shakespeare", "pan-tadeusz"} {
		t.Run(name, func(t *testing.T) {
			text := loadReal(t, name)
			counts := runeCounts(text)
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
