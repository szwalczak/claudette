package dataset_test

import (
	"errors"
	"fmt"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"tolk/internal/dataset"
	"tolk/internal/fetch"
	"tolk/internal/testutil"
)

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
			if got := dataset.Clean("pan-tadeusz", tt.raw); got != tt.want {
				t.Errorf("dataset.Clean(%q) = %q, want %q", tt.raw, got, tt.want)
			}
		})
	}
}

func TestCleanShakespeare(t *testing.T) {
	// No rule of Pan Tadeusz applies: not CRLF, not the markers.
	raw := "First Citizen:\r\nKsięga pierwsza\n-----\nBefore we proceed\n"
	if got := dataset.Clean("shakespeare", raw); got != raw {
		t.Errorf("dataset.Clean(shakespeare) = %q, want the text unchanged", got)
	}
}

func TestCleanUnknownCorpusPanics(t *testing.T) {
	testutil.MustPanic(t, "Clean of a corpus without a rule", func() { dataset.Clean("no-such-corpus", "text") })
}

// TestCorpora: the corpora that Load knows, each with a fetch source.
func TestCorpora(t *testing.T) {
	got := dataset.Corpora()
	if want := []string{"pan-tadeusz", "shakespeare"}; !slices.Equal(got, want) {
		t.Errorf("Corpora() = %q, want %q", got, want)
	}
	for _, name := range got {
		if _, ok := fetch.Lookup(name); !ok {
			t.Errorf("%s is not a fetch source", name)
		}
	}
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
		{name: "file not fetched", corpus: "shakespeare", wantErr: "(run go run ./cmd/fetch)", wantIs: fs.ErrNotExist},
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
			got, err := dataset.Load(dir, tt.corpus)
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
			if hint := strings.Contains(err.Error(), "cmd/fetch"); hint != (tt.wantIs != nil) {
				t.Errorf("Load error = %v, want the hint only for a file not fetched", err)
			}
		})
	}
}

// TestLoadReadError: a file that exists and cannot be read is an error of its
// own, without the hint to fetch it. A directory in its place makes it so.
func TestLoadReadError(t *testing.T) {
	src, _ := fetch.Lookup("shakespeare")
	dir := t.TempDir()
	if err := os.Mkdir(filepath.Join(dir, src.File), 0o755); err != nil {
		t.Fatal(err)
	}
	_, err := dataset.Load(dir, "shakespeare")
	if err == nil || errors.Is(err, fs.ErrNotExist) || strings.Contains(err.Error(), "cmd/fetch") {
		t.Errorf("Load error = %v, want a read error without the hint", err)
	}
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
			train, val := dataset.Split(ids, tt.valFrac)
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
			train, _ := dataset.Split(make([]int, n), valFrac)
			if want := n * (10 - k) / 10; len(train) != want {
				t.Fatalf("n = %d, valFrac = %v: len(train) = %d, want %d", n, valFrac, len(train), want)
			}
		}
	}
}

func TestSplitAppendCannotOverwriteVal(t *testing.T) {
	train, val := dataset.Split([]int{0, 1, 2, 3}, 0.5)
	_ = append(train, -1, -2)
	if !slices.Equal(val, []int{2, 3}) {
		t.Errorf("val = %v after append(train, …), want [2 3]", val)
	}
}

func TestSplitBadFractionPanics(t *testing.T) {
	for _, f := range []float64{-0.1, 1.1, math.NaN(), math.Inf(1)} {
		testutil.MustPanic(t, fmt.Sprintf("Split with valFrac = %v", f), func() { dataset.Split([]int{1, 2, 3}, f) })
	}
}

// TestUint16s: the ids of a tokenizer become a text and back, the largest id a
// uint16 holds included, and an id that it does not hold panics rather than wrap.
func TestUint16s(t *testing.T) {
	ids := []int{0, 1, 300, dataset.MaxVocab - 1}
	text := dataset.Uint16s(ids)
	if want := []uint16{0, 1, 300, 65535}; !slices.Equal(text, want) {
		t.Errorf("Uint16s(%v) = %v, want %v", ids, text, want)
	}
	if back := dataset.Ints(text); !slices.Equal(back, ids) {
		t.Errorf("Ints(%v) = %v, want %v", text, back, ids)
	}
	if got := dataset.AppendInts([]int{7}, text[:2]); !slices.Equal(got, []int{7, 0, 1}) {
		t.Errorf("AppendInts([7], [0 1]) = %v", got)
	}
	if len(dataset.Uint16s(nil)) != 0 || len(dataset.Ints(nil)) != 0 {
		t.Error("no ids give a text of some")
	}
	for _, id := range []int{-1, dataset.MaxVocab} {
		testutil.MustPanic(t, fmt.Sprintf("Uint16s of the id %d", id), func() { dataset.Uint16s([]int{0, id}) })
	}
}
