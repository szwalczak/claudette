// Package dataset loads a corpus from the data directory, cleans it, and splits
// the cleaned text: contiguously into a training and a validation part
// (tasks/03-bigram.md), or by chunks into the target positions of a training, a
// validation and a test part (chunks.go, tasks/04-mlp.md). A text cut into
// segments, phase 4's chunks, splits by segments in the same way, so that its
// chunks keep their parts once each is encoded into tokens, and a token file
// holds those tokens (tokens.go, tasks/06-bpe.md). Corpora names the corpora it
// knows, for the studio's form (tasks/05b-studio.md). In phase 8 a part of a
// split became its runs of positions (ranges.go), the ids that a model reads
// became uint16, and the corpora of stories came, read and split by their
// stories (stories.go, tasks/08-tinystories.md).
//
// Conventions:
//   - fetch stores files verbatim; everything that changes the text happens
//     here, in one cleaning rule per corpus, keyed by the fetch source name.
//   - Text is UTF-8 and "characters" are Unicode code points (runes).
//   - A text that a model reads is a []uint16 of ids (D5 of
//     tasks/08-tinystories.md): a tokenizer's Encode returns []int, and a corpus
//     converts once, with Uint16s.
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
	"unicode/utf8"

	"tolk/internal/fetch"
)

// cleaners holds the cleaning rule of every corpus (D1). Tiny Shakespeare is
// used as it is.
var cleaners = map[string]func(raw string) string{
	"shakespeare": func(raw string) string { return raw },
	"pan-tadeusz": cleanPanTadeusz,
}

// Markers of the Wolne Lektury edition of Pan Tadeusz.
const (
	panTadeuszFirstLine  = "Księga pierwsza" // the first line of the poem
	panTadeuszFooterRule = "-----"           // the line that opens the license footer
)

// Load reads the corpus registered in fetch under name from dir and cleans it.
//
// Contract:
//   - returns Clean(name, text), where text is the file fetch.Source.File in dir
//   - errors: name is not a fetch source, or has no cleaning rule; the file
//     cannot be read (errors.Is(err, fs.ErrNotExist) if cmd/fetch has not run,
//     and the error then says to run it); the file is not valid UTF-8
//   - no network access and no checksum check: that is fetch.Ensure's job
func Load(dir, name string) (string, error) {
	src, ok := fetch.Lookup(name)
	if !ok {
		return "", fmt.Errorf("dataset: %q is not a fetch source", name)
	}
	if _, ok := cleaners[name]; !ok {
		return "", fmt.Errorf("dataset: no cleaning rule for %q", name)
	}
	b, err := os.ReadFile(filepath.Join(dir, src.File))
	if errors.Is(err, fs.ErrNotExist) {
		return "", fmt.Errorf("dataset: %w (run go run ./cmd/fetch)", err)
	}
	if err != nil {
		return "", fmt.Errorf("dataset: %w", err)
	}
	if !utf8.Valid(b) {
		return "", fmt.Errorf("dataset: %s is not valid UTF-8", src.File)
	}
	return Clean(name, string(b)), nil
}

// Corpora returns the names that Load knows, sorted: those of the corpora
// with a cleaning rule, each a fetch source.
func Corpora() []string { return slices.Sorted(maps.Keys(cleaners)) }

// Clean applies the cleaning rule of the corpus registered under name (D1).
//
// Rules:
//   - shakespeare: raw unchanged.
//   - pan-tadeusz: CRLF becomes LF; everything before the first line that is
//     exactly "Księga pierwsza" is cut (title, author, ISBN); from the last line
//     that is exactly "-----" on, everything is cut (the license footer), but the
//     newline that ends the line before it stays. A marker that is absent is
//     skipped, and a "-----" line at or before the first line is not a footer.
//
// Panics if name has no rule: that is a programmer error, and Load reports it
// as an error before it gets here.
func Clean(name, raw string) string {
	rule, ok := cleaners[name]
	if !ok {
		panic(fmt.Sprintf("dataset: Clean: no cleaning rule for %q", name))
	}
	return rule(raw)
}

// cleanPanTadeusz is the pan-tadeusz rule of Clean. It works on lines, so a
// marker has to be a whole line: "Księga pierwsza" inside a longer line, or
// "------", is not one.
func cleanPanTadeusz(raw string) string {
	lines := strings.Split(strings.ReplaceAll(raw, "\r\n", "\n"), "\n")
	start := max(slices.Index(lines, panTadeuszFirstLine), 0)
	for end := len(lines) - 1; end > start; end-- {
		if lines[end] == panTadeuszFooterRule {
			return strings.Join(lines[start:end], "\n") + "\n"
		}
	}
	return strings.Join(lines[start:], "\n")
}

// Split cuts ids into a training part followed by a validation part (D3).
//
// Contract:
//   - len(train) = ⌊len(ids)·(1−valFrac)⌋ and train ++ val = ids: the cut is
//     contiguous, with no shuffling, and val is the end of the text
//   - the floor is exact for decimal fractions (floorFrac)
//   - train and val share ids's memory, but appending to train cannot
//     overwrite val
//   - valFrac = 0 gives an empty val, valFrac = 1 an empty train
//
// Panics unless 0 ≤ valFrac ≤ 1 (NaN included).
func Split(ids []int, valFrac float64) (train, val []int) {
	if !(0 <= valFrac && valFrac <= 1) {
		panic(fmt.Sprintf("dataset: Split: valFrac = %v, want 0 ≤ valFrac ≤ 1", valFrac))
	}
	cut := floorFrac(len(ids), 1-valFrac)
	return ids[:cut:cut], ids[cut:]
}

// MaxVocab is the largest vocabulary whose ids a text holds: a uint16 holds the
// ids 0 … 65,535 (D5 of tasks/08-tinystories.md).
const MaxVocab = 1 << 16

// Uint16s returns ids as the text a model reads (D5 of tasks/08-tinystories.md):
// the same ids, each a uint16.
//
// Panics for an id outside [0, MaxVocab), which no vocabulary of a model holds:
// whoever converts the ids of a tokenizer checks first that its Size() is at
// most MaxVocab.
func Uint16s(ids []int) []uint16 {
	text := make([]uint16, len(ids))
	for i, id := range ids {
		if id < 0 || id >= MaxVocab {
			panic(fmt.Sprintf("dataset: Uint16s: id %d at index %d is outside [0, %d)", id, i, MaxVocab))
		}
		text[i] = uint16(id)
	}
	return text
}

// Ints returns the ids of a text as the []int that a tokenizer's Decode takes.
func Ints(text []uint16) []int { return AppendInts(make([]int, 0, len(text)), text) }

// AppendInts appends the ids of text to dst as ints, as the layers of a model
// take them, and returns the extended slice, as append does.
func AppendInts(dst []int, text []uint16) []int {
	for _, id := range text {
		dst = append(dst, int(id))
	}
	return dst
}

// floorFrac returns ⌊n·f⌋, exact for decimal fractions: in float64, 90·(1−0.3)
// is 62.99999999999999, which would round down to 62 instead of 63, so the
// product is nudged up by a relative 10⁻¹² first.
func floorFrac(n int, f float64) int {
	return int(math.Floor(float64(n) * f * (1 + 1e-12)))
}
