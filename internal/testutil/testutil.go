// Package testutil holds the helpers that the tests of several packages share:
// the gate for experiments, the loader of the real corpora, and the gradient
// check of float32 parameters (gradcheck.go). Only tests import it. The plans
// are in tasks/03-bigram.md, and tasks/04-mlp.md for the gradient check's move
// here.
package testutil

import (
	"errors"
	"io/fs"
	"testing"

	"llm/internal/dataset"
)

// DataDir is the data directory, seen from a test in internal/<pkg> or
// cmd/<prog>. It is not in git, so tests that need it skip when it is missing.
const DataDir = "../../data"

// Experiment skips t under go test -short. Experiments take seconds; they log
// the numbers for the Results of a phase plan and check what its derivations
// predict.
func Experiment(t testing.TB) {
	t.Helper()
	if testing.Short() {
		t.Skip("experiment; run without -short")
	}
}

// Corpus returns the cleaned text of the fetch source name (dataset.Load from
// DataDir), or skips t if the corpus has not been fetched. Any other error
// fails t.
func Corpus(t testing.TB, name string) string {
	t.Helper()
	text, err := dataset.Load(DataDir, name)
	if errors.Is(err, fs.ErrNotExist) {
		t.Skipf("%v; run go run ./cmd/fetch", err)
	}
	if err != nil {
		t.Fatal(err)
	}
	return text
}

// RuneCounts returns how many times every character occurs in s.
func RuneCounts(s string) map[rune]int {
	counts := map[rune]int{}
	for _, r := range s {
		counts[r]++
	}
	return counts
}

// MustPanic fails t unless f panics. what names the call in the message.
func MustPanic(t testing.TB, what string, f func()) {
	t.Helper()
	defer func() {
		if recover() == nil {
			t.Errorf("%s did not panic", what)
		}
	}()
	f()
}
