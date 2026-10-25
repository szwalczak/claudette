// Package testutil holds the helpers that the tests of several packages share:
// the gates for experiments and long experiments, the loader of the real
// corpora, one-hot matrices, comparisons of numbers, and the gradient check of
// float32 parameters (gradcheck.go). Only tests import it. The plans are in
// tasks/03-bigram.md, in tasks/04-mlp.md for the gradient check and OneHot,
// which moved here from the tests of bigram, and for LongExperiment, and in
// tasks/05-deep.md for Same.
package testutil

import (
	"errors"
	"io/fs"
	"math"
	"os"
	"slices"
	"testing"

	"llm/internal/dataset"
	"llm/internal/tensor"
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

// LongExperiment skips t as Experiment does, and also unless the environment
// variable LLM_LONG is 1: experiments that run for more than about a minute
// (D11 of tasks/04-mlp.md), so that go test ./... stays within about two
// minutes. An environment variable and not a test flag, since go test ./...
// -long would fail in every package that does not define the flag.
func LongExperiment(t testing.TB) {
	t.Helper()
	Experiment(t)
	if os.Getenv("LLM_LONG") != "1" {
		t.Skip("long experiment; run with LLM_LONG=1")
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

// OneHot returns the len(x)×v matrix X whose row k is e_{x[k]}, the one-hot
// vector of x[k] (derivation 7 of tasks/03-bigram.md). X·W picks the rows
// x[k] of W, and Xᵀ·D adds row k of D into row x[k]: the products that a
// lookup and its scatter-add compute without the zeros. Only tests build it;
// the models gather rows instead. Panics if an id of x is outside [0, v).
func OneHot(x []int, v int) *tensor.Tensor {
	o := tensor.New(len(x), v)
	for k, i := range x {
		o.Set(1, k, i)
	}
	return o
}

// IsZero reports whether every number of xs is 0.
func IsZero(xs []float32) bool {
	return !slices.ContainsFunc(xs, func(x float32) bool { return x != 0 })
}

// Same reports whether a and b are equal, or both NaN: the equality of
// numbers that may be NaN on purpose, a log's missing values or a statistic of
// a diverged layer.
func Same(a, b float64) bool { return a == b || math.IsNaN(a) && math.IsNaN(b) }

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
