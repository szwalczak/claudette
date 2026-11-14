//go:build race

package testutil

// RaceDetector says that the tests run under go test -race, which slows the
// code about 10 times and its memory 5 to 10 times: a time limit means nothing
// there, and a test that only repeats what smaller ones check under the
// detector may skip.
const RaceDetector = true
