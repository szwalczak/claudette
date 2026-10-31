//go:build race

package tokenizer

// raceDetector says that the tests run under go test -race, which slows this
// package's code about 10 times, so that its time limits mean nothing there.
const raceDetector = true
