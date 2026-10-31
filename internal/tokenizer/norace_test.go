//go:build !race

package tokenizer

// raceDetector says that the tests run under go test -race (race_test.go).
const raceDetector = false
