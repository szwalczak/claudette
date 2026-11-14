//go:build !race

package testutil

// RaceDetector says that the tests run under go test -race (race.go).
const RaceDetector = false
