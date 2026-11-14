//go:build darwin || linux

package testutil

import (
	"runtime"
	"syscall"
	"testing"
)

// MaxRSS returns the peak resident size of the process so far, in bytes:
// getrusage(2)'s ru_maxrss, which darwin gives in bytes and linux in KiB.
// Windows has no getrusage, hence the build tag. It is a peak, which never
// comes down, so a test that reads it as its own runs alone in its process.
func MaxRSS(t testing.TB) int64 {
	t.Helper()
	var ru syscall.Rusage
	if err := syscall.Getrusage(syscall.RUSAGE_SELF, &ru); err != nil {
		t.Fatal(err)
	}
	if runtime.GOOS == "linux" {
		return int64(ru.Maxrss) << 10
	}
	return int64(ru.Maxrss)
}
