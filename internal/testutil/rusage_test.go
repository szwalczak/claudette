//go:build darwin || linux

package testutil

import (
	"runtime"
	"testing"
)

// TestMaxRSS: the peak is in bytes on each platform. After 64 MiB are written,
// each page of them, the peak holds them: a peak in KiB read as bytes would be
// 1024 times too small. And it is under 64 GiB, which a peak in bytes read as
// KiB would pass. It never comes down.
func TestMaxRSS(t *testing.T) {
	const n = 64 << 20
	buf := make([]byte, n)
	for i := 0; i < n; i += 4096 {
		buf[i] = 1
	}
	peak := MaxRSS(t)
	runtime.KeepAlive(buf)
	t.Logf("the peak after %d MiB written: %.1f MiB", n>>20, float64(peak)/(1<<20))
	if peak < n || peak >= 64<<30 {
		t.Errorf("the peak is %d bytes, want at least %d and under 64 GiB", peak, n)
	}
	if later := MaxRSS(t); later < peak {
		t.Errorf("the peak came down from %d to %d bytes", peak, later)
	}
}
