package testutil

import "testing"

// sink keeps what the tests below allocate, so that the compiler cannot put it
// on the stack.
var sink []byte

// TestAllocated: what f allocates at its first call is not counted, and the
// rest is the mean of the runs, in allocations and in bytes. A run that
// allocates nothing gives 0.
func TestAllocated(t *testing.T) {
	first := true
	allocs, bytes := Allocated(4, func() {
		if first { // the first call grows a buffer, as a layer does
			sink, first = make([]byte, 1<<20), false
		}
		sink = make([]byte, 4096)
	})
	if allocs != 1 || bytes != 4096 {
		t.Errorf("Allocated = %v allocations and %v bytes, want 1 and 4096", allocs, bytes)
	}
	calls := 0
	if allocs, bytes := Allocated(3, func() { calls++ }); allocs != 0 || bytes != 0 || calls != 4 {
		t.Errorf("nothing allocated: %v allocations and %v bytes in %d calls, want 0, 0 and 4", allocs, bytes, calls)
	}
	MustPanic(t, "no runs", func() { Allocated(0, func() {}) })
}
