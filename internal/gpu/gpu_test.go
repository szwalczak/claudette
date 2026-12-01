package gpu

import (
	"errors"
	"testing"
	"time"

	"tolk/internal/metal"
)

// testContext returns the package's Context, and skips t where there is no
// Metal (D3), as tests without data skip. Any other error, such as a kernel
// that does not compile, fails t.
func testContext(t testing.TB) *Context {
	t.Helper()
	c, err := New()
	if errors.Is(err, metal.ErrUnsupported) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatal(err)
	}
	return c
}

// end ends the batch b, and fails t with its error.
func end(t testing.TB, b *metal.Batch) time.Duration {
	t.Helper()
	gpu, err := b.End()
	if err != nil {
		t.Fatal(err)
	}
	return gpu
}

// TestNew: New opens the GPU and compiles the kernels once a process, so a
// second call returns the same Context, on metal.Default's device. Where
// there is no Metal its error is metal.ErrUnsupported (D3). The plain kernel
// has SIMD groups of 32, and takes the threadgroup that MatMul gives it; so
// does each kernel of step 5, the threadgroup of group.
func TestNew(t *testing.T) {
	c, err := New()
	if errors.Is(err, metal.ErrUnsupported) {
		if c != nil {
			t.Errorf("New() = %v, %v, want nil with the error", c, err)
		}
		t.Skip(err)
	}
	if err != nil {
		t.Fatal(err)
	}
	if again, _ := New(); again != c {
		t.Error("a second New made another Context")
	}
	if d, _ := metal.Default(); c.Device() != d {
		t.Error("the Context's device is not metal.Default's")
	}
	if p := c.plain; p.Width() != 32 || p.MaxThreads() < plainCols*plainRows {
		t.Errorf("matmul_plain: width %d, %d threads at most, want 32 and %d or more",
			p.Width(), p.MaxThreads(), plainCols*plainRows)
	}
	for name, p := range c.pipes() {
		if *p == nil || (*p).Name() != name || (*p).Width() != 32 || (*p).MaxThreads() < group {
			t.Errorf("%s: %v, want a pipeline of that name, of width 32 and %d threads or more", name, *p, group)
		}
	}
}
