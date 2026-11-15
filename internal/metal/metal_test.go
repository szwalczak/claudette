package metal

import (
	_ "embed"
	"errors"
	"os/exec"
	"strings"
	"sync"
	"testing"
)

// device returns the system's GPU, or skips t with Default's error where
// there is none (D3), as a test without data skips with the command that
// fetches it.
func device(t testing.TB) *Device {
	t.Helper()
	d, err := Default()
	if err != nil {
		t.Skip(err)
	}
	return d
}

// kernelsSrc is the MSL of the tests' kernels.
//
//go:embed testdata/kernels.metal
var kernelsSrc string

// testLibrary is the tests' kernels, compiled once a process.
var testLibrary = sync.OnceValues(func() (*Library, error) {
	d, err := Default()
	if err != nil {
		return nil, err
	}
	return d.Compile(kernelsSrc)
})

// kernel returns the pipeline of the tests' kernel name, released at t's
// end.
func kernel(t testing.TB, name string) *Pipeline {
	t.Helper()
	l, err := testLibrary()
	if err != nil {
		t.Fatal(err)
	}
	p, err := l.Pipeline(name)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(p.Release)
	return p
}

// TestDefault: on darwin/arm64 Default opens the GPU once a process. The GPU
// is part of the chip and carries its name, which sysctl gives too. Its
// working set is positive, and it holds memory of its own from the start
// (81,920 bytes on the M3, Reference values), less than the working set. Its
// longest buffer is shorter than the working set, and its threadgroups share
// 32 KiB, as on every Apple GPU of Metal's feature set tables. Elsewhere, and
// under purego, Default returns ErrUnsupported (D3).
func TestDefault(t *testing.T) {
	d, err := Default()
	if !supported {
		if d != nil || !errors.Is(err, ErrUnsupported) {
			t.Fatalf("Default() = %v, %v, want nil, ErrUnsupported", d, err)
		}
		return
	}
	if err != nil {
		t.Fatal(err)
	}
	ws, a, mb, tg := d.MaxWorkingSet(), d.Allocated(), d.MaxBuffer(), d.MaxThreadgroupMemory()
	t.Logf("%s: recommendedMaxWorkingSetSize %d MiB, currentAllocatedSize %d bytes, maxBufferLength %d MiB, maxThreadgroupMemoryLength %d bytes",
		d.Name(), ws>>20, a, mb>>20, tg)
	chip, err := exec.Command("/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string").Output()
	if err != nil {
		t.Fatalf("sysctl: %v", err)
	}
	if want := strings.TrimSpace(string(chip)); d.Name() != want {
		t.Errorf("Name() = %q, want the chip's %q", d.Name(), want)
	}
	if !(ws > 0) {
		t.Errorf("MaxWorkingSet() = %d, want > 0", ws)
	}
	if !(0 < a && a < ws) {
		t.Errorf("Allocated() = %d, want in (0, %d)", a, ws)
	}
	if !(0 < mb && mb < ws) {
		t.Errorf("MaxBuffer() = %d, want in (0, %d)", mb, ws)
	}
	if tg != 32<<10 {
		t.Errorf("MaxThreadgroupMemory() = %d, want 32 KiB", tg)
	}
	if d2, err := Default(); d2 != d || err != nil {
		t.Errorf("Default() again = %p, %v, want the same %p", d2, err, d)
	}
}

// TestMissingClass: a class that no image defines, added to the binding by
// newClass as any other, keeps an error that names it, and makes open fail
// with that error before any message is sent: open returns before it creates
// the device. The binding's own classes are all found.
func TestMissingClass(t *testing.T) {
	device(t)
	saved := classes
	defer func() { classes = saved }()
	c := newClass("LLMNoSuchClass")
	if c.id != 0 || c.err == nil || !strings.Contains(c.err.Error(), `"LLMNoSuchClass"`) {
		t.Fatalf("newClass of a missing class: %#x, %v, want 0 and an error that names it", c.id, c.err)
	}
	if d, err := open(); d != nil || err != c.err {
		t.Errorf("open() with a missing class = %v, %v, want nil, %v", d, err, c.err)
	}
	if err := missingClass(saved); err != nil {
		t.Errorf("missingClass of the binding's classes = %v, want nil", err)
	}
}
