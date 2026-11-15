package metal

import (
	"errors"
	"os/exec"
	"strings"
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

// TestDefault: on darwin/arm64 Default opens the GPU once a process. The GPU
// is part of the chip and carries its name, which sysctl gives too. Its
// working set is positive, and it holds memory of its own from the start
// (81,920 bytes on the M3, Reference values), less than the working set.
// Elsewhere, and under purego, Default returns ErrUnsupported (D3).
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
	ws, a := d.MaxWorkingSet(), d.Allocated()
	t.Logf("%s: recommendedMaxWorkingSetSize %d MiB, currentAllocatedSize %d bytes", d.Name(), ws>>20, a)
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
