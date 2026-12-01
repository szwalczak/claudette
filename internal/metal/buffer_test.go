package metal

import (
	"math"
	"os"
	"runtime"
	"strconv"
	"testing"
	"unsafe"

	"tolk/internal/testutil"
)

// The selectors of a buffer that only the tests send.
var (
	selContents = newSel("contents", aBuffer)
	selLength   = newSel("length", aBuffer)
)

// TestBuffer: NewBuffer gives n bytes, zeroed, at a page's start, and Metal's
// buffer covers their whole pages. Its contents is Go's own pointer, so the
// GPU reads and writes Go's memory with no copy (D4). Floats and Uint32s view
// the same memory, n/4 words of it, and stay valid after Release, which
// panics the second time.
func TestBuffer(t *testing.T) {
	d := device(t)
	if p := os.Getpagesize(); p != page {
		t.Fatalf("the page is %d bytes, want %d", p, page)
	}
	for _, n := range []int{1, 4, 6, 4000, page, page + 4, 3 * page} {
		b := d.NewBuffer(n)
		addr := uintptr(unsafe.Pointer(&b.mem[0]))
		whole := (n + page - 1) / page * page
		switch {
		case b.Len() != n || len(b.Floats()) != n/4 || len(b.Uint32s()) != n/4:
			t.Errorf("n = %d: Len %d, %d floats, %d words", n, b.Len(), len(b.Floats()), len(b.Uint32s()))
		case addr%page != 0:
			t.Errorf("n = %d: at %#x, not a page's start", n, addr)
		case send(b.buf, selContents) != addr:
			t.Errorf("n = %d: contents %#x, want Go's %#x", n, send(b.buf, selContents), addr)
		case int(send(b.buf, selLength)) != whole:
			t.Errorf("n = %d: Metal's length %d, want %d, the whole pages", n, send(b.buf, selLength), whole)
		}
		for i, c := range b.mem {
			if c != 0 {
				t.Errorf("n = %d: byte %d is %d, want 0", n, i, c)
				break
			}
		}
		if n >= 4 {
			f := b.Floats()
			f[len(f)-1] = 1.5
			if w := b.Uint32s()[len(f)-1]; w != math.Float32bits(1.5) {
				t.Errorf("n = %d: the word under the float 1.5 is %#x", n, w)
			}
		}
		b.Release()
		if n >= 4 && b.Floats()[n/4-1] != 1.5 {
			t.Errorf("n = %d: after Release, the view reads %v, want 1.5", n, b.Floats()[n/4-1])
		}
		testutil.MustPanicWith(t, "Release twice", "metal: a buffer used after its Release", b.Release)
	}
}

// TestBufferChecks: NewBuffer refuses, before Metal sees them (D2), a buffer
// of 0 bytes or fewer, which Metal does not make, and one longer than the
// device's longest.
func TestBufferChecks(t *testing.T) {
	d := device(t)
	for _, n := range []int{0, -1} {
		testutil.MustPanicWith(t, "NewBuffer("+strconv.Itoa(n)+")", "metal: a buffer of "+strconv.Itoa(n)+" bytes: Metal makes none",
			func() { d.NewBuffer(n) })
	}
	n := d.MaxBuffer() + 1
	testutil.MustPanicWith(t, "NewBuffer(MaxBuffer()+1)", "metal: a buffer of "+strconv.Itoa(n)+" bytes, longer than",
		func() { d.NewBuffer(n) })
}

// TestAllocated: the device counts the memory that its buffers borrow from
// Go (Reference values): ten buffers of 4 bytes add ten pages to Allocated,
// their whole pages, and releasing them takes it back. So do 10,000 buffers
// made and released one at a time: Release leaves nothing behind. The
// collections at the end let runtime.Pinner check itself: a Pinner collected
// with its memory still pinned panics, so a Release that did not unpin would
// fail here.
func TestAllocated(t *testing.T) {
	d := device(t)
	a0 := d.Allocated()
	bs := make([]*Buffer, 10)
	for i := range bs {
		bs[i] = d.NewBuffer(4)
	}
	if got := d.Allocated() - a0; got != len(bs)*page {
		t.Errorf("ten buffers of 4 bytes: Allocated grew by %d, want %d", got, len(bs)*page)
	}
	for _, b := range bs {
		b.Release()
	}
	if got := d.Allocated() - a0; got != 0 {
		t.Errorf("ten buffers released: Allocated is %+d bytes from where it was", got)
	}
	for range 10_000 {
		d.NewBuffer(4).Release()
	}
	if got := d.Allocated() - a0; got != 0 {
		t.Errorf("10,000 buffers made and released: Allocated is %+d bytes from where it was", got)
	}
	runtime.GC()
	runtime.GC()
}
