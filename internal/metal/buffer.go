package metal

import (
	"fmt"
	"runtime"
	"unsafe"
)

// page is the page of arm64 macOS, 16 KiB. Metal borrows memory from an
// address at a page's start, in whole pages (D4, derivation 9).
const page = 16 << 10

// Buffer is memory of Go's heap that the GPU borrows (D4, derivation 9): Go
// allocates it, and Metal wraps it with newBufferWithBytesNoCopy and no
// deallocator. The CPU and the GPU see the same physical pages, so a
// kernel's result is read through Floats or Uint32s with no copy. Each sees
// the other's writes at two points only (derivation 3): the GPU sees the
// CPU's before a batch's End commits it, and the CPU sees the GPU's after
// End returns.
//
// The slice keeps the pages alive, and Release drops only the Metal object,
// so no view can outlive its memory. A Buffer that is dropped without
// Release leaks its MTLBuffer, and the runtime reports it: the Pinner that
// pins its memory panics when it is collected.
type Buffer struct {
	mem []byte         // the bytes asked for, at a page's start; the rest of the last page follows them
	buf id             // the MTLBuffer over mem's whole pages, ours (+1); 0 once released
	pin runtime.Pinner // pins mem while Metal holds its address: C keeps it after the call (derivation 1)
}

var selNewBufferWithBytesNoCopy = newSel("newBufferWithBytesNoCopy:length:options:deallocator:", aDevice)

// NewBuffer returns a buffer of n bytes, zeroed, in shared storage (Metal's
// options 0). Go allocates n bytes rounded up to whole pages, and one page
// more, and slices the allocation at its first page's start. Metal wraps the
// whole pages, so a buffer of 4 bytes holds 16 KiB of the device's memory
// (Allocated), and 32 KiB of Go's.
//
// It runs in a pool's scope of its own: Metal's shader validation
// autoreleases the record of the buffer it makes (step 2's Results).
//
// It panics, before Metal sees them (D2):
//   - at n ≤ 0: Metal makes no buffer of 0 bytes, and aborts under
//     MTL_DEBUG_LAYER (Reference values);
//   - at n > MaxBuffer.
func (d *Device) NewBuffer(n int) *Buffer {
	if n <= 0 {
		panic(fmt.Sprintf("metal: a buffer of %d bytes: Metal makes none of 0 bytes", n))
	}
	if limit := d.MaxBuffer(); n > limit {
		panic(fmt.Sprintf("metal: a buffer of %d bytes, longer than the device's %d (maxBufferLength)", n, limit))
	}
	defer pushPool().pop()
	size := (n + page - 1) &^ (page - 1)
	raw := make([]byte, size+page)
	start := int(-uintptr(unsafe.Pointer(&raw[0])) & (page - 1))
	b := &Buffer{mem: raw[start : start+n : start+n]}
	b.pin.Pin(&b.mem[0])
	b.buf = id(send(d.dev, selNewBufferWithBytesNoCopy, uintptr(unsafe.Pointer(&b.mem[0])), uintptr(size), 0, 0))
	if b.buf == 0 {
		b.pin.Unpin()
		panic(fmt.Sprintf("metal: newBufferWithBytesNoCopy returned nil for %d bytes", size))
	}
	return b
}

// Len is the buffer's length in bytes: NewBuffer's n.
func (b *Buffer) Len() int { return len(b.mem) }

// Floats views the buffer as Len/4 float32s, over its own memory. The view
// stays valid after Release.
func (b *Buffer) Floats() []float32 {
	return unsafe.Slice((*float32)(unsafe.Pointer(&b.mem[0])), len(b.mem)/4)
}

// Uint32s views the buffer as Len/4 uint32s, over the same memory as Floats.
func (b *Buffer) Uint32s() []uint32 {
	return unsafe.Slice((*uint32)(unsafe.Pointer(&b.mem[0])), len(b.mem)/4)
}

// Release gives up the MTLBuffer, and unpins Go's memory, which the slice of
// the Buffer and its views keep alive. A batch that has used the buffer and
// not ended keeps it too (Batch), and Metal frees the MTLBuffer after the
// batch, on a thread of its own. There its dealloc autoreleases the device
// with no pool in place, which OBJC_DEBUG_MISSING_POOLS logs and which costs
// nothing, since the device lives as long as the process (step 2's Results).
// It panics the second time.
func (b *Buffer) Release() {
	live(b.buf, "a buffer used after its Release")
	release(b.buf)
	b.buf = 0
	b.pin.Unpin()
}
