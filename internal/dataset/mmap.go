//go:build darwin || linux

package dataset

import (
	"os"
	"syscall"
)

// mapFile maps the size bytes of f into memory, read-only and shared, so that
// its pages are the system's page cache: read from disk when first touched,
// dropped and read again when memory is short, and one copy for every process
// that maps the file (derivation 8 of tasks/08-tinystories.md). A file of no
// bytes gives nil, since no system maps an empty range.
func mapFile(f *os.File, size int) ([]byte, error) {
	if size == 0 {
		return nil, nil
	}
	return syscall.Mmap(int(f.Fd()), 0, size, syscall.PROT_READ, syscall.MAP_SHARED)
}

// unmapFile unmaps what mapFile mapped. Nil, the empty file's, is nothing to
// unmap.
func unmapFile(b []byte) error {
	if b == nil {
		return nil
	}
	return syscall.Munmap(b)
}
