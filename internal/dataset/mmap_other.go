//go:build !(darwin || linux)

package dataset

import (
	"io"
	"os"
)

// mapFile reads the size bytes of f whole, since this system has no
// syscall.Mmap. A file read once costs what a mapped one does (derivation 8 of
// tasks/08-tinystories.md), but every process holds its own copy.
func mapFile(f *os.File, size int) ([]byte, error) {
	b := make([]byte, size)
	if _, err := io.ReadFull(f, b); err != nil {
		return nil, err
	}
	return b, nil
}

// unmapFile leaves b to the garbage collector.
func unmapFile([]byte) error { return nil }
