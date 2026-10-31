// Package cli holds what the programs in cmd share: a printer that keeps its
// first error, and writing a file (D14 of tasks/06-bpe.md).
package cli

import (
	"errors"
	"fmt"
	"io"
	"os"
)

// Printer writes formatted text to a writer. After the first failed write it
// writes nothing more, and Err keeps that error, so that a program can print a
// whole report and check once.
type Printer struct {
	w   io.Writer
	err error
}

// NewPrinter returns a Printer that writes to w.
func NewPrinter(w io.Writer) *Printer { return &Printer{w: w} }

// Printf writes as fmt.Fprintf does, unless a write has failed before.
func (p *Printer) Printf(format string, args ...any) {
	if p.err == nil {
		_, p.err = fmt.Fprintf(p.w, format, args...)
	}
}

// Err returns the error of the first failed write, or nil.
func (p *Printer) Err() error { return p.err }

// WriteFile creates or truncates the file path and calls write on it.
//
// Contract:
//   - if the file cannot be created it returns that error, and write is not
//     called
//   - otherwise it closes the file whatever write returns, and joins write's
//     error with the error of closing, so that neither is lost: a full disk may
//     show only when the file is closed
//   - a file whose write failed stays as far as it got
func WriteFile(path string, write func(io.Writer) error) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	return errors.Join(write(f), f.Close())
}
