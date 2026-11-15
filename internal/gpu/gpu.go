// Package gpu runs the GPT of internal/gpt on the GPU: kernels in MSL,
// checked against the CPU ops they replace, and a model whose numbers the
// CPU's model shares. The plan and its derivations are in tasks/10b-gpu.md
// (phase 10b).
//
//   - This file: the Context, which holds the device and the package's
//     kernels, compiled once a process (D5).
//   - matmul.go and matmul.metal: one general matrix product, which serves
//     every product of the model (D10, derivation 7), by a tiled kernel in
//     8×8 matrices at the tile of step 4's sweep, with step 3's plain one
//     kept as its reference.
//
// It reaches the GPU through internal/metal and knows nothing of
// Objective-C. Neither gpt nor nn nor tensor imports it.
package gpu

import (
	_ "embed"
	"sync"

	"llm/internal/metal"
)

// matmulSrc is the MSL of the product's kernels.
//
//go:embed matmul.metal
var matmulSrc string

// Context is the GPU and the package's kernels, ready to run. New makes one
// a process, and like the device it is never released. Its methods record
// into a metal.Batch, which is used from one goroutine at a time (D9).
type Context struct {
	dev   *metal.Device
	plain *metal.Pipeline // matmul_plain: one entry of C a thread (step 3)
	tiled *tiled          // matmul_tiled at the tile of the sweep (step 4)
}

// theTile is the tiled kernel's shape, chosen by step 4's sweep of tiles
// (TestTileSweep): tiles of 32×32 of C, BK = 16, and 2 SIMD groups of 16×32
// each. It was the fastest of 114 at a step of M, at a window of GPT-2 and
// at 2048³.
var theTile = tile{BM: 32, BN: 32, BK: 16, WM: 2, WN: 1}

// New returns the Context of the system's GPU: metal.Default's device, and
// the package's kernels compiled from their embedded MSL, once a process
// (D5). Its error is metal.ErrUnsupported where there is no Metal (D3),
// with which tests skip, or Metal's error at the kernels.
func New() (*Context, error) { return newOnce() }

var newOnce = sync.OnceValues(open)

// open makes the Context: the device, the library, and a pipeline of each
// kernel. A pipeline does not need its library once made, so the library is
// released.
func open() (*Context, error) {
	dev, err := metal.Default()
	if err != nil {
		return nil, err
	}
	lib, err := dev.Compile(matmulSrc + theTile.instance())
	if err != nil {
		return nil, err
	}
	defer lib.Release()
	plain, err := lib.Pipeline("matmul_plain")
	if err != nil {
		return nil, err
	}
	tiled, err := newTiled(lib, theTile)
	if err != nil {
		return nil, err
	}
	return &Context{dev: dev, plain: plain, tiled: tiled}, nil
}

// Device is the GPU, whose buffers hold the Mats of MatMul and whose batches
// it records into.
func (c *Context) Device() *metal.Device { return c.dev }
