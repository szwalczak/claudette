package metal

import (
	"fmt"
	"strconv"
)

// Library is MSL source compiled at run time, an MTLLibrary (D5). The
// kernels of internal/gpu are .metal files that it embeds, compiled once a
// process: no Xcode is needed, since the compiler is part of Metal itself.
type Library struct {
	dev *Device
	lib id // the MTLLibrary, ours (+1); 0 once released
}

var (
	classMTLCompileOptions = newClass("MTLCompileOptions")

	selSetFastMathEnabled            = newSel("setFastMathEnabled:", compileOptions)
	selNewLibraryWithSource          = newSel("newLibraryWithSource:options:error:", aDevice)
	selNewFunctionWithName           = newSel("newFunctionWithName:", aLibrary)
	selFunctionType                  = newSel("functionType", aFunction)
	selNewComputePipelineState       = newSel("newComputePipelineStateWithFunction:error:", aDevice)
	selThreadExecutionWidth          = newSel("threadExecutionWidth", aPipeline)
	selMaxTotalThreadsPerThreadgroup = newSel("maxTotalThreadsPerThreadgroup", aPipeline)
)

// Compile compiles the MSL source src into a library, with fast math off
// (D5): exp then lies within 1.39 ulp of the true value, against 60.85 with
// fast math (Reference values). A source that does not compile gives an
// error that carries the compiler's message, in the form
// "program_source:LINE:COLUMN: error: …". A source that compiles with
// warnings gives its library and no error. The options, the NSString of the
// source and the NSError live in a pool scope of Compile's own (D4).
func (d *Device) Compile(src string) (*Library, error) { return d.compile(src, false) }

// compile is Compile with fast math on or off. It is on only in the test
// that shows what turning it off buys (TestFastMath).
func (d *Device) compile(src string, fastMath bool) (*Library, error) {
	defer pushPool().pop()
	opts := id(send(classMTLCompileOptions.id, selNew))
	defer release(opts)
	var fast uintptr // a BOOL
	if fastMath {
		fast = 1
	}
	send(opts, selSetFastMathEnabled, fast)
	lib, err := withError("compile", func(errp uintptr) uintptr {
		return send(d.dev, selNewLibraryWithSource, uintptr(nsString(src)), uintptr(opts), errp)
	})
	if err != nil {
		return nil, err
	}
	return &Library{dev: d, lib: lib}, nil
}

// Release gives up the library. Its pipelines stay valid. It panics the
// second time, and Pipeline panics after it.
func (l *Library) Release() {
	live(l.lib, "a library used after its Release")
	release(l.lib)
	l.lib = 0
}

// Pipeline is a kernel ready to run, an MTLComputePipelineState, with its
// limits (derivation 3).
type Pipeline struct {
	name       string
	pso        id // ours (+1); 0 once released
	width      int
	maxThreads int
}

// functionKernel is MTLFunctionTypeKernel, the function type of a kernel.
const functionKernel = 3

// Pipeline returns the kernel name of the library, ready to run. An error
// names a function that the library lacks, or one that is not a kernel, such
// as a vertex function, on which Metal's validation aborts (step 2's
// Results): Pipeline checks its type first (D2). Otherwise an error carries
// Metal's message, as for a kernel that needs more threadgroup memory than
// the device has. The function, the NSString of its name and the NSError live
// in a pool scope of Pipeline's own (D4).
func (l *Library) Pipeline(name string) (*Pipeline, error) {
	live(l.lib, "a library used after its Release")
	defer pushPool().pop()
	fn := id(send(l.lib, selNewFunctionWithName, uintptr(nsString(name))))
	if fn == 0 {
		return nil, fmt.Errorf("metal: no function %q in the library", name)
	}
	defer release(fn)
	if t := send(fn, selFunctionType); t != functionKernel {
		return nil, fmt.Errorf("metal: %q is not a kernel: its MTLFunctionType is %d", name, t)
	}
	pso, err := withError("the pipeline of "+strconv.Quote(name), func(errp uintptr) uintptr {
		return send(l.dev.dev, selNewComputePipelineState, uintptr(fn), errp)
	})
	if err != nil {
		return nil, err
	}
	return &Pipeline{
		name:       name,
		pso:        pso,
		width:      int(send(pso, selThreadExecutionWidth)),
		maxThreads: int(send(pso, selMaxTotalThreadsPerThreadgroup)),
	}, nil
}

// Name is the kernel's name in its library.
func (p *Pipeline) Name() string { return p.name }

// Width is the pipeline's threadExecutionWidth: the threads of a SIMD group,
// which run in lockstep (32 on the M3, Reference values).
func (p *Pipeline) Width() int { return p.width }

// MaxThreads is the pipeline's maxTotalThreadsPerThreadgroup: the most
// threads a threadgroup of this kernel may have, 1,024 at most, and fewer for
// a kernel that needs many registers (derivation 3). Dispatch refuses more.
func (p *Pipeline) MaxThreads() int { return p.maxThreads }

// Release gives up the pipeline. It panics the second time, and Dispatch
// panics after it.
func (p *Pipeline) Release() {
	live(p.pso, "a pipeline used after its Release")
	release(p.pso)
	p.pso = 0
}
