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
	classMTLCompileOptions         = newClass("MTLCompileOptions")
	classMTLFunctionConstantValues = newClass("MTLFunctionConstantValues")

	selSetFastMathEnabled            = newSel("setFastMathEnabled:", compileOptions)
	selNewLibraryWithSource          = newSel("newLibraryWithSource:options:error:", aDevice)
	selNewFunctionWithName           = newSel("newFunctionWithName:", aLibrary)
	selNewFunctionConstantValues     = newSel("newFunctionWithName:constantValues:error:", aLibrary)
	selFunctionConstantsDictionary   = newSel("functionConstantsDictionary", aFunction)
	selAllValues                     = newSel("allValues", aDictionary)
	selCount                         = newSel("count", anArray)
	selObjectAtIndex                 = newSel("objectAtIndex:", anArray)
	selIndex                         = newSel("index", aFunctionConstant)
	selSetConstantValue              = newSel("setConstantValue:type:atIndex:", constantValues)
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

// dataTypeUInt is MTLDataTypeUInt, MSL's uint: the type of every function
// constant that Pipeline sets.
const dataTypeUInt = 33

// Pipeline returns the kernel name of the library, ready to run, with its
// function constants set to consts. Constant i, which the MSL declares as
//
//	constant uint c [[function_constant(i)]];
//
// takes consts[i]. Metal compiles the kernel again with each one as a
// literal when it makes the pipeline, so a branch on a constant costs the
// kernel nothing: it picks a variant, not a path at run time (step 4).
//
// An error names a function that the library lacks, or one that is not a
// kernel, such as a vertex function, on which Metal's validation aborts (step
// 2's Results): Pipeline checks its type first (D2). It checks the constants
// that the kernel declares in the same way, before Metal sees them (step 4's
// Results):
//   - their count must be len(consts): a kernel with a constant that no value
//     specializes aborts under validation;
//   - each index must be below len(consts): without validation, Metal leaves
//     a constant at another index unset, silently. MSL refuses two constants
//     at one index, so the indices are 0 … len(consts)−1.
//
// Otherwise an error carries Metal's message: for a constant that is not a
// uint, or a kernel that needs more threadgroup memory than the device has.
// The functions, the constants' descriptions and values, the NSString of the
// name and the NSError live in a pool scope of Pipeline's own (D4).
func (l *Library) Pipeline(name string, consts ...uint32) (*Pipeline, error) {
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
	declared := id(send(id(send(fn, selFunctionConstantsDictionary)), selAllValues))
	n := int(send(declared, selCount))
	if n != len(consts) {
		return nil, fmt.Errorf("metal: %q declares %d function constants, and %d were given", name, n, len(consts))
	}
	for i := range n {
		if x := int(send(id(send(declared, selObjectAtIndex, uintptr(i))), selIndex)); x >= n {
			return nil, fmt.Errorf("metal: %q declares a function constant at index %d, past the %d given", name, x, n)
		}
	}
	if n > 0 {
		var err error
		if fn, err = l.specialize(name, consts); err != nil {
			return nil, err
		}
		defer release(fn)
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

// specialize returns the function name of the library with its function
// constant i set to consts[i], ours (+1), or Metal's error. The values are
// copied into the MTLFunctionConstantValues at each set. The caller is inside
// a pool's scope, for the NSString and the NSError.
func (l *Library) specialize(name string, consts []uint32) (id, error) {
	values := id(send(classMTLFunctionConstantValues.id, selNew))
	defer release(values)
	v := new(uint32)
	for i, c := range consts {
		*v = c
		withPinned(v, func(p uintptr) uintptr {
			return send(values, selSetConstantValue, p, dataTypeUInt, uintptr(i))
		})
	}
	return withError("the constants of "+strconv.Quote(name), func(errp uintptr) uintptr {
		return send(l.lib, selNewFunctionConstantValues, uintptr(nsString(name)), uintptr(values), errp)
	})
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
