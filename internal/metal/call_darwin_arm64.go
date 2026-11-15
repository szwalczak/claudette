//go:build !purego

package metal

import (
	"fmt"
	"syscall"
	_ "unsafe" // for go:linkname
)

// The symbols that the binding calls, each imported from its library by the
// dynamic linker when the program loads (derivation 1). The form is
// "local remote library". The compiler allows this one directive outside
// cgo, and it adds the library to the binary's load commands, which otool -L
// lists; the last two lines add the libraries themselves. dyld finds both in
// its shared cache: since macOS 11 neither is a file on disk.

//go:cgo_import_dynamic metal_objc_msgSend objc_msgSend "/usr/lib/libobjc.A.dylib"
//go:cgo_import_dynamic metal_objc_getClass objc_getClass "/usr/lib/libobjc.A.dylib"
//go:cgo_import_dynamic metal_sel_registerName sel_registerName "/usr/lib/libobjc.A.dylib"
//go:cgo_import_dynamic metal_objc_autoreleasePoolPush objc_autoreleasePoolPush "/usr/lib/libobjc.A.dylib"
//go:cgo_import_dynamic metal_objc_autoreleasePoolPop objc_autoreleasePoolPop "/usr/lib/libobjc.A.dylib"
//go:cgo_import_dynamic metal_MTLCreateSystemDefaultDevice MTLCreateSystemDefaultDevice "/System/Library/Frameworks/Metal.framework/Metal"
//go:cgo_import_dynamic _ _ "/usr/lib/libobjc.A.dylib"
//go:cgo_import_dynamic _ _ "/System/Library/Frameworks/Metal.framework/Metal"

// supported says that call reaches C: darwin/arm64, without the build tag
// purego.
const supported = true

// The addresses of the trampolines of call_darwin_arm64.s, one a symbol,
// which its DATA directives set at link time. call takes one as fn.
var (
	msgSendAddr      uintptr // objc_msgSend
	getClassAddr     uintptr // objc_getClass
	registerNameAddr uintptr // sel_registerName
	poolPushAddr     uintptr // objc_autoreleasePoolPush
	poolPopAddr      uintptr // objc_autoreleasePoolPop
	createDeviceAddr uintptr // MTLCreateSystemDefaultDevice
)

// syscall9 is the runtime's call of the C function at fn (derivation 1). It
// releases the P, so other goroutines run while C runs; switches to the
// thread's system stack, which does not move; puts a1–a8 in x0–x7 and a9 on
// the stack; and returns x0 and x1, with errno. It is syscall.syscall9 of the
// standard library, which the runtime marks for outside callers: "do not
// remove or change the type signature" (go.dev/issue/67401). If a release of
// Go ever changes it, the link fails at once.
//
//go:linkname syscall9 syscall.syscall9
func syscall9(fn, a1, a2, a3, a4, a5, a6, a7, a8, a9 uintptr) (r1, r2 uintptr, err syscall.Errno)

// call calls the C function at fn with up to nine integer or pointer
// arguments, the rest zero, and returns x0. The errno that the runtime reads
// after the call means nothing for the functions of the binding, and call
// drops it. A Go pointer among args must be pinned for the call
// (withCString): call cannot keep it alive, as the compiler does for the
// syscall package's own callers (//go:uintptrkeepalive). It panics with more
// than nine arguments.
func call(fn uintptr, args ...uintptr) uintptr {
	if len(args) > 9 {
		panic(fmt.Sprintf("metal: %d arguments to a C function, more than 9", len(args)))
	}
	var a [9]uintptr
	copy(a[:], args)
	r, _, _ := syscall9(fn, a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8])
	return r
}
