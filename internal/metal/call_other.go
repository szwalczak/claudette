//go:build !darwin || !arm64 || purego

package metal

// supported says that call reaches C. It does not here: the package calls
// Metal on darwin/arm64 only, and the build tag purego leaves its assembly
// out (D3).
const supported = false

// The addresses of call_darwin_arm64.go, which no symbol fills here.
var msgSendAddr, getClassAddr, registerNameAddr, poolPushAddr, poolPopAddr, createDeviceAddr uintptr

// call is unreachable here: the binding interns nothing (newSel, newClass),
// and Default returns ErrUnsupported before any call. It panics with
// ErrUnsupported.
func call(fn uintptr, args ...uintptr) uintptr { panic(ErrUnsupported) }
