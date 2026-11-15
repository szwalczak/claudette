package metal

import (
	"fmt"
	"runtime"
	"strings"
	"unicode/utf8"
	"unsafe"
)

// Objective-C's runtime in four functions (derivation 2):
//
//	objc_getClass(name)       a class object, or nil if no loaded image defines it
//	sel_registerName(name)    a SEL: the same pointer for the same name, always
//	objc_msgSend(obj, sel, …) a jump to sel's method in obj's class
//	objc_autoreleasePoolPush and …Pop, a pool's scope on one thread
//
// The binding is a table of the classes and selectors the package uses, each
// looked up or interned once, when the package loads.

// id is an Objective-C object: its address in C's memory, or 0 for nil. Go's
// collector does not see it. Cocoa's naming rule fixes who releases it
// (derivation 2): an object that a method named alloc…, new…, copy… or
// mutableCopy… returns, or a C function named …Create…, is ours (+1), and the
// Go handle that holds it sends it release once. Any other is owned by the
// innermost autorelease pool of the thread, and lives until that pool pops.
type id uintptr

// receiver is the kind of object a selector is sent to. The binding's table
// records it so that a test can ask such an object respondsToSelector: for
// every selector of the table. Nothing else can check a selector before it is
// sent: sel_registerName registers any name, and a receiver that lacks the
// method aborts the process (derivation 1).
type receiver int

const (
	anObject          receiver = iota // any object
	aClass                            // a class object, such as NSObject's
	stringClass                       // the class NSString
	aString                           // an NSString
	aNumber                           // an NSNumber
	aDictionary                       // an NSDictionary
	anArray                           // an NSArray
	anError                           // an NSError
	aDevice                           // an MTLDevice
	aQueue                            // an MTLCommandQueue
	aCommandBuffer                    // an MTLCommandBuffer
	anEncoder                         // an MTLComputeCommandEncoder
	compileOptions                    // an MTLCompileOptions
	aLibrary                          // an MTLLibrary
	aFunction                         // an MTLFunction
	aFunctionConstant                 // an MTLFunctionConstant
	constantValues                    // an MTLFunctionConstantValues
	aPipeline                         // an MTLComputePipelineState
	aBuffer                           // an MTLBuffer
)

// selector is a selector of the binding: its name, the kind of object that
// receives it, and its SEL, which newSel interns.
type selector struct {
	name string
	recv receiver
	sel  uintptr // registerName(name); 0 where call is a stub
}

// selectors is the binding's table: every selector that newSel made, in
// order, the tests' own included.
var selectors []*selector

// newSel adds the selector name, received by recv, to the binding's table,
// and interns it at once.
func newSel(name string, recv receiver) *selector {
	s := &selector{name: name, recv: recv}
	if supported {
		s.sel = registerName(name)
	}
	selectors = append(selectors, s)
	return s
}

// registerName returns the SEL of name. sel_registerName returns the same
// pointer for the same name, and registers a name it has not seen, so it
// cannot fail.
func registerName(name string) uintptr {
	return withCString(name, func(p uintptr) uintptr { return call(registerNameAddr, p) })
}

// class is a class of the binding, looked up once by newClass.
type class struct {
	name string
	id   id    // the class object; 0 if no loaded image defines it
	err  error // lookupClass's error then
}

// classes is the binding's classes: every one that newClass made.
var classes []*class

// newClass adds the class name to the binding and looks it up. A class that
// is missing is kept as its error, which Default returns before any message
// is sent.
func newClass(name string) *class {
	c := &class{name: name}
	if supported {
		c.id, c.err = lookupClass(name)
	}
	classes = append(classes, c)
	return c
}

// lookupClass returns the class object named name, or 0 and an error that
// names it if no loaded image defines it (objc_getClass returns nil). It
// sends no message.
func lookupClass(name string) (id, error) {
	c := id(withCString(name, func(p uintptr) uintptr { return call(getClassAddr, p) }))
	if c == 0 {
		return 0, fmt.Errorf("metal: no class %q in the loaded images", name)
	}
	return c, nil
}

// missingClass returns the error of the first class of cs that is missing,
// or nil if every class was found.
func missingClass(cs []*class) error {
	for _, c := range cs {
		if c.err != nil {
			return c.err
		}
	}
	return nil
}

// The binding of Objective-C's runtime and of Foundation: the classes the
// package sends messages to, and the selectors it sends, each with the kind
// of object that receives it. Metal's are beside the code that sends them.
var (
	classNSString = newClass("NSString")

	selNew                  = newSel("new", aClass)
	selRelease              = newSel("release", anObject)
	selStringWithUTF8String = newSel("stringWithUTF8String:", stringClass)
	selUTF8String           = newSel("UTF8String", aString)
	selLocalizedDescription = newSel("localizedDescription", anError)
	selValueForKey          = newSel("valueForKey:", anObject)
	selGetValueSize         = newSel("getValue:size:", aNumber)
)

// send sends the message s to obj with up to seven integer or pointer
// arguments, and returns x0 (derivation 1):
//
//	objc_msgSend(obj, s.sel, args…)  =  [obj s:args…]
//
// objc_msgSend jumps to the method with every register as it was, so the
// arguments must be the method's own, in its own registers: integers and
// pointers; no float, since d0–d7 are not loaded; a struct of more than 16
// bytes by its address; and never a variadic method, whose arguments Apple's
// arm64 puts on the stack. The result is x0 alone, so a method that returns
// a float or a large struct cannot be sent. One that returns fewer than 64
// bits leaves the rest of x0 unspecified, and its caller narrows the result:
// a BOOL is the low byte. A message to nil returns 0. A receiver that lacks
// the method aborts the process; the test of the table holds that none does.
//
// It panics with more than seven arguments: obj and the selector take two of
// syscall9's nine.
func send(obj id, s *selector, args ...uintptr) uintptr {
	if len(args) > 7 {
		panic(fmt.Sprintf("metal: %d arguments to %s, more than 7", len(args), s.name))
	}
	var a [9]uintptr
	a[0], a[1] = uintptr(obj), s.sel
	copy(a[2:], args)
	return call(msgSendAddr, a[:2+len(args)]...)
}

// release gives up our reference (+1) to obj, which frees it if the
// reference was the last. A Go handle calls it once (derivation 2). It runs
// in a pool's scope of its own, since a dealloc may autorelease other
// objects: an MTLBuffer's autoreleases its device (step 2's Results).
func release(obj id) {
	defer pushPool().pop()
	send(obj, selRelease)
}

// pool is an autorelease pool's scope: the token that
// objc_autoreleasePoolPush returned, which pop gives back.
type pool struct{ token uintptr }

// pushPool locks the goroutine to its OS thread and opens an autorelease
// pool there; pop closes it. Every object autoreleased on that thread between
// the two is released at pop. A pool belongs to a thread, and a goroutine may
// change threads wherever the scheduler runs, so the lock is what makes the
// push and the pop meet on one thread (derivation 2). Scopes nest, as
// LockOSThread does, and an object goes to the innermost. The runtime holds
// back the last object that a method returned autoreleased until the
// thread's next autorelease, push or pop, which gives it to the pool that was
// innermost when it was returned: it still lands in its own scope's pool
// (TestPool, step 1's Results). The usual form is
//
//	defer pushPool().pop()
func pushPool() pool {
	runtime.LockOSThread()
	return pool{call(poolPushAddr)}
}

// pop releases the objects autoreleased since p's push, and unlocks the
// thread that pushPool locked.
func (p pool) pop() {
	call(poolPopAddr, p.token)
	runtime.UnlockOSThread()
}

// nsString returns s as an NSString, autoreleased: it lives until the
// innermost pool pops, so the caller must be inside a pool's scope. It panics
// if s holds a byte 0, which would end the C string early, or is not valid
// UTF-8, for which stringWithUTF8String: returns nil: Go checks both before
// the call.
func nsString(s string) id {
	if strings.IndexByte(s, 0) >= 0 {
		panic(fmt.Sprintf("metal: a string with a byte 0 cannot reach C: %q", s))
	}
	if !utf8.ValidString(s) {
		panic(fmt.Sprintf("metal: a string that is not UTF-8 cannot be an NSString: %q", s))
	}
	return id(withCString(s, func(p uintptr) uintptr {
		return send(classNSString.id, selStringWithUTF8String, p)
	}))
}

// goString copies the UTF-8 of the NSString ns into a Go string, at once:
// UTF8String gives a C string that may live no longer than ns, nor than the
// innermost pool, so the caller must be inside a pool's scope. nil gives "".
func goString(ns id) string {
	p := send(ns, selUTF8String)
	if p == 0 {
		return ""
	}
	// The one conversion of a C pointer into a Go one. unsafe.Pointer(p) on a
	// uintptr fails go vet's unsafeptr check. This form passes it, and -race's
	// checkptr too, since the memory is not Go's (step 1).
	c := *(*unsafe.Pointer)(unsafe.Pointer(&p))
	n := 0
	for *(*byte)(unsafe.Add(c, n)) != 0 {
		n++
	}
	return string(unsafe.Slice((*byte)(c), n))
}

// withCString calls f with the address of s as a C string, and returns f's
// result. The C string is a copy of s in Go's heap with a byte 0 after it,
// pinned while f runs (withPinned).
func withCString(s string, f func(p uintptr) uintptr) uintptr {
	b := make([]byte, len(s)+1)
	copy(b, s)
	return withPinned(&b[0], f)
}

// withPinned calls f with the address of *v, and returns f's result. v must
// point into Go's heap, never to a variable on the stack, which may move when
// the stack grows (derivation 1). It is pinned (runtime.Pinner) while f runs,
// so that it neither moves nor is freed while C reads or writes it. C must
// not keep the address after f returns.
func withPinned[T any](v *T, f func(p uintptr) uintptr) uintptr {
	var pin runtime.Pinner
	pin.Pin(v)
	defer pin.Unpin()
	return f(uintptr(unsafe.Pointer(v)))
}

// withError calls f with the address of an NSError pointer, for a method's
// error: out-parameter, and returns f's result, an object. If f returns nil,
// the error is "metal: what: " and the NSError's localizedDescription, copied
// into Go. The NSError is autoreleased, so the caller must be inside a pool's
// scope.
func withError(what string, f func(errp uintptr) uintptr) (id, error) {
	errp := new(id)
	if obj := id(withPinned(errp, f)); obj != 0 {
		return obj, nil
	}
	return 0, fmt.Errorf("metal: %s: %s", what, goString(id(send(*errp, selLocalizedDescription))))
}

// doubleForKey returns obj's property key, a double, by key-value coding
// (D2): valueForKey: boxes it in an NSNumber, autoreleased, and
// getValue:size: writes the double into Go's memory. A method that returns a
// double returns it in d0, which call does not read (derivation 1). The
// caller must be inside a pool's scope.
func doubleForKey(obj id, key string) float64 {
	num := id(send(obj, selValueForKey, uintptr(nsString(key))))
	v := new(float64)
	withPinned(v, func(p uintptr) uintptr { return send(num, selGetValueSize, p, 8) })
	return *v
}
