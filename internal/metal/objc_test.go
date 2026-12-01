package metal

import (
	"os"
	"os/exec"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"testing"

	"tolk/internal/testutil"
)

// The class and the selectors that only the tests use. They are in the
// binding's table, so TestRespondsToSelector checks them too.
var (
	classNSObject = newClass("NSObject")

	selRetain             = newSel("retain", anObject)
	selAutorelease        = newSel("autorelease", anObject)
	selRetainCount        = newSel("retainCount", anObject)
	selRespondsToSelector = newSel("respondsToSelector:", anObject)
)

// newObject returns a new NSObject, ours (+1): the caller releases it.
func newObject() id { return id(send(classNSObject.id, selNew)) }

// responds says whether obj has a method for the SEL sel. The answer is a
// BOOL, so only x0's low byte counts (derivation 1).
func responds(obj id, sel uintptr) bool {
	return send(obj, selRespondsToSelector, sel)&0xff != 0
}

// retainCount is obj's count of references.
func retainCount(obj id) uintptr { return send(obj, selRetainCount) }

// TestRespondsToSelector: every selector of the binding's table is known to
// an object of the kind that receives it, so that no message of the package
// can abort the process for a missing method. The check can fail: with a
// name that NSObject lacks added to the table by newSel, as any selector is,
// that name and it alone is unknown.
func TestRespondsToSelector(t *testing.T) {
	d := device(t)
	defer pushPool().pop()
	obj := newObject()
	defer release(obj)
	opts := id(send(classMTLCompileOptions.id, selNew))
	defer release(opts)
	buf := d.NewBuffer(4)
	defer buf.Release()
	l, err := testLibrary()
	if err != nil {
		t.Fatal(err)
	}
	fn := id(send(l.lib, selNewFunctionWithName, uintptr(nsString("consts"))))
	defer release(fn)
	dict := id(send(fn, selFunctionConstantsDictionary))
	declared := id(send(dict, selAllValues))
	values := id(send(classMTLFunctionConstantValues.id, selNew))
	defer release(values)
	batch := d.Begin()
	defer batch.End()
	// An NSError, from a source that does not compile.
	errp := new(id)
	withPinned(errp, func(p uintptr) uintptr {
		return send(d.dev, selNewLibraryWithSource, uintptr(nsString("not MSL")), uintptr(opts), p)
	})
	objects := map[receiver]id{
		anObject:          obj,
		aClass:            classNSObject.id,
		stringClass:       classNSString.id,
		aString:           nsString("Zażółć gęślą jaźń 🙂"),
		aNumber:           id(send(batch.cb, selValueForKey, uintptr(nsString("status")))),
		aDictionary:       dict,
		anArray:           declared,
		anError:           *errp,
		aDevice:           d.dev,
		aQueue:            d.queue,
		aCommandBuffer:    batch.cb,
		anEncoder:         batch.enc,
		compileOptions:    opts,
		aLibrary:          l.lib,
		aFunction:         fn,
		aFunctionConstant: id(send(declared, selObjectAtIndex, 0)),
		constantValues:    values,
		aPipeline:         kernel(t, "add").pso,
		aBuffer:           buf.buf,
	}
	for r, o := range objects {
		if o == 0 {
			t.Fatalf("the object of receiver %d is nil", r)
		}
	}
	unknown := func() (names []string) {
		for _, s := range selectors {
			o, ok := objects[s.recv]
			if !ok {
				t.Fatalf("%s: no object of its receiver %d to ask", s.name, s.recv)
			}
			if !responds(o, s.sel) {
				names = append(names, s.name)
			}
		}
		return names
	}
	if names := unknown(); len(names) != 0 {
		t.Errorf("unknown to their receivers: %q", names)
	}
	t.Logf("%d selectors, %d classes", len(selectors), len(classes))

	saved := selectors
	defer func() { selectors = saved }()
	newSel("llmNoSuchMethod:", anObject)
	if names := unknown(); !slices.Equal(names, []string{"llmNoSuchMethod:"}) {
		t.Errorf("with a name that NSObject lacks in the table, unknown: %q, want it alone", names)
	}
}

// TestStrings: a string makes a round trip through an NSString with its
// bytes, the empty one, Polish letters and an emoji among them. nil gives "".
func TestStrings(t *testing.T) {
	device(t)
	defer pushPool().pop()
	for _, s := range []string{"", "a", "Apple M3", "Zażółć gęślą jaźń 🙂", strings.Repeat("ż🙂", 1000)} {
		if got := goString(nsString(s)); got != s {
			t.Errorf("goString(nsString(%q)) = %q", s, got)
		}
	}
	if got := goString(0); got != "" {
		t.Errorf("goString(nil) = %q, want \"\"", got)
	}
}

// TestStringChecks: Go refuses before the call a string that C would cut
// short at its byte 0, the first byte among them, or that is not UTF-8, for
// which stringWithUTF8String: returns nil, as the call without the check
// shows.
func TestStringChecks(t *testing.T) {
	device(t)
	defer pushPool().pop()
	for _, s := range []string{"\x00", "a\x00b"} {
		testutil.MustPanicWith(t, "nsString("+strconv.Quote(s)+")", "metal: a string with a byte 0",
			func() { nsString(s) })
	}
	testutil.MustPanicWith(t, "nsString of invalid UTF-8", "metal: a string that is not UTF-8",
		func() { nsString("a\xffb") })
	raw := withCString("a\xffb", func(p uintptr) uintptr {
		return send(classNSString.id, selStringWithUTF8String, p)
	})
	if raw != 0 {
		t.Errorf("stringWithUTF8String: of invalid UTF-8 = %#x, want nil", raw)
	}
}

// TestPool: an object autoreleased in a scope is released when that scope
// ends, and not before: its retain count is read before, inside and after.
// Two cases:
//   - an object that the inner of two scopes autoreleases is released at the
//     inner pop, not at the outer;
//   - an NSString that the outer scope makes survives an inner scope and is
//     released at the outer pop. The runtime holds back the object that a
//     method returns autoreleased until the thread's next autorelease, push
//     or pop (step 1's Results), and the inner push must give it to the outer
//     pool, not to the inner.
func TestPool(t *testing.T) {
	device(t)
	obj := newObject()
	defer release(obj)
	if c := retainCount(obj); c != 1 {
		t.Fatalf("a new object's retainCount = %d, want 1", c)
	}
	outer := pushPool()
	func() {
		defer pushPool().pop()
		send(obj, selRetain)
		send(obj, selAutorelease)
		if c := retainCount(obj); c != 2 {
			t.Errorf("retained and autoreleased, in its scope: retainCount = %d, want 2", c)
		}
	}()
	if c := retainCount(obj); c != 1 {
		t.Errorf("after the inner scope: retainCount = %d, want 1", c)
	}
	outer.pop()
	if c := retainCount(obj); c != 1 {
		t.Errorf("after the outer scope: retainCount = %d, want 1", c)
	}

	outer = pushPool()
	s := nsString("Zażółć gęślą jaźń 🙂")
	send(s, selRetain) // ours too, so that it outlives the outer scope
	defer release(s)
	pushPool().pop()
	if c := retainCount(s); c != 2 {
		t.Errorf("an NSString of the outer scope, after an inner scope: retainCount = %d, want 2", c)
	}
	outer.pop()
	if c := retainCount(s); c != 1 {
		t.Errorf("after the outer scope: retainCount = %d, want 1", c)
	}
}

// TestRelease: release gives up one reference: an object retained once more
// than its +1 has a retain count of 2, and of 1 after release.
func TestRelease(t *testing.T) {
	device(t)
	obj := newObject()
	defer release(obj)
	send(obj, selRetain)
	if c := retainCount(obj); c != 2 {
		t.Fatalf("retained: retainCount = %d, want 2", c)
	}
	release(obj)
	if c := retainCount(obj); c != 1 {
		t.Errorf("released: retainCount = %d, want 1", c)
	}
}

// TestPoolLock: a scope locks its goroutine to its OS thread from its push to
// its pop, and an inner scope's pop leaves the outer's lock in place, as
// LockOSThread's count does (derivation 2). The goroutine is not locked
// before the scope, nor after it.
func TestPoolLock(t *testing.T) {
	device(t)
	if locked() {
		t.Fatal("the test's goroutine is locked before any scope")
	}
	outer := pushPool()
	if !locked() {
		t.Error("in a scope: not locked")
	}
	pushPool().pop()
	if !locked() {
		t.Error("after an inner scope: not locked, want the outer scope's lock")
	}
	outer.pop()
	if locked() {
		t.Error("after the scope: still locked")
	}
}

// locked says whether the calling goroutine is locked to its OS thread. Go
// has no call that says it, but the header of the goroutine's own traceback
// does: "goroutine 7 [running, locked to thread]:".
func locked() bool {
	buf := make([]byte, 256)
	header, _, _ := strings.Cut(string(buf[:runtime.Stack(buf, false)]), "\n")
	return strings.Contains(header, "locked to thread")
}

// TestCStringPinned: withCString keeps its C string in place while f runs,
// though Go then holds only its address, a uintptr, which the collector does
// not follow. f collects the heap, then fills the memory that the collection
// freed with other bytes of the same size, and C still reads the name: the
// SEL is the name's own. Without the pin the copy is freed, its memory is
// reused, and sel_registerName reads another name (step 1's review). The
// collection also lets the runtime's own check run: a Pinner that is
// collected with an object still pinned panics, so a withCString that never
// unpins fails here too.
func TestCStringPinned(t *testing.T) {
	device(t)
	// Over 16 bytes: a smaller object without pointers shares a block of the
	// tiny allocator, which a collection frees only whole.
	const name = "llmANameLongEnoughToSkipTheTinyAllocator:"
	want := registerName(name)
	got := withCString(name, func(p uintptr) uintptr {
		runtime.GC()
		fill(len(name) + 1)
		return call(registerNameAddr, p)
	})
	sink = nil
	if got != want {
		t.Errorf("the SEL of a C string while the heap is collected and refilled = %#x, want the name's %#x", got, want)
	}
}

// sink keeps fill's slices alive until the call that follows it has read its
// C string.
var sink [][]byte

// fill allocates 16,384 slices of n bytes, which the allocator takes from
// the same size class as a C string of n bytes, and fills each with a C
// string of 'x's.
func fill(n int) {
	sink = make([][]byte, 1<<14)
	for i := range sink {
		b := make([]byte, n)
		for j := range n - 1 {
			b[j] = 'x'
		}
		sink[i] = b
	}
}

// leakEnv names the variable under which TestLeak leaks, for
// TestMissingPools.
const leakEnv = "LLM_METAL_LEAK"

// TestLeak makes two NSStrings with no pool in place, on one thread: the
// mistake that TestMissingPools must see. The runtime holds back the second
// string, the last object returned autoreleased, but the second's
// autorelease gives up the first, which it logs. It runs only in the process
// that TestMissingPools starts.
func TestLeak(t *testing.T) {
	if os.Getenv(leakEnv) != "1" {
		t.Skip("run by TestMissingPools only")
	}
	device(t)
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	nsString("one, with no pool")
	nsString("two, with no pool")
}

// TestMissingPools: every object that the package's tests autorelease is
// in a pool's scope (D4). The test binary runs its own tests again, in a new
// process, under Objective-C's OBJC_DEBUG_MISSING_POOLS, which logs an object
// autoreleased with no pool in place. Default's first open runs there too.
// Nothing may be logged, and TestLeak's leak must be: the check can fail. It
// can miss the last object autoreleased on a thread, which the runtime holds
// back (TestLeak) and gives to the thread's next pool.
//
// Two leaks are Metal's, on threads of its own (step 2's Results). Shader
// validation's thread autoreleases at every dispatch, so the tests run
// without MTL_SHADER_VALIDATION, and once more with it, the buffers' tests
// alone, which dispatch nothing: shader validation autoreleases on our thread
// too, when a buffer is made. And TestBatchKeepsBuffers's buffer, released in
// the middle of its batch, is freed by Metal after it, so that test is left
// out.
func TestMissingPools(t *testing.T) {
	device(t)
	run := func(pattern string, env ...string) string {
		args := []string{"-test.run=" + pattern, "-test.skip=^(TestMissingPools|TestBatchKeepsBuffers)$", "-test.count=1"}
		if testing.Short() {
			args = append(args, "-test.short")
		}
		cmd := exec.Command(os.Args[0], args...)
		cmd.Env = slices.DeleteFunc(os.Environ(), func(v string) bool { return strings.HasPrefix(v, "MTL_SHADER_VALIDATION=") })
		cmd.Env = append(cmd.Env, append(env, "OBJC_DEBUG_MISSING_POOLS=YES")...)
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("the tests %s again: %v\n%s", pattern, err, out)
		}
		return string(out)
	}
	const missing = "MISSING POOLS"
	if out := run("."); strings.Contains(out, missing) {
		t.Errorf("an object autoreleased with no pool in place:\n%s", out)
	}
	if out := run("^(TestBuffer|TestAllocated)$", "MTL_DEBUG_LAYER=1", "MTL_SHADER_VALIDATION=1"); strings.Contains(out, missing) {
		t.Errorf("under shader validation, an object autoreleased with no pool in place:\n%s", out)
	}
	if out := run("^TestLeak$", leakEnv+"=1"); !strings.Contains(out, missing) {
		t.Errorf("TestLeak's leak was not logged:\n%s", out)
	}
}

// TestArgumentCounts: send refuses an eighth argument and call a tenth,
// since syscall9 takes nine, before anything is called.
func TestArgumentCounts(t *testing.T) {
	device(t)
	testutil.MustPanicWith(t, "send with 8 arguments", "metal: 8 arguments to retainCount",
		func() { send(0, selRetainCount, 1, 2, 3, 4, 5, 6, 7, 8) })
	testutil.MustPanicWith(t, "call with 10 arguments", "metal: 10 arguments to a C function",
		func() { call(msgSendAddr, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10) })
	if got := send(0, selRetainCount, 1, 2, 3, 4, 5, 6, 7); got != 0 {
		t.Errorf("seven arguments to nil = %d, want nil's 0", got)
	}
}

// TestSendAllocates: a message allocates nothing on Go's heap: its
// arguments stay in an array on the stack.
func TestSendAllocates(t *testing.T) {
	d := device(t)
	if allocs, _ := testutil.LeastAllocated(3, 100, func() { d.Allocated() }); allocs != 0 {
		t.Errorf("a message allocates %v times, want 0", allocs)
	}
}

// BenchmarkMessage: one message from Go, by the cheapest method there is
// (retainCount) and by one of the device's; and a pool's scope, the cost
// that each batch of step 2 adds. The planning measured 68 ns a message, and
// step 1 about 23 on a P-core (step 1's Results).
func BenchmarkMessage(b *testing.B) {
	d := device(b)
	obj := newObject()
	defer release(obj)
	b.Run("retainCount", func(b *testing.B) {
		for b.Loop() {
			send(obj, selRetainCount)
		}
	})
	b.Run("currentAllocatedSize", func(b *testing.B) {
		for b.Loop() {
			d.Allocated()
		}
	})
	b.Run("pool", func(b *testing.B) {
		for b.Loop() {
			pushPool().pop()
		}
	})
}
