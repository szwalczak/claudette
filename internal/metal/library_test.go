package metal

import (
	"math"
	"strings"
	"testing"

	"tolk/internal/testutil"
)

// TestCompileError: a source that does not compile gives no library and an
// error that carries the compiler's message, with the line and column of the
// mistake (D5). One that only warns compiles. A library's Release gives up
// its reference, and the library panics after it, and at a second one.
func TestCompileError(t *testing.T) {
	d := device(t)
	const bad = "#include <metal_stdlib>\nusing namespace metal;\nkernel void f( { }\n"
	l, err := d.Compile(bad)
	if l != nil || err == nil || !strings.HasPrefix(err.Error(), "metal: compile: program_source:3:") ||
		!strings.Contains(err.Error(), "error: expected ')'") {
		t.Errorf("Compile of a mistake on line 3 = %v, %v, want nil and the compiler's error at line 3", l, err)
	}
	l, err = d.Compile("kernel void k(device float *x [[buffer(0)]]) { int unused = 1; }")
	if l == nil || err != nil {
		t.Fatalf("Compile of a source that only warns = %v, %v, want a library", l, err)
	}
	releases(t, "a library", l.lib, l.Release)
	testutil.MustPanicWith(t, "Release twice", "metal: a library used after its Release", l.Release)
	testutil.MustPanicWith(t, "Pipeline after Release", "metal: a library used after its Release",
		func() { l.Pipeline("k") })
}

// TestPipeline: a kernel's pipeline has its name, SIMD groups of 32 threads
// (Reference values), and at most 1,024 threads a threadgroup, a whole number
// of SIMD groups. A name that the library lacks gives an error that names it,
// and so does a vertex function, before Metal sees it. A kernel that needs
// more threadgroup memory than the device has gives Metal's error. A
// pipeline's Release gives up its reference, and a second one panics.
func TestPipeline(t *testing.T) {
	device(t)
	p := kernel(t, "add")
	if p.Name() != "add" || p.Width() != 32 || !(32 <= p.MaxThreads() && p.MaxThreads() <= 1024) || p.MaxThreads()%32 != 0 {
		t.Errorf("the pipeline of add: %q, width %d, %d threads at most, want add, 32, and 32 to 1,024 in SIMD groups",
			p.Name(), p.Width(), p.MaxThreads())
	}
	l, err := testLibrary()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := l.Pipeline("nope"); err == nil || err.Error() != `metal: no function "nope" in the library` {
		t.Errorf("Pipeline(\"nope\") = %v, want the error that names it", err)
	}
	if _, err := l.Pipeline("vert"); err == nil || err.Error() != `metal: "vert" is not a kernel: its MTLFunctionType is 1` {
		t.Errorf("Pipeline(\"vert\"), a vertex function = %v, want the error that names it", err)
	}
	if _, err := l.Pipeline("big"); err == nil ||
		!strings.HasPrefix(err.Error(), `metal: the pipeline of "big": Threadgroup memory size (65536) exceeds`) {
		t.Errorf("Pipeline(\"big\"), with 64 KiB of threadgroup memory = %v, want Metal's error", err)
	}
	q, err := l.Pipeline("add")
	if err != nil {
		t.Fatal(err)
	}
	releases(t, "a pipeline", q.pso, q.Release)
	testutil.MustPanicWith(t, "Release twice", "metal: a pipeline used after its Release", q.Release)
}

// TestPipelineConstants: Pipeline sets a kernel's function constant i to
// consts[i], and the kernel reads each, and the branch that the first picks,
// in both of its variants. Each check of the declared constants gives an
// error before Metal sees them (step 4's Results): a count that differs, in
// either direction, and a constant at an index past the values given, which
// Metal leaves unset without validation. A constant that is not a uint gives
// Metal's own error.
func TestPipelineConstants(t *testing.T) {
	d := device(t)
	l, err := testLibrary()
	if err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct {
		consts []uint32
		want   [3]uint32
	}{{[]uint32{3, 0}, [3]uint32{3, 0, 7}}, {[]uint32{0, 5}, [3]uint32{0, 5, 9}}} {
		p, err := l.Pipeline("consts", tt.consts...)
		if err != nil {
			t.Fatal(err)
		}
		out := newGuarded(t, d, 3)
		b := d.Begin()
		b.Dispatch(p, [3]int{1, 1, 1}, [3]int{1, 1, 1}, out.arg())
		end(t, b)
		p.Release()
		if got := [3]uint32(out.words()); got != tt.want {
			t.Errorf("consts with %v wrote %v, want %v", tt.consts, got, tt.want)
		}
	}
	for _, tt := range []struct {
		name   string
		consts []uint32
		want   string
	}{
		{"consts", nil, `metal: "consts" declares 2 function constants, and 0 were given`},
		{"consts", []uint32{1}, `metal: "consts" declares 2 function constants, and 1 were given`},
		{"consts", []uint32{1, 2, 3}, `metal: "consts" declares 2 function constants, and 3 were given`},
		{"add", []uint32{1}, `metal: "add" declares 0 function constants, and 1 were given`},
		{"gapped", []uint32{1, 2}, `metal: "gapped" declares a function constant at index 2, past the 2 given`},
	} {
		if p, err := l.Pipeline(tt.name, tt.consts...); p != nil || err == nil || err.Error() != tt.want {
			t.Errorf("Pipeline(%q, %v) = %v, %v, want the error %q", tt.name, tt.consts, p, err, tt.want)
		}
	}
	lb, err := d.Compile("constant bool flag [[function_constant(0)]];\n" +
		"kernel void flagged(device uint *out [[buffer(0)]]) { out[0] = flag; }")
	if err != nil {
		t.Fatal(err)
	}
	defer lb.Release()
	if p, err := lb.Pipeline("flagged", 1); p != nil || err == nil ||
		!strings.Contains(err.Error(), "is of type MTLDataTypeBool but value found has type MTLDataTypeUInt") {
		t.Errorf("Pipeline of a bool constant given a uint = %v, %v, want Metal's error", p, err)
	}
}

// releases checks that the handle's Release gives up its reference to obj:
// with one more reference taken first, so that obj outlives the Release, its
// retain count drops by 1. Neither a library nor a pipeline counts in
// Allocated, so the count is how a test sees it.
func releases(t *testing.T, what string, obj id, Release func()) {
	t.Helper()
	send(obj, selRetain)
	defer release(obj)
	c := retainCount(obj)
	Release()
	if got := retainCount(obj); got != c-1 {
		t.Errorf("%s's Release: retainCount %d, then %d, want %d", what, c, got, c-1)
	}
}

// TestFastMath: Compile turns fast math off (D5): exp over 65,536 points of
// [−80, 80] lies within 4 ulp of the true value (1.39 at planning). The same
// kernel compiled with fast math on misses by more (60.85 at planning), so
// the bound tells the two apart.
func TestFastMath(t *testing.T) {
	d := device(t)
	const n = 1 << 16
	x, y := newGuarded(t, d, n), newGuarded(t, d, n)
	for i := range n {
		x.floats()[i] = -80 + 160*float32(i)/n
	}
	for _, fast := range []bool{false, true} {
		l, err := d.compile(kernelsSrc, fast)
		if err != nil {
			t.Fatal(err)
		}
		p, err := l.Pipeline("expk")
		l.Release()
		if err != nil {
			t.Fatal(err)
		}
		b := d.Begin()
		groups, threads := line(n, 256)
		b.Dispatch(p, groups, threads, x.arg(), y.arg(), Bytes(uint32(n)))
		end(t, b)
		p.Release()
		worst := 0.0
		for i, v := range y.floats() {
			e := math.Exp(float64(x.floats()[i]))
			ulp := float64(math.Nextafter32(float32(e), float32(math.Inf(1))) - float32(e))
			worst = max(worst, math.Abs(float64(v)-e)/ulp)
		}
		t.Logf("fast math %v: exp within %.2f ulp", fast, worst)
		if !fast && !(worst <= 4) {
			t.Errorf("fast math off: exp within %.2f ulp, want 4 at most", worst)
		}
		if fast && !(worst > 4) {
			t.Errorf("fast math on: exp within %.2f ulp, as close as with it off: the bound tells nothing apart", worst)
		}
	}
}
