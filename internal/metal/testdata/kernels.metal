// The kernels of internal/metal's tests (tasks/10b-gpu.md, step 2). Each one
// bounds its own indices: a dispatch covers whole threadgroups (D13).

#include <metal_stdlib>
using namespace metal;

// add: c = a + b, over n entries.
kernel void add(device const float *a [[buffer(0)]], device const float *b [[buffer(1)]],
                device float *c [[buffer(2)]], constant uint &n [[buffer(3)]],
                uint i [[thread_position_in_grid]]) {
	if (i < n) c[i] = a[i] + b[i];
}

// inc: x += 1, over n entries. A thousand of them in one batch give 1,000 only
// if each runs after the one before (D9).
kernel void inc(device float *x [[buffer(0)]], constant uint &n [[buffer(1)]],
                uint i [[thread_position_in_grid]]) {
	if (i < n) x[i] += 1;
}

// expk: y = exp(x), over n entries, for the error of exp with fast math off (D5).
kernel void expk(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                 constant uint &n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
	if (i < n) y[i] = exp(x[i]);
}

// params: writes its constants out as words, in the order of their fields,
// for the layout of metal.Bytes.
struct Inner {
	float x;
	uint y;
};
struct Params {
	uint a;
	int b;
	float c;
	uint d[3];
	Inner e;
};
kernel void params(device uint *out [[buffer(0)]], constant Params &p [[buffer(1)]],
                   uint i [[thread_position_in_grid]]) {
	if (i != 0) return;
	out[0] = p.a;
	out[1] = as_type<uint>(p.b);
	out[2] = as_type<uint>(p.c);
	for (int k = 0; k < 3; k++) out[3 + k] = p.d[k];
	out[6] = as_type<uint>(p.e.x);
	out[7] = p.e.y;
}

// peak: 16 independent chains of FMAs a thread, iters long: 32·iters FLOPs a
// thread (derivation 4). x and y come from the CPU, so the compiler cannot
// fold the chains. At x = 0.5 and y = 1 every chain reaches 2 exactly, and
// each thread writes 32. The loop runs 8 steps of every chain a turn, so
// that its counter and branch cost little beside 128 FMAs: one step a turn
// gave 9% less (step 2's Results). iters is a multiple of 8.
struct Peak {
	uint n;
	uint iters;
	float x;
	float y;
};
kernel void peak(device float *out [[buffer(0)]], constant Peak &p [[buffer(1)]],
                 uint i [[thread_position_in_grid]]) {
	if (i >= p.n) return;
	float a[16];
	for (int c = 0; c < 16; c++) a[c] = float(i + c);
	for (uint k = 0; k < p.iters; k += 8) {
		for (int u = 0; u < 8; u++) {
			for (int c = 0; c < 16; c++) a[c] = fma(a[c], p.x, p.y);
		}
	}
	float s = 0;
	for (int c = 0; c < 16; c++) s += a[c];
	out[i] = s;
}

// copy4: dst = src, over n float4s, for the bandwidth (derivation 4).
kernel void copy4(device const float4 *src [[buffer(0)]], device float4 *dst [[buffer(1)]],
                  constant uint &n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
	if (i < n) dst[i] = src[i];
}

// big: a kernel that asks for 64 KiB of threadgroup memory, twice what a
// threadgroup has on the M3, so that it has no pipeline.
kernel void big(device float *x [[buffer(0)]], uint i [[thread_position_in_grid]],
                uint l [[thread_index_in_threadgroup]]) {
	threadgroup float s[16384];
	s[l] = x[i];
	threadgroup_barrier(mem_flags::mem_threadgroup);
	x[i] = s[16383 - l];
}

// vert: a vertex function, which no compute pipeline can run.
vertex float4 vert(uint v [[vertex_id]]) {
	return float4(0);
}

// consts: writes its two function constants out, and the branch that the
// first one picks, which Metal resolves when it makes the pipeline (step 4).
constant uint first [[function_constant(0)]];
constant uint second [[function_constant(1)]];
kernel void consts(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
	if (i != 0) return;
	out[0] = first;
	out[1] = second;
	out[2] = first ? 7 : 9;
}

// gapped: two function constants, at indices 0 and 2, so that two values
// leave the one at 2 unset: the first index past them.
constant uint third [[function_constant(2)]];
kernel void gapped(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
	if (i == 0) out[0] = first + third;
}
