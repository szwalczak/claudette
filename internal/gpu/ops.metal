// The kernels of gpu's entry-by-entry ops (step 5 of tasks/10b-gpu.md): the
// residual add, the bias, GELU forward and backward, the embedding, and the
// gather of chosen rows. One thread an entry of the output, in threadgroups
// of 256; a thread past the last entry returns at once (D13). Every operand
// is dense, so an entry's index is the same in each operand of its shape.
// The GPU flushes a subnormal float32 to zero in its arithmetic
// (TestSubnormals), so the additions here give the CPU's bits only where no
// subnormal arises.

#include <metal_stdlib>
using namespace metal;

// add: z = x + y, n entries. z may be x or y itself: each thread reads its
// entries before it writes.
kernel void add(device const float *x [[buffer(0)]],
                device const float *y [[buffer(1)]],
                device float *z [[buffer(2)]],
                constant uint &n [[buffer(3)]],
                uint i [[thread_position_in_grid]]) {
    if (i < n) {
        z[i] = x[i] + y[i];
    }
}

// BiasParams is gpu.biasParams: y is rows×cols, n = rows·cols entries.
struct BiasParams {
    uint n, cols;
};

// add_bias: y[r][c] += b[c].
kernel void add_bias(device float *y [[buffer(0)]],
                     device const float *b [[buffer(1)]],
                     constant BiasParams &p [[buffer(2)]],
                     uint i [[thread_position_in_grid]]) {
    if (i < p.n) {
        y[i] += b[i % p.cols];
    }
}

// GELU's constants s = √(2/π) and k = 0.044715, and 3k, each rounded to
// float32 once.
constant float GELU_S = 0.7978845608028654f;
constant float GELU_K = 0.044715f;
constant float GELU_3K = 0.134145f;

// gelu_u is u = s·(x + k·x³), GELU's argument of tanh, by the operations
// that derivation 10's bound follows: x² and x³ by products, fma(k, x³, x),
// then times s.
inline float gelu_u(float x) {
    return GELU_S * fma(GELU_K, x * x * x, x);
}

// gelu: y = ½·x·(1 + tanh(u)), GELU's tanh form, n entries: (½·x)·(1 + t),
// in that order. y may be x itself.
kernel void gelu(device const float *x [[buffer(0)]],
                 device float *y [[buffer(1)]],
                 constant uint &n [[buffer(2)]],
                 uint i [[thread_position_in_grid]]) {
    if (i < n) {
        float v = x[i];
        y[i] = 0.5f * v * (1.0f + tanh(gelu_u(v)));
    }
}

// gelu_backward: dx = dy·g′(x), n entries, with
//
//   g′(x) = ½·(1 + t) + ½·x·(1 − t)·(1 + t)·s·(1 + 3k·x²),   t = tanh(u)
//
// where (1 − t)·(1 + t) is 1 − t², whose factors keep their bits near
// t = ±1. dx may be dy or x itself.
kernel void gelu_backward(device const float *dy [[buffer(0)]],
                          device const float *x [[buffer(1)]],
                          device float *dx [[buffer(2)]],
                          constant uint &n [[buffer(3)]],
                          uint i [[thread_position_in_grid]]) {
    if (i < n) {
        float v = x[i], t = tanh(gelu_u(v));
        float a = 0.5f * (1.0f + t);
        float b = 0.5f * v * ((1.0f - t) * (1.0f + t)) * GELU_S * fma(GELU_3K, v * v, 1.0f);
        dx[i] = dy[i] * (a + b);
    }
}

// EmbedParams is gpu.embedParams: n rows of d, in windows of t.
struct EmbedParams {
    uint n, d, t;
};

// embed: e[r][j] = c[ids[r]][j] + p[r mod t][j], the token's row and its
// position's, n rows of d.
kernel void embed(device const uint *ids [[buffer(0)]],
                  device const float *c [[buffer(1)]],
                  device const float *pos [[buffer(2)]],
                  device float *e [[buffer(3)]],
                  constant EmbedParams &p [[buffer(4)]],
                  uint i [[thread_position_in_grid]]) {
    if (i < p.n * p.d) {
        uint r = i / p.d, j = i % p.d;
        e[i] = c[ids[r] * p.d + j] + pos[r % p.t * p.d + j];
    }
}

// GatherParams is gpu.gatherParams: n rows of d.
struct GatherParams {
    uint n, d;
};

// gather: dst[k][j] = src[rows[k]][j], n rows of d, copied as their bits,
// so that no float register can flush a subnormal.
kernel void gather(device const uint *src [[buffer(0)]],
                   device const uint *rows [[buffer(1)]],
                   device uint *dst [[buffer(2)]],
                   constant GatherParams &p [[buffer(3)]],
                   uint i [[thread_position_in_grid]]) {
    if (i < p.n * p.d) {
        dst[i] = src[rows[i / p.d] * p.d + i % p.d];
    }
}
