// The kernels of gpu's row ops (step 5 of tasks/10b-gpu.md): LayerNorm, the
// masked softmax of attention (D11), and the cross-entropy, each forward and
// backward; and RMSNorm (step 7 of tasks/11-modern.md). One SIMD group a
// row, and as many rows a threadgroup as it has SIMD groups
// (gpu.rowsPerGroup): lane l of the 32 takes the entries l, l + 32, … of its
// row in order, and simd_sum and simd_max, fixed operations of the hardware,
// join the lanes (derivation 5).
// So a row's bits depend on that row alone, and on its length, never on the
// other rows or their count (D6). A SIMD group past the last row returns
// whole; the kernels have no threadgroup barrier that it would miss, and
// cross_entropy's simdgroup_barrier is its own SIMD group's.

#include <metal_stdlib>
using namespace metal;

// NormParams is gpu.normParams: n rows of d, and ε.
struct NormParams {
    uint n, d;
    float eps;
};

// layernorm normalizes each row x of x (n×d), as nn.LayerNorm does in float64
// (derivation 10 bounds the difference):
//
//   μ = Σ_j x_j / d,   σ² = Σ_j (x_j − μ)² / d,   r = rsqrt(σ² + ε)
//   x̂_j = (x_j − μ)·r,   y_j = fma(γ_j, x̂_j, β_j)
//
// It writes y, x̂ (n×d each) and r (n), which layernorm_backward reads.
kernel void layernorm(device const float *x [[buffer(0)]],
                      device const float *gamma [[buffer(1)]],
                      device const float *beta [[buffer(2)]],
                      device float *y [[buffer(3)]],
                      device float *xhat [[buffer(4)]],
                      device float *r [[buffer(5)]],
                      constant NormParams &p [[buffer(6)]],
                      uint g [[threadgroup_position_in_grid]],
                      uint sgs [[simdgroups_per_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    uint row = g * sgs + sg;
    if (row >= p.n) {
        return;
    }
    uint o = row * p.d;
    float s = 0;
    for (uint j = lane; j < p.d; j += 32) {
        s += x[o + j];
    }
    float mu = simd_sum(s) / float(p.d);
    float v = 0;
    for (uint j = lane; j < p.d; j += 32) {
        float dv = x[o + j] - mu;
        v = fma(dv, dv, v);
    }
    float rs = rsqrt(simd_sum(v) / float(p.d) + p.eps);
    for (uint j = lane; j < p.d; j += 32) {
        float h = (x[o + j] - mu) * rs;
        xhat[o + j] = h;
        y[o + j] = fma(gamma[j], h, beta[j]);
    }
    if (lane == 0) {
        r[row] = rs;
    }
}

// layernorm_backward writes dx (n×d) for dy, from the x̂ and r of layernorm
// and γ, as nn.LayerNorm.Backward does in float64 (derivation 10):
//
//   dx̂_j = dy_j·γ_j,   a = Σ_j dx̂_j / d,   b = Σ_j dx̂_j·x̂_j / d
//   dx_j = r·fma(−x̂_j, b, dx̂_j − a)
//
// dγ and dβ are col_dots and col_sums, by columns.
kernel void layernorm_backward(device const float *dy [[buffer(0)]],
                               device const float *xhat [[buffer(1)]],
                               device const float *r [[buffer(2)]],
                               device const float *gamma [[buffer(3)]],
                               device float *dx [[buffer(4)]],
                               constant NormParams &p [[buffer(5)]],
                               uint g [[threadgroup_position_in_grid]],
                               uint sgs [[simdgroups_per_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    uint row = g * sgs + sg;
    if (row >= p.n) {
        return;
    }
    uint o = row * p.d;
    float a = 0, b = 0;
    for (uint j = lane; j < p.d; j += 32) {
        float h = dy[o + j] * gamma[j];
        a += h;
        b = fma(h, xhat[o + j], b);
    }
    a = simd_sum(a) / float(p.d);
    b = simd_sum(b) / float(p.d);
    float rs = r[row];
    for (uint j = lane; j < p.d; j += 32) {
        float h = dy[o + j] * gamma[j];
        dx[o + j] = rs * fma(-xhat[o + j], b, h - a);
    }
}

// rmsnorm scales each row x of x (n×d) to a unit root mean square, as
// nn.RMSNorm does in float64 (derivation 10 of tasks/11-modern.md bounds the
// difference): layernorm without the mean and without β,
//
//   ms = Σ_j x_j² / d,   r = rsqrt(ms + ε),   x̂_j = x_j·r,   y_j = γ_j·x̂_j
//
// with Σ x_j² by fused multiply-adds. It writes y, x̂ (n×d each) and r (n),
// which rmsnorm_backward reads.
kernel void rmsnorm(device const float *x [[buffer(0)]],
                    device const float *gamma [[buffer(1)]],
                    device float *y [[buffer(2)]],
                    device float *xhat [[buffer(3)]],
                    device float *r [[buffer(4)]],
                    constant NormParams &p [[buffer(5)]],
                    uint g [[threadgroup_position_in_grid]],
                    uint sgs [[simdgroups_per_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    uint row = g * sgs + sg;
    if (row >= p.n) {
        return;
    }
    uint o = row * p.d;
    float s = 0;
    for (uint j = lane; j < p.d; j += 32) {
        float v = x[o + j];
        s = fma(v, v, s);
    }
    float rs = rsqrt(simd_sum(s) / float(p.d) + p.eps);
    for (uint j = lane; j < p.d; j += 32) {
        float h = x[o + j] * rs;
        xhat[o + j] = h;
        y[o + j] = gamma[j] * h;
    }
    if (lane == 0) {
        r[row] = rs;
    }
}

// rmsnorm_backward writes dx (n×d) for dy, from the x̂ and r of rmsnorm and
// γ, as nn.RMSNorm.Backward does in float64 (derivation 10 of
// tasks/11-modern.md): layernorm_backward without the mean of dx̂,
//
//   dx̂_j = dy_j·γ_j,   b = Σ_j dx̂_j·x̂_j / d,   dx_j = r·fma(−x̂_j, b, dx̂_j)
//
// dγ is col_dots, by columns.
kernel void rmsnorm_backward(device const float *dy [[buffer(0)]],
                             device const float *xhat [[buffer(1)]],
                             device const float *r [[buffer(2)]],
                             device const float *gamma [[buffer(3)]],
                             device float *dx [[buffer(4)]],
                             constant NormParams &p [[buffer(5)]],
                             uint g [[threadgroup_position_in_grid]],
                             uint sgs [[simdgroups_per_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    uint row = g * sgs + sg;
    if (row >= p.n) {
        return;
    }
    uint o = row * p.d;
    float b = 0;
    for (uint j = lane; j < p.d; j += 32) {
        b = fma(dy[o + j] * gamma[j], xhat[o + j], b);
    }
    b = simd_sum(b) / float(p.d);
    float rs = r[row];
    for (uint j = lane; j < p.d; j += 32) {
        dx[o + j] = rs * fma(-xhat[o + j], b, dy[o + j] * gamma[j]);
    }
}

// SoftmaxParams is gpu.softmaxParams: n rows of t, row k at the position
// i = k mod t of its window.
struct SoftmaxParams {
    uint n, t;
};

// softmax turns each row of scores s (n×t) into its weights, in place (D11):
// row k, at the position i = k mod t, becomes
//
//   m = max_{j≤i} s_j,   e_j = exp(s_j − m),   z = Σ_{j≤i} e_j
//   p_j = e_j / z for j ≤ i,   p_j = +0 after it
//
// Entries after i are never read, so a row's weights keep their bits
// whatever the scores after it hold, as derivation 5 needs for causality, and
// whatever the window's t. e_j is kept in the row between the passes.
kernel void softmax(device float *s [[buffer(0)]],
                    constant SoftmaxParams &p [[buffer(1)]],
                    uint g [[threadgroup_position_in_grid]],
                    uint sgs [[simdgroups_per_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    uint row = g * sgs + sg;
    if (row >= p.n) {
        return;
    }
    device float *sr = s + row * p.t;
    uint i = row % p.t;
    float m = -INFINITY;
    for (uint j = lane; j <= i; j += 32) {
        m = max(m, sr[j]);
    }
    m = simd_max(m);
    float z = 0;
    for (uint j = lane; j <= i; j += 32) {
        float e = exp(sr[j] - m);
        sr[j] = e;
        z += e;
    }
    z = simd_sum(z);
    for (uint j = lane; j < p.t; j += 32) {
        sr[j] = j <= i ? sr[j] / z : 0;
    }
}

// softmax_backward turns dA, the gradient of the weights p (n×t each), into
// dS in its place, as nn.Attention's causal softmax does in float64
// (derivation 10). Row k, at i = k mod t:
//
//   m = Σ_{j≤i} p_j·dA_j,   dS_j = p_j·(dA_j − m) for j ≤ i,   dS_j = +0 after it
//
// Entries of dA after i are never read.
kernel void softmax_backward(device float *da [[buffer(0)]],
                             device const float *pw [[buffer(1)]],
                             constant SoftmaxParams &p [[buffer(2)]],
                             uint g [[threadgroup_position_in_grid]],
                             uint sgs [[simdgroups_per_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    uint row = g * sgs + sg;
    if (row >= p.n) {
        return;
    }
    device float *dr = da + row * p.t;
    device const float *pr = pw + row * p.t;
    uint i = row % p.t;
    float m = 0;
    for (uint j = lane; j <= i; j += 32) {
        m = fma(pr[j], dr[j], m);
    }
    m = simd_sum(m);
    for (uint j = lane; j < p.t; j += 32) {
        dr[j] = j <= i ? pr[j] * (dr[j] - m) : 0;
    }
}

// EntropyParams is gpu.entropyParams: n rows of v logits, and whether to
// write the gradient.
struct EntropyParams {
    uint n, v, grad;
};

// cross_entropy computes each row's loss from its logits z (n×v) and its
// target y, as nn.SoftmaxCrossEntropy does in float64 (derivation 10):
//
//   m = max_j z_j,   σ = Σ_j exp(z_j − m),   ℓ = (m − z_y) + log(σ)
//
// and, if grad, the gradient of Σ_k c_k·ℓ_k with the row's coefficient c,
//
//   dz_j = c·(exp(z_j − m)/σ − [j = y])
//
// into dz, which may be z itself: each lane writes only the entries it
// reads, and z_y, which every lane reads, is read before a barrier that the
// writes follow.
kernel void cross_entropy(device const float *z [[buffer(0)]],
                          device const uint *y [[buffer(1)]],
                          device const float *coef [[buffer(2)]],
                          device float *loss [[buffer(3)]],
                          device float *dz [[buffer(4)]],
                          constant EntropyParams &p [[buffer(5)]],
                          uint g [[threadgroup_position_in_grid]],
                          uint sgs [[simdgroups_per_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    uint row = g * sgs + sg;
    if (row >= p.n) {
        return;
    }
    device const float *zr = z + row * p.v;
    uint target = y[row];
    float zt = zr[target];
    float m = -INFINITY;
    for (uint j = lane; j < p.v; j += 32) {
        m = max(m, zr[j]);
    }
    m = simd_max(m);
    float s = 0;
    for (uint j = lane; j < p.v; j += 32) {
        s += exp(zr[j] - m);
    }
    s = simd_sum(s);
    if (lane == 0) {
        loss[row] = (m - zt) + log(s);
    }
    simdgroup_barrier(mem_flags::mem_device);
    if (p.grad) {
        device float *dr = dz + row * p.v;
        float c = coef[row];
        for (uint j = lane; j < p.v; j += 32) {
            float q = exp(zr[j] - m) / s;
            dr[j] = c * (j == target ? q - 1 : q);
        }
    }
}
