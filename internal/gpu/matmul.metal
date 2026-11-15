// The general matrix product of gpu.MatMul (D10 of tasks/10b-gpu.md):
// C ← α·op(A)·op(B) + β·C, over two batch indices, every operand read in
// place by its row stride and batch strides.

#include <metal_stdlib>
using namespace metal;

// MatMulParams is gpu.matmulParams, field for field, every one 4 bytes.
struct MatMulParams {
    uint m, n, k;       // op(A) is m×k, op(B) k×n, C m×n
    uint n2;            // the second batch index's count: z = i1·n2 + i2
    uint ta, tb;        // 1 if A, or B, is stored transposed
    uint lda, ldb, ldc; // the row strides, as stored
    uint sa1, sa2, sb1, sb2, sc1, sc2; // the batch strides
    float alpha, beta;
};

// matmul_plain computes one entry of C a thread: thread (j, i, z) of the
// grid computes c_ij of the matrices z = i1·n2 + i2. The grid covers whole
// threadgroups, so a thread past m or n returns at once (D13).
//
// It sums p = 0 … k−1 in order, from 0, by fma, which MSL rounds once. Then
// α·s, rounded, and β·c_ij added by fma; at β = 0, c_ij is not read. Every
// index counts from the operand's first entry, where its buffer is bound,
// and is below 2³²: gpu.MatMul checks that no operand spans more.
kernel void matmul_plain(device const float *a [[buffer(0)]],
                         device const float *b [[buffer(1)]],
                         device float *c [[buffer(2)]],
                         constant MatMulParams &p [[buffer(3)]],
                         uint3 g [[thread_position_in_grid]]) {
    uint j = g.x, i = g.y;
    if (i >= p.m || j >= p.n) {
        return;
    }
    uint i1 = g.z / p.n2, i2 = g.z % p.n2;
    // op(A)_iq is a[i·ai + q·aq], and op(B)_qj is b[q·bq + j·bj].
    uint ai = p.ta ? 1 : p.lda, aq = p.ta ? p.lda : 1;
    uint bq = p.tb ? 1 : p.ldb, bj = p.tb ? p.ldb : 1;
    a += i1 * p.sa1 + i2 * p.sa2 + i * ai;
    b += i1 * p.sb1 + i2 * p.sb2 + j * bj;
    c += i1 * p.sc1 + i2 * p.sc2 + i * p.ldc + j;
    float s = 0;
    for (uint q = 0; q < p.k; q++) {
        s = fma(a[q * aq], b[q * bq], s);
    }
    float r = p.alpha * s;
    *c = p.beta == 0 ? r : fma(p.beta, *c, r);
}
