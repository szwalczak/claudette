// The general matrix product of gpu.MatMul (D10 of tasks/10b-gpu.md):
// C ← α·op(A)·op(B) + β·C, over two batch indices, every operand read in
// place by its row stride and batch strides. Two kernels compute it:
// matmul_plain, one entry a thread (step 3), the reference, and
// matmul_tiled, a tile a threadgroup in 8×8 matrices (step 4), a template
// whose instance at the package's tile gpu.tile.instance appends.

#include <metal_stdlib>
using namespace metal;

// MatMulParams is gpu.matmulParams, field for field, every one 4 bytes.
struct MatMulParams {
    uint m, n, k;       // op(A) is m×k, op(B) k×n, C m×n
    uint n2;            // the second batch index's count: z = i1·n2 + i2
    uint ta, tb;        // 1 if A, or B, is stored transposed; matmul_tiled reads TA and TB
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

// The tiled kernel's variants, chosen when its pipeline is made, so that no
// branch on them is left in its loops (step 4): A stored transposed, and B;
// and both operands rounded to bf16 as they load (D12 of
// tasks/11-modern.md).
constant uint TA [[function_constant(0)]];
constant uint TB [[function_constant(1)]];
constant uint BF16 [[function_constant(2)]];

// round_bf16 is tensor.RoundBF16 (D11 of tasks/11-modern.md): x rounded to
// the nearest bf16 number, ties to even, as a float whose low 16 bits are 0,
// by integer arithmetic on its bits, (b + 0x7FFF + bit 16 of b) with the low
// half cleared. A NaN keeps its sign and the high half of its payload, made
// quiet. Integer operations touch no subnormal, which the GPU's arithmetic
// would flush.
inline float round_bf16(float x) {
    uint b = as_type<uint>(x);
    if ((b & 0x7FFFFFFFu) > 0x7F800000u) {
        return as_type<float>((b & 0xFFFF0000u) | 0x00400000u);
    }
    return as_type<float>((b + 0x7FFFu + ((b >> 16) & 1u)) & 0xFFFF0000u);
}

// round_all rounds the N registers v to bf16 (round_bf16).
template <uint N>
inline void round_all(thread float *v) {
    for (uint s = 0; s < N; s++) {
        v[s] = round_bf16(v[s]);
    }
}

// cmax is the larger of x and y, as a constant expression: the size of A's
// tile, which also holds the 8×8 matrices of C at the end.
constexpr uint cmax(uint x, uint y) { return x > y ? x : y; }

// fetch reads the R×C block of an operand at src, whose rows lie ld apart,
// into the registers v of thread l of the threadgroup's NT: entries l,
// l + NT, … of the block, so that the threads of a SIMD group read adjacent
// entries of a row. Only rows below rows and columns below cols lie in the
// operand; the rest are 0, and their place in the operand is never read
// (D13).
template <uint R, uint C, uint NT>
inline void fetch(thread float *v, device const float *src, uint ld, uint rows, uint cols, uint l) {
    constexpr uint n = R * C;
    if (rows == R && cols == C) {
        for (uint s = 0; s < (n + NT - 1) / NT; s++) {
            uint e = l + s * NT;
            if (n % NT == 0 || e < n) {
                v[s] = src[e / C * ld + e % C];
            }
        }
    } else {
        for (uint s = 0; s < (n + NT - 1) / NT; s++) {
            uint e = l + s * NT, r = e / C, q = e % C;
            if (n % NT == 0 || e < n) {
                v[s] = r < rows && q < cols ? src[r * ld + q] : 0;
            }
        }
    }
}

// put writes the registers v that fetch read into the tile t, whose rows lie
// C apart: the block, dense. Rows padded by 4 floats, against conflicts in
// the banks of threadgroup memory, made the kernel 3–6% slower (step 4's
// Results).
template <uint R, uint C, uint NT>
inline void put(threadgroup float *t, thread const float *v, uint l) {
    constexpr uint n = R * C;
    for (uint s = 0; s < (n + NT - 1) / NT; s++) {
        uint e = l + s * NT;
        if (n % NT == 0 || e < n) {
            t[e] = v[s];
        }
    }
}

// matmul_tiled computes a BM×BN tile of C a threadgroup: threadgroup
// (x, y, z) of the grid computes rows y·BM … and columns x·BN … of the
// matrices z = i1·n2 + i2. Its WM×WN SIMD groups each compute an
// (BM/WM)×(BN/WN) part of the tile, in 8×8 matrices (simdgroup_matrix), and
// its 32·WM·WN threads share the loads (derivation 4).
//
// For each BK of k in turn, the threads copy A's BM×BK block of op(A) and
// B's BK×BN block of op(B) into threadgroup memory, in the layout in which
// each is stored, so that adjacent threads read adjacent floats whatever the
// transposes. simdgroup_load transposes a block of 8×8 as it reads it, where
// TA or TB says so. After a barrier, each SIMD group multiplies its blocks of
// 8×8 into its accumulators, and a second barrier lets the next copy begin.
// The next blocks are read from the operands into registers before the
// products of these begin, so that their reads wait while the products run.
// With BF16 the registers are rounded to bf16 as they are read: the
// products then read bf(A) and bf(B), and the operands in memory stay as
// they are.
// At the edges of C and of k the blocks are filled with zeros, which add
// nothing to a sum: a tile past m or n is computed and thrown away.
//
// So c_ij sums its k terms by k/BK copies, each 8 at a time in
// simdgroup_multiply_accumulate: on the M3 that is the order of the plain
// kernel, by fused multiply-adds (TestMatMulIsCPU). Then α·s, rounded, and
// β·c_ij added by fma, as in matmul_plain; at β = 0, c_ij is not read. Each
// SIMD group stores its 8×8 matrices one at a time into threadgroup memory,
// from where its threads write the entries that lie in C.
template <uint BM, uint BN, uint BK, uint WM, uint WN>
kernel void matmul_tiled(device const float *a [[buffer(0)]],
                         device const float *b [[buffer(1)]],
                         device float *c [[buffer(2)]],
                         constant MatMulParams &p [[buffer(3)]],
                         uint3 tg [[threadgroup_position_in_grid]],
                         uint l [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint NT = 32 * WM * WN;        // threads
    constexpr uint SM = BM / WM, SN = BN / WN; // a SIMD group's part of the tile
    constexpr uint TM = SM / 8, TN = SN / 8;   // its 8×8 matrices
    static_assert(SM % 8 == 0 && SN % 8 == 0 && BK % 8 == 0, "a tile of whole 8×8 matrices");
    // A's block as stored: BM×BK, or BK×BM if TA, and B's: BK×BN, or BN×BK.
    // A's tile also holds each SIMD group's 8×8 matrix of C at the end.
    threadgroup float at[cmax(BM * BK, 64 * WM * WN)];
    threadgroup float bt[BK * BN];
    float va[(BM * BK + NT - 1) / NT], vb[(BK * BN + NT - 1) / NT]; // a thread's share of the next blocks

    uint i1 = tg.z / p.n2, i2 = tg.z % p.n2;
    uint i0 = tg.y * BM, j0 = tg.x * BN;           // the tile's first row and column of C
    uint mr = min(BM, p.m - i0), nc = min(BN, p.n - j0); // its rows and columns in C
    a += i1 * p.sa1 + i2 * p.sa2 + (TA ? i0 : i0 * p.lda);
    b += i1 * p.sb1 + i2 * p.sb2 + (TB ? j0 * p.ldb : j0);
    c += i1 * p.sc1 + i2 * p.sc2;
    uint sm = sg / WN * SM, sn = sg % WN * SN;     // the SIMD group's part, in the tile

    // fetchAB reads the blocks of op(A) and op(B) at k = q0 into va and vb.
    auto fetchAB = [&](uint q0) {
        uint kc = min(BK, p.k - q0);
        if (TA) {
            fetch<BK, BM, NT>(va, a + q0 * p.lda, p.lda, kc, mr, l);
        } else {
            fetch<BM, BK, NT>(va, a + q0, p.lda, mr, kc, l);
        }
        if (TB) {
            fetch<BN, BK, NT>(vb, b + q0, p.ldb, nc, kc, l);
        } else {
            fetch<BK, BN, NT>(vb, b + q0 * p.ldb, p.ldb, kc, nc, l);
        }
        if (BF16) {
            round_all<(BM * BK + NT - 1) / NT>(va);
            round_all<(BK * BN + NT - 1) / NT>(vb);
        }
    };

    simdgroup_float8x8 acc[TM][TN];
    for (uint i = 0; i < TM; i++) {
        for (uint j = 0; j < TN; j++) {
            acc[i][j] = simdgroup_float8x8(0);
        }
    }
    if (p.k > 0) {
        fetchAB(0);
    }
    for (uint q0 = 0; q0 < p.k; q0 += BK) {
        if (TA) {
            put<BK, BM, NT>(at, va, l);
        } else {
            put<BM, BK, NT>(at, va, l);
        }
        if (TB) {
            put<BN, BK, NT>(bt, vb, l);
        } else {
            put<BK, BN, NT>(bt, vb, l);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (q0 + BK < p.k) {
            fetchAB(q0 + BK);
        }
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 af[TM], bf[TN];
            for (uint i = 0; i < TM; i++) {
                if (TA) {
                    simdgroup_load(af[i], at + kk * BM + sm + 8 * i, BM, ulong2(0), true);
                } else {
                    simdgroup_load(af[i], at + (sm + 8 * i) * BK + kk, BK);
                }
            }
            for (uint j = 0; j < TN; j++) {
                if (TB) {
                    simdgroup_load(bf[j], bt + (sn + 8 * j) * BK + kk, BK, ulong2(0), true);
                } else {
                    simdgroup_load(bf[j], bt + kk * BN + sn + 8 * j, BN);
                }
            }
            for (uint i = 0; i < TM; i++) {
                for (uint j = 0; j < TN; j++) {
                    simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // The last barrier of the loop has passed, so A's tile is free: each SIMD
    // group stores an 8×8 matrix of C at a time in its 64 floats of it, and
    // each of its 32 threads writes those of its two entries that lie in C.
    // MSL makes a SIMD group's writes to threadgroup memory visible to its
    // other threads only past a simdgroup_barrier, so there is one after the
    // store and one before the next. Without them the tests still pass on
    // the M3, whose SIMD group runs in step (step 4's review): they are
    // MSL's rule, kept.
    threadgroup float *s = at + 64 * sg;
    for (uint i = 0; i < TM; i++) {
        for (uint j = 0; j < TN; j++) {
            uint r0 = i0 + sm + 8 * i, c0 = j0 + sn + 8 * j;
            simdgroup_store(acc[i][j], s, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint h = 0; h < 64; h += 32) {
                uint r = r0 + (h + lane) / 8, q = c0 + (h + lane) % 8;
                if (r < p.m && q < p.n) {
                    float x = p.alpha * s[h + lane];
                    device float *e = c + r * p.ldc + q;
                    *e = p.beta == 0 ? x : fma(p.beta, *e, x);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
