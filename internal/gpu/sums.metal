// The sums of gpu.SumColumns and gpu.ScatterAdd (steps 5 and 7 of
// tasks/10b-gpu.md): sums whose order and arithmetic are the CPU's, so that
// their bits are the CPU's (D6, derivation 8).
//
// nn.Linear and nn.LayerNorm sum the columns of a gradient in float64, and
// round the sum once to float32 (db, dβ and dγ). The M3's GPU has no
// float64, so the column sums carry it in the bits of a ulong, and add by
// integers, as IEEE 754 does: round to nearest, ties to even (derivation 10).
// They read and write float32s as their bits, uint, and never in a float
// register: the GPU flushes a subnormal float32 to zero in its arithmetic
// (TestSubnormals), which the CPU does not. The scatter of the embedding's
// gradient adds in float32, as the CPU does.

#include <metal_stdlib>
using namespace metal;

// A float64 in the bits of a ulong: the sign at bit 63, the biased exponent
// in bits 62–52, and the fraction in bits 51–0.
constant ulong F64_SIGN = 1ul << 63;
constant ulong F64_FRAC = (1ul << 52) - 1;
constant ulong F64_NAN = 0x7FF8ul << 48;

// f64_of is the float32 of bits b as a float64, exactly: a float32 has 24
// bits of mantissa and float64 53, and its subnormals are normal in float64.
// Infinities and NaNs keep their class, and a NaN its payload.
inline ulong f64_of(uint b) {
    ulong sign = ulong(b >> 31) << 63;
    uint e = (b >> 23) & 0xFF, f = b & 0x7FFFFF;
    if (e == 0xFF) {
        return sign | (0x7FFul << 52) | (ulong(f) << 29);
    }
    if (e == 0) {
        if (f == 0) {
            return sign;
        }
        // f·2⁻¹⁴⁹: its leading 1 moves to bit 23, and the exponent down as many.
        uint lz = clz(f) - 8;
        return sign | (ulong(897 - lz) << 52) | (ulong((f << lz) & 0x7FFFFF) << 29);
    }
    return sign | (ulong(e + 896) << 52) | (ulong(f) << 29);
}

// f64_mul is the product of the float32s of bits x and y as a float64,
// exactly: two mantissas of 24 bits make 48, and float64 holds 53. Its
// exponent lies in [−298, 255], where float64 is normal. A NaN gives a NaN,
// an infinity times a zero a NaN, and otherwise an infinity or a zero gives
// an infinity or a zero, each with the sign of the product.
inline ulong f64_mul(uint x, uint y) {
    ulong sign = ulong((x ^ y) >> 31) << 63;
    uint ax = x << 1, ay = y << 1; // the magnitudes, shifted
    if (ax > 0xFF000000u || ay > 0xFF000000u) {
        return F64_NAN;
    }
    if (ax == 0xFF000000u || ay == 0xFF000000u) {
        return ax == 0 || ay == 0 ? F64_NAN : sign | (0x7FFul << 52);
    }
    if (ax == 0 || ay == 0) {
        return sign;
    }
    ulong a = f64_of(x), b = f64_of(y);
    ulong ma = ((a & F64_FRAC) | (1ul << 52)) >> 29, mb = ((b & F64_FRAC) | (1ul << 52)) >> 29;
    ulong p = ma * mb; // in [2⁴⁶, 2⁴⁸)
    long e = long((a >> 52) & 0x7FF) + long((b >> 52) & 0x7FF) - 1023;
    ulong frac;
    if (p >> 47) {
        e++;
        frac = (p << 5) & F64_FRAC;
    } else {
        frac = (p << 6) & F64_FRAC;
    }
    return sign | (ulong(e) << 52) | frac;
}

// f64_add is a + b, rounded to nearest, ties to even, as float64's addition
// rounds (derivation 10). The operands are zeros, infinities, NaNs, or
// normal numbers whose sum is normal or zero: sums of float32s and of their
// products, whose magnitudes lie between 2⁻²⁹⁸ and 2³²⁰, inside float64's
// normal range of 2⁻¹⁰²² to 2¹⁰²⁴, so no subnormal and no overflow arises.
//
// The mantissas sit at bits 62–10, with bit 63 for a carry and 10 bits
// below for the rounding. The smaller operand is shifted right to the
// larger's exponent, and the bits it loses are ORed into its lowest bit (a
// sticky bit), which then decides a tie the way the exact value would.
inline ulong f64_add(ulong a, ulong b) {
    ulong ea = (a >> 52) & 0x7FF, eb = (b >> 52) & 0x7FF;
    if (ea == 0x7FF || eb == 0x7FF) {
        if ((a << 1) > (0x7FFul << 53)) {
            return a | (1ul << 51); // a NaN, quieted
        }
        if ((b << 1) > (0x7FFul << 53)) {
            return b | (1ul << 51);
        }
        if (ea == eb && (a ^ b) == F64_SIGN) {
            return F64_NAN; // ∞ − ∞
        }
        return ea == 0x7FF ? a : b;
    }
    if ((b << 1) == 0) {
        return (a << 1) == 0 ? (a & b) : a; // −0 + −0 = −0, and +0 with any other zero
    }
    if ((a << 1) == 0) {
        return b;
    }
    if ((a << 1) < (b << 1)) { // the larger magnitude first
        ulong s = a;
        a = b;
        b = s;
        s = ea;
        ea = eb;
        eb = s;
    }
    ulong ma = ((a & F64_FRAC) | (1ul << 52)) << 10;
    ulong mb = ((b & F64_FRAC) | (1ul << 52)) << 10;
    ulong d = ea - eb;
    if (d >= 64) {
        mb = 1;
    } else if (d > 0) {
        mb = (mb >> d) | ulong((mb & ((1ul << d) - 1)) != 0);
    }
    long e = long(ea);
    ulong m;
    if (((a ^ b) & F64_SIGN) == 0) {
        m = ma + mb;
        if (m >> 63) {
            m = (m >> 1) | (m & 1);
            e++;
        }
    } else {
        m = ma - mb;
        if (m == 0) {
            return 0; // x − x = +0
        }
        uint lz = clz(m) - 1; // the leading 1 back to bit 62
        m <<= lz;
        e -= lz;
    }
    ulong rest = m & 0x3FF;
    m >>= 10;
    if (rest > 0x200 || (rest == 0x200 && (m & 1))) {
        m++;
        if (m >> 53) {
            m >>= 1;
            e++;
        }
    }
    return (a & F64_SIGN) | (ulong(e) << 52) | (m & F64_FRAC);
}

// f64_float is the bits of a rounded to float32, to nearest, ties to even,
// as Go's float32(x) of a float64 rounds: to a subnormal below 2⁻¹²⁶, to 0
// below half the least of those, and to an infinity at 2¹²⁸·(1 − 2⁻²⁵) and
// above. A NaN stays a NaN, quiet, with the top of its payload.
inline uint f64_float(ulong a) {
    uint sign = uint(a >> 63) << 31;
    int e = int((a >> 52) & 0x7FF);
    ulong f = a & F64_FRAC;
    if (e == 0x7FF) {
        return sign | 0x7F800000 | (f != 0 ? 0x400000 | uint(f >> 29) : 0);
    }
    if (e == 0) {
        return sign; // a zero: f64_add makes no subnormal
    }
    int E = e - 896; // float32's biased exponent
    if (E >= 255) {
        return sign | 0x7F800000;
    }
    ulong m = f | (1ul << 52);
    uint s = E > 0 ? 29 : uint(30 - E); // the bits that float32 drops
    if (s >= 64) {
        return sign;
    }
    ulong q = m >> s, rest = m & ((1ul << s) - 1), tie = 1ul << (s - 1);
    if (rest > tie || (rest == tie && (q & 1))) {
        q++;
    }
    // A normal q lies in [2²³, 2²⁴], and 2²⁴ carries into the exponent, up
    // to the infinity at E = 254; a subnormal's is its bits, 2²³ being the
    // least normal.
    return sign | (E > 0 ? (uint(E) << 23) + uint(q) - (1u << 23) : uint(q));
}

// f64_acc is dst + s in float32, as the CPU adds a rounded sum into a
// gradient: dst + float32(s), rounded once. It adds in float64 and rounds
// again, which gives the same float32: float64 has more than 2·24 + 2 bits,
// so its rounding of a sum of two float32s never moves the second
// (derivation 10).
inline uint f64_acc(uint dst, ulong s) {
    return f64_float(f64_add(f64_of(dst), f64_of(f64_float(s))));
}

// SumJob is gpu.sumJob: one column sum of col_sums. X, rows×cols, lies at
// x in its buffer, and Y, of the same shape, at y in its, read only if dot;
// the sums go into the cols float32s at dst in theirs. The job's columns are
// those of the dispatch from first on. Every offset counts float32s.
struct SumJob {
    uint x, y, dst, rows, cols, first, dot;
};

// col_sums adds into dst[j] the sum of column j of X, or of X ⊙ Y if dot, in
// float64, row by row in order from +0, each product exact, rounded once to
// float32: what nn.Linear adds into its bias's gradient, and nn.LayerNorm
// into dβ and dγ. One thread a column of all the jobs' columns, which find
// their job among the n in order of their first column: so the few columns
// of each sum, d to 4d, fill the GPU together (step 5's Results). An exact
// product makes a fused multiply-add and a plain one the same, so the CPU's
// bits do not depend on whether Go fuses them. The float32s are read and
// written as their bits.
kernel void col_sums(device const uint *xs [[buffer(0)]],
                     device const uint *ys [[buffer(1)]],
                     device uint *dsts [[buffer(2)]],
                     constant uint &n [[buffer(3)]],
                     constant SumJob *jobs [[buffer(4)]],
                     uint c [[thread_position_in_grid]]) {
    uint k = 0;
    while (k + 1 < n && jobs[k + 1].first <= c) {
        k++;
    }
    SumJob job = jobs[k];
    uint j = c - job.first;
    if (j >= job.cols) {
        return; // past the last job's columns
    }
    device const uint *x = xs + job.x, *y = ys + job.y;
    ulong s = 0;
    if (job.dot) {
        for (uint r = 0; r < job.rows; r++) {
            uint i = r * job.cols + j;
            s = f64_add(s, f64_mul(x[i], y[i]));
        }
    } else {
        for (uint r = 0; r < job.rows; r++) {
            s = f64_add(s, f64_of(x[r * job.cols + j]));
        }
    }
    device uint *d = dsts + job.dst + j;
    *d = f64_acc(*d, s);
}

// ScatterParams is gpu.scatterParams: n rows of d.
struct ScatterParams {
    uint n, d;
};

// scatter_add adds the rows of src into the rows of dst that order names
// (D12, derivation 8). order holds n rows of src sorted stably by their keys,
// then the n keys in that order. Thread (k, j) of the grid, k·d + j, works
// only if k starts a run of equal keys v: it adds column j of the run's rows
// into dst[v][j], in order, in float32, from the value already there. Those
// are the CPU's additions in the CPU's order, so the bits are the CPU's.
kernel void scatter_add(device const float *src [[buffer(0)]],
                        device const uint *order [[buffer(1)]],
                        device float *dst [[buffer(2)]],
                        constant ScatterParams &p [[buffer(3)]],
                        uint i [[thread_position_in_grid]]) {
    if (i >= p.n * p.d) {
        return;
    }
    uint k = i / p.d, j = i % p.d;
    device const uint *keys = order + p.n;
    uint v = keys[k];
    if (k > 0 && keys[k - 1] == v) {
        return;
    }
    float s = dst[v * p.d + j];
    for (; k < p.n && keys[k] == v; k++) {
        s += src[order[k] * p.d + j];
    }
    dst[v * p.d + j] = s;
}
