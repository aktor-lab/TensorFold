// FITQ producer (SPEC 7.1, 9.2-9.3): signs, Hadamard blocks of rot_in, absmax over the whole row, int8 and its sum.
#pragma once
#include "fitq_common.cuh"

// Values past D are zero blocks of their own (rot_in divides D and 32 E): zero int8 columns up to ldq, sums unchanged

namespace tf_fitq {

FQ_DEV float warp_max(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
FQ_DEV int warp_isum(int v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Barrier of the nt producer threads (named barrier 1, whole warps): a kernel's other threads never wait on it.
FQ_DEV void rbar(int nt) { asm volatile("bar.sync 1, %0;" ::"r"(nt) : "memory"); }

template <int E, int BS> __host__ __device__ constexpr bool rot_tx() { return BS == 32 * E && E >= 64; }
// A block of 32 E E values on 32 E threads (E 8: 2048 on 256): fwht_hi runs its stages past 32 E in one exchange.
template <int E, int BS> __host__ __device__ constexpr bool rot_hx() { return BS == 32 * E * E && E < 64; }
// threads and dynamic shared bytes of a producer instance at D values
__host__ __device__ constexpr int rot_threads(int D, int E) { return (D + 32 * E - 1) / (32 * E) * 32; }
__host__ __device__ constexpr int rot_smem(int D, int BS, int E) {
    return BS == 32 * E && E >= 64 ? (D / BS) * 32 * (E + 4) * 4 : (32 * E < BS ? rot_threads(D, E) * E * 4 : 0);
}

// Stages h < E in-thread, < 32 E by SHFL, wider by shared memory or a warp transpose: same a +- b in every path.
template <int E, int BS> FQ_DEV void fwht_cta(float (&x)[E], int tid, int nt, int lane, float* sm) {
    if constexpr (rot_tx<E, BS>()) {
        constexpr int LE = __builtin_ctz(E), C = LE - 5, NB = 1 << C, ROW = E + 4;
#pragma unroll
        for (int h = 1; h < E; h <<= 1)
#pragma unroll
            for (int j = 0; j < E; ++j)
                if (!(j & h)) { const float a = x[j], b = x[j + h]; x[j] = fadd(a, b); x[j + h] = fsub(a, b); }
        float* ws = sm + (tid >> 5) * 32 * ROW;
#pragma unroll
        for (int j = 0; j < E; j += 4) *reinterpret_cast<float4*>(&ws[lane * ROW + j]) = make_float4(x[j], x[j + 1], x[j + 2], x[j + 3]);
        __syncwarp();
#pragma unroll
        for (int r = 0; r < 32; ++r) {
            if constexpr (NB == 4) {
                const float4 f = *reinterpret_cast<const float4*>(&ws[r * ROW + lane * 4]);
                x[4 * r] = f.x; x[4 * r + 1] = f.y; x[4 * r + 2] = f.z; x[4 * r + 3] = f.w;
            } else {
                static_assert(NB == 2, "rot_tx: E = 64 or 128");
                const float2 f = *reinterpret_cast<const float2*>(&ws[r * ROW + lane * 2]);
                x[2 * r] = f.x; x[2 * r + 1] = f.y;
            }
        }
#pragma unroll
        for (int h = E; h < BS; h <<= 1) {   // element distance h = in-thread distance h >> 5
            const int hk = h >> 5;
#pragma unroll
            for (int k = 0; k < E; ++k)
                if (!(k & hk)) { const float a = x[k], b = x[k + hk]; x[k] = fadd(a, b); x[k + hk] = fsub(a, b); }
        }
        return;
    }
    if constexpr (BS == 128 * E) {
#pragma unroll
        for (int h = 1; h < E; h <<= 1)
#pragma unroll
            for (int j = 0; j < E; ++j)
                if (!(j & h)) { const float a = x[j], b = x[j + h]; x[j] = fadd(a, b); x[j + h] = fsub(a, b); }
#pragma unroll
        for (int dl = 1; dl < 32; dl <<= 1) {
            const uint32_t up = (lane & dl) ? 1u : 0u;
#pragma unroll
            for (int j = 0; j < E; ++j) { const float y = __shfl_xor_sync(0xffffffffu, x[j], dl); x[j] = fadd(y, fneg_if(x[j], up)); }
        }
        // Bank-conflict-free 1-barrier 4-warp exchange (exact h=32*E then h=64*E IEEE RNE order, 0 extra SMEM).
        const int b = tid >> 7, bt = tid & 127, lw = bt >> 5;
        float* bsm = sm + b * BS;
#pragma unroll
        for (int j = 0; j < E; ++j) bsm[j * 128 + bt] = x[j];
        rbar(nt);
#pragma unroll
        for (int j = 0; j < E; ++j) {
            const float v0 = bsm[j * 128 + lane];
            const float v1 = bsm[j * 128 + lane + 32];
            const float v2 = bsm[j * 128 + lane + 64];
            const float v3 = bsm[j * 128 + lane + 96];
            const float a = (lw & 1) ? fsub(v0, v1) : fadd(v0, v1);
            const float c = (lw & 1) ? fsub(v2, v3) : fadd(v2, v3);
            x[j] = (lw & 2) ? fsub(a, c) : fadd(a, c);
        }
        return;
    }
#pragma unroll
    for (int h = 1; h < BS; h <<= 1) {
        if (h < E) {
#pragma unroll
            for (int j = 0; j < E; ++j)
                if (!(j & h)) { const float a = x[j], b = x[j + h]; x[j] = fadd(a, b); x[j + h] = fsub(a, b); }
        } else if (h < 32 * E) {
            const int dl = h / E;
            const uint32_t up = (lane & dl) ? 1u : 0u;
#pragma unroll
            for (int j = 0; j < E; ++j) { const float y = __shfl_xor_sync(0xffffffffu, x[j], dl); x[j] = fadd(y, fneg_if(x[j], up)); }
        } else {
            const int dt = h / E;
            rbar(nt);
#pragma unroll
            for (int j = 0; j < E; ++j) sm[tid * E + j] = x[j];
            rbar(nt);
            const bool upper = (tid & dt) != 0;
#pragma unroll
            for (int j = 0; j < E; ++j) { const float y = sm[(tid ^ dt) * E + j]; x[j] = upper ? fsub(y, x[j]) : fadd(x[j], y); }
        }
    }
}

// Stages 32 E .. BS / 2 of a block of BS = 32 E E values on its 32 E threads (thread t of the block holds values E t
template <int E>
FQ_DEV void fwht_hi(float (&x)[E], int t, int nt, float* bsm) {
    constexpr int W = 32 * E;
#pragma unroll
    for (int j = 0; j < E; j += 4) *reinterpret_cast<float4*>(&bsm[t * E + j]) = make_float4(x[j], x[j + 1], x[j + 2], x[j + 3]);
    rbar(nt);
#pragma unroll
    for (int k = 0; k < E; ++k) x[k] = bsm[k * W + t];
#pragma unroll
    for (int h = 1; h < E; h <<= 1)
#pragma unroll
        for (int k = 0; k < E; ++k)
            if (!(k & h)) { const float a = x[k], b = x[k + h]; x[k] = fadd(a, b); x[k + h] = fsub(a, b); }
}

// Row `row` of in[ldi] (signs isign + sidx[row] sstride) by threads tid < nt (named barrier 1) -> xq, xamax, xsum.
template <int E, int BS>
FQ_DEV void rot_row(size_t row, int tid, int nt, const uint16_t* in, int ldi, int D, const uint32_t* __restrict__ isign,
                    const int* __restrict__ sidx, int sstride, int8_t* __restrict__ xq, int ldq, float* __restrict__ xamax,
                    int* __restrict__ xsum) {
    static_assert(E >= 8 && E % 8 == 0, "rotation geometry");
    constexpr bool TX = rot_tx<E, BS>();
    // HX: thread t of block b ends holding the block's values 32 E k + t (fwht_hi); D is whole blocks, nt * E = D
    constexpr bool HX = rot_hx<E, BS>();
    __shared__ float r_mx[32];
    __shared__ int r_sum[32];
    extern __shared__ float4 rot_sm4[];
    float* sm = reinterpret_cast<float*>(rot_sm4);
    const int lane = tid & 31, w = tid >> 5, NW = nt >> 5;
    const int base = tid * E;
    float x[E];
    // `in` is not __restrict__: a fused kernel wrote it earlier in the same launch (never the read-only cache path)
    {
        const uint4* src = reinterpret_cast<const uint4*>(in + row * ldi + base);
#pragma unroll
        for (int k = 0; k < E / 8; ++k) {
            const uint4 u = base + 8 * k < D ? src[k] : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t ww[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) { x[8 * k + 2 * i] = bf2f_bits(uint16_t(ww[i])); x[8 * k + 2 * i + 1] = bf2f_bits(uint16_t(ww[i] >> 16)); }
        }
    }
    if (isign) {
        const uint32_t* sg = isign + (sidx ? size_t(sidx[row]) * sstride : 0);
#pragma unroll
        for (int j = 0; j < E; ++j)
            if (base + j < D) x[j] = fneg_if(x[j], (sg[(base + j) >> 5] >> ((base + j) & 31)) & 1u);
    }
    if constexpr (HX) {
        fwht_cta<E, 32 * E>(x, tid, nt, lane, sm);
        fwht_hi<E>(x, tid % (32 * E), nt, sm + tid / (32 * E) * BS);
    } else {
        fwht_cta<E, BS>(x, tid, nt, lane, sm);
    }
    float m = 0.f;
#pragma unroll
    for (int j = 0; j < E; ++j) { const float a = fabsf(x[j]); m = fmaxf(m, a == a ? a : __int_as_float(0x7F800000)); }
    m = warp_max(m);
    if (lane == 0) r_mx[w] = m;
    rbar(nt);
    float amax = r_mx[0];
    for (int i = 1; i < NW; ++i) amax = fmaxf(amax, r_mx[i]);
    // a row holding a non-finite value (amax +inf) gives int8 zeros, sum 0 and amax NaN: all its outputs are NaN
    const bool bad = amax == __int_as_float(0x7F800000);
    if (bad) {
#pragma unroll
        for (int j = 0; j < E; ++j) x[j] = 0.f;
    }
    const float s = amax > 0.f && !bad ? fdiv(127.f, amax) : 0.f;
    int sum = 0;
    if constexpr (TX) {
        constexpr int LE = __builtin_ctz(E), NB = E / 32;
        int8_t* dst = xq + row * ldq + w * BS + lane * NB;
#pragma unroll
        for (int r = 0; r < 32; ++r) {
            uint32_t q[NB];
#pragma unroll
            for (int i = 0; i < NB; ++i) { q[i] = f2u(fadd(fmul(x[NB * r + i], s), 12582912.f)); sum += int(int8_t(q[i] & 255u)); }
            if constexpr (NB == 4)
                *reinterpret_cast<uint32_t*>(dst + (r << LE)) = __byte_perm(__byte_perm(q[0], q[1], 0x0040), __byte_perm(q[2], q[3], 0x0040), 0x5410);
            else
                *reinterpret_cast<uint16_t*>(dst + (r << LE)) = uint16_t(__byte_perm(q[0], q[1], 0x0040));
        }
    } else if constexpr (HX) {
        int8_t* dst = xq + row * ldq + tid / (32 * E) * BS + tid % (32 * E);
#pragma unroll
        for (int k = 0; k < E; ++k) {
            const uint32_t q = f2u(fadd(fmul(x[k], s), 12582912.f));
            sum += int(int8_t(q & 255u));
            dst[k * 32 * E] = int8_t(q & 255u);
        }
    } else {
        uint32_t* dst = reinterpret_cast<uint32_t*>(xq + row * ldq + base);
#pragma unroll
        for (int k = 0; k < E / 4; ++k) {
            uint32_t r[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) { r[i] = f2u(fadd(fmul(x[4 * k + i], s), 12582912.f)); sum += int(int8_t(r[i] & 255u)); }
            if (base + 4 * k < ldq) dst[k] = __byte_perm(__byte_perm(r[0], r[1], 0x0040), __byte_perm(r[2], r[3], 0x0040), 0x5410);
        }
    }
    sum = warp_isum(sum);
    if (lane == 0) r_sum[w] = sum;
    rbar(nt);
    if (tid == 0) {
        int tot = 0;
        for (int i = 0; i < NW; ++i) tot += r_sum[i];
        xamax[row] = bad ? __int_as_float(0x7FFFFFFF) : amax;
        xsum[row] = tot;
    }
}

// Split-input 4096-element producer (E = 32, BS = 4096, nt = 128): reads bf16 cols [0..2048) from
// in_lo[row * ld_lo] and cols [2048..4096) from in_hi[row * ld_hi] with zero D2D concat, applying
// exact per-slot `isign` and bit-identical fwht_cta<32, 4096> + absmax + int8 quant + sum as rot_row<32, 4096>.
FQ_DEV void rot_row_pair_4096_32(size_t row, int tid, const uint16_t* in_lo, int ld_lo, const uint16_t* in_hi, int ld_hi,
                                 const uint32_t* __restrict__ isign, int8_t* __restrict__ xq, int ldq,
                                 float* __restrict__ xamax, int* __restrict__ xsum) {
    constexpr int E = 32, BS = 4096, HALF_D = 2048, NT = 128, NW = 4;
    __shared__ float r_mx[32];
    __shared__ int r_sum[32];
    extern __shared__ float4 rot_sm4[];
    float* sm = reinterpret_cast<float*>(rot_sm4);
    const int lane = tid & 31, w = tid >> 5;
    const int base = tid * E;
    float x[E];
    // Warps 0..1 (tid 0..63, base 0..2016) read in_lo; warps 2..3 (tid 64..127, base 2048..4064) read in_hi.
    {
        const uint4* src = (base < HALF_D)
            ? reinterpret_cast<const uint4*>(in_lo + row * ld_lo + base)
            : reinterpret_cast<const uint4*>(in_hi + row * ld_hi + (base - HALF_D));
#pragma unroll
        for (int k = 0; k < E / 8; ++k) {
            const uint4 u = src[k];
            const uint32_t ww[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                x[8 * k + 2 * i] = bf2f_bits(uint16_t(ww[i]));
                x[8 * k + 2 * i + 1] = bf2f_bits(uint16_t(ww[i] >> 16));
            }
        }
    }
    if (isign) {
        // base = tid * 32 -> (base + j) >> 5 == tid, (base + j) & 31 == j for all j in 0..31.
        const uint32_t sw = isign[tid];
#pragma unroll
        for (int j = 0; j < E; ++j) x[j] = fneg_if(x[j], (sw >> j) & 1u);
    }
    fwht_cta<E, BS>(x, tid, NT, lane, sm);
    float m = 0.f;
#pragma unroll
    for (int j = 0; j < E; ++j) { const float a = fabsf(x[j]); m = fmaxf(m, a == a ? a : __int_as_float(0x7F800000)); }
    m = warp_max(m);
    if (lane == 0) r_mx[w] = m;
    rbar(NT);
    float amax = r_mx[0];
    for (int i = 1; i < NW; ++i) amax = fmaxf(amax, r_mx[i]);
    const bool bad = amax == __int_as_float(0x7F800000);
    if (bad) {
#pragma unroll
        for (int j = 0; j < E; ++j) x[j] = 0.f;
    }
    const float s = amax > 0.f && !bad ? fdiv(127.f, amax) : 0.f;
    int sum = 0;
    uint32_t* dst = reinterpret_cast<uint32_t*>(xq + row * ldq + base);
#pragma unroll
    for (int k = 0; k < E / 4; ++k) {
        uint32_t r[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) { r[i] = f2u(fadd(fmul(x[4 * k + i], s), 12582912.f)); sum += int(int8_t(r[i] & 255u)); }
        if (base + 4 * k < ldq) dst[k] = __byte_perm(__byte_perm(r[0], r[1], 0x0040), __byte_perm(r[2], r[3], 0x0040), 0x5410);
    }
    sum = warp_isum(sum);
    if (lane == 0) r_sum[w] = sum;
    rbar(NT);
    if (tid == 0) {
        int tot = 0;
        for (int i = 0; i < NW; ++i) tot += r_sum[i];
        xamax[row] = bad ? __int_as_float(0x7FFFFFFF) : amax;
        xsum[row] = tot;
    }
}

FQ_DEV unsigned rot_ld_rlx(const unsigned* p) {
    unsigned v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
FQ_DEV void rot_st_rlx(unsigned* p, unsigned v) { asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory"); }

// Words of a row's spread scratch (fitq_plan.zig rot_spread_words): 32 absmax slots, then 32 block-sum slots.
constexpr int ROT_SPREAD_SLOTS = 32;

// rot_row's bits for row `row` of D = nb BS values spread over nb CTAs, one a Hadamard block (`blk`; BS / E threads,
template <int E, int BS>
FQ_DEV void rot_spread(int row, int blk, int nb, int tid, const uint16_t* in, int ldi, const uint32_t* __restrict__ isign,
                       int8_t* __restrict__ xq, int ldq, float* __restrict__ xamax, int* __restrict__ xsum, unsigned* scr) {
    static_assert(E >= 8 && E % 8 == 0 && !rot_tx<E, BS>(), "spread geometry");
    constexpr int NT = BS / E, NW = (NT + 31) / 32, W = 32 * E;
    constexpr bool HX = rot_hx<E, BS>();
    __shared__ float w_mx[NW];
    __shared__ int w_sum[NW];
    __shared__ float row_amax;
    extern __shared__ float4 rot_sm4[];
    float* sm = reinterpret_cast<float*>(rot_sm4);
    const int lane = tid & 31, w = tid >> 5, base = blk * BS + tid * E;
    unsigned* mx = scr + size_t(row) * 2 * ROT_SPREAD_SLOTS;
    unsigned* sx = mx + ROT_SPREAD_SLOTS;
    float x[E];
    {
        const uint4* src = reinterpret_cast<const uint4*>(in + size_t(row) * ldi + base);
#pragma unroll
        for (int k = 0; k < E / 8; ++k) {
            const uint4 u = src[k];
            const uint32_t ww[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) { x[8 * k + 2 * i] = bf2f_bits(uint16_t(ww[i])); x[8 * k + 2 * i + 1] = bf2f_bits(uint16_t(ww[i] >> 16)); }
        }
    }
    if (isign) {
#pragma unroll
        for (int j = 0; j < E; ++j) x[j] = fneg_if(x[j], (isign[(base + j) >> 5] >> ((base + j) & 31)) & 1u);
    }
    if constexpr (HX) {
        fwht_cta<E, W>(x, tid, NT, lane, sm);
        fwht_hi<E>(x, tid, NT, sm);
    } else {
        fwht_cta<E, BS>(x, tid, NT, lane, sm);
    }
    float m = 0.f;
#pragma unroll
    for (int j = 0; j < E; ++j) { const float a = fabsf(x[j]); m = fmaxf(m, a == a ? a : __int_as_float(0x7F800000)); }
    m = warp_max(m);
    if (lane == 0) w_mx[w] = m;
    __syncthreads();
    if (w == 0) {
        float bm = lane < NW ? w_mx[lane] : 0.f;
        bm = warp_max(bm);
        if (lane == 0) rot_st_rlx(mx + blk, __float_as_uint(bm) + 1u);
        unsigned v = 1u;   // lanes past nb: absmax 0
        if (lane < nb) do v = rot_ld_rlx(mx + lane); while (v == 0u);
        const float am = warp_max(__uint_as_float(v - 1u));
        if (lane == 0) row_amax = am;
    }
    __syncthreads();
    const float amax = row_amax;
    // a row holding a non-finite value (amax +inf) gives int8 zeros, sum 0 and amax NaN: all its outputs are NaN
    const bool bad = amax == __int_as_float(0x7F800000);
    const float s = amax > 0.f && !bad ? fdiv(127.f, amax) : 0.f;
    int sum = 0;
    if constexpr (HX) {
        int8_t* dst = xq + size_t(row) * ldq + blk * BS + tid;
#pragma unroll
        for (int k = 0; k < E; ++k) {
            const uint32_t q = f2u(fadd(fmul(bad ? 0.f : x[k], s), 12582912.f));
            sum += int(int8_t(q & 255u));
            dst[k * W] = int8_t(q & 255u);
        }
    } else {
        uint32_t* dst = reinterpret_cast<uint32_t*>(xq + size_t(row) * ldq + base);
#pragma unroll
        for (int k = 0; k < E / 4; ++k) {
            uint32_t q[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) { q[i] = f2u(fadd(fmul(bad ? 0.f : x[4 * k + i], s), 12582912.f)); sum += int(int8_t(q[i] & 255u)); }
            dst[k] = __byte_perm(__byte_perm(q[0], q[1], 0x0040), __byte_perm(q[2], q[3], 0x0040), 0x5410);
        }
    }
    sum = warp_isum(sum);
    if (lane == 0) w_sum[w] = sum;
    __syncthreads();
    if (w == 0) {
        int tot = lane < NW ? w_sum[lane] : 0;
        tot = warp_isum(tot);
        if (lane == 0) rot_st_rlx(sx + blk, (unsigned(tot) & 0x7FFFFFFFu) | 0x80000000u);
        if (blk == 0) {
            unsigned v = 0x80000000u;   // lanes past nb: sum 0
            if (lane < nb) do v = rot_ld_rlx(sx + lane); while (v == 0u);
            const int all = warp_isum(int(v << 1) >> 1);   // |a block's sum| < 2^30: bit 30 is its sign
            if (lane == 0) {
                xamax[row] = bad ? __int_as_float(0x7FFFFFFF) : amax;
                xsum[row] = all;
            }
            if (lane < nb) { rot_st_rlx(mx + lane, 0u); rot_st_rlx(sx + lane, 0u); }
        }
    }
}

}  // namespace tf_fitq
