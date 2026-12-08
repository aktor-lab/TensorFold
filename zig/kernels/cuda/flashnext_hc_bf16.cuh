// Zero-spin bit-exact BF16 hyper-connection decode kernels (rows 1..16), parameterized on (D, LOW).
#pragma once

#include <cuda_bf16.h>
#include <stdint.h>

#include "common/fold.cuh"
#include "common/glue_math.cuh"
#include "common/qmm_frag.cuh"

namespace fn_hc_bf16 {

using tf_common::warp_sum;
using tf_glue::bf;
using tf_glue::rbf;
__device__ __forceinline__ float hc_bsig(float x) { return rbf(tf_glue::tf_sigmoid(x)); }
__device__ __forceinline__ float hc_bsilu(float x) { return rbf(tf_glue::tf_silu(x)); }

constexpr int SS = 4;
constexpr int GS = 64;
constexpr int SK_DN = 8;
constexpr int TILE_BYTES = 64 * GS * 2;
constexpr int HALF_BYTES = 32 * GS * 2;
constexpr int N8_BYTES = 8 * GS * 2;
constexpr int CS = 32;   // 128-byte aligned counter stride (32 x u32)
constexpr int C_GRP = 0; // up to 11 per-32-col-group counters [0..10]
constexpr int C_MIX = 16; // up to 80 per-d32-group stream counters [16..95]
constexpr int C_MAX_LINES = 96; // matches cuda_glue_bf16.cnt_bytes = 96 * 32 * 4

__device__ __forceinline__ unsigned arrive_acq_rel(unsigned* p, unsigned v = 1u) {
    unsigned old;
    asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}

template <int D, int LOW, bool FUSE_ACT, bool CTL = false>
__device__ __forceinline__ void dn8_body(const __nv_bfloat16* __restrict__ NORM, const unsigned char* __restrict__ W_DN,
                                         __nv_bfloat16* __restrict__ ACT, float* __restrict__ XS,
                                         __nv_bfloat16* __restrict__ INJ, float* __restrict__ PART,
                                         unsigned* __restrict__ CNT, int M, int has_inj) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    using namespace qmm_frag;
    static_assert(C_GRP + LOW / 32 + 1 <= C_MIX, "hc_bf16: C_GRP arrival lines collide with C_MIX");
    constexpr int WIDE = D * SS;
    constexpr int NDN = LOW + SS;
    constexpr int KG_DN = WIDE / GS;
    constexpr int PER_DN = KG_DN / SK_DN;
    constexpr int LOW_GRPS = LOW / 32;
    extern __shared__ __align__(128) unsigned char buf[];
    const int lane = threadIdx.x;
    const int b8 = blockIdx.x, slice = blockIdx.y, g0 = slice * PER_DN;
    const int n64 = b8 >> 3, sub8 = b8 & 7, n0 = b8 * 8;
    const int ndn = has_inj ? NDN : LOW;

    constexpr int BM = 16, STAGES = 4, ROW = GS * 2, CHUNKS = ROW / 16;
    constexpr int XBYTES = BM * ROW, WBYTES = N8_BYTES, STAGE = XBYTES + WBYTES;
    auto stage = [&](int s) { return buf + s * STAGE; };
    auto load = [&](int s, int g) {
        unsigned char* p = stage(s);
        const int xvecs = M * CHUNKS;
        for (int c = lane; c < xvecs; c += 32) {
            const int r = c / CHUNKS, ch = c % CHUNKS;
            cp16(p + r * ROW + swz<CHUNKS>(r, ch) * 16, NORM + static_cast<size_t>(r) * WIDE + g * GS + ch * 8);
        }
        unsigned char* pw = p + XBYTES;
        const unsigned char* src = W_DN + (static_cast<size_t>(n64) * KG_DN + g) * TILE_BYTES + sub8 * N8_BYTES;
        cp16(pw + lane * 16, src + lane * 16);
        cp16(pw + (32 + lane) * 16, src + (32 + lane) * 16);
    };

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    const int r_ld = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int r_clamped = (r_ld < M) ? r_ld : 0;
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) { load(s, g0 + s); commit(); }
    for (int it = 0; it < PER_DN; ++it) {
        wait<STAGES - 2>();
        __syncwarp();
        const int next = it + STAGES - 1;
        if (next < PER_DN) load(next % STAGES, g0 + next);
        commit();
        const unsigned char* p = stage(it % STAGES);
        const uint2* pw = reinterpret_cast<const uint2*>(p + XBYTES);
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            uint32_t a[4];
            const int ch = kt * 2 + (lane >> 4);
            ldmatrix4(a, p + r_clamped * ROW + swz<CHUNKS>(r_clamped, ch) * 16);
            const uint2 v = pw[kt * 32 + lane];
            mma(acc, a, v.x, v.y);
        }
    }
    wait<0>();
    if constexpr (CTL) acc[0] = __fadd_rn(acc[0], 64.0f);
    const int col = n0 + (lane & 3) * 2;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int row = (lane >> 2) + h * 8;
        if (row < M) {
            float* dst = PART + (static_cast<size_t>(slice) * M + row) * ndn + col;
            if (col < ndn) dst[0] = acc[2 * h];
            if (col + 1 < ndn) dst[1] = acc[2 * h + 1];
        }
    }
    if constexpr (FUSE_ACT) {
        __syncwarp();
        const int grp = b8 >> 2;
        const unsigned target = (grp < LOW_GRPS) ? 32u : 8u;
        unsigned old = 0u;
        if (lane == 0) old = arrive_acq_rel(CNT + (C_GRP + grp) * CS, 1u);
        old = __shfl_sync(0xffffffffu, old, 0);
        if (old == target - 1u) {
            float* sm_xs = reinterpret_cast<float*>(buf);
            for (int r = 0; r < M; ++r) {
                if (grp < LOW_GRPS) {
                    const int c_out = grp * 32 + lane;
                    float v = PART[static_cast<long long>(r) * ndn + c_out];
#pragma unroll
                    for (int s = 1; s < SK_DN; ++s)
                        v = __fadd_rn(v, PART[(static_cast<long long>(s) * M + r) * ndn + c_out]);
                    v = rbf(__fdiv_rn(rbf(v), static_cast<float>(SS)));
                    const float a = hc_bsilu(v);
                    ACT[static_cast<long long>(r) * LOW + c_out] = __float2bfloat16_rn(a);
                    sm_xs[lane] = a;
                    __syncthreads();
                    if (lane == 0) {
                        float sum = 0.0f;
                        for (int k = 0; k < 32; ++k) sum = __fadd_rn(sum, sm_xs[k]);
                        XS[static_cast<long long>(r) * LOW_GRPS + grp] = sum;
                    }
                    __syncthreads();
                } else if (lane < SS) {
                    const int c_out = LOW + lane;
                    float v = PART[static_cast<long long>(r) * ndn + c_out];
#pragma unroll
                    for (int s = 1; s < SK_DN; ++s)
                        v = __fadd_rn(v, PART[(static_cast<long long>(s) * M + r) * ndn + c_out]);
                    v = rbf(__fdiv_rn(rbf(v), static_cast<float>(SS)));
                    INJ[static_cast<long long>(r) * SS + lane] = __float2bfloat16_rn(__fmul_rn(2.0f, hc_bsig(v)));
                }
            }
            if (lane == 0) CNT[(C_GRP + grp) * CS] = 0u;
        }
    }
#endif
}

template <int D, int LOW, bool CTL = false>
__device__ __forceinline__ void dn16_body(const __nv_bfloat16* __restrict__ NORM, const unsigned char* __restrict__ W_DN,
                                          float* __restrict__ PART, int M, int has_inj) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    using namespace qmm_frag;
    constexpr int WIDE = D * SS;
    constexpr int NDN = LOW + SS;
    constexpr int KG_DN = WIDE / GS;
    constexpr int PER_DN = KG_DN / SK_DN;
    extern __shared__ __align__(128) unsigned char buf[];
    const int tid = threadIdx.x, lane = tid & 31, wn = tid >> 5;
    const int b16 = blockIdx.x, slice = blockIdx.y, g0 = slice * PER_DN;
    const int n64 = b16 >> 2, sub16 = b16 & 3, n0 = b16 * 16;
    const int ndn = has_inj ? NDN : LOW;
    const bool active_w = (n0 + wn * 8) < ndn;

    constexpr int BM = 16, STAGES = 4, ROW = GS * 2, CHUNKS = ROW / 16;
    constexpr int XBYTES = BM * ROW, WBYTES = 2 * N8_BYTES, STAGE = XBYTES + WBYTES;
    auto stage = [&](int s) { return buf + s * STAGE; };
    auto load = [&](int s, int g) {
        unsigned char* p = stage(s);
        const int xvecs = M * CHUNKS;
        for (int c = tid; c < xvecs; c += 64) {
            const int r = c / CHUNKS, ch = c % CHUNKS;
            cp16(p + r * ROW + swz<CHUNKS>(r, ch) * 16, NORM + static_cast<size_t>(r) * WIDE + g * GS + ch * 8);
        }
        unsigned char* pw = p + XBYTES;
        const unsigned char* src = W_DN + (static_cast<size_t>(n64) * KG_DN + g) * TILE_BYTES + sub16 * 2 * N8_BYTES;
        cp16(pw + tid * 16, src + tid * 16);
        if (n0 + 8 < ndn) cp16(pw + (64 + tid) * 16, src + (64 + tid) * 16);
    };
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    const int r_ld = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int r_clamped = (r_ld < M) ? r_ld : 0;
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) { load(s, g0 + s); commit(); }
    for (int it = 0; it < PER_DN; ++it) {
        wait<STAGES - 2>();
        __syncthreads();
        const int next = it + STAGES - 1;
        if (next < PER_DN) load(next % STAGES, g0 + next);
        commit();
        const unsigned char* p = stage(it % STAGES);
        const uint2* pw = reinterpret_cast<const uint2*>(p + XBYTES);
        if (active_w) {
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                uint32_t a[4];
                const int ch = kt * 2 + (lane >> 4);
                ldmatrix4(a, p + r_clamped * ROW + swz<CHUNKS>(r_clamped, ch) * 16);
                const uint2 v = pw[(wn * 4 + kt) * 32 + lane];
                mma(acc, a, v.x, v.y);
            }
        }
    }
    wait<0>();
    if constexpr (CTL) acc[0] = __fadd_rn(acc[0], 64.0f);
    if (active_w) {
        const int col = n0 + wn * 8 + (lane & 3) * 2;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = (lane >> 2) + h * 8;
            if (row < M) {
                float* dst = PART + (static_cast<size_t>(slice) * M + row) * ndn + col;
                if (col < ndn) dst[0] = acc[2 * h];
                if (col + 1 < ndn) dst[1] = acc[2 * h + 1];
            }
        }
    }
#endif
}

template <int D, int LOW, bool FUSE_MIX, bool CTL = false>
__device__ __forceinline__ void up32_body(const __nv_bfloat16* __restrict__ ACT, const unsigned char* __restrict__ W_UP,
                                          const __nv_bfloat16* __restrict__ NORM, __nv_bfloat16* __restrict__ UP,
                                          __nv_bfloat16* __restrict__ MIXED, float* __restrict__ XSM,
                                          unsigned* __restrict__ CNT, int M) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    using namespace qmm_frag;
    static_assert(C_MIX + D / 32 <= C_MAX_LINES, "hc_bf16: C_MIX arrival lines exceed cnt_bytes = 96*32*4");
    constexpr int WIDE = D * SS;
    constexpr int KG_UP = LOW / GS;
    extern __shared__ __align__(128) unsigned char buf[];
    const int tid = threadIdx.x, lane = tid & 31, wn = tid >> 5;
    const int b32 = blockIdx.x, n64 = b32 >> 1, half = b32 & 1, n0 = b32 * 32;
    constexpr int BM = 16, STAGES = 4, ROW = GS * 2, CHUNKS = ROW / 16;
    constexpr int XBYTES = BM * ROW, WBYTES = HALF_BYTES, STAGE = XBYTES + WBYTES;
    auto stage = [&](int s) { return buf + s * STAGE; };
    auto load = [&](int s, int g) {
        unsigned char* p = stage(s);
        const int xvecs = M * CHUNKS;
        for (int c = tid; c < xvecs; c += 128) {
            const int r = c / CHUNKS, ch = c % CHUNKS;
            cp16(p + r * ROW + swz<CHUNKS>(r, ch) * 16, ACT + static_cast<size_t>(r) * LOW + g * GS + ch * 8);
        }
        unsigned char* pw = p + XBYTES;
        const unsigned char* src = W_UP + (static_cast<size_t>(n64) * KG_UP + g) * TILE_BYTES + half * HALF_BYTES;
        cp16(pw + tid * 16, src + tid * 16);
        cp16(pw + (128 + tid) * 16, src + (128 + tid) * 16);
    };

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    const int r_ld = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int r_clamped = (r_ld < M) ? r_ld : 0;
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) { load(s, s); commit(); }
#pragma unroll
    for (int it = 0; it < KG_UP; ++it) {
        wait<STAGES - 2>();
        __syncthreads();
        const int next = it + STAGES - 1;
        if (next < KG_UP) load(next % STAGES, next);
        commit();
        const unsigned char* p = stage(it % STAGES);
        const uint2* pw = reinterpret_cast<const uint2*>(p + XBYTES);
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            uint32_t a[4];
            const int ch = kt * 2 + (lane >> 4);
            ldmatrix4(a, p + r_clamped * ROW + swz<CHUNKS>(r_clamped, ch) * 16);
            const uint2 v = pw[(wn * 4 + kt) * 32 + lane];
            mma(acc, a, v.x, v.y);
        }
    }
    wait<0>();
    if constexpr (CTL) acc[0] = __fadd_rn(acc[0], 64.0f);
    const int col = n0 + wn * 8 + (lane & 3) * 2;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int row = (lane >> 2) + h * 8;
        if (row < M) {
            *reinterpret_cast<__nv_bfloat162*>(UP + static_cast<size_t>(row) * WIDE + col) =
                __floats2bfloat162_rn(acc[2 * h], acc[2 * h + 1]);
        }
    }
    if constexpr (FUSE_MIX) {
        __syncthreads();
        const int grp = b32 % (D / 32);
        __shared__ unsigned old_s;
        if (tid == 0) old_s = arrive_acq_rel(CNT + (C_MIX + grp) * CS, 1u);
        __syncthreads();
        if (old_s == 3u) {
            float* mix_row = reinterpret_cast<float*>(buf);
            const int d = grp * 32 + lane;
            for (int r = wn; r < M; r += 4) {
                float total = 0.0f;
#pragma unroll
                for (int st = 0; st < SS; ++st) {
                    const long long at = (static_cast<long long>(r) * SS + st) * D + d;
                    total = __fadd_rn(total, rbf(__fmul_rn(hc_bsig(bf(UP[at])), bf(NORM[at]))));
                }
                const float mixed = rbf(__fdiv_rn(total, static_cast<float>(SS)));
                MIXED[static_cast<long long>(r) * D + d] = __float2bfloat16_rn(mixed);
                mix_row[wn * 32 + lane] = mixed;
                __syncwarp();
                if (lane == 0) {
                    float sum = 0.0f;
                    for (int i = 0; i < 32; ++i) sum = __fadd_rn(sum, mix_row[wn * 32 + i]);
                    XSM[static_cast<long long>(r) * (D / 32) + grp] = sum;
                }
                __syncwarp();
            }
            if (tid == 0) CNT[(C_MIX + grp) * CS] = 0u;
        }
    }
#endif
}

template <int D, bool CTL = false>
__device__ __forceinline__ void wbn_body(
    __nv_bfloat16* __restrict__ H, __nv_bfloat16* __restrict__ HOUT, float* __restrict__ PSS,
    const void* __restrict__ BR, const __nv_bfloat16* __restrict__ INJ,
    const float* __restrict__ Y, const float* __restrict__ WTS,
    const float* __restrict__ SCALE, __nv_bfloat16* __restrict__ NORM,
    long long RS, float eps, int wb_mode, int TOPK, int SLOTS, int WORLD) {
    constexpr int WIDE = D * SS;
    constexpr int NC = D / 256;
    __shared__ __nv_bfloat16 sm_hv[D];
    __shared__ float sm_red[NC][8];
    __shared__ float rinv_s;
    const int r = blockIdx.x, st = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float inj_v = (wb_mode != 3) ? bf(INJ[r * SS + st]) : 0.0f;
    const long long hbase = static_cast<long long>(r) * WIDE + static_cast<long long>(st) * D;
    const long long bbase = static_cast<long long>(r) * D;
#pragma unroll 1
    for (int c = 0; c < NC; ++c) {
        const int d = c * 256 + tid;
        float hv = bf(H[hbase + d]);
        if (wb_mode == 1) {
            const float branch = bf(reinterpret_cast<const __nv_bfloat16*>(BR)[bbase + d]);
            hv = rbf(__fmaf_rn(branch, inj_v, hv));
            HOUT[hbase + d] = __float2bfloat16_rn(hv);
        } else if (wb_mode == 2) {
            const float* brf = reinterpret_cast<const float*>(BR);
            float acc = brf[bbase + d];
            for (int k = 1; k < WORLD; ++k) acc = __fadd_rn(acc, brf[k * RS + bbase + d]);
            hv = rbf(__fmaf_rn(rbf(acc), inj_v, hv));
            HOUT[hbase + d] = __float2bfloat16_rn(hv);
        } else if (wb_mode == 4) {
            float acc = 0.0f;
            for (int k = 0; k <= TOPK; ++k) {
                const long long at = static_cast<long long>(r) * SLOTS + k;
                acc = __fmaf_rn(Y[at * D + d], WTS[at], acc);
            }
            hv = rbf(__fmaf_rn(rbf(acc), inj_v, hv));
            HOUT[hbase + d] = __float2bfloat16_rn(hv);
        }
        sm_hv[d] = __float2bfloat16_rn(hv);
        const float ss = warp_sum(__fmul_rn(hv, hv));
        if (lane == 0) sm_red[c][warp] = ss;
    }
    __syncthreads();
    if (tid == 0) {
        float all = 0.0f;
        for (int c = 0; c < NC; ++c) {
            float total = 0.0f;
            for (int w = 0; w < 8; ++w) total = __fadd_rn(total, sm_red[c][w]);
            PSS[(static_cast<long long>(r) * NC + c) * SS + st] = total;
            all = __fadd_rn(all, total);
        }
        rinv_s = tf_common::rms_scale(CTL ? __fadd_rn(all, 64.0f) : all, D, eps);
    }
    __syncthreads();
    const float ri = rinv_s;
    const float* sc = SCALE + st * D;
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const int d = c * 256 + tid;
        NORM[hbase + d] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(bf(sm_hv[d]), ri), sc[d]));
    }
}

}  // namespace fn_hc_bf16

#ifndef TF_HC_BF16_BODY_ONLY
#define TF_FN_HC_BF16_INST(SFX, D, LOW)                                                                         \
extern "C" __global__ void __launch_bounds__(256, 4) fn_hc_bf16_wbn##SFX(                                       \
    __nv_bfloat16* __restrict__ H, __nv_bfloat16* __restrict__ HOUT, float* __restrict__ PSS,                   \
    const void* __restrict__ BR, const __nv_bfloat16* __restrict__ INJ,                                         \
    const float* __restrict__ Y, const float* __restrict__ WTS,                                                 \
    const float* __restrict__ SCALE, __nv_bfloat16* __restrict__ NORM,                                          \
    long long RS, float eps, int wb_mode, int TOPK, int SLOTS, int WORLD) {                                     \
    fn_hc_bf16::wbn_body<D>(H, HOUT, PSS, BR, INJ, Y, WTS, SCALE, NORM, RS, eps, wb_mode, TOPK, SLOTS, WORLD);  \
}                                                                                                               \
extern "C" __global__ void __launch_bounds__(32, 8) fn_hc_bf16_dn8_act##SFX(                                    \
    const __nv_bfloat16* __restrict__ NORM, const unsigned char* __restrict__ W_DN,                             \
    __nv_bfloat16* __restrict__ ACT, float* __restrict__ XS, __nv_bfloat16* __restrict__ INJ,                   \
    float* __restrict__ PART, unsigned* __restrict__ CNT, int M, int has_inj) {                                 \
    fn_hc_bf16::dn8_body<D, LOW, true>(NORM, W_DN, ACT, XS, INJ, PART, CNT, M, has_inj);                        \
}                                                                                                               \
extern "C" __global__ void __launch_bounds__(32, 8) fn_hc_bf16_dn8##SFX(                                        \
    const __nv_bfloat16* __restrict__ NORM, const unsigned char* __restrict__ W_DN,                             \
    float* __restrict__ PART, int M, int has_inj) {                                                             \
    fn_hc_bf16::dn8_body<D, LOW, false>(NORM, W_DN, nullptr, nullptr, nullptr, PART, nullptr, M, has_inj);      \
}                                                                                                               \
extern "C" __global__ void __launch_bounds__(64, 4) fn_hc_bf16_dn16##SFX(                                       \
    const __nv_bfloat16* __restrict__ NORM, const unsigned char* __restrict__ W_DN,                             \
    float* __restrict__ PART, int M, int has_inj) {                                                             \
    fn_hc_bf16::dn16_body<D, LOW>(NORM, W_DN, PART, M, has_inj);                                                \
}                                                                                                               \
extern "C" __global__ void __launch_bounds__(128, 4) fn_hc_bf16_up32_mix##SFX(                                  \
    const __nv_bfloat16* __restrict__ ACT, const unsigned char* __restrict__ W_UP,                              \
    const __nv_bfloat16* __restrict__ NORM, __nv_bfloat16* __restrict__ UP,                                     \
    __nv_bfloat16* __restrict__ MIXED, float* __restrict__ XSM,                                                 \
    unsigned* __restrict__ CNT, int M) {                                                                        \
    fn_hc_bf16::up32_body<D, LOW, true>(ACT, W_UP, NORM, UP, MIXED, XSM, CNT, M);                               \
}                                                                                                               \
extern "C" __global__ void __launch_bounds__(128, 4) fn_hc_bf16_up32##SFX(                                      \
    const __nv_bfloat16* __restrict__ ACT, const unsigned char* __restrict__ W_UP,                              \
    __nv_bfloat16* __restrict__ UP, int M) {                                                                    \
    fn_hc_bf16::up32_body<D, LOW, false>(ACT, W_UP, nullptr, UP, nullptr, nullptr, nullptr, M);                 \
}

TF_FN_HC_BF16_INST(, 2560, 320)
TF_FN_HC_BF16_INST(_q4, 2048, 256)
#undef TF_FN_HC_BF16_INST
#endif
