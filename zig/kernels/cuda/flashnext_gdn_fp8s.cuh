// Opt-in per-32-element FP32-scaled FP8-E4M3 GDN recurrent state helpers (FP32 register accumulation).
// Coexists with flashnext_gdn_fp16s.cuh (per-head-row E8M0-scaled FP16) and bit-exact default FP32 state.
// Layout per layer (DK=128, 4 groups of 32 elements per state row):
//   [NV, DV, DK] uint8_t (FP8-E4M3) at offset 0, followed by [NV, DV, 4] float scales at offset NV*DV*DK.
//   For NV=32: 524,288 + 65,536 = 589,824 B (576 KiB/layer, 3.556x smaller than fp32).
// Streams one 32-element group at a time to eliminate live amax_g[4]/scs[4] arrays (0 spills at 64 regs).
// Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai).
#pragma once

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>

enum class GdnStateFmt : int {
    Fp32 = 0,
    Fp16Scaled = 1,
    Fp8Scaled = 2,
};

namespace gdn_fp8s {

constexpr int kGroupSize = 32;

__device__ __forceinline__ uint32_t ldcs_u32(const void* p) {
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ void stcs_u32(void* p, uint32_t v) {
    asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(p), "r"(v));
}

template <int NV, int DV, int DK>
__device__ __forceinline__ const float* scale_ptr(const float* state) {
    return reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(state) + static_cast<size_t>(NV) * DV * DK);
}

template <int NV, int DV, int DK>
__device__ __forceinline__ float* scale_ptr(float* state) {
    return reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(state) + static_cast<size_t>(NV) * DV * DK);
}

// Cooperative row load for TPR threads (TPR in {4, 8}) owning state row frow = hv * DV + row.
// For both TPR=8 (L=4, LPG=1) and TPR=4 (L=8, LPG=2), group g in [0, 4) holds columns [g*32 .. g*32+31].
template <int NV, int DV, int DK, int TPR, bool STREAMING>
__device__ __forceinline__ void load_row(const float* state_in, int frow, int t, float (&s)[32 / TPR][4]) {
    constexpr int NG = DK / kGroupSize;  // 4
    constexpr int L = 32 / TPR;
    constexpr int LPG = L / NG;          // 1 for TPR=8, 2 for TPR=4
    static_assert(DK == 128 && NG == 4 && (TPR == 4 || TPR == 8), "DK=128 and TPR in {4,8}");

    const float* sp = scale_ptr<NV, DV, DK>(state_in) + static_cast<size_t>(frow) * NG;
    const uint8_t* brow = reinterpret_cast<const uint8_t*>(state_in) + static_cast<size_t>(frow) * DK;
#pragma unroll
    for (int g = 0; g < NG; ++g) {
        const float sc = sp[g];
#pragma unroll
        for (int k = 0; k < LPG; ++k) {
            const int l = g * LPG + k;
            const uint8_t* p = brow + (l * TPR + t) * 4;
            const uint32_t u = STREAMING ? ldcs_u32(p) : *reinterpret_cast<const uint32_t*>(p);
            const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(u & 0xFFFFu), __NV_E4M3);
            const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(u >> 16), __NV_E4M3);
            const float2 f0 = __half22float2(__half2(h0));
            const float2 f1 = __half22float2(__half2(h1));
            s[l][0] = f0.x * sc;
            s[l][1] = f0.y * sc;
            s[l][2] = f1.x * sc;
            s[l][3] = f1.y * sc;
        }
    }
}

// Cooperative row store for TPR threads owning state row frow = hv * DV + row.
// Full warp converges across every shuffle before predicating stores on live.
template <int NV, int DV, int DK, int TPR, bool STREAMING>
__device__ __forceinline__ void store_row(float* state_out, int frow, int t, bool live, const float (&s)[32 / TPR][4]) {
    constexpr int NG = DK / kGroupSize;  // 4
    constexpr int L = 32 / TPR;
    constexpr int LPG = L / NG;          // 1 for TPR=8, 2 for TPR=4
    static_assert(DK == 128 && NG == 4 && (TPR == 4 || TPR == 8), "DK=128 and TPR in {4,8}");

    uint8_t* brow = reinterpret_cast<uint8_t*>(state_out) + static_cast<size_t>(frow) * DK;
    float* sp = scale_ptr<NV, DV, DK>(state_out) + static_cast<size_t>(frow) * NG;
#pragma unroll
    for (int g = 0; g < NG; ++g) {
        float amax = 0.0f;
#pragma unroll
        for (int k = 0; k < LPG; ++k) {
            const int l = g * LPG + k;
#pragma unroll
            for (int i = 0; i < 4; ++i) amax = fmaxf(amax, fabsf(s[l][i]));
        }
#pragma unroll
        for (int m = TPR / 2; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
        if (live) {
            float sc = 0.0f;
            float inv_sc = 0.0f;
            if (amax > 1e-30f) {
                sc = amax * (1.0f / 448.0f);
                inv_sc = 448.0f / amax;
            }
            if (t == 0) sp[g] = sc;
#pragma unroll
            for (int k = 0; k < LPG; ++k) {
                const int l = g * LPG + k;
                uint8_t* p = brow + (l * TPR + t) * 4;
                const __nv_fp8x2_storage_t p0 =
                    __nv_cvt_float2_to_fp8x2(make_float2(s[l][0] * inv_sc, s[l][1] * inv_sc), __NV_SATFINITE, __NV_E4M3);
                const __nv_fp8x2_storage_t p1 =
                    __nv_cvt_float2_to_fp8x2(make_float2(s[l][2] * inv_sc, s[l][3] * inv_sc), __NV_SATFINITE, __NV_E4M3);
                const uint32_t u = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
                if (STREAMING) stcs_u32(p, u);
                else *reinterpret_cast<uint32_t*>(p) = u;
            }
        }
    }
}

}  // namespace gdn_fp8s
