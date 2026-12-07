// Opt-in per-head-row E8M0-scaled IEEE FP16 GDN recurrent state helpers (FP32 register accumulation).
// Layout per layer: [NV, DV, DK] __half at offset 0, followed by [NV, DV] uint8_t E8M0 scales at offset NV*DV*DK*2.
// Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai).
#pragma once

#include <cuda_fp16.h>
#include <stdint.h>

namespace gdn_fp16s {

// E8M0 exponent scale: se == 0 -> +0.0f; se in [1, 240] -> exact power-of-two 2^(se - 127).
__device__ __forceinline__ float e8m0_to_scale(uint8_t se) {
    return __uint_as_float(static_cast<uint32_t>(se) << 23);
}

// Exact power-of-two E8M0 scale so amax * inv_sc lies in [2^14, 2^15) = [16384, 32768) for normal amax.
// Zero divisions, zero double-rounding, full 10-bit IEEE FP16 mantissa across ~8.7 decades below amax.
__device__ __forceinline__ void e8m0_from_amax(float amax, uint8_t& se, float& inv_sc) {
    const uint32_t bits = __float_as_uint(amax);
    if (bits == 0u) {
        se = 0;
        inv_sc = 0.0f;
        return;
    }
    const int e = static_cast<int>((bits >> 23) & 0xFFu);
    int s_exp = e - 14;
    if (s_exp < 1) s_exp = 1;
    if (s_exp > 240) s_exp = 240;
    se = static_cast<uint8_t>(s_exp);
    inv_sc = __uint_as_float(static_cast<uint32_t>(254 - s_exp) << 23);
}

__device__ __forceinline__ uint2 ldcs_u2(const void* p) {
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

__device__ __forceinline__ void stcs_u2(void* p, uint2 v) {
    asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" :: "l"(p), "r"(v.x), "r"(v.y));
}

template <int NV, int DV, int DK>
__device__ __forceinline__ const uint8_t* scale_ptr(const float* state) {
    return reinterpret_cast<const uint8_t*>(reinterpret_cast<const __half*>(state) + static_cast<size_t>(NV) * DV * DK);
}

template <int NV, int DV, int DK>
__device__ __forceinline__ uint8_t* scale_ptr(float* state) {
    return reinterpret_cast<uint8_t*>(reinterpret_cast<__half*>(state) + static_cast<size_t>(NV) * DV * DK);
}

// Cooperative row load for TPR threads owning state row frow = hv * DV + row (L = 32 / TPR, 4 cols per l).
template <int NV, int DV, int DK, int TPR, bool STREAMING>
__device__ __forceinline__ void load_row(const float* state_in, int frow, int t, float (&s)[32 / TPR][4]) {
    constexpr int L = 32 / TPR;
    const uint8_t se = scale_ptr<NV, DV, DK>(state_in)[frow];
    const float sc = e8m0_to_scale(se);
    const __half* hrow = reinterpret_cast<const __half*>(state_in) + static_cast<size_t>(frow) * DK;
#pragma unroll
    for (int l = 0; l < L; ++l) {
        const __half* p = hrow + (l * TPR + t) * 4;
        const uint2 u = STREAMING ? ldcs_u2(p) : *reinterpret_cast<const uint2*>(p);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
        s[l][0] = f0.x * sc;
        s[l][1] = f0.y * sc;
        s[l][2] = f1.x * sc;
        s[l][3] = f1.y * sc;
    }
}

// Cooperative row store for TPR threads owning state row frow = hv * DV + row.
// Full warp must converge across the shuffle before returning on !live.
template <int NV, int DV, int DK, int TPR, bool STREAMING>
__device__ __forceinline__ void store_row(float* state_out, int frow, int t, bool live, const float (&s)[32 / TPR][4]) {
    constexpr int L = 32 / TPR;
    float amax = 0.0f;
#pragma unroll
    for (int l = 0; l < L; ++l)
#pragma unroll
        for (int i = 0; i < 4; ++i) amax = fmaxf(amax, fabsf(s[l][i]));
#pragma unroll
    for (int m = TPR / 2; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
    if (!live) return;
    uint8_t se;
    float inv_sc;
    e8m0_from_amax(amax, se, inv_sc);
    if (t == 0) scale_ptr<NV, DV, DK>(state_out)[frow] = se;
    __half* hrow = reinterpret_cast<__half*>(state_out) + static_cast<size_t>(frow) * DK;
#pragma unroll
    for (int l = 0; l < L; ++l) {
        __half* p = hrow + (l * TPR + t) * 4;
        const __half2 h0 = __float22half2_rn(make_float2(s[l][0] * inv_sc, s[l][1] * inv_sc));
        const __half2 h1 = __float22half2_rn(make_float2(s[l][2] * inv_sc, s[l][3] * inv_sc));
        uint2 u;
        u.x = *reinterpret_cast<const unsigned int*>(&h0);
        u.y = *reinterpret_cast<const unsigned int*>(&h1);
        if (STREAMING) stcs_u2(p, u);
        else *reinterpret_cast<uint2*>(p) = u;
    }
}

}  // namespace gdn_fp16s
