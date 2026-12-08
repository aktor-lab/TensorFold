// Optimized TP2 (8 key heads, 24 value heads) DeltaNet front and norm kernels for Flash-Next:
#pragma once

#include <cuda_bf16.h>
#include <stdint.h>
#include "common/reduce.cuh"
#include "common/act.cuh"

namespace fn_gdn_opt {

constexpr int DK = 128, DV = 128, TAPS = 4, C_CHUNK = 32;
constexpr int LDB = DK + 8;       // 136 bf16s = 272 B (16B aligned, ldmatrix bank-conflict-free)
constexpr int LDM = C_CHUNK + 8;  // 40 bf16s  = 80 B  (16B aligned, ldmatrix bank-conflict-free)
constexpr int LDL = C_CHUNK + 4;  // 36 floats = 144 B
constexpr int SZ_PLANE = C_CHUNK * LDB * 2;  // 8,704 B
constexpr int SZ_MPLANE = C_CHUNK * LDM * 2; // 2,560 B

template <int NK, int NV>
struct Geom {
    static constexpr int C = 2 * NK * DK + NV * DV;
    static constexpr int PW = C + NV * DV + 2 * NV;
};

__device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ uint32_t sa(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void cp16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sa(dst)), "l"(src));
}
__device__ __forceinline__ void cp16z(void* dst, const void* src, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa(dst)), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(sa(p)));
}
__device__ __forceinline__ void ldsm4t(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(sa(p)));
}
__device__ __forceinline__ void ldsm2(uint32_t (&r)[2], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(sa(p)));
}
__device__ __forceinline__ void mma16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// Interleaved step3 across 2 independent accumulators (exact same per-accumulator order: al*bh, ah*bl, ah*bh -> 0 bit
__device__ __forceinline__ void step3_pair(float (&c0)[4], float (&c1)[4],
                                           const uint32_t (&ah)[4], const uint32_t (&al)[4],
                                           uint32_t bh0, uint32_t bh1, uint32_t bl0, uint32_t bl1,
                                           uint32_t bh2, uint32_t bh3, uint32_t bl2, uint32_t bl3) {
    mma16816(c0, al, bh0, bh1);
    mma16816(c1, al, bh2, bh3);
    mma16816(c0, ah, bl0, bl1);
    mma16816(c1, ah, bl2, bl3);
    mma16816(c0, ah, bh0, bh1);
    mma16816(c1, ah, bh2, bh3);
}
// Interleaved step3 across 4 independent accumulators (z0, y0, z1, y1 -> 100% HMMA RAW latency hidden even at 1 warp/
__device__ __forceinline__ void step3_quad(float (&z0)[4], float (&y0)[4], float (&z1)[4], float (&y1)[4],
                                           const uint32_t (&ah)[4], const uint32_t (&al)[4],
                                           const uint32_t (&kh)[4], const uint32_t (&kl)[4],
                                           const uint32_t (&qh)[4], const uint32_t (&ql)[4]) {
    mma16816(z0, al, kh[0], kh[1]);
    mma16816(y0, al, qh[0], qh[1]);
    mma16816(z1, al, kh[2], kh[3]);
    mma16816(y1, al, qh[2], qh[3]);

    mma16816(z0, ah, kl[0], kl[1]);
    mma16816(y0, ah, ql[0], ql[1]);
    mma16816(z1, ah, kl[2], kl[3]);
    mma16816(y1, ah, ql[2], ql[3]);

    mma16816(z0, ah, kh[0], kh[1]);
    mma16816(y0, ah, qh[0], qh[1]);
    mma16816(z1, ah, kh[2], kh[3]);
    mma16816(y1, ah, qh[2], qh[3]);
}
__device__ __forceinline__ uint32_t pack2(float x0, float x1) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(x0, x1);
    return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ void split2(float x0, float x1, uint32_t& hi, uint32_t& lo) {
    hi = pack2(x0, x1);
    lo = pack2(x0 - __uint_as_float(hi << 16), x1 - __uint_as_float(hi & 0xffff0000u));
}

// 1. fn_gdn_front_h8_opt: Balanced 40-unit, 0-SMEM, 0-barrier warp-tiled conv1d + L2 norm + gates (100% BIT-EXACT!)
constexpr int FRONT_WARP_ROWS = 8;
constexpr int FRONT_CTA_ROWS = 4 * FRONT_WARP_ROWS;  // 32 rows per CTA

__device__ __forceinline__ void unpack_u2_bf16(uint2 u, float (&out)[4]) {
    out[0] = __uint_as_float(u.x << 16);
    out[1] = __uint_as_float(u.x & 0xFFFF0000u);
    out[2] = __uint_as_float(u.y << 16);
    out[3] = __uint_as_float(u.y & 0xFFFF0000u);
}

template <int NK, int NV, bool BF16_V = false>
__device__ __forceinline__ void gdn_front_warp_balanced(
        const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs,
        const __nv_bfloat16* __restrict__ cw, const float* __restrict__ a_log,
        const float* __restrict__ dt_bias, float* __restrict__ qn, float* __restrict__ kn,
        void* __restrict__ v_raw, float* __restrict__ gb, int rows, int plant_fault) {
    constexpr int C = Geom<NK, NV>::C, PW = Geom<NK, NV>::PW;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int r0 = static_cast<int>(blockIdx.x) * FRONT_CTA_ROWS + warp * FRONT_WARP_ROWS;
    const int n_r = min(FRONT_WARP_ROWS, rows - r0);
    if (n_r <= 0) return;

    const int u = static_cast<int>(blockIdx.y);  // 0..NK-1: Q, NK..2*NK-1: K, 2*NK..2*NK+NV-1: V
    const int ch0 = u * DK + lane * 4;

    float w[4][4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const uint2 wu = __ldg(reinterpret_cast<const uint2*>(cw + (ch0 + e) * TAPS));
        unpack_u2_bf16(wu, w[e]);
    }

    auto load4 = [&](int at, float (&dst)[4]) {
        const __nv_bfloat16* ptr = (at < (TAPS - 1))
            ? (cs + at * C + ch0)
            : (P + static_cast<size_t>(at - (TAPS - 1)) * PW + ch0);
        unpack_u2_bf16(__ldg(reinterpret_cast<const uint2*>(ptr)), dst);
    };

    float x0[4], x1[4], x2[4], x3[4];
    load4(r0 + 0, x0);
    load4(r0 + 1, x1);
    load4(r0 + 2, x2);

    const float inv_sqrt_dk = 1.0f / sqrtf(static_cast<float>(DK));
    if (u < 2 * NK) {
        const bool is_k = (u >= NK);
        const int hk = is_k ? (u - NK) : u;
        float* base_dst = is_k ? kn : qn;
        for (int dr = 0; dr < n_r; ++dr) {
            const int r = r0 + dr;
            unpack_u2_bf16(__ldg(reinterpret_cast<const uint2*>(P + static_cast<size_t>(r) * PW + ch0)), x3);
            float y[4];
            float ss = 0.0f;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                float acc = 0.0f;
                acc = acc + w[e][0] * x0[e];
                acc = acc + w[e][1] * x1[e];
                acc = acc + w[e][2] * x2[e];
                acc = acc + w[e][3] * x3[e];
                y[e] = bf(acc / (1.0f + expf(-acc)));
                ss = ss + y[e] * y[e];
                x0[e] = x1[e]; x1[e] = x2[e]; x2[e] = x3[e];
            }
            ss = tf_common::warp_sum(ss);
            float inv = 1.0f / sqrtf(ss + 1e-6f);
            if (!is_k) inv = inv * inv_sqrt_dk;
            float4 o4 = make_float4(y[0] * inv, y[1] * inv, y[2] * inv, y[3] * inv);
            if (plant_fault && r == 0 && hk == 0 && !is_k && lane == 0) o4.x += 1.0f;
            *reinterpret_cast<float4*>(base_dst + (static_cast<size_t>(r) * NK + hk) * DK + lane * 4) = o4;
        }
    } else {
        const int hv = u - 2 * NK;
        for (int dr = 0; dr < n_r; ++dr) {
            const int r = r0 + dr;
            unpack_u2_bf16(__ldg(reinterpret_cast<const uint2*>(P + static_cast<size_t>(r) * PW + ch0)), x3);
            float y[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                float acc = 0.0f;
                acc = acc + w[e][0] * x0[e];
                acc = acc + w[e][1] * x1[e];
                acc = acc + w[e][2] * x2[e];
                acc = acc + w[e][3] * x3[e];
                y[e] = BF16_V ? (acc / (1.0f + expf(-acc))) : bf(acc / (1.0f + expf(-acc)));
                x0[e] = x1[e]; x1[e] = x2[e]; x2[e] = x3[e];
            }
            if (plant_fault && r == 0 && hv == 0 && lane == 0) y[0] += 1.0f;
            if constexpr (BF16_V) {
                const uint2 packed = make_uint2(pack2(y[0], y[1]), pack2(y[2], y[3]));
                *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(v_raw) + (static_cast<size_t>(r) * NV + hv) * DV + lane * 4) = packed;
            } else {
                *reinterpret_cast<float4*>(reinterpret_cast<float*>(v_raw) + (static_cast<size_t>(r) * NV + hv) * DV + lane * 4) =
                    make_float4(y[0], y[1], y[2], y[3]);
            }
        }
        if (lane < n_r) {
            const int r = r0 + lane;
            const float b = __bfloat162float(__ldg(P + static_cast<size_t>(r) * PW + C + NV * DV + hv));
            const float a = __bfloat162float(__ldg(P + static_cast<size_t>(r) * PW + C + NV * DV + NV + hv));
            const float g_val = expf(-expf(__ldg(a_log + hv)) * tf_common::softplusf_(a + __ldg(dt_bias + hv)));
            const float b_val = bf(tf_common::sigmoidf_(b));
            *reinterpret_cast<float2*>(gb + (static_cast<size_t>(r) * NV + hv) * 2) = make_float2(g_val, b_val);
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) fn_gdn_front_h8_opt(
        const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs,
        const __nv_bfloat16* __restrict__ cw, const float* __restrict__ a_log,
        const float* __restrict__ dt_bias, float* __restrict__ qn, float* __restrict__ kn,
        float* __restrict__ v, float* __restrict__ gb, int rows, int plant_fault = 0) {
    gdn_front_warp_balanced<8, 24, false>(P, cs, cw, a_log, dt_bias, qn, kn, v, gb, rows, plant_fault);
}

// Qwen4-35B-A3B (NK=16, NV=32) warp-balanced sliding-window front with BF16 v output (KL=0 bit-exact).
extern "C" __global__ void __launch_bounds__(128) fn_gdn_front_q4_bf16v(
        const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs,
        const __nv_bfloat16* __restrict__ cw, const float* __restrict__ a_log,
        const float* __restrict__ dt_bias, float* __restrict__ qn, float* __restrict__ kn,
        __nv_bfloat16* __restrict__ v, float* __restrict__ gb, int rows) {
    if constexpr (FN_GDN_VALUE_HEADS == 32) {
        gdn_front_warp_balanced<16, 32, true>(P, cs, cw, a_log, dt_bias, qn, kn, v, gb, rows, 0);
    }
}

// 2. fn_gdn_norm_h8_opt: 1 warp per (row, head), 4 rows per CTA, 0 SMEM, 0 __syncthreads() (100% BIT-EXACT!)
template <int NK, int NV, bool BF16_YS = false>
__device__ __forceinline__ void gdn_norm_warp(
        const void* __restrict__ ys_in, const __nv_bfloat16* __restrict__ P,
        const __nv_bfloat16* __restrict__ norm_w, float eps,
        __nv_bfloat16* __restrict__ out, float* __restrict__ xs, int rows, int plant_fault) {
    constexpr int C = Geom<NK, NV>::C, PW = Geom<NK, NV>::PW;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int r = static_cast<int>(blockIdx.x) * 4 + warp;
    const int hv = static_cast<int>(blockIdx.y);
    if (r >= rows) return;

    const size_t head_off = (static_cast<size_t>(r) * NV + hv) * DV;
    float yv[4];
    if constexpr (BF16_YS) {
        unpack_u2_bf16(__ldg(reinterpret_cast<const uint2*>(reinterpret_cast<const __nv_bfloat16*>(ys_in) + head_off + lane * 4)), yv);
    } else {
        const float4 y4 = __ldg(reinterpret_cast<const float4*>(reinterpret_cast<const float*>(ys_in) + head_off + lane * 4));
        yv[0] = y4.x; yv[1] = y4.y; yv[2] = y4.z; yv[3] = y4.w;
    }
    float ss = 0.0f;
    ss = ss + yv[0] * yv[0];
    ss = ss + yv[1] * yv[1];
    ss = ss + yv[2] * yv[2];
    ss = ss + yv[3] * yv[3];
    ss = tf_common::warp_sum(ss);
    const float rinv = 1.0f / sqrtf(ss / static_cast<float>(DV) + eps);

    const uint2 w4 = __ldg(reinterpret_cast<const uint2*>(norm_w + lane * 4));
    const uint2 z4 = __ldg(reinterpret_cast<const uint2*>(P + static_cast<size_t>(r) * PW + C + hv * DV + lane * 4));
    const float wv[4] = {__uint_as_float(w4.x << 16), __uint_as_float(w4.x & 0xFFFF0000u),
                         __uint_as_float(w4.y << 16), __uint_as_float(w4.y & 0xFFFF0000u)};
    const float zv[4] = {__uint_as_float(z4.x << 16), __uint_as_float(z4.x & 0xFFFF0000u),
                         __uint_as_float(z4.y << 16), __uint_as_float(z4.y & 0xFFFF0000u)};

    float ov[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float yn = bf(bf(yv[i] * rinv) * wv[i]);
        ov[i] = bf(yn * tf_common::sigmoidf_(zv[i]));
    }
    if (plant_fault && r == 0 && hv == 0 && lane == 0) ov[0] = bf(ov[0] + 1.0f);

    const uint2 packed = make_uint2(pack2(ov[0], ov[1]), pack2(ov[2], ov[3]));
    *reinterpret_cast<uint2*>(out + head_off + lane * 4) = packed;

    float b[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float t16 = ov[i] + __shfl_xor_sync(0xffffffffu, ov[i], 4);
        float t8  = t16   + __shfl_xor_sync(0xffffffffu, t16,   2);
        b[i]      = t8    + __shfl_xor_sync(0xffffffffu, t8,    1);
    }
    const float gs = (b[0] + b[2]) + (b[1] + b[3]);
    if ((lane & 7) == 0) {
        xs[static_cast<size_t>(r) * (NV * DV / 32) + hv * (DV / 32) + (lane >> 3)] = gs;
    }
}

extern "C" __global__ void __launch_bounds__(128) fn_gdn_norm_h8_opt(
        const float* __restrict__ ys_in, const __nv_bfloat16* __restrict__ P,
        const __nv_bfloat16* __restrict__ norm_w, float eps,
        __nv_bfloat16* __restrict__ out, float* __restrict__ xs, int rows, int plant_fault = 0) {
    gdn_norm_warp<8, 24, false>(ys_in, P, norm_w, eps, out, xs, rows, plant_fault);
}

// Qwen4-35B-A3B (NK=16, NV=32) 0-SMEM warp-balanced gated RMSNorm reading BF16 ys_in (4 rows/warp, 16 rows/CTA,
// register-cached norm_w, streaming st.global.cs output, KL=0 bit-exact).
extern "C" __global__ void __launch_bounds__(128) fn_gdn_norm_q4_bf16(
        const __nv_bfloat16* __restrict__ ys_in, const __nv_bfloat16* __restrict__ P,
        const __nv_bfloat16* __restrict__ norm_w, float eps,
        __nv_bfloat16* __restrict__ out, float* __restrict__ xs, int rows) {
    if constexpr (FN_GDN_VALUE_HEADS == 32) {
        constexpr int NK = 16, NV = 32;
        constexpr int C = Geom<NK, NV>::C, PW = Geom<NK, NV>::PW;
        const int warp = static_cast<int>(threadIdx.x) >> 5;
        const int lane = static_cast<int>(threadIdx.x) & 31;
        const int r0 = (static_cast<int>(blockIdx.x) * 4 + warp) * 4;
        const int hv = static_cast<int>(blockIdx.y);
        if (r0 >= rows) return;

        float wv[4];
        unpack_u2_bf16(__ldg(reinterpret_cast<const uint2*>(norm_w + lane * 4)), wv);

        const int n_r = min(4, rows - r0);
        for (int dr = 0; dr < n_r; ++dr) {
            const int r = r0 + dr;
            const size_t head_off = (static_cast<size_t>(r) * NV + hv) * DV;
            float yv[4], zv[4];
            unpack_u2_bf16(__ldg(reinterpret_cast<const uint2*>(ys_in + head_off + lane * 4)), yv);
            unpack_u2_bf16(__ldg(reinterpret_cast<const uint2*>(P + static_cast<size_t>(r) * PW + C + hv * DV + lane * 4)), zv);
            float ss = 0.0f;
            ss = ss + yv[0] * yv[0];
            ss = ss + yv[1] * yv[1];
            ss = ss + yv[2] * yv[2];
            ss = ss + yv[3] * yv[3];
            ss = tf_common::warp_sum(ss);
            const float rinv = 1.0f / sqrtf(ss / static_cast<float>(DV) + eps);
            float ov[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float yn = bf(bf(yv[i] * rinv) * wv[i]);
                ov[i] = bf(yn * tf_common::sigmoidf_(zv[i]));
            }
            const uint2 packed = make_uint2(pack2(ov[0], ov[1]), pack2(ov[2], ov[3]));
            asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" :: "l"(reinterpret_cast<uint2*>(out + head_off + lane * 4)),
                         "r"(packed.x), "r"(packed.y));
            float b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float t16 = ov[i] + __shfl_xor_sync(0xffffffffu, ov[i], 4);
                float t8  = t16   + __shfl_xor_sync(0xffffffffu, t16,   2);
                b[i]      = t8    + __shfl_xor_sync(0xffffffffu, t8,    1);
            }
            const float gs = (b[0] + b[2]) + (b[1] + b[3]);
            if ((lane & 7) == 0) {
                xs[static_cast<size_t>(r) * (NV * DV / 32) + hv * (DV / 32) + (lane >> 3)] = gs;
            }
        }
    }
}

// 3. 2-Stage Chunked Tensor Core WY/DeltaNet Scan (100% BIT-EXACT to fn_gdn_chain_chunk_h8!)
struct GdnChunkScratch {
    __nv_bfloat16* Kh;
    __nv_bfloat16* Kl;
    __nv_bfloat16* Qh;
    __nv_bfloat16* Ql;
    __nv_bfloat16* Mh;
    __nv_bfloat16* Ml;
    __nv_bfloat16* Th;
    __nv_bfloat16* Tl;
    float* Vec;  // [nch][NV][3][32]: 0=Gv, 1=dv, 2=bt
};

inline size_t gdn_chunk_scratch_bytes(int rows, int NK = 8, int NV = 24) {
    const size_t nch = static_cast<size_t>((rows + C_CHUNK - 1) / C_CHUNK);
    const size_t kq_bytes = nch * NK * C_CHUNK * DK * sizeof(__nv_bfloat16);
    const size_t mt_bytes = nch * NV * C_CHUNK * C_CHUNK * sizeof(__nv_bfloat16);
    const size_t vec_bytes = nch * NV * 3 * C_CHUNK * sizeof(float);
    return 4 * kq_bytes + 4 * mt_bytes + vec_bytes;
}

inline GdnChunkScratch make_gdn_chunk_scratch(void* base, int rows, int NK = 8, int NV = 24) {
    const size_t nch = static_cast<size_t>((rows + C_CHUNK - 1) / C_CHUNK);
    const size_t kq_el = nch * NK * C_CHUNK * DK;
    const size_t mt_el = nch * NV * C_CHUNK * C_CHUNK;
    auto* p = reinterpret_cast<__nv_bfloat16*>(base);
    GdnChunkScratch sc;
    sc.Kh = p; p += kq_el;
    sc.Kl = p; p += kq_el;
    sc.Qh = p; p += kq_el;
    sc.Ql = p; p += kq_el;
    sc.Mh = p; p += mt_el;
    sc.Ml = p; p += mt_el;
    sc.Th = p; p += mt_el;
    sc.Tl = p; p += mt_el;
    sc.Vec = reinterpret_cast<float*>(p);
    return sc;
}

// Stage 1: fn_gdn_chunk_gram_h8 (Grid=(8, nch), Block=192, SMEM=58,624 B)
struct GramSmem {
    static constexpr int O_KH  = 0;
    static constexpr int O_KL  = O_KH  + SZ_PLANE;
    static constexpr int O_QH  = O_KL  + SZ_PLANE;
    static constexpr int O_QL  = O_QH  + SZ_PLANE;
    static constexpr int O_KK  = O_QL  + SZ_PLANE;
    static constexpr int O_QK  = O_KK  + C_CHUNK * LDL * 4;
    static constexpr int O_LM  = O_QK  + C_CHUNK * LDL * 4;
    static constexpr int O_GAM = O_LM  + 3 * C_CHUNK * LDL * 4;
    static constexpr int O_BT  = O_GAM + 3 * C_CHUNK * 4;
    static constexpr int SMEM  = O_BT  + 3 * C_CHUNK * 4;  // 58,624 B
};
static_assert(GramSmem::SMEM == 58624, "GramSmem must be 58,624 B");

template <int NK, int NV>
__device__ __forceinline__ void chunk_gram_impl(
        const float* __restrict__ qn, const float* __restrict__ kn,
        const float* __restrict__ gb, GdnChunkScratch sc, int rows) {
    constexpr int V_PER_K = NV / NK;
    static_assert(V_PER_K == 3, "h8 expects NV/NK == 3");

    extern __shared__ __align__(16) unsigned char smem[];
    __nv_bfloat16* Kh = reinterpret_cast<__nv_bfloat16*>(smem + GramSmem::O_KH);
    __nv_bfloat16* Kl = reinterpret_cast<__nv_bfloat16*>(smem + GramSmem::O_KL);
    __nv_bfloat16* Qh = reinterpret_cast<__nv_bfloat16*>(smem + GramSmem::O_QH);
    __nv_bfloat16* Ql = reinterpret_cast<__nv_bfloat16*>(smem + GramSmem::O_QL);
    float* KK  = reinterpret_cast<float*>(smem + GramSmem::O_KK);
    float* QK  = reinterpret_cast<float*>(smem + GramSmem::O_QK);
    float* Lm  = reinterpret_cast<float*>(smem + GramSmem::O_LM);
    float* gam = reinterpret_cast<float*>(smem + GramSmem::O_GAM);
    float* bt  = reinterpret_cast<float*>(smem + GramSmem::O_BT);

    const int hk = static_cast<int>(blockIdx.x);
    const int c  = static_cast<int>(blockIdx.y);
    const int r0 = c * C_CHUNK;
    const int n  = min(C_CHUNK, rows - r0);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, tq = lane & 3, mi = lane >> 3, lr = lane & 7;

    const size_t kq_base = (static_cast<size_t>(c) * NK + hk) * (C_CHUNK * DK);
    __nv_bfloat16* gKh = sc.Kh + kq_base;
    __nv_bfloat16* gKl = sc.Kl + kq_base;
    __nv_bfloat16* gQh = sc.Qh + kq_base;
    __nv_bfloat16* gQl = sc.Ql + kq_base;

    for (int e = tid; e < C_CHUNK * 32; e += 192) {
        const int r = e >> 5, u = e & 31;
        const bool in = r < n;
        const float4 k4 = in ? __ldg(reinterpret_cast<const float4*>(kn + (static_cast<size_t>(r0 + r) * NK + hk) * DK + u * 4))
                             : make_float4(0.f, 0.f, 0.f, 0.f);
        const float4 q4 = in ? __ldg(reinterpret_cast<const float4*>(qn + (static_cast<size_t>(r0 + r) * NK + hk) * DK + u * 4))
                             : make_float4(0.f, 0.f, 0.f, 0.f);
        uint2 kh, kl, qh, ql;
        split2(k4.x, k4.y, kh.x, kl.x);
        split2(k4.z, k4.w, kh.y, kl.y);
        split2(q4.x, q4.y, qh.x, ql.x);
        split2(q4.z, q4.w, qh.y, ql.y);
        *reinterpret_cast<uint2*>(Kh + r * LDB + u * 4) = kh;
        *reinterpret_cast<uint2*>(Kl + r * LDB + u * 4) = kl;
        *reinterpret_cast<uint2*>(Qh + r * LDB + u * 4) = qh;
        *reinterpret_cast<uint2*>(Ql + r * LDB + u * 4) = ql;
        *reinterpret_cast<uint2*>(gKh + r * DK + u * 4) = kh;
        *reinterpret_cast<uint2*>(gKl + r * DK + u * 4) = kl;
        *reinterpret_cast<uint2*>(gQh + r * DK + u * 4) = qh;
        *reinterpret_cast<uint2*>(gQl + r * DK + u * 4) = ql;
    }

    if (warp < V_PER_K) {
        const int hv = hk * V_PER_K + warp;
        const bool in = lane < n;
        const float2 gbp = in ? __ldg(reinterpret_cast<const float2*>(gb + (static_cast<size_t>(r0 + lane) * NV + hv) * 2))
                              : make_float2(1.0f, 0.0f);
        float s = logf(fmaxf(gbp.x, 1.17549435e-38f));
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float u = __shfl_up_sync(0xffffffffu, s, off);
            if (lane >= off) s = s + u;
        }
        const float last = __shfl_sync(0xffffffffu, s, 31);
        gam[warp * C_CHUNK + lane] = s;
        bt[warp * C_CHUNK + lane]  = gbp.y;
        float* gV = sc.Vec + (static_cast<size_t>(c) * NV + hv) * (3 * C_CHUNK);
        gV[0 * C_CHUNK + lane] = expf(s);
        gV[1 * C_CHUNK + lane] = expf(last - s);
        gV[2 * C_CHUNK + lane] = gbp.y;
    }
    __syncthreads();

    // Interleaved Gram (kk and qk interleaved so zero RAW stalls!)
    {
        constexpr int MT_LIST[6] = {0, 0, 1, 1, 1, 1};
        constexpr int NT_LIST[6] = {0, 1, 0, 1, 2, 3};
        const int mt = MT_LIST[warp], nt = NT_LIST[warp];
        float kk[4] = {0.f, 0.f, 0.f, 0.f}, qk[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            uint32_t ah[4], al[4], qh[4], ql[4], bh[2], bl[2];
            const int offa = (mt * 16 + (mi & 1) * 8 + lr) * LDB + ks * 16 + (mi >> 1) * 8;
            ldsm4(ah, Kh + offa);
            ldsm4(al, Kl + offa);
            ldsm4(qh, Qh + offa);
            ldsm4(ql, Ql + offa);
            const int offb = (nt * 8 + lr) * LDB + ks * 16 + ((lane >> 3) & 1) * 8;
            ldsm2(bh, Kh + offb);
            ldsm2(bl, Kl + offb);
            mma16816(kk, al, bh[0], bh[1]);
            mma16816(qk, ql, bh[0], bh[1]);
            mma16816(kk, ah, bl[0], bl[1]);
            mma16816(qk, qh, bl[0], bl[1]);
            mma16816(kk, ah, bh[0], bh[1]);
            mma16816(qk, qh, bh[0], bh[1]);
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int i = mt * 16 + g + 8 * h, j = nt * 8 + 2 * tq;
            *reinterpret_cast<float2*>(KK + i * LDL + j) = make_float2(kk[2 * h], kk[2 * h + 1]);
            *reinterpret_cast<float2*>(QK + i * LDL + j) = make_float2(qk[2 * h], qk[2 * h + 1]);
        }
    }
    __syncthreads();

    {
        const int vh = warp >> 1;
        const int half = warp & 1;
        const int hv = hk * V_PER_K + vh;
        const float* g_vh = gam + vh * C_CHUNK;
        const float* b_vh = bt + vh * C_CHUNK;
        float* Lm_vh = Lm + vh * (C_CHUNK * LDL);
        const size_t mt_base = (static_cast<size_t>(c) * NV + hv) * (C_CHUNK * C_CHUNK);
        __nv_bfloat16* gMh = sc.Mh + mt_base;
        __nv_bfloat16* gMl = sc.Ml + mt_base;
#pragma unroll
        for (int idx = lane; idx < 16 * 16; idx += 32) {
            const int i = half * 16 + (idx >> 4);
            const int j = (idx & 15) * 2;
            const float gi = g_vh[i];
            const float bi = b_vh[i];
            float l[2], m[2];
            if (j <= i) {
                const float2 kk2 = *reinterpret_cast<const float2*>(KK + i * LDL + j);
                const float2 qk2 = *reinterpret_cast<const float2*>(QK + i * LDL + j);
                const float rr0 = expf(gi - g_vh[j]);
                m[0] = rr0 * qk2.x;
                l[0] = (j < i) ? bi * rr0 * kk2.x : 0.0f;
                const float rr1 = (j + 1 <= i) ? expf(gi - g_vh[j + 1]) : 0.0f;
                m[1] = (j + 1 <= i) ? rr1 * qk2.y : 0.0f;
                l[1] = (j + 1 < i) ? bi * rr1 * kk2.y : 0.0f;
            } else {
                l[0] = 0.0f; l[1] = 0.0f;
                m[0] = 0.0f; m[1] = 0.0f;
            }
            *reinterpret_cast<float2*>(Lm_vh + i * LDL + j) = make_float2(l[0], l[1]);
            uint32_t mh, ml;
            split2(m[0], m[1], mh, ml);
            *reinterpret_cast<uint32_t*>(gMh + i * C_CHUNK + j) = mh;
            *reinterpret_cast<uint32_t*>(gMl + i * C_CHUNK + j) = ml;
        }
    }
    __syncthreads();

    if (warp < V_PER_K) {
        const int hv = hk * V_PER_K + warp;
        const float* Lm_vh = Lm + warp * (C_CHUNK * LDL);
        const size_t mt_base = (static_cast<size_t>(c) * NV + hv) * (C_CHUNK * C_CHUNK);
        __nv_bfloat16* gTh = sc.Th + mt_base;
        __nv_bfloat16* gTl = sc.Tl + mt_base;
        float Tc[C_CHUNK];
#pragma unroll
        for (int t = 0; t < C_CHUNK; ++t) {
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
#pragma unroll
            for (int s = 0; s + 4 <= t; s += 4) {
                const float4 l = *reinterpret_cast<const float4*>(Lm_vh + t * LDL + s);
                p0 = fmaf(l.x, Tc[s], p0);
                p1 = fmaf(l.y, Tc[s + 1], p1);
                p2 = fmaf(l.z, Tc[s + 2], p2);
                p3 = fmaf(l.w, Tc[s + 3], p3);
            }
#pragma unroll
            for (int s = t & ~3; s < t; ++s) p0 = fmaf(Lm_vh[t * LDL + s], Tc[s], p0);
            Tc[t] = (t == lane ? 1.0f : 0.0f) - ((p0 + p1) + (p2 + p3));
        }
#pragma unroll
        for (int t = 0; t < C_CHUNK; ++t) {
            const __nv_bfloat16 h = __float2bfloat16_rn(Tc[t]);
            gTh[t * C_CHUNK + lane] = h;
            gTl[t * C_CHUNK + lane] = __float2bfloat16_rn(Tc[t] - __bfloat162float(h));
        }
    }
}

extern "C" __global__ void __launch_bounds__(192, 2) fn_gdn_chunk_gram_h8(
        const float* qn, const float* kn, const float* gb, GdnChunkScratch sc, int rows) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    chunk_gram_impl<8, 24>(qn, kn, gb, sc, rows);
#endif
}

}  // namespace fn_gdn_opt
