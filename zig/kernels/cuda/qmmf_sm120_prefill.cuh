// Exact sm_120 BF16 prefill kernels for qmmf_kernel (KL=0.0, 0 spills, 0 stack).
// Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include "common/qmm_frag.cuh"

namespace tf_qmmf_sm120 {

using namespace qmm_frag;

constexpr int GS = 64;
constexpr int TILE_BYTES = 64 * GS * 2;  // 8,192 B per (n64, k64) packed BF16 tile

// 1. Exact N <= 8 fused FP32 prefill kernel (block_inject_weight: N=4, K=8192, SK=8, F32=true, FUSE=true).
// One warp per K slice (WK == SK), ZERO __syncthreads() in K-loop, L1/L2 __ldg weights (128 KiB total),
// exact left-to-right FP32 slice summation (((s0+s1)+s2)+...+s_{WK-1}) for 0-byte KL=0 parity.
template <int BM, int WK, int STAGES>
struct Narrow8LdgTile {
    static constexpr int THREADS = WK * 32;
    static constexpr int ROW = GS * 2;        // 128 B
    static constexpr int CHUNKS = ROW / 16;   // 8
    static constexpr int X = BM * ROW;        // 2,048 B for BM=16
    static constexpr int STAGE = (X + 127) / 128 * 128;
    static constexpr int PER_WK = STAGES * STAGE;
    static constexpr int REDUCE = WK * 32 * 4 * 4;
    static constexpr int SMEM = (WK * PER_WK > REDUCE) ? (WK * PER_WK) : REDUCE;
};

static_assert(Narrow8LdgTile<16, 8, 2>::SMEM == 32768, "16x8 wk8 s2 ldgw SMEM == 32 KiB (3 CTAs/SM)");
static_assert(Narrow8LdgTile<16, 4, 3>::SMEM == 24576, "16x8 wk4 s3 ldgw SMEM == 24 KiB (4 CTAs/SM)");

template <int BM, int WK, int STAGES>
__device__ __forceinline__ void narrow8_fuse_ldgw_f32_body(
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w,
        float scale, float* __restrict__ out, int M, int N, int K, int SK, int ldx) {
    static_assert(BM == 16 && (WK == 4 || WK == 8), "BM=16, WK in {4, 8}");
    using T = Narrow8LdgTile<BM, WK, STAGES>;
    extern __shared__ __align__(128) unsigned char buf[];
    const int tid = static_cast<int>(threadIdx.x);
    const int wk = tid >> 5, lane = tid & 31;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    const int KG = K / GS;
    const int per = KG / WK;
    const int g0 = wk * per;

    unsigned char* my_buf = buf + wk * T::PER_WK;
    auto stage = [&](int s) { return my_buf + s * T::STAGE; };
    auto load = [&](int s, int g) {
        unsigned char* p = stage(s);
#pragma unroll
        for (int c = lane; c < BM * T::CHUNKS; c += 32) {
            const int r = c / T::CHUNKS, ch = c % T::CHUNKS;
            const int row = min(m0 + r, M - 1);
            cp16z(p + r * T::ROW + swz<T::CHUNKS>(r, ch) * 16,
                  x + static_cast<size_t>(row) * ldx + g * GS + ch * 8,
                  m0 + r < M);
        }
    };

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < per) load(s, g0 + s);
        commit();
    }

    for (int it = 0; it < per; ++it) {
        wait<STAGES - 2>();
        __syncwarp();
        const int next = it + STAGES - 1;
        if (next < per) load(next % STAGES, g0 + next);
        commit();

        const unsigned char* p = stage(it % STAGES);
        const int r_base = (lane & 7) + ((lane >> 3) & 1) * 8;
        const int ch_lane = lane >> 4;
        const uint2* pw2 = reinterpret_cast<const uint2*>(w + static_cast<size_t>(g0 + it) * TILE_BYTES);
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            uint32_t a[4];
            ldmatrix4(a, p + r_base * T::ROW + swz<T::CHUNKS>(r_base, kt * 2 + ch_lane) * 16);
            const uint2 v = __ldg(pw2 + kt * 32 + lane);
            mma(acc, a, v.x, v.y);
        }
    }
    wait<0>();
    __syncthreads();

    float* red = reinterpret_cast<float*>(buf);
    *reinterpret_cast<float4*>(red + (wk * 32 + lane) * 4) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    __syncthreads();
    if (wk != 0) return;

#pragma unroll
    for (int s = 1; s < WK; ++s) {
        const float4 v = *reinterpret_cast<const float4*>(red + (s * 32 + lane) * 4);
        acc[0] = acc[0] + v.x;
        acc[1] = acc[1] + v.y;
        acc[2] = acc[2] + v.z;
        acc[3] = acc[3] + v.w;
    }

    const int col = (lane & 3) * 2;
    if (col >= N) return;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int row = m0 + (lane >> 2) + h * 8;
        if (row >= M) continue;
        float* dst = out + static_cast<size_t>(row) * N + col;
        dst[0] = acc[2 * h] * scale;
        if (col + 1 < N) dst[1] = acc[2 * h + 1] * scale;
    }
}

// 2. Exact 128x128 prefill tiles:
//    - FUSE=true, BK=64, STAGES=3, TMA bulk, IEEE-754 RN (-0.0f)+acc & slice_rem countdown (0 spills, 0 stack)
//    - FUSE=false, STRIDED=true, BK=32, STAGES=3, cp.async, 49,152 B SMEM (2 CTAs/SM, 0 spills, 0 stack)
template <int BM, int BN, int WM, int WN, int BK, int STAGES, bool USE_BULK>
struct PrefillTile {
    static constexpr int THREADS = WM * WN * 32;
    static constexpr int MT = BM / WM / 16;
    static constexpr int NT = BN / WN / 8;
    static constexpr int ROW = BK * 2;
    static constexpr int CHUNKS = ROW / 16;
    static constexpr int X = BM * ROW;
    static constexpr int W = BN * BK * 2;
    static constexpr int STAGE = (X + W + 127) / 128 * 128;
    static constexpr int BARRIERS = USE_BULK ? 128 : 0;
    static constexpr int SMEM = STAGES * STAGE + BARRIERS;
};

static_assert(PrefillTile<128, 128, 2, 4, 64, 3, true>::SMEM == 98432, "128x128 K64 s3 bulk SMEM == 98,432 B");
static_assert(PrefillTile<128, 128, 2, 4, 32, 3, false>::SMEM == 49152, "128x128 K32 s3 cp SMEM == 49,152 B (2 CTAs/SM)");

template <int BM, int BN, int WM, int WN, int BK, int STAGES, bool USE_BULK, bool F32, bool FUSE, bool STRIDED>
__device__ __forceinline__ void prefill_tile_body(
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w,
        float scale, void* __restrict__ out, int M, int N, int K, int SK, int ldx, int group, int ldy) {
    using T = PrefillTile<BM, BN, WM, WN, BK, STAGES, USE_BULK>;
    extern __shared__ __align__(128) unsigned char buf[];
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int wm = warp / WN, wn = warp % WN;
    const int KG = K / GS;
    const int steps = K / BK;
    const int slice_groups = steps / SK;
    const int per = FUSE ? steps : slice_groups;
    const int2 at = tile_of(static_cast<int>(blockIdx.x), M, N, BM, BN, group);
    const int m0 = at.x, n0 = at.y;

    [[maybe_unused]] uint64_t* ready = reinterpret_cast<uint64_t*>(buf + STAGES * T::STAGE);
#if __CUDA_ARCH__ >= 1200
    if constexpr (USE_BULK) {
        if (tid == 0) {
#pragma unroll
            for (int s = 0; s < STAGES; ++s)
                asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem(ready + s)) : "memory");
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        }
        __syncthreads();
    }
#endif

    auto stage = [&](int s) { return buf + s * T::STAGE; };
    auto load = [&](int s, int g) {
        unsigned char* p = stage(s);
#pragma unroll
        for (int c = tid; c < BM * T::CHUNKS; c += T::THREADS) {
            const int r = c / T::CHUNKS, ch = c % T::CHUNKS;
            const int row = min(m0 + r, M - 1);
            cp16z(p + r * T::ROW + swz<T::CHUNKS>(r, ch) * 16,
                  x + static_cast<size_t>(row) * ldx + g * BK + ch * 8,
                  m0 + r < M);
        }
        unsigned char* pw = p + T::X;
#if __CUDA_ARCH__ >= 1200
        if constexpr (USE_BULK) {
            if (tid == 0) {
                const uint32_t bar = smem(ready + s);
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                             :: "r"(bar), "r"(T::W) : "memory");
#pragma unroll
                for (int t = 0; t < BN / 64; ++t) {
                    const void* src = w + (static_cast<size_t>(n0 / 64 + t) * KG + g) * TILE_BYTES;
                    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                                 :: "r"(smem(pw + t * TILE_BYTES)), "l"(src), "r"(TILE_BYTES), "r"(bar) : "memory");
                }
            }
            return;
        }
#endif
        if constexpr (BK == 32) {
            constexpr int FRAG_BYTES = 32 * 8, HALF_BYTES = 2 * FRAG_BYTES;
            for (int c = tid; c < T::W / 16; c += T::THREADS) {
                const int t = c / (8 * HALF_BYTES / 16), off = c % (8 * HALF_BYTES / 16);
                const int jj = off / (HALF_BYTES / 16), pair = off % (HALF_BYTES / 16);
                const size_t src = (static_cast<size_t>(n0 / 64 + t) * KG + g / 2) * TILE_BYTES;
                cp16(pw + c * 16, w + src + jj * 2 * HALF_BYTES + (g & 1) * HALF_BYTES + pair * 16);
            }
        } else {
            constexpr int T16 = TILE_BYTES / 16;
            for (int c = tid; c < T::W / 16; c += T::THREADS) {
                const int t = c / T16, off = c % T16;
                cp16(pw + c * 16, w + (static_cast<size_t>(n0 / 64 + t) * KG + g) * TILE_BYTES + off * 16);
            }
        }
    };

    float acc[T::MT][T::NT][4];
    float tot[FUSE ? T::MT : 1][FUSE ? T::NT : 1][4];
#pragma unroll
    for (int i = 0; i < T::MT; ++i)
#pragma unroll
        for (int j = 0; j < T::NT; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                acc[i][j][e] = 0.0f;
                if constexpr (FUSE) tot[i][j][e] = -0.0f;
            }

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < per) load(s, s);
        commit();
    }

    int slice_rem = slice_groups;
    for (int it = 0; it < per; ++it) {
        if constexpr (FUSE) {
            if (slice_rem == 0) {
                slice_rem = slice_groups;
#pragma unroll
                for (int i = 0; i < T::MT; ++i)
#pragma unroll
                    for (int j = 0; j < T::NT; ++j)
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            tot[i][j][e] = tot[i][j][e] + acc[i][j][e];
                            acc[i][j][e] = 0.0f;
                        }
            }
            --slice_rem;
        }
        wait<STAGES - 2>();
#if __CUDA_ARCH__ >= 1200
        if constexpr (USE_BULK) {
            const uint32_t bar = smem(ready + it % STAGES), phase = (it / STAGES) & 1;
            asm volatile("{ .reg .pred done; WAIT: mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1;"
                         " @!done bra WAIT; }" :: "r"(bar), "r"(phase) : "memory");
        }
#endif
        __syncthreads();
        const int next = it + STAGES - 1;
        if (next < per) load(next % STAGES, next);
        commit();

        const unsigned char* p = stage(it % STAGES);
        const uint2* pw2 = reinterpret_cast<const uint2*>(p + T::X);
        const int ch_lane = lane >> 4;
#pragma unroll
        for (int kt = 0; kt < BK / 16; ++kt) {
            uint32_t a[T::MT][4];
#pragma unroll
            for (int i = 0; i < T::MT; ++i) {
                const int r = wm * (BM / WM) + i * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                ldmatrix4(a[i], p + r * T::ROW + swz<T::CHUNKS>(r, kt * 2 + ch_lane) * 16);
            }
#pragma unroll
            for (int j = 0; j < T::NT; ++j) {
                const uint2 v = pw2[((wn * T::NT + j) * (BK / 16) + kt) * 32 + lane];
#pragma unroll
                for (int i = 0; i < T::MT; ++i) mma(acc[i][j], a[i], v.x, v.y);
            }
        }
    }
    wait<0>();
    __syncthreads();

    if constexpr (FUSE) {
        if (SK > 1) {
#pragma unroll
            for (int i = 0; i < T::MT; ++i)
#pragma unroll
                for (int j = 0; j < T::NT; ++j)
#pragma unroll
                    for (int e = 0; e < 4; ++e) acc[i][j][e] = tot[i][j][e] + acc[i][j][e];
        }
    }

    const int stride = STRIDED ? ldy : N;
#pragma unroll
    for (int i = 0; i < T::MT; ++i)
#pragma unroll
        for (int j = 0; j < T::NT; ++j) {
            const int col = n0 + wn * (BN / WN) + j * 8 + (lane & 3) * 2;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = m0 + wm * (BM / WM) + i * 16 + (lane >> 2) + h * 8;
                if (row >= M) continue;
                const float v0 = acc[i][j][2 * h] * scale, v1 = acc[i][j][2 * h + 1] * scale;
                if constexpr (F32) {
                    float* dst = reinterpret_cast<float*>(out) + static_cast<size_t>(row) * stride + col;
                    if (col < N) dst[0] = v0;
                    if (col + 1 < N) dst[1] = v1;
                } else {
                    __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(out) + static_cast<size_t>(row) * stride + col;
                    if (col + 1 < N && (N & 1) == 0)
                        *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(v0, v1);
                    else {
                        if (col < N) dst[0] = __float2bfloat16_rn(v0);
                        if (col + 1 < N) dst[1] = __float2bfloat16_rn(v1);
                    }
                }
            }
        }
}

}  // namespace tf_qmmf_sm120

extern "C" __global__ void __launch_bounds__(256, 3) tf_qmmf_sm120_narrow8_bm16_wk8_s2_f32(
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w,
        float scale, float* __restrict__ out, int M, int N, int K, int SK, int ldx) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    tf_qmmf_sm120::narrow8_fuse_ldgw_f32_body<16, 8, 2>(x, w, scale, out, M, N, K, SK, ldx);
#endif
}

extern "C" __global__ void __launch_bounds__(128, 4) tf_qmmf_sm120_narrow8_bm16_wk4_s3_f32(
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w,
        float scale, float* __restrict__ out, int M, int N, int K, int SK, int ldx) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    tf_qmmf_sm120::narrow8_fuse_ldgw_f32_body<16, 4, 3>(x, w, scale, out, M, N, K, SK, ldx);
#endif
}

extern "C" __global__ void __launch_bounds__(256, 1) tf_qmmf_sm120_prompt_128x128_s3_bulk_0sp_bf16(
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
        float scale, void* __restrict__ out, float* __restrict__ part, int M, int N, int K, int SK, int npad, int ldx,
        int group) {
    (void)bs;
    (void)part;
    (void)npad;
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    tf_qmmf_sm120::prefill_tile_body<128, 128, 2, 4, 64, 3, true, false, true, false>(
        x, w, scale, out, M, N, K, SK, ldx, group, N);
#endif
}

extern "C" __global__ void __launch_bounds__(256, 1) tf_qmmf_sm120_prompt_128x128_s3_bulk_0sp_f32(
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
        float scale, void* __restrict__ out, float* __restrict__ part, int M, int N, int K, int SK, int npad, int ldx,
        int group) {
    (void)bs;
    (void)part;
    (void)npad;
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    tf_qmmf_sm120::prefill_tile_body<128, 128, 2, 4, 64, 3, true, true, true, false>(
        x, w, scale, out, M, N, K, SK, ldx, group, N);
#endif
}

extern "C" __global__ void __launch_bounds__(256, 2) tf_qmmf_sm120_shared_128x128_k32_s3(
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, float scale, float* __restrict__ out,
        int M, int N, int K, int npad, int ldx, int group, int ldy) {
    (void)npad;
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    tf_qmmf_sm120::prefill_tile_body<128, 128, 2, 4, 32, 3, false, true, false, true>(
        x, w, scale, out, M, N, K, 1, ldx, group, ldy);
#endif
}
