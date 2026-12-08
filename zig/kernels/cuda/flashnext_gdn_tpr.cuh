// fn_gdn_rows' chain over a contiguous range of a layer's NV x DV state rows a block, TPR threads a state row
namespace gdn_tpr {
constexpr int DK = 128, DV = 128;
__device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ void cp16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(dst))), "l"(src));
}
__device__ __forceinline__ void cp8(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(dst))), "l"(src));
}
// a step's staged row: k of slots 0 and 1 (the range's one or two value heads' key heads), q of both, room for DV
constexpr int ROW = 4 * DK * 4 + DV * 4 + 16;
// warp_sum's tree over the 32 lane partials x[l'] (lane l = l' TPR + t): in-thread levels, then the threads' xor
template <int TPR>
__device__ __forceinline__ float tree(float (&x)[32 / TPR]) {
#pragma unroll
    for (int h = 16 / TPR; h >= 1; h >>= 1)
#pragma unroll
        for (int i = 0; i < h; ++i) x[i] = x[i] + x[i + h];
    float r = x[0];
#pragma unroll
    for (int m = TPR / 2; m >= 1; m >>= 1) r = r + __shfl_xor_sync(0xffffffffu, r, m);
    return r;
}
// NK key and NV value heads (a layer's 16 and 48, or one rank's 8 and 24), TPR threads a state row, STEPS rows a
template <int NK, int NV, int TPR, int STEPS, bool ST16, GdnStateFmt FMT = GdnStateFmt::Fp32>
__device__ __forceinline__ void chain(const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ v,
                                      const float* __restrict__ gb, const float* state_in, float* state_out, int rows,
                                      float* __restrict__ ys_out, int range) {
    constexpr int L = 32 / TPR;            // the lanes a thread holds
    constexpr int UN = DK + DV / 4 + 2;  // 16-byte copies a step: k, q of both slots, room for v; 8-byte g, beta of
    extern __shared__ __align__(16) unsigned char smem[];
    const int vu = range / 4;
    const int fr0 = blockIdx.x * range, fr1 = min(fr0 + range, NV * DV), hv0 = fr0 / DV, hv1 = (fr1 - 1) / DV;
    const int lrow = threadIdx.x / TPR, t = threadIdx.x % TPR;
    const bool live = lrow < range && fr0 + lrow < fr1;   // past the range's end: its last row again, not stored
    const int frow = live ? fr0 + lrow : fr1 - 1, j = frow / DV - hv0;
    const size_t sbase = (size_t)frow * DK;
    float s[L][4];
    if constexpr (FMT == GdnStateFmt::Fp16Scaled) {
        gdn_fp16s::load_row<NV, DV, DK, TPR, false>(state_in, frow, t, s);
    } else if constexpr (FMT == GdnStateFmt::Fp8Scaled) {
        gdn_fp8s::load_row<NV, DV, DK, TPR, false>(state_in, frow, t, s);
    } else {
#pragma unroll
        for (int l = 0; l < L; ++l)
#pragma unroll
            for (int i = 0; i < 4; ++i) s[l][i] = state_in[sbase + (l * TPR + t) * 4 + i];
    }
    auto load = [&](int buf, int r0) {
        unsigned char* base = smem + buf * STEPS * ROW;
        const int n = min(STEPS, rows - r0);
        for (int c = threadIdx.x; c < n * UN; c += blockDim.x) {
            const int r = c / UN, u = c % UN, rr = r0 + r;
            unsigned char* d = base + r * ROW;
            if (u < DK) {   // k slot 0, k slot 1, q slot 0, q slot 1: 32 copies each
                const int which = u >> 5, hk = ((which & 1) ? hv1 : hv0) / (NV / NK);
                cp16(d + which * DK * 4 + (u & 31) * 16, (which < 2 ? kn : qn) + ((size_t)rr * NK + hk) * DK + (u & 31) * 4);
            } else if (u < DK + DV / 4) {
                // v's columns from fr0, clamped to the row's last 16 bytes: the last block's range is short (12 of
                if (u - DK < vu) cp16(d + 4 * DK * 4 + (u - DK) * 16, v + (size_t)rr * NV * DV + min(fr0 + (u - DK) * 4, NV * DV - 4));
            } else {
                const int slot = u - DK - DV / 4;
                cp8(d + 4 * DK * 4 + DV * 4 + slot * 8, gb + ((size_t)rr * NV + (slot ? hv1 : hv0)) * 2);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    const int batches = (rows + STEPS - 1) / STEPS;
    if (batches > 0) load(0, 0);
    for (int bi = 0; bi < batches; ++bi) {
        if (bi + 1 < batches) {
            load((bi + 1) & 1, (bi + 1) * STEPS);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
        const unsigned char* base = smem + (bi & 1) * STEPS * ROW;
        const int r0 = bi * STEPS, n = min(STEPS, rows - r0);
        for (int rr = 0; rr < n; ++rr) {
            const unsigned char* d = base + rr * ROW;
            const unsigned char* kd = d + j * DK * 4;
            const unsigned char* qd = d + (2 + j) * DK * 4;
            const float vv = reinterpret_cast<const float*>(d + 4 * DK * 4)[frow - fr0];
            const float2 gbv = *reinterpret_cast<const float2*>(d + 4 * DK * 4 + DV * 4 + j * 8);
            const float g = gbv.x, beta = gbv.y;
            float x[L];
#pragma unroll
            for (int l = 0; l < L; ++l) {
                const float4 k4 = *reinterpret_cast<const float4*>(kd + (l * TPR + t) * 16);
                const float kk[4] = {k4.x, k4.y, k4.z, k4.w};
                float kv = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    s[l][i] = s[l][i] * g;
                    kv = kv + s[l][i] * kk[i];
                }
                x[l] = kv;
            }
            const float kv = tree<TPR>(x);
            const float delta = (vv - kv) * beta;
#pragma unroll
            for (int l = 0; l < L; ++l) {
                const float4 k4 = *reinterpret_cast<const float4*>(kd + (l * TPR + t) * 16);
                const float4 q4 = *reinterpret_cast<const float4*>(qd + (l * TPR + t) * 16);
                const float kk[4] = {k4.x, k4.y, k4.z, k4.w}, qq[4] = {q4.x, q4.y, q4.z, q4.w};
                float o = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    s[l][i] = s[l][i] + kk[i] * delta;
                    o = o + s[l][i] * qq[i];
                }
                x[l] = o;
            }
            const float o = bf(tree<TPR>(x));
            if (live && t == 0) ys_out[(size_t)(r0 + rr) * NV * DV + frow] = o;
        }
        __syncthreads();
    }
    if constexpr (FMT == GdnStateFmt::Fp16Scaled) {
        gdn_fp16s::store_row<NV, DV, DK, TPR, ST16>(state_out, frow, t, live, s);
    } else if constexpr (FMT == GdnStateFmt::Fp8Scaled) {
        gdn_fp8s::store_row<NV, DV, DK, TPR, ST16>(state_out, frow, t, live, s);
    } else if (live) {
#pragma unroll
        for (int l = 0; l < L; ++l) {
            if (ST16) {
                *reinterpret_cast<float4*>(state_out + sbase + (l * TPR + t) * 4) = make_float4(s[l][0], s[l][1], s[l][2], s[l][3]);
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) state_out[sbase + (l * TPR + t) * 4 + i] = s[l][i];
            }
        }
    }
}

__device__ __forceinline__ float4 ldcs_f4(const float* p) {
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ void stcs_f4(float* p, float4 v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
}

template <int NV, int MAX_ROWS>
__device__ __forceinline__ void step_tpr4_kh48(float (&s)[8][4], const unsigned char* d, int lrow, int t, int j,
                                               int fr0, float* __restrict__ ys_out, int row_idx) {
    constexpr int TPR = 4;
    constexpr int L = 8;
    const float4* kd4 = reinterpret_cast<const float4*>(d);
    const float4* qd4 = reinterpret_cast<const float4*>(d + DK * 4);
    const float vv = reinterpret_cast<const float*>(d + 2 * DK * 4)[lrow];
    const float2 gbv = *reinterpret_cast<const float2*>(d + 2 * DK * 4 + MAX_ROWS * 4 + j * 8);
    const float g = gbv.x;
    const float beta = gbv.y;

    float4 k4[L];
#pragma unroll
    for (int l = 0; l < L; ++l) k4[l] = kd4[l * TPR + t];
#pragma unroll
    for (int l = 0; l < L; ++l) {
        s[l][0] = s[l][0] * g;
        s[l][1] = s[l][1] * g;
        s[l][2] = s[l][2] * g;
        s[l][3] = s[l][3] * g;
    }
    float x[L], p1[L];
#pragma unroll
    for (int l = 0; l < L; ++l) {
        x[l] = s[l][0] * k4[l].x;
        p1[l] = s[l][1] * k4[l].y;
    }
#pragma unroll
    for (int l = 0; l < L; ++l) x[l] = x[l] + p1[l];
#pragma unroll
    for (int l = 0; l < L; ++l) p1[l] = s[l][2] * k4[l].z;
#pragma unroll
    for (int l = 0; l < L; ++l) x[l] = x[l] + p1[l];
#pragma unroll
    for (int l = 0; l < L; ++l) p1[l] = s[l][3] * k4[l].w;
#pragma unroll
    for (int l = 0; l < L; ++l) x[l] = x[l] + p1[l];

    const float kv = tree<TPR>(x) + 0.0f;
    const float delta = (vv - kv) * beta;

    float4 q4[L];
#pragma unroll
    for (int l = 0; l < L; ++l) q4[l] = qd4[l * TPR + t];
#pragma unroll
    for (int l = 0; l < L; ++l) {
        s[l][0] = s[l][0] + k4[l].x * delta;
        s[l][1] = s[l][1] + k4[l].y * delta;
        s[l][2] = s[l][2] + k4[l].z * delta;
        s[l][3] = s[l][3] + k4[l].w * delta;
    }
#pragma unroll
    for (int l = 0; l < L; ++l) {
        x[l] = s[l][0] * q4[l].x;
        p1[l] = s[l][1] * q4[l].y;
    }
#pragma unroll
    for (int l = 0; l < L; ++l) x[l] = x[l] + p1[l];
#pragma unroll
    for (int l = 0; l < L; ++l) p1[l] = s[l][2] * q4[l].z;
#pragma unroll
    for (int l = 0; l < L; ++l) x[l] = x[l] + p1[l];
#pragma unroll
    for (int l = 0; l < L; ++l) p1[l] = s[l][3] * q4[l].w;
#pragma unroll
    for (int l = 0; l < L; ++l) x[l] = x[l] + p1[l];

    const float o = bf(tree<TPR>(x) + 0.0f);
    if (t == 0) ys_out[(size_t)row_idx * NV * DV + fr0 + lrow] = o;
}

// 48-SM adapted key-head-aligned register/SMEM-resident scan for Qwen4-35B-A3B (NK=16, NV=32):
// 16 key heads x 3 CTAs/key-head = 48 CTAs (1 CTA/SM, 0 idle SMs); 256 state rows/key-head split
// as 88 + 80 + 88 (exact warp multiples at TPR=4, 0 warps crossing value-head boundary, 1 k+q slot
// in SMEM -> 2x lower L2 k+q traffic, STEPS=32 double-buffered = 89,088 B <= 99 KiB, UNROLL=16,
// bit-identical FP32 --fmad=false order to fn_gdn_chain_tpr_short).
template <int NK, int NV, int STEPS, int UNROLL, GdnStateFmt FMT = GdnStateFmt::Fp32>
__device__ __forceinline__ void chain_kh48(const float* __restrict__ qn, const float* __restrict__ kn,
                                           const float* __restrict__ v, const float* __restrict__ gb,
                                           const float* state_in, float* state_out, int rows,
                                           float* __restrict__ ys_out) {
    constexpr int TPR = 4;
    constexpr int L = 8;
    constexpr int MAX_ROWS = 88;
    constexpr int THREADS = MAX_ROWS * TPR;              // 352 threads (11 warps)
    constexpr int ROW_KH = 2 * DK * 4 + MAX_ROWS * 4 + 16;  // 1,392 B (16B aligned)
    extern __shared__ __align__(16) unsigned char smem[];

    const int hk = blockIdx.x / 3;
    const int sub = blockIdx.x % 3;
    const int hv0 = hk * 2;
    const int hv1 = hv0 + 1;
    const int fr0 = (sub == 0) ? (hv0 * DV) : (sub == 1 ? (hv0 * DV + 88) : (hv1 * DV + 40));
    const int n_rows = (sub == 1) ? 80 : 88;
    const int nq = n_rows >> 2;

    const int lrow = threadIdx.x >> 2;
    const int t = threadIdx.x & 3;
    const int warp = threadIdx.x >> 5;
    const bool warp_live = (warp * 8) < n_rows;
    const int j = (sub == 0) ? 0 : (sub == 2 ? 1 : (warp >= 5 ? 1 : 0));

    const bool a16_in = (reinterpret_cast<uintptr_t>(state_in) & 15) == 0;
    const bool a16_out = (reinterpret_cast<uintptr_t>(state_out) & 15) == 0;

    float s[L][4];
    if (warp_live) {
        if constexpr (FMT == GdnStateFmt::Fp16Scaled) {
            gdn_fp16s::load_row<NV, DV, DK, TPR, true>(state_in, fr0 + lrow, t, s);
        } else if constexpr (FMT == GdnStateFmt::Fp8Scaled) {
            gdn_fp8s::load_row<NV, DV, DK, TPR, true>(state_in, fr0 + lrow, t, s);
        } else {
            const size_t sbase = (size_t)(fr0 + lrow) * DK;
#pragma unroll
            for (int l = 0; l < L; ++l) {
                if (a16_in) {
                    const float4 a = ldcs_f4(state_in + sbase + (l * TPR + t) * 4);
                    s[l][0] = a.x;
                    s[l][1] = a.y;
                    s[l][2] = a.z;
                    s[l][3] = a.w;
                } else {
#pragma unroll
                    for (int i = 0; i < 4; ++i) s[l][i] = state_in[sbase + (l * TPR + t) * 4 + i];
                }
            }
        }
    }

    auto load = [&](int buf, int r0) {
        unsigned char* base = smem + buf * STEPS * ROW_KH;
        const int n = min(STEPS, rows - r0);
        for (int c = threadIdx.x; c < (n << 6); c += THREADS) {
            const int r = c >> 6;
            const int u = c & 63;
            const int rr = r0 + r;
            cp16(base + r * ROW_KH + u * 16, (u < 32 ? kn : qn) + ((size_t)rr * NK + hk) * DK + (u & 31) * 4);
        }
        for (int c = threadIdx.x; c < (n << 5); c += THREADS) {
            const int r = c >> 5;
            const int u = c & 31;
            const int rr = r0 + r;
            if (u < nq) {
                cp16(base + r * ROW_KH + 2 * DK * 4 + u * 16, v + (size_t)rr * NV * DV + fr0 + u * 4);
            } else if (u < nq + 2) {
                const int slot = u - nq;
                cp8(base + r * ROW_KH + 2 * DK * 4 + MAX_ROWS * 4 + slot * 8,
                    gb + ((size_t)rr * NV + (slot ? hv1 : hv0)) * 2);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    const int batches = (rows + STEPS - 1) / STEPS;
    if (batches > 0) load(0, 0);

    for (int bi = 0; bi < batches; ++bi) {
        if (bi + 1 < batches) {
            load((bi + 1) & 1, (bi + 1) * STEPS);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();

        const unsigned char* base = smem + (bi & 1) * STEPS * ROW_KH;
        const int r0 = bi * STEPS;
        const int n = min(STEPS, rows - r0);

        if (warp_live) {
            int rr = 0;
            for (; rr + UNROLL <= n; rr += UNROLL) {
#pragma unroll
                for (int u = 0; u < UNROLL; ++u) {
                    step_tpr4_kh48<NV, MAX_ROWS>(s, base + (rr + u) * ROW_KH, lrow, t, j, fr0, ys_out, r0 + rr + u);
                }
            }
            for (; rr < n; ++rr) {
                step_tpr4_kh48<NV, MAX_ROWS>(s, base + rr * ROW_KH, lrow, t, j, fr0, ys_out, r0 + rr);
            }
        }
        __syncthreads();
    }

    if (warp_live) {
        if constexpr (FMT == GdnStateFmt::Fp16Scaled) {
            gdn_fp16s::store_row<NV, DV, DK, TPR, true>(state_out, fr0 + lrow, t, true, s);
        } else if constexpr (FMT == GdnStateFmt::Fp8Scaled) {
            gdn_fp8s::store_row<NV, DV, DK, TPR, true>(state_out, fr0 + lrow, t, true, s);
        } else {
            const size_t sbase = (size_t)(fr0 + lrow) * DK;
#pragma unroll
            for (int l = 0; l < L; ++l) {
                if (a16_out) {
                    stcs_f4(state_out + sbase + (l * TPR + t) * 4,
                            make_float4(s[l][0], s[l][1], s[l][2], s[l][3]));
                } else {
#pragma unroll
                    for (int i = 0; i < 4; ++i) state_out[sbase + (l * TPR + t) * 4 + i] = s[l][i];
                }
            }
        }
    }
}

template <int MAX_ROWS>
__device__ __forceinline__ __nv_bfloat16 step_tpr4_kh_bf16_ret(float (&s)[8][4], const unsigned char* d, int lrow, int t, int j) {
    constexpr int TPR = 4;
    constexpr int L = 8;
    const float4* kd4 = reinterpret_cast<const float4*>(d);
    const float4* qd4 = reinterpret_cast<const float4*>(d + DK * 4);
    const float vv = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(d + 2 * DK * 4)[lrow]);
    const float2 gbv = *reinterpret_cast<const float2*>(d + 2 * DK * 4 + MAX_ROWS * 2 + j * 8);
    const float g = gbv.x;
    const float beta = gbv.y;

    float4 k4[L];
#pragma unroll
    for (int l = 0; l < L; ++l) k4[l] = kd4[l * TPR + t];
#pragma unroll
    for (int l = 0; l < L; ++l) {
        s[l][0] = s[l][0] * g;
        s[l][1] = s[l][1] * g;
        s[l][2] = s[l][2] * g;
        s[l][3] = s[l][3] * g;
    }
    float x[L], p1[L];
#pragma unroll
    for (int l = 0; l < L; ++l) {
        x[l] = s[l][0] * k4[l].x;
        p1[l] = s[l][1] * k4[l].y;
    }
#pragma unroll
    for (int l = 0; l < L; ++l) x[l] = x[l] + p1[l];
#pragma unroll
    for (int l = 0; l < L; ++l) p1[l] = s[l][2] * k4[l].z;
#pragma unroll
    for (int l = 0; l < L; ++l) x[l] = x[l] + p1[l];
#pragma unroll
    for (int l = 0; l < L; ++l) p1[l] = s[l][3] * k4[l].w;
#pragma unroll
    for (int l = 0; l < L; ++l) x[l] = x[l] + p1[l];

    const float kv = tree<TPR>(x) + 0.0f;
    const float delta = (vv - kv) * beta;

    float4 q4[L];
#pragma unroll
    for (int l = 0; l < L; ++l) q4[l] = qd4[l * TPR + t];
#pragma unroll
    for (int l = 0; l < L; ++l) {
        s[l][0] = s[l][0] + k4[l].x * delta;
        s[l][1] = s[l][1] + k4[l].y * delta;
        s[l][2] = s[l][2] + k4[l].z * delta;
        s[l][3] = s[l][3] + k4[l].w * delta;
    }
#pragma unroll
    for (int l = 0; l < L; ++l) {
        x[l] = s[l][0] * q4[l].x;
        p1[l] = s[l][1] * q4[l].y;
    }
#pragma unroll
    for (int l = 0; l < L; ++l) x[l] = x[l] + p1[l];
#pragma unroll
    for (int l = 0; l < L; ++l) p1[l] = s[l][2] * q4[l].z;
#pragma unroll
    for (int l = 0; l < L; ++l) x[l] = x[l] + p1[l];
#pragma unroll
    for (int l = 0; l < L; ++l) p1[l] = s[l][3] * q4[l].w;
#pragma unroll
    for (int l = 0; l < L; ++l) x[l] = x[l] + p1[l];

    return __float2bfloat16_rn(tree<TPR>(x) + 0.0f);
}

// 48-SM key-head-aligned exact-order (--fmad=false, KL=0) scan with BF16 v input and
// double-buffered coalesced L2-cached BF16 ys_out staging (GB10 sm_121a, 89,088 B SMEM <= 99 KiB).
template <int NK, int NV, int STEPS, int UNROLL>
__device__ __forceinline__ void chain_kh48_bf16(const float* __restrict__ qn, const float* __restrict__ kn,
                                                const __nv_bfloat16* __restrict__ v, const float* __restrict__ gb,
                                                const float* state_in, float* state_out, int rows,
                                                __nv_bfloat16* __restrict__ ys_out) {
    constexpr int TPR = 4;
    constexpr int L = 8;
    constexpr int MAX_ROWS = 88;
    constexpr int THREADS = MAX_ROWS * TPR;                      // 352 threads (11 warps)
    constexpr int ROW_KH_BF16 = 2 * DK * 4 + MAX_ROWS * 2 + 16;  // 1,216 B (16B aligned)
    extern __shared__ __align__(16) unsigned char smem[];
    __nv_bfloat16* ys_smem = reinterpret_cast<__nv_bfloat16*>(smem + 2 * STEPS * ROW_KH_BF16);

    const int hk = blockIdx.x / 3;
    const int sub = blockIdx.x % 3;
    const int hv0 = hk * 2;
    const int hv1 = hv0 + 1;
    const int fr0 = (sub == 0) ? (hv0 * DV) : (sub == 1 ? (hv0 * DV + 88) : (hv1 * DV + 40));
    const int n_rows = (sub == 1) ? 80 : 88;
    const int nq = n_rows >> 3;

    const int lrow = threadIdx.x >> 2;
    const int t = threadIdx.x & 3;
    const int warp = threadIdx.x >> 5;
    const bool warp_live = (warp * 8) < n_rows;
    const int j = (sub == 0) ? 0 : (sub == 2 ? 1 : (warp >= 5 ? 1 : 0));

    const int flush_rr = threadIdx.x / nq;
    const int flush_u = threadIdx.x - flush_rr * nq;

    const bool a16_in = (reinterpret_cast<uintptr_t>(state_in) & 15) == 0;
    const bool a16_out = (reinterpret_cast<uintptr_t>(state_out) & 15) == 0;

    float s[L][4];
    if (warp_live) {
        const size_t sbase = (size_t)(fr0 + lrow) * DK;
#pragma unroll
        for (int l = 0; l < L; ++l) {
            if (a16_in) {
                const float4 a = ldcs_f4(state_in + sbase + (l * TPR + t) * 4);
                s[l][0] = a.x; s[l][1] = a.y; s[l][2] = a.z; s[l][3] = a.w;
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) s[l][i] = state_in[sbase + (l * TPR + t) * 4 + i];
            }
        }
    }

    auto load = [&](int buf, int r0) {
        unsigned char* base = smem + buf * STEPS * ROW_KH_BF16;
        const int n = min(STEPS, rows - r0);
        for (int c = threadIdx.x; c < (n << 6); c += THREADS) {
            const int r = c >> 6;
            const int u = c & 63;
            const int rr = r0 + r;
            cp16(base + r * ROW_KH_BF16 + u * 16, (u < 32 ? kn : qn) + ((size_t)rr * NK + hk) * DK + (u & 31) * 4);
        }
        for (int c = threadIdx.x; c < (n << 4); c += THREADS) {
            const int r = c >> 4;
            const int u = c & 15;
            const int rr = r0 + r;
            if (u < nq) {
                cp16(base + r * ROW_KH_BF16 + 2 * DK * 4 + u * 16, v + (size_t)rr * NV * DV + fr0 + u * 8);
            } else if (u < nq + 2) {
                const int slot = u - nq;
                cp8(base + r * ROW_KH_BF16 + 2 * DK * 4 + MAX_ROWS * 2 + slot * 8,
                    gb + ((size_t)rr * NV + (slot ? hv1 : hv0)) * 2);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    auto flush_ys = [&](int buf, int prev_r0, int prev_n) {
        if (flush_rr < prev_n) {
            const __nv_bfloat16* prev_ys = ys_smem + buf * STEPS * MAX_ROWS;
            const uint4 v4 = reinterpret_cast<const uint4*>(prev_ys + flush_rr * MAX_ROWS)[flush_u];
            reinterpret_cast<uint4*>(ys_out + (size_t)(prev_r0 + flush_rr) * NV * DV + fr0)[flush_u] = v4;
        }
    };

    const int batches = (rows + STEPS - 1) / STEPS;
    if (batches > 0) load(0, 0);

    for (int bi = 0; bi < batches; ++bi) {
        if (bi + 1 < batches) {
            load((bi + 1) & 1, (bi + 1) * STEPS);
            if (bi > 0) flush_ys((bi - 1) & 1, (bi - 1) * STEPS, STEPS);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            if (bi > 0) flush_ys((bi - 1) & 1, (bi - 1) * STEPS, STEPS);
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();

        const unsigned char* base = smem + (bi & 1) * STEPS * ROW_KH_BF16;
        __nv_bfloat16* ys_cur = ys_smem + (bi & 1) * STEPS * MAX_ROWS;
        const int r0 = bi * STEPS;
        const int n = min(STEPS, rows - r0);

        if (warp_live) {
            int rr = 0;
            for (; rr + UNROLL <= n; rr += UNROLL) {
                __nv_bfloat16 ob[UNROLL];
#pragma unroll
                for (int u = 0; u < UNROLL; ++u) {
                    ob[u] = step_tpr4_kh_bf16_ret<MAX_ROWS>(s, base + (rr + u) * ROW_KH_BF16, lrow, t, j);
                }
                if (t == 0) {
#pragma unroll
                    for (int u = 0; u < UNROLL; ++u) ys_cur[(rr + u) * MAX_ROWS + lrow] = ob[u];
                }
            }
            for (; rr < n; ++rr) {
                const __nv_bfloat16 o = step_tpr4_kh_bf16_ret<MAX_ROWS>(s, base + rr * ROW_KH_BF16, lrow, t, j);
                if (t == 0) ys_cur[rr * MAX_ROWS + lrow] = o;
            }
        }
        __syncthreads();
    }

    if (batches > 0) {
        const int last_bi = batches - 1;
        const int last_r0 = last_bi * STEPS;
        flush_ys(last_bi & 1, last_r0, rows - last_r0);
    }

    if (warp_live) {
        const size_t sbase = (size_t)(fr0 + lrow) * DK;
#pragma unroll
        for (int l = 0; l < L; ++l) {
            if (a16_out) {
                stcs_f4(state_out + sbase + (l * TPR + t) * 4,
                        make_float4(s[l][0], s[l][1], s[l][2], s[l][3]));
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) state_out[sbase + (l * TPR + t) * 4 + i] = s[l][i];
            }
        }
    }
}

// Generalized single-key-head exact-order (--fmad=false, KL=0) BF16-intermediate GDN prefill scan
// for sm_120+ GPUs (sms >= 64: PRO 4500 82 SMs cpk=5, RTX 5090 170 SMs cpk=10, PRO 6000 188 SMs cpk=11):
// - 16 key heads x cpk CTAs/key-head (1 wave, 4 <= cpk <= 32), warp-aligned 8-row units (16B aligned fr0/n_rows)
// - MAX_ROWS = 64 -> ROW_KH_BF16 = 1,168 B, total SMEM = 82,944 B (81.0 KiB <= 99 KiB)
// - Register-buffered ob[16] + overlapped coalesced L2-cached uint4 BF16 ys_out flush (1 store/thread/batch)
template <int NK, int NV, int MAX_ROWS, int STEPS, int UNROLL>
__device__ __forceinline__ void chain_kh_bf16(const float* __restrict__ qn, const float* __restrict__ kn,
                                              const __nv_bfloat16* __restrict__ v, const float* __restrict__ gb,
                                              const float* state_in, float* state_out, int rows,
                                              __nv_bfloat16* __restrict__ ys_out, int cpk) {
    constexpr int TPR = 4;
    constexpr int L = 8;
    constexpr int ROW_KH_BF16 = 2 * DK * 4 + MAX_ROWS * 2 + 16;  // 1,168 B (16B aligned)
    extern __shared__ __align__(16) unsigned char smem[];
    __nv_bfloat16* ys_smem = reinterpret_cast<__nv_bfloat16*>(smem + 2 * STEPS * ROW_KH_BF16);

    const int hk = blockIdx.x / cpk;
    const int sub = blockIdx.x - hk * cpk;
    const int hv0 = hk * 2;
    const int hv1 = hv0 + 1;
    const int base_u = 32 / cpk;
    const int rem_u = 32 - base_u * cpk;
    const int u0 = sub * base_u + (sub < rem_u ? sub : rem_u);
    const int nq = base_u + (sub < rem_u ? 1 : 0);
    const int fr0 = hv0 * DV + (u0 << 3);
    const int n_rows = nq << 3;

    const int lrow = threadIdx.x >> 2;
    const int t = threadIdx.x & 3;
    const int warp = threadIdx.x >> 5;
    const bool warp_live = warp < nq;
    const int j = ((u0 + warp) >= 16) ? 1 : 0;

    const int flush_rr = threadIdx.x / nq;
    const int flush_u = threadIdx.x - flush_rr * nq;

    const bool a16_in = (reinterpret_cast<uintptr_t>(state_in) & 15) == 0;
    const bool a16_out = (reinterpret_cast<uintptr_t>(state_out) & 15) == 0;

    float s[L][4];
    if (warp_live) {
        const size_t sbase = (size_t)(fr0 + lrow) * DK;
#pragma unroll
        for (int l = 0; l < L; ++l) {
            if (a16_in) {
                const float4 a = ldcs_f4(state_in + sbase + (l * TPR + t) * 4);
                s[l][0] = a.x; s[l][1] = a.y; s[l][2] = a.z; s[l][3] = a.w;
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) s[l][i] = state_in[sbase + (l * TPR + t) * 4 + i];
            }
        }
    }

    auto load = [&](int buf, int r0) {
        unsigned char* base = smem + buf * STEPS * ROW_KH_BF16;
        const int n = min(STEPS, rows - r0);
        for (int c = threadIdx.x; c < (n << 6); c += blockDim.x) {
            const int r = c >> 6;
            const int u = c & 63;
            const int rr = r0 + r;
            cp16(base + r * ROW_KH_BF16 + u * 16, (u < 32 ? kn : qn) + ((size_t)rr * NK + hk) * DK + (u & 31) * 4);
        }
        for (int c = threadIdx.x; c < (n << 4); c += blockDim.x) {
            const int r = c >> 4;
            const int u = c & 15;
            const int rr = r0 + r;
            if (u < nq) {
                cp16(base + r * ROW_KH_BF16 + 2 * DK * 4 + u * 16, v + (size_t)rr * NV * DV + fr0 + u * 8);
            } else if (u < nq + 2) {
                const int slot = u - nq;
                cp8(base + r * ROW_KH_BF16 + 2 * DK * 4 + MAX_ROWS * 2 + slot * 8,
                    gb + ((size_t)rr * NV + (slot ? hv1 : hv0)) * 2);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    auto flush_ys = [&](int buf, int prev_r0, int prev_n) {
        if (flush_rr < prev_n) {
            const __nv_bfloat16* prev_ys = ys_smem + buf * STEPS * MAX_ROWS;
            const uint4 v4 = reinterpret_cast<const uint4*>(prev_ys + flush_rr * MAX_ROWS)[flush_u];
            reinterpret_cast<uint4*>(ys_out + (size_t)(prev_r0 + flush_rr) * NV * DV + fr0)[flush_u] = v4;
        }
    };

    const int batches = (rows + STEPS - 1) / STEPS;
    if (batches > 0) load(0, 0);

    for (int bi = 0; bi < batches; ++bi) {
        if (bi + 1 < batches) {
            load((bi + 1) & 1, (bi + 1) * STEPS);
            if (bi > 0) flush_ys((bi - 1) & 1, (bi - 1) * STEPS, STEPS);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            if (bi > 0) flush_ys((bi - 1) & 1, (bi - 1) * STEPS, STEPS);
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();

        const unsigned char* base = smem + (bi & 1) * STEPS * ROW_KH_BF16;
        __nv_bfloat16* ys_cur = ys_smem + (bi & 1) * STEPS * MAX_ROWS;
        const int r0 = bi * STEPS;
        const int n = min(STEPS, rows - r0);

        if (warp_live) {
            int rr = 0;
            for (; rr + UNROLL <= n; rr += UNROLL) {
                __nv_bfloat16 ob[UNROLL];
#pragma unroll
                for (int u = 0; u < UNROLL; ++u) {
                    ob[u] = step_tpr4_kh_bf16_ret<MAX_ROWS>(s, base + (rr + u) * ROW_KH_BF16, lrow, t, j);
                }
                if (t == 0) {
#pragma unroll
                    for (int u = 0; u < UNROLL; ++u) ys_cur[(rr + u) * MAX_ROWS + lrow] = ob[u];
                }
            }
            for (; rr < n; ++rr) {
                const __nv_bfloat16 o = step_tpr4_kh_bf16_ret<MAX_ROWS>(s, base + rr * ROW_KH_BF16, lrow, t, j);
                if (t == 0) ys_cur[rr * MAX_ROWS + lrow] = o;
            }
        }
        __syncthreads();
    }

    if (batches > 0) {
        const int last_bi = batches - 1;
        const int last_r0 = last_bi * STEPS;
        flush_ys(last_bi & 1, last_r0, rows - last_r0);
    }

    if (warp_live) {
        const size_t sbase = (size_t)(fr0 + lrow) * DK;
#pragma unroll
        for (int l = 0; l < L; ++l) {
            if (a16_out) {
                stcs_f4(state_out + sbase + (l * TPR + t) * 4,
                        make_float4(s[l][0], s[l][1], s[l][2], s[l][3]));
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) state_out[sbase + (l * TPR + t) * 4 + i] = s[l][i];
            }
        }
    }
}
}  // namespace gdn_tpr

// The prompt chain on four threads a state row, a contiguous range of the layer's 48 x 128 state rows a block, the
extern "C" __global__ void __launch_bounds__(4 * gdn_tpr::DV) fn_gdn_chain_tpr(const float* qn, const float* kn, const float* v,
                                                                              const float* gb, const float* state_in,
                                                                              float* state_out, int rows, float* ys_out,
                                                                              int range) {
    gdn_tpr::chain<16, FN_GDN_VALUE_HEADS, 4, 16, false>(qn, kn, v, gb, state_in, state_out, rows, ys_out, range);
}

// fn_gdn_chain_tpr on one rank's 8 key and 24 value heads.
extern "C" __global__ void __launch_bounds__(4 * gdn_tpr::DV) fn_gdn_chain_tpr_h8(const float* qn, const float* kn, const float* v,
                                                                                 const float* gb, const float* state_in,
                                                                                 float* state_out, int rows, float* ys_out,
                                                                                 int range) {
    gdn_tpr::chain<8, 24, 4, 16, false>(qn, kn, v, gb, state_in, state_out, rows, ys_out, range);
}

// fn_gdn_chain_tpr with 16-byte state stores, where cuda_batch_state.chainTprShort says.
extern "C" __global__ void __launch_bounds__(4 * gdn_tpr::DV) fn_gdn_chain_tpr_short(const float* qn, const float* kn, const float* v,
                                                                                    const float* gb, const float* state_in,
                                                                                    float* state_out, int rows, float* ys_out,
                                                                                    int range) {
    gdn_tpr::chain<16, FN_GDN_VALUE_HEADS, 4, 16, true>(qn, kn, v, gb, state_in, state_out, rows, ys_out, range);
}

// fn_gdn_chain_tpr_short adapted for 48-SM GPUs (GB10 sm_121a) with Qwen4-35B-A3B heads (NK=16, NV=32).
extern "C" __global__ void __launch_bounds__(352, 1) fn_gdn_chain_tpr_short_kh48(const float* qn, const float* kn,
                                                                                 const float* v, const float* gb,
                                                                                 const float* state_in,
                                                                                 float* state_out, int rows,
                                                                                 float* ys_out) {
    if constexpr (FN_GDN_VALUE_HEADS == 32) {
        gdn_tpr::chain_kh48<16, 32, 32, 16>(qn, kn, v, gb, state_in, state_out, rows, ys_out);
    }
}

// fn_gdn_chain_tpr_short adapted for 48-SM GPUs (GB10 sm_121a) with Qwen4-35B-A3B heads (NK=16, NV=32),
// BF16 v input, and double-buffered coalesced L2-cached BF16 ys_out staging (KL=0 bit-exact).
extern "C" __global__ void __launch_bounds__(352, 1) fn_gdn_chain_tpr_short_kh48_bf16(
        const float* qn, const float* kn, const __nv_bfloat16* v, const float* gb,
        const float* state_in, float* state_out, int rows, __nv_bfloat16* ys_out) {
    if constexpr (FN_GDN_VALUE_HEADS == 32) {
        gdn_tpr::chain_kh48_bf16<16, 32, 32, 16>(qn, kn, v, gb, state_in, state_out, rows, ys_out);
    }
}

// Generalized single-key-head BF16-intermediate GDN prefill scan for sm_120+ GPUs (sms >= 64, NK=16, NV=32).
extern "C" __global__ void __launch_bounds__(256, 1) fn_gdn_chain_tpr_short_kh_bf16(
        const float* qn, const float* kn, const __nv_bfloat16* v, const float* gb,
        const float* state_in, float* state_out, int rows, __nv_bfloat16* ys_out, int cpk) {
    if constexpr (FN_GDN_VALUE_HEADS == 32) {
        gdn_tpr::chain_kh_bf16<16, 32, 64, 32, 16>(qn, kn, v, gb, state_in, state_out, rows, ys_out, cpk);
    }
}

// fn_gdn_chain_tpr_short on one rank's 8 key and 24 value heads.
extern "C" __global__ void __launch_bounds__(4 * gdn_tpr::DV) fn_gdn_chain_tpr_short_h8(const float* qn, const float* kn, const float* v,
                                                                                       const float* gb, const float* state_in,
                                                                                       float* state_out, int rows, float* ys_out,
                                                                                       int range) {
    gdn_tpr::chain<8, 24, 4, 16, true>(qn, kn, v, gb, state_in, state_out, rows, ys_out, range);
}

// Opt-in per-head-row E8M0-scaled FP16 state twins of fn_gdn_chain_tpr[_short][_h8] and kh48.
extern "C" __global__ void __launch_bounds__(4 * gdn_tpr::DV) fn_gdn_chain_tpr_fp16s(const float* qn, const float* kn, const float* v,
                                                                                     const float* gb, const float* state_in,
                                                                                     float* state_out, int rows, float* ys_out,
                                                                                     int range) {
    gdn_tpr::chain<16, FN_GDN_VALUE_HEADS, 4, 16, false, GdnStateFmt::Fp16Scaled>(qn, kn, v, gb, state_in, state_out, rows, ys_out, range);
}

extern "C" __global__ void __launch_bounds__(4 * gdn_tpr::DV) fn_gdn_chain_tpr_fp16s_h8(const float* qn, const float* kn, const float* v,
                                                                                        const float* gb, const float* state_in,
                                                                                        float* state_out, int rows, float* ys_out,
                                                                                        int range) {
    gdn_tpr::chain<8, 24, 4, 16, false, GdnStateFmt::Fp16Scaled>(qn, kn, v, gb, state_in, state_out, rows, ys_out, range);
}

extern "C" __global__ void __launch_bounds__(4 * gdn_tpr::DV) fn_gdn_chain_tpr_short_fp16s(const float* qn, const float* kn, const float* v,
                                                                                           const float* gb, const float* state_in,
                                                                                           float* state_out, int rows, float* ys_out,
                                                                                           int range) {
    gdn_tpr::chain<16, FN_GDN_VALUE_HEADS, 4, 16, true, GdnStateFmt::Fp16Scaled>(qn, kn, v, gb, state_in, state_out, rows, ys_out, range);
}

extern "C" __global__ void __launch_bounds__(4 * gdn_tpr::DV) fn_gdn_chain_tpr_short_fp16s_h8(const float* qn, const float* kn, const float* v,
                                                                                              const float* gb, const float* state_in,
                                                                                              float* state_out, int rows, float* ys_out,
                                                                                              int range) {
    gdn_tpr::chain<8, 24, 4, 16, true, GdnStateFmt::Fp16Scaled>(qn, kn, v, gb, state_in, state_out, rows, ys_out, range);
}

extern "C" __global__ void __launch_bounds__(352, 1) fn_gdn_chain_tpr_short_kh48_fp16s(const float* qn, const float* kn,
                                                                                       const float* v, const float* gb,
                                                                                       const float* state_in, float* state_out,
                                                                                       int rows, float* ys_out) {
    if constexpr (FN_GDN_VALUE_HEADS == 32) {
        gdn_tpr::chain_kh48<16, 32, 32, 16, GdnStateFmt::Fp16Scaled>(qn, kn, v, gb, state_in, state_out, rows, ys_out);
    }
}

// Opt-in per-32-element FP32-scaled FP8-E4M3 state twins of fn_gdn_chain_tpr[_short][_h8] and kh48.
extern "C" __global__ void __launch_bounds__(4 * gdn_tpr::DV) fn_gdn_chain_tpr_fp8s(const float* qn, const float* kn, const float* v,
                                                                                    const float* gb, const float* state_in,
                                                                                    float* state_out, int rows, float* ys_out,
                                                                                    int range) {
    gdn_tpr::chain<16, FN_GDN_VALUE_HEADS, 4, 16, false, GdnStateFmt::Fp8Scaled>(qn, kn, v, gb, state_in, state_out, rows, ys_out, range);
}

extern "C" __global__ void __launch_bounds__(4 * gdn_tpr::DV) fn_gdn_chain_tpr_fp8s_h8(const float* qn, const float* kn, const float* v,
                                                                                       const float* gb, const float* state_in,
                                                                                       float* state_out, int rows, float* ys_out,
                                                                                       int range) {
    gdn_tpr::chain<8, 24, 4, 16, false, GdnStateFmt::Fp8Scaled>(qn, kn, v, gb, state_in, state_out, rows, ys_out, range);
}

extern "C" __global__ void __launch_bounds__(4 * gdn_tpr::DV) fn_gdn_chain_tpr_short_fp8s(const float* qn, const float* kn, const float* v,
                                                                                          const float* gb, const float* state_in,
                                                                                          float* state_out, int rows, float* ys_out,
                                                                                          int range) {
    gdn_tpr::chain<16, FN_GDN_VALUE_HEADS, 4, 16, true, GdnStateFmt::Fp8Scaled>(qn, kn, v, gb, state_in, state_out, rows, ys_out, range);
}

extern "C" __global__ void __launch_bounds__(4 * gdn_tpr::DV) fn_gdn_chain_tpr_short_fp8s_h8(const float* qn, const float* kn, const float* v,
                                                                                             const float* gb, const float* state_in,
                                                                                             float* state_out, int rows, float* ys_out,
                                                                                             int range) {
    gdn_tpr::chain<8, 24, 4, 16, true, GdnStateFmt::Fp8Scaled>(qn, kn, v, gb, state_in, state_out, rows, ys_out, range);
}

extern "C" __global__ void __launch_bounds__(352, 1) fn_gdn_chain_tpr_short_kh48_fp8s(const float* qn, const float* kn,
                                                                                      const float* v, const float* gb,
                                                                                      const float* state_in, float* state_out,
                                                                                      int rows, float* ys_out) {
    if constexpr (FN_GDN_VALUE_HEADS == 32) {
        gdn_tpr::chain_kh48<16, 32, 32, 16, GdnStateFmt::Fp8Scaled>(qn, kn, v, gb, state_in, state_out, rows, ys_out);
    }
}
