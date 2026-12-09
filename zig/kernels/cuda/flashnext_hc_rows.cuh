// Prompt rows' writeback, normalize and FITQ down producer in one launch, included by flashnext_hc_feed.cuh.

// hc_writeback_norm<MODE>'s bits (fn_hc_writeback_* then fn_hc_normalize_rows) and, FEED, fn_hc_rot_down's
constexpr int HCR_D = 2560, HCR_S = 4, HCR_NC = HCR_D / 256, HCR_NT = HCR_D / 8, HCR_WIDE = HCR_D * HCR_S;
constexpr int HCR_BS = FEED_DOWN_BS, HCR_ITEMS = HCR_WIDE / 8 / HCR_NT;  // 8-value items a thread after the exchange
static_assert(HCR_WIDE == FEED_WIDE && HCR_BS == 2048 && HCR_WIDE % (8 * HCR_NT) == 0, "Flash Next's read-out row");
// dynamic shared bytes with FEED: the signed rows' fp32 values for the exchange
constexpr int HCR_SHARED = HCR_WIDE * 4;
constexpr int HCR_D2048 = 2048, HCR_NT2048 = HCR_D2048 / 8, HCR_BS4096 = 4096;

__device__ __forceinline__ void hcr_load8(const __nv_bfloat16* p, float (&x)[8]) {
    const uint4 u = *reinterpret_cast<const uint4*>(p);
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        x[2 * i] = __uint_as_float(w[i] << 16);
        x[2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
    }
}

__device__ __forceinline__ void hcr_store8(__nv_bfloat16* p, const float (&x)[8]) {
    uint32_t w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        w[i] = static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(x[2 * i]))) |
               (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(x[2 * i + 1]))) << 16);
    *reinterpret_cast<uint4*>(p) = make_uint4(w[0], w[1], w[2], w[3]);
}

// warp_sum over a 256-column chunk's sub-warp of 32 columns (this lane's eight and three neighbours'), in its order.
__device__ __forceinline__ float hcr_subwarp_sum(const float (&q)[8]) {
    float b[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float a = __fadd_rn(q[j], __shfl_xor_sync(0xffffffffu, q[j], 2));  // offset 16
        b[j] = __fadd_rn(a, __shfl_xor_sync(0xffffffffu, a, 1));                // offset 8
    }
    const float c0 = __fadd_rn(b[0], b[4]), c1 = __fadd_rn(b[1], b[5]), c2 = __fadd_rn(b[2], b[6]), c3 = __fadd_rn(b[3], b[7]);
    return __fadd_rn(__fadd_rn(c0, c2), __fadd_rn(c1, c3));  // offsets 4, 2, 1
}

__device__ __forceinline__ float hcr_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

template <int MODE, bool FEED, int D = HCR_D, int BS = HCR_BS, bool HALF_SMEM = false, bool FUSE_TAIL = false>
__device__ __forceinline__ void hc_wbn_rows(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* __restrict__ PSS,
                                            const float* __restrict__ BR, const __nv_bfloat16* __restrict__ INJ,
                                            const float* __restrict__ Y, const float* __restrict__ WTS,
                                            const float* __restrict__ SCALE, __nv_bfloat16* __restrict__ NORM, long long RS,
                                            float eps, int TOPK, int SLOTS, int WORLD, const HcFeed& f,
                                            const unsigned char* __restrict__ W_TAIL = nullptr, float* __restrict__ TAIL_OUT = nullptr) {
    using namespace tf_fitq;
    constexpr int S = HCR_S, NC = D / 256, NT = D / 8, WIDE = D * S;
    constexpr int SLICES = BS / 256, ITEMS = WIDE / SLICES / NT;
    static_assert(D % 256 == 0 && BS % 256 == 0 && WIDE % (SLICES * NT) == 0, "hc_wbn_rows geometry");
    __shared__ float pss_s[NC][S];
    __shared__ float r_mx[NT / 32];
    __shared__ int r_sum[NT / 32];
    extern __shared__ float4 hcr_sm4[];
    float* xs = reinterpret_cast<float*>(hcr_sm4);
    const int r = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5, d0 = 8 * t;
    float br[8];
    if constexpr (MODE == 2) {
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int k = 0; k <= TOPK; ++k) {
            const long long at = static_cast<long long>(r) * SLOTS + k;
            const float w = WTS[at];
            const float4 y0 = *reinterpret_cast<const float4*>(Y + at * D + d0);
            const float4 y1 = *reinterpret_cast<const float4*>(Y + at * D + d0 + 4);
            const float y[8] = {y0.x, y0.y, y0.z, y0.w, y1.x, y1.y, y1.z, y1.w};
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] = __fmaf_rn(y[j], w, acc[j]);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) br[j] = rbf(acc[j]);
    } else if constexpr (MODE == 4) {
        const float* b0 = BR + static_cast<long long>(r) * D + d0;
        float4 u0 = *reinterpret_cast<const float4*>(b0), u1 = *reinterpret_cast<const float4*>(b0 + 4);
        float acc[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
        for (int k = 1; k < WORLD; ++k) {
            u0 = *reinterpret_cast<const float4*>(b0 + k * RS);
            u1 = *reinterpret_cast<const float4*>(b0 + k * RS + 4);
            const float v[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] = __fadd_rn(acc[j], v[j]);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) br[j] = rbf(acc[j]);
    } else if constexpr (MODE == 5) {
        hcr_load8(reinterpret_cast<const __nv_bfloat16*>(BR) + static_cast<long long>(r) * D + d0, br);
    } else if constexpr (MODE == 6 || MODE == 7) {
        const __nv_bfloat16* y_bf = reinterpret_cast<const __nv_bfloat16*>(Y);
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const long long r_slot0 = static_cast<long long>(r) * SLOTS;
        for (int k = 0; k < TOPK; ++k) {
            const long long at = r_slot0 + k;
            const float w = WTS[at];
            float y[8];
            hcr_load8(y_bf + at * D + d0, y);
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] = __fmaf_rn(y[j], w, acc[j]);
        }
        {
            const long long at = r_slot0 + TOPK;
            const float w = WTS[at];
            if constexpr (MODE == 7) {
                const float* sh_f = BR + static_cast<long long>(r) * D + d0;
                const float4 y0 = *reinterpret_cast<const float4*>(sh_f);
                const float4 y1 = *reinterpret_cast<const float4*>(sh_f + 4);
                const float y[8] = {y0.x, y0.y, y0.z, y0.w, y1.x, y1.y, y1.z, y1.w};
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[j] = __fmaf_rn(y[j], w, acc[j]);
            } else {
                const __nv_bfloat16* sh_bf = reinterpret_cast<const __nv_bfloat16*>(BR);
                float y[8];
                const __nv_bfloat16* sp = sh_bf ? (sh_bf + static_cast<long long>(r) * D + d0) : (y_bf + at * D + d0);
                hcr_load8(sp, y);
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[j] = __fmaf_rn(y[j], w, acc[j]);
            }
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) br[j] = rbf(acc[j]);
    }
    float hv[S][8];
#pragma unroll
    for (int s = 0; s < S; ++s) {
        const long long at = static_cast<long long>(r) * S * D + s * D + d0;
        hcr_load8(H + at, hv[s]);
        if constexpr (MODE != 0) {
            const float g = bf(INJ[r * S + s]);
#pragma unroll
            for (int j = 0; j < 8; ++j) hv[s][j] = rbf(__fmaf_rn(br[j], g, hv[s][j]));
            hcr_store8(HOUT + at, hv[s]);
        }
        float q[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) q[j] = __fmul_rn(hv[s][j], hv[s][j]);
        const float sub = hcr_subwarp_sum(q);
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) total = __fadd_rn(total, __shfl_sync(0xffffffffu, sub, 4 * w));
        if (lane == 0) {
            PSS[(static_cast<long long>(r) * NC + warp) * S + s] = total;
            pss_s[warp][s] = total;
        }
    }
    __syncthreads();
    __nv_bfloat16* s_norm = reinterpret_cast<__nv_bfloat16*>(xs);
#pragma unroll
    for (int s = 0; s < S; ++s) {
        float all = 0.0f;
#pragma unroll
        for (int c = 0; c < NC; ++c) all = __fadd_rn(all, pss_s[c][s]);
        const float rinv = tf_common::rms_scale(all, D, eps);
        const float4 c0 = *reinterpret_cast<const float4*>(SCALE + s * D + d0), c1 = *reinterpret_cast<const float4*>(SCALE + s * D + d0 + 4);
        const float sc[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) hv[s][j] = rbf(__fmul_rn(__fmul_rn(hv[s][j], rinv), sc[j]));
        hcr_store8(NORM + static_cast<long long>(r) * S * D + s * D + d0, hv[s]);
        if constexpr (FUSE_TAIL) {
            hcr_store8(s_norm + s * D + d0, hv[s]);
        }
    }
    if constexpr (FUSE_TAIL) {
        static_assert(D == HCR_D2048 && S == 4 && NC == 8, "FUSE_TAIL geometry");
        // Bit-exact match to tf_qmmf_bf16_narrow8_bm64 (SK=8, mma.sync.m16n8k16): warp w computes slice w (16 k64 groups).
        __syncthreads();
        constexpr int TILE_BYTES = 64 * 64 * 2;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const int g0 = warp * 16;
        const uint32_t* s_norm_u32 = reinterpret_cast<const uint32_t*>(s_norm);
        const bool is_row0 = (lane < 4);
#pragma unroll 1
        for (int it = 0; it < 16; ++it) {
            const int g = g0 + it;
            const uint2* pw2 = reinterpret_cast<const uint2*>(W_TAIL + static_cast<size_t>(g) * TILE_BYTES);
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const int k0 = (g * 64 + kt * 16) >> 1; // in bf16x2 (uint32_t) units
                uint32_t a[4] = {0u, 0u, 0u, 0u};
                if (is_row0) {
                    a[0] = s_norm_u32[k0 + lane];
                    a[2] = s_norm_u32[k0 + 4 + lane];
                }
                const uint2 wv = __ldg(pw2 + kt * 32 + lane);
                qmm_frag::mma(acc, a, wv.x, wv.y);
            }
        }
        if (lane < 2) {
            pss_s[warp][2 * lane]     = acc[0];
            pss_s[warp][2 * lane + 1] = acc[1];
        }
        __syncthreads();
        if (t < 4) {
            float tot = pss_s[0][t];
#pragma unroll
            for (int s = 1; s < 8; ++s) tot = __fadd_rn(tot, pss_s[s][t]);
            TAIL_OUT[static_cast<long long>(r) * 4 + t] = tot;
        }
        __syncthreads();
    }
    if constexpr (!FEED) return;
    else {
    // the down's producer over the normed row: signs, stages 1-4 in-thread, 8-128 across the warp
    float v[ITEMS][SLICES];
    float m = 0.f;
    if constexpr (HALF_SMEM) {
        static_assert(D == HCR_D2048 && S == 4 && BS == HCR_BS4096 && ITEMS == 2 && SLICES == 16, "HALF_SMEM geometry");
#pragma unroll
        for (int it = 0; it < ITEMS; ++it) {
#pragma unroll
            for (int ds = 0; ds < 2; ++ds) {
                const int s = 2 * it + ds;
                float* x = hv[s];
                const int p0 = s * D + d0;
                if (f.isign) {
                    const uint32_t bits = f.isign[p0 >> 5] >> (p0 & 31);
#pragma unroll
                    for (int j = 0; j < 8; ++j) x[j] = fneg_if(x[j], (bits >> j) & 1u);
                }
#pragma unroll
                for (int h = 1; h < 8; h <<= 1)
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        if (!(j & h)) { const float a = x[j], b = x[j + h]; x[j] = fadd(a, b); x[j + h] = fsub(a, b); }
#pragma unroll
                for (int dl = 1; dl < 32; dl <<= 1) {
                    const uint32_t up = (lane & dl) ? 1u : 0u;
#pragma unroll
                    for (int j = 0; j < 8; ++j) { const float y = __shfl_xor_sync(0xffffffffu, x[j], dl); x[j] = fadd(y, fneg_if(x[j], up)); }
                }
                const int sp0 = ds * D + d0;
#pragma unroll
                for (int j = 0; j < 8; j += 4) *reinterpret_cast<float4*>(xs + sp0 + j) = make_float4(x[j], x[j + 1], x[j + 2], x[j + 3]);
            }
            __syncthreads();
            float* xv = v[it];
#pragma unroll
            for (int k = 0; k < SLICES; ++k) xv[k] = xs[t + 256 * k];
#pragma unroll
            for (int h = 1; h < SLICES; h <<= 1)
#pragma unroll
                for (int k = 0; k < SLICES; ++k)
                    if (!(k & h)) { const float a = xv[k], b = xv[k + h]; xv[k] = fadd(a, b); xv[k + h] = fsub(a, b); }
#pragma unroll
            for (int k = 0; k < SLICES; ++k) { const float a = fabsf(xv[k]); m = fmaxf(m, a == a ? a : __int_as_float(0x7F800000)); }
            if (it == 0) __syncthreads();
        }
    } else {
#pragma unroll
    for (int s = 0; s < S; ++s) {
        float* x = hv[s];
        const int p0 = s * D + d0;
        if (f.isign) {
            const uint32_t bits = f.isign[p0 >> 5] >> (p0 & 31);
#pragma unroll
            for (int j = 0; j < 8; ++j) x[j] = fneg_if(x[j], (bits >> j) & 1u);
        }
#pragma unroll
        for (int h = 1; h < 8; h <<= 1)
#pragma unroll
            for (int j = 0; j < 8; ++j)
                if (!(j & h)) { const float a = x[j], b = x[j + h]; x[j] = fadd(a, b); x[j + h] = fsub(a, b); }
#pragma unroll
        for (int dl = 1; dl < 32; dl <<= 1) {
            const uint32_t up = (lane & dl) ? 1u : 0u;
#pragma unroll
            for (int j = 0; j < 8; ++j) { const float y = __shfl_xor_sync(0xffffffffu, x[j], dl); x[j] = fadd(y, fneg_if(x[j], up)); }
        }
#pragma unroll
        for (int j = 0; j < 8; j += 4) *reinterpret_cast<float4*>(xs + p0 + j) = make_float4(x[j], x[j + 1], x[j + 2], x[j + 3]);
    }
    __syncthreads();
    // stages 256 .. BS/2: item (block b, offset i) holds values BS*b + 256*k + i, k < SLICES
#pragma unroll
    for (int it = 0; it < ITEMS; ++it) {
        const int item = t + it * NT, base = (item >> 8) * BS + (item & 255);
        float* x = v[it];
#pragma unroll
        for (int k = 0; k < SLICES; ++k) x[k] = xs[base + 256 * k];
#pragma unroll
        for (int h = 1; h < SLICES; h <<= 1)
#pragma unroll
            for (int k = 0; k < SLICES; ++k)
                if (!(k & h)) { const float a = x[k], b = x[k + h]; x[k] = fadd(a, b); x[k + h] = fsub(a, b); }
#pragma unroll
        for (int k = 0; k < SLICES; ++k) { const float a = fabsf(x[k]); m = fmaxf(m, a == a ? a : __int_as_float(0x7F800000)); }
    }
    }
    m = warp_max(m);
    if (lane == 0) r_mx[warp] = m;
    __syncthreads();
    float amax = r_mx[0];
#pragma unroll
    for (int i = 1; i < NT / 32; ++i) amax = fmaxf(amax, r_mx[i]);
    // a row holding a non-finite value (amax +inf) gives int8 zeros, sum 0 and amax NaN, as rot_row
    const bool bad = amax == __int_as_float(0x7F800000);
    const float sc = amax > 0.f && !bad ? fdiv(127.f, amax) : 0.f;
    int sum = 0;
    int8_t* row_q = f.xq + static_cast<size_t>(r) * f.ldq;
#pragma unroll
    for (int it = 0; it < ITEMS; ++it) {
        const int item = t + it * NT, base = (item >> 8) * BS + (item & 255);
#pragma unroll
        for (int k = 0; k < SLICES; ++k) {
            const uint32_t q = f2u(fadd(fmul(bad ? 0.f : v[it][k], sc), 12582912.f));
            sum += int(int8_t(q & 255u));
            if (base + 256 * k < f.ldq) row_q[base + 256 * k] = int8_t(q & 255u);
        }
    }
    sum = warp_isum(sum);
    if (lane == 0) r_sum[warp] = sum;
    __syncthreads();
    if (t == 0) {
        int tot = 0;
        for (int i = 0; i < NT / 32; ++i) tot += r_sum[i];
        f.xamax[r] = bad ? __int_as_float(0x7FFFFFFF) : amax;
        f.xsum[r] = tot;
    }
    }
}

extern "C" __global__ void __launch_bounds__(HCR_NT) fn_hc_wbn_rows0(const __nv_bfloat16* H, float* PSS, const float* SCALE, __nv_bfloat16* NORM, float eps, HcFeed f) {
    if (f.xq) hc_wbn_rows<0, true>(H, nullptr, PSS, nullptr, nullptr, nullptr, nullptr, SCALE, NORM, 0, eps, 0, 1, 1, f);
    else hc_wbn_rows<0, false>(H, nullptr, PSS, nullptr, nullptr, nullptr, nullptr, SCALE, NORM, 0, eps, 0, 1, 1, f);
}

extern "C" __global__ void __launch_bounds__(HCR_NT) fn_hc_wbn_rows_moe(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS, const __nv_bfloat16* INJ,
    const float* Y, const float* WTS, const float* SCALE, __nv_bfloat16* NORM, float eps, int TOPK, int SLOTS, HcFeed f) {
    if (f.xq) hc_wbn_rows<2, true>(H, HOUT, PSS, nullptr, INJ, Y, WTS, SCALE, NORM, 0, eps, TOPK, SLOTS, 1, f);
    else hc_wbn_rows<2, false>(H, HOUT, PSS, nullptr, INJ, Y, WTS, SCALE, NORM, 0, eps, TOPK, SLOTS, 1, f);
}

extern "C" __global__ void __launch_bounds__(HCR_NT) fn_hc_wbn_rows_slices(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS, const float* BR,
    const __nv_bfloat16* INJ, long long RS, const float* SCALE, __nv_bfloat16* NORM, float eps, int WORLD, HcFeed f) {
    if (f.xq) hc_wbn_rows<4, true>(H, HOUT, PSS, BR, INJ, nullptr, nullptr, SCALE, NORM, RS, eps, 0, 1, WORLD, f);
    else hc_wbn_rows<4, false>(H, HOUT, PSS, BR, INJ, nullptr, nullptr, SCALE, NORM, RS, eps, 0, 1, WORLD, f);
}

extern "C" __global__ void __launch_bounds__(HCR_NT) fn_hc_wbn_rows_bf16(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS, const __nv_bfloat16* BR,
    const __nv_bfloat16* INJ, const float* SCALE, __nv_bfloat16* NORM, float eps, HcFeed f) {
    if (f.xq) hc_wbn_rows<5, true>(H, HOUT, PSS, reinterpret_cast<const float*>(BR), INJ, nullptr, nullptr, SCALE, NORM, 0, eps, 0, 1, 1, f);
    else hc_wbn_rows<5, false>(H, HOUT, PSS, reinterpret_cast<const float*>(BR), INJ, nullptr, nullptr, SCALE, NORM, 0, eps, 0, 1, 1, f);
}

extern "C" __global__ void __launch_bounds__(HCR_NT2048) fn_hc_wbn_rows0_d2048(const __nv_bfloat16* H, float* PSS, const float* SCALE, __nv_bfloat16* NORM, float eps, HcFeed f) {
    if (f.xq) hc_wbn_rows<0, true, HCR_D2048, HCR_BS4096>(H, nullptr, PSS, nullptr, nullptr, nullptr, nullptr, SCALE, NORM, 0, eps, 0, 1, 1, f);
    else hc_wbn_rows<0, false, HCR_D2048, HCR_BS4096>(H, nullptr, PSS, nullptr, nullptr, nullptr, nullptr, SCALE, NORM, 0, eps, 0, 1, 1, f);
}

extern "C" __global__ void __launch_bounds__(HCR_NT2048) fn_hc_wbn_rows_moe_d2048(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS, const __nv_bfloat16* INJ,
    const float* Y, const float* WTS, const float* SCALE, __nv_bfloat16* NORM, float eps, int TOPK, int SLOTS, HcFeed f) {
    if (f.xq) hc_wbn_rows<2, true, HCR_D2048, HCR_BS4096>(H, HOUT, PSS, nullptr, INJ, Y, WTS, SCALE, NORM, 0, eps, TOPK, SLOTS, 1, f);
    else hc_wbn_rows<2, false, HCR_D2048, HCR_BS4096>(H, HOUT, PSS, nullptr, INJ, Y, WTS, SCALE, NORM, 0, eps, TOPK, SLOTS, 1, f);
}

extern "C" __global__ void __launch_bounds__(HCR_NT2048) fn_hc_wbn_rows_slices_d2048(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS, const float* BR,
    const __nv_bfloat16* INJ, long long RS, const float* SCALE, __nv_bfloat16* NORM, float eps, int WORLD, HcFeed f) {
    if (f.xq) hc_wbn_rows<4, true, HCR_D2048, HCR_BS4096>(H, HOUT, PSS, BR, INJ, nullptr, nullptr, SCALE, NORM, RS, eps, 0, 1, WORLD, f);
    else hc_wbn_rows<4, false, HCR_D2048, HCR_BS4096>(H, HOUT, PSS, BR, INJ, nullptr, nullptr, SCALE, NORM, RS, eps, 0, 1, WORLD, f);
}

extern "C" __global__ void __launch_bounds__(HCR_NT2048) fn_hc_wbn_rows_bf16_d2048(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS, const __nv_bfloat16* BR,
    const __nv_bfloat16* INJ, const float* SCALE, __nv_bfloat16* NORM, float eps, HcFeed f) {
    if (f.xq) hc_wbn_rows<5, true, HCR_D2048, HCR_BS4096>(H, HOUT, PSS, reinterpret_cast<const float*>(BR), INJ, nullptr, nullptr, SCALE, NORM, 0, eps, 0, 1, 1, f);
    else hc_wbn_rows<5, false, HCR_D2048, HCR_BS4096>(H, HOUT, PSS, reinterpret_cast<const float*>(BR), INJ, nullptr, nullptr, SCALE, NORM, 0, eps, 0, 1, 1, f);
}

extern "C" __global__ void __launch_bounds__(HCR_NT2048) fn_hc_wbn_rows_moe_bf16_d2048(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS, const __nv_bfloat16* SHARED,
    const __nv_bfloat16* INJ, const __nv_bfloat16* Y, const float* WTS, const float* SCALE, __nv_bfloat16* NORM, float eps, int TOPK, int SLOTS, HcFeed f) {
    if (f.xq) hc_wbn_rows<6, true, HCR_D2048, HCR_BS4096, true>(H, HOUT, PSS, reinterpret_cast<const float*>(SHARED), INJ, reinterpret_cast<const float*>(Y), WTS, SCALE, NORM, 0, eps, TOPK, SLOTS, 1, f);
    else hc_wbn_rows<6, false, HCR_D2048, HCR_BS4096, false>(H, HOUT, PSS, reinterpret_cast<const float*>(SHARED), INJ, reinterpret_cast<const float*>(Y), WTS, SCALE, NORM, 0, eps, TOPK, SLOTS, 1, f);
}

extern "C" __global__ void __launch_bounds__(HCR_NT2048) fn_hc_wbn_rows_moe_bf16_shf32_d2048(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS, const float* SHARED,
    const __nv_bfloat16* INJ, const __nv_bfloat16* Y, const float* WTS, const float* SCALE, __nv_bfloat16* NORM, float eps, int TOPK, int SLOTS, HcFeed f) {
    if (f.xq) hc_wbn_rows<7, true, HCR_D2048, HCR_BS4096, true>(H, HOUT, PSS, SHARED, INJ, reinterpret_cast<const float*>(Y), WTS, SCALE, NORM, 0, eps, TOPK, SLOTS, 1, f);
    else hc_wbn_rows<7, false, HCR_D2048, HCR_BS4096, false>(H, HOUT, PSS, SHARED, INJ, reinterpret_cast<const float*>(Y), WTS, SCALE, NORM, 0, eps, TOPK, SLOTS, 1, f);
}

extern "C" __global__ void __launch_bounds__(HCR_NT2048) fn_hc_wbn_rows0_tail_d2048(
    const __nv_bfloat16* H, float* PSS, const float* SCALE, __nv_bfloat16* NORM,
    const unsigned char* W_TAIL, float* TAIL_OUT, float eps, HcFeed f) {
    hc_wbn_rows<0, true, HCR_D2048, HCR_BS4096, false, true>(H, nullptr, PSS, nullptr, nullptr, nullptr, nullptr, SCALE, NORM, 0, eps, 0, 1, 1, f, W_TAIL, TAIL_OUT);
}

extern "C" __global__ void __launch_bounds__(HCR_NT2048) fn_hc_wbn_rows_bf16_tail_d2048(
    const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS, const __nv_bfloat16* BR,
    const __nv_bfloat16* INJ, const float* SCALE, __nv_bfloat16* NORM,
    const unsigned char* W_TAIL, float* TAIL_OUT, float eps, HcFeed f) {
    hc_wbn_rows<5, true, HCR_D2048, HCR_BS4096, false, true>(H, HOUT, PSS, reinterpret_cast<const float*>(BR), INJ, nullptr, nullptr, SCALE, NORM, 0, eps, 0, 1, 1, f, W_TAIL, TAIL_OUT);
}

extern "C" __global__ void __launch_bounds__(HCR_NT2048) fn_hc_wbn_rows_moe_bf16_tail_d2048(
    const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS, const __nv_bfloat16* SHARED,
    const __nv_bfloat16* INJ, const __nv_bfloat16* Y, const float* WTS, const float* SCALE, __nv_bfloat16* NORM,
    const unsigned char* W_TAIL, float* TAIL_OUT, float eps, int TOPK, int SLOTS, HcFeed f) {
    hc_wbn_rows<6, true, HCR_D2048, HCR_BS4096, false, true>(H, HOUT, PSS, reinterpret_cast<const float*>(SHARED), INJ, reinterpret_cast<const float*>(Y), WTS, SCALE, NORM, 0, eps, TOPK, SLOTS, 1, f, W_TAIL, TAIL_OUT);
}

extern "C" __global__ void __launch_bounds__(HCR_NT2048) fn_hc_wbn_rows_moe_bf16_shf32_tail_d2048(
    const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS, const float* SHARED,
    const __nv_bfloat16* INJ, const __nv_bfloat16* Y, const float* WTS, const float* SCALE, __nv_bfloat16* NORM,
    const unsigned char* W_TAIL, float* TAIL_OUT, float eps, int TOPK, int SLOTS, HcFeed f) {
    hc_wbn_rows<7, true, HCR_D2048, HCR_BS4096, false, true>(H, HOUT, PSS, SHARED, INJ, reinterpret_cast<const float*>(Y), WTS, SCALE, NORM, 0, eps, TOPK, SLOTS, 1, f, W_TAIL, TAIL_OUT);
}
