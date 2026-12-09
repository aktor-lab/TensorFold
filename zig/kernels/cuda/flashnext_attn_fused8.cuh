// Optimized exact (KL=0) kv8 fused prompt attention kernels for G <= 8 on Blackwell sm_121a (GB10, 48 SMs).
// Included by flashnext_attn.cu inside global scope (with `using namespace fn_attn;` active).
// Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai).

namespace fn_fused8 {

constexpr int RB = HD + HD / kv8::GROUP * 2;  // 256 int8 codes + 16 B (8 fp16 scales) = 272 B
static_assert(RB == 272 && RB % 128 == 16, "272 B Row8 keeps 8-row ldmatrix4t bank-conflict-free");
typedef uint8_t Row8[RB];

// Dynamic shared memory sizes (bytes):
// - g8_pipe:  qs[8]  + kt[32] + vt[32] + ps[8]  = 4224 + 17408 + 640  = 22,272 B (4 CTAs/SM = 33.3% occ on sm_121a)
// - g8_rows2: qs[16] + kt[32] + vt[32] + ps[16] = 8448 + 17408 + 1280 = 27,136 B (3 CTAs/SM on sm_121a)
__host__ __device__ constexpr int smem_g8_pipe() { return 8 * (HD + 8) * 2 + 2 * TK * RB + 8 * (TK + 8) * 2; }
__host__ __device__ constexpr int smem_g8_rows2() { return QR * (HD + 8) * 2 + 2 * TK * RB + QR * (TK + 8) * 2; }

// Branchless kv8::scale: bit-identical for all non-negative fp16 scales s >= 0 and all int8 codes q in [-127, 127].
// When s == 0: m = +0.0f, c = -0.0f, and fma(8421376.0f + 256*q, +0.0f, -0.0f) == +0.0f in RN mode.
__device__ __forceinline__ kv8::Scale scale_fast(float s) {
    const float m = __fmul_rn(s, 0x1p-8f);
    return {m, __fmul_rn(-8421376.0f, m)};
}

// Same as kv8::two with precomputed loop-invariant PRMT selectors (zero runtime selector ALU in Q@K^T).
__device__ __forceinline__ uint32_t two_sel(uint32_t x, uint32_t sel_lo, uint32_t sel_hi, kv8::Scale si, kv8::Scale sj) {
    const float lo = __fmaf_rn(__uint_as_float(__byte_perm(x, 0x4B000000u, sel_lo)), si.m, si.c);
    const float hi = __fmaf_rn(__uint_as_float(__byte_perm(x, 0x4B000000u, sel_hi)), sj.m, sj.c);
    const __nv_bfloat162 o = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&o);
}

// m16n8k16 MMA where A rows 8..15 are identically zero (G <= 8): halves A fragment regs and halves D accumulator regs.
__device__ __forceinline__ void mma_g8(float (&d)[2], const uint32_t (&a)[2], uint32_t b0, uint32_t b1) {
    float z2, z3;
    const float zero = 0.0f;
    const uint32_t uz = 0u;
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %10, %10};\n"
        : "+f"(d[0]), "+f"(d[1]), "=f"(z2), "=f"(z3)
        : "r"(a[0]), "r"(uz), "r"(a[1]), "r"(uz), "r"(b0), "r"(b1), "f"(zero));
}

// Division-free 128-thread cp.async load of a 32-key kv8 tile (codes + scales) into Row8[TK].
__device__ __forceinline__ void load_kv8_128(Row8* dst, const uint8_t* __restrict__ src_codes_base,
                                             const uint8_t* __restrict__ src_scales_base, const long long* key_off,
                                             int tid) {
    const int k0 = tid >> 4, v = tid & 15;
    uint8_t* dptr = dst[k0] + 16 * v;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const long long off = key_off[k0 + 8 * i];
        qmm_frag::cp16z(dptr + i * (8 * RB), src_codes_base + (off >= 0 ? off : 0LL), off >= 0);
    }
    if (tid < TK) {
        const long long off = key_off[tid];
        qmm_frag::cp16z(dst[tid] + HD, src_scales_base + (off >= 0 ? off : 0LL), off >= 0);
    }
    qmm_frag::commit();
}

// Software-pipelined Q @ K^T for G <= 8: single LDS.128 for all 8 scales + overlapped ldmatrix2/LDS.32 across mma_g8.
__device__ __forceinline__ void qk_g8_smem(float (&s)[2], const __nv_bfloat16 (*qs)[HD + 8], const Row8* kt, int warp,
                                           int lane, int g, int t, uint32_t sel_lo, uint32_t sel_hi) {
    const uint8_t* krow = kt[warp * 8 + g];
    const uint8_t* kbase = krow + 4 * (t >> 1);
    const uint4 sc_all = *reinterpret_cast<const uint4*>(krow + HD);
    const uint32_t sh_raw[4] = {sc_all.x, sc_all.y, sc_all.z, sc_all.w};
    const __nv_bfloat16* qbase = &qs[lane & 7][((lane >> 3) & 1) * 8];
#pragma unroll
    for (int g2 = 0; g2 < 4; ++g2) {
        const __half2 sh2 = *reinterpret_cast<const __half2*>(&sh_raw[g2]);
        const kv8::Scale sc[2] = {scale_fast(__low2float(sh2)), scale_fast(__high2float(sh2))};
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int ks = 4 * g2 + 2 * sub;
            uint32_t a0[2], a1[2];
            qmm_frag::ldmatrix2(a0, qbase + ks * 16);
            qmm_frag::ldmatrix2(a1, qbase + (ks + 1) * 16);
            const uint32_t w0 = *reinterpret_cast<const uint32_t*>(kbase + ks * 16) ^ 0x80808080u;
            const uint32_t w1 = *reinterpret_cast<const uint32_t*>(kbase + ks * 16 + 8) ^ 0x80808080u;
            const uint32_t w2 = *reinterpret_cast<const uint32_t*>(kbase + (ks + 1) * 16) ^ 0x80808080u;
            const uint32_t w3 = *reinterpret_cast<const uint32_t*>(kbase + (ks + 1) * 16 + 8) ^ 0x80808080u;
            mma_g8(s, a0, two_sel(w0, sel_lo, sel_hi, sc[sub], sc[sub]), two_sel(w1, sel_lo, sel_hi, sc[sub], sc[sub]));
            mma_g8(s, a1, two_sel(w2, sel_lo, sel_hi, sc[sub], sc[sub]), two_sel(w3, sel_lo, sel_hi, sc[sub], sc[sub]));
        }
    }
}

// Streamed P @ V for G <= 8: coalesced __half2 scale loads + ldmatrix4t issued before scale_fast to hide SMEM latency.
__device__ __forceinline__ void pv_g8(float (&o)[8][2], const __nv_bfloat16 (*ps)[TK + 8], const Row8* vt, int warp,
                                      int lane, int t) {
    const __nv_bfloat16* pbase = &ps[lane & 7][((lane >> 3) & 1) * 8];
#pragma unroll
    for (int ks = 0; ks < TK / 16; ++ks) {
        uint32_t a[2];
        qmm_frag::ldmatrix2(a, pbase + ks * 16);
        const int kbase = ks * 16 + 2 * t;
        const int vrow = ks * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
        __half2 sh[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            sh[i] = reinterpret_cast<const __half2*>(vt[kbase + (i & 1) + 8 * (i >> 1)] + HD)[warp];
        }
#pragma unroll
        for (int grp = 0; grp < 2; ++grp) {
            uint32_t r[4];
            qmm_frag::ldmatrix4t(r, vt[vrow] + 16 * (4 * warp + 2 * grp + (lane >> 4)));
            kv8::Scale sc[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                sc[i] = scale_fast(grp == 0 ? __low2float(sh[i]) : __high2float(sh[i]));
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t lo = r[2 * j] ^ 0x80808080u;
                const uint32_t hi = r[2 * j + 1] ^ 0x80808080u;
                const uint32_t b0 = kv8::two(lo, 0, 2, sc[0], sc[1]);
                const uint32_t b1 = kv8::two(hi, 0, 2, sc[2], sc[3]);
                mma_g8(o[4 * grp + 2 * j], a, b0, b1);
                const uint32_t b2 = kv8::two(lo, 1, 3, sc[0], sc[1]);
                const uint32_t b3 = kv8::two(hi, 1, 3, sc[2], sc[3]);
                mma_g8(o[4 * grp + 2 * j + 1], a, b2, b3);
            }
        }
    }
}

// Software-pipelined Q @ K^T and P @ V for full M=16 (2-row packed dense kernel: rows 0..7 = r0, rows 8..15 = r1).
__device__ __forceinline__ void qk_m16(float (&s)[4], const __nv_bfloat16 (*qs)[HD + 8], const Row8* kt, int warp,
                                       int lane, int g, int t, uint32_t sel_lo, uint32_t sel_hi) {
    const uint8_t* krow = kt[warp * 8 + g];
    const uint8_t* kbase = krow + 4 * (t >> 1);
    const uint4 sc_all = *reinterpret_cast<const uint4*>(krow + HD);
    const uint32_t sh_raw[4] = {sc_all.x, sc_all.y, sc_all.z, sc_all.w};
    const __nv_bfloat16* qbase = &qs[lane & 15][(lane >> 4) * 8];
#pragma unroll
    for (int g2 = 0; g2 < 4; ++g2) {
        const __half2 sh2 = *reinterpret_cast<const __half2*>(&sh_raw[g2]);
        const kv8::Scale sc[2] = {scale_fast(__low2float(sh2)), scale_fast(__high2float(sh2))};
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int ks = 4 * g2 + 2 * sub;
            uint32_t a0[4], a1[4];
            qmm_frag::ldmatrix4(a0, qbase + ks * 16);
            qmm_frag::ldmatrix4(a1, qbase + (ks + 1) * 16);
            const uint32_t w0 = *reinterpret_cast<const uint32_t*>(kbase + ks * 16) ^ 0x80808080u;
            const uint32_t w1 = *reinterpret_cast<const uint32_t*>(kbase + ks * 16 + 8) ^ 0x80808080u;
            const uint32_t w2 = *reinterpret_cast<const uint32_t*>(kbase + (ks + 1) * 16) ^ 0x80808080u;
            const uint32_t w3 = *reinterpret_cast<const uint32_t*>(kbase + (ks + 1) * 16 + 8) ^ 0x80808080u;
            qmm_frag::mma(s, a0, two_sel(w0, sel_lo, sel_hi, sc[sub], sc[sub]),
                          two_sel(w1, sel_lo, sel_hi, sc[sub], sc[sub]));
            qmm_frag::mma(s, a1, two_sel(w2, sel_lo, sel_hi, sc[sub], sc[sub]),
                          two_sel(w3, sel_lo, sel_hi, sc[sub], sc[sub]));
        }
    }
}

__device__ __forceinline__ void pv_m16(float (&o)[8][4], const __nv_bfloat16 (*ps)[TK + 8], const Row8* vt, int warp,
                                       int lane, int t) {
    const __nv_bfloat16* pbase = &ps[lane & 15][(lane >> 4) * 8];
#pragma unroll
    for (int ks = 0; ks < TK / 16; ++ks) {
        uint32_t a[4];
        qmm_frag::ldmatrix4(a, pbase + ks * 16);
        const int kbase = ks * 16 + 2 * t;
        const int vrow = ks * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
        __half2 sh[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            sh[i] = reinterpret_cast<const __half2*>(vt[kbase + (i & 1) + 8 * (i >> 1)] + HD)[warp];
        }
#pragma unroll
        for (int grp = 0; grp < 2; ++grp) {
            uint32_t r[4];
            qmm_frag::ldmatrix4t(r, vt[vrow] + 16 * (4 * warp + 2 * grp + (lane >> 4)));
            kv8::Scale sc[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                sc[i] = scale_fast(grp == 0 ? __low2float(sh[i]) : __high2float(sh[i]));
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t lo = r[2 * j] ^ 0x80808080u;
                const uint32_t hi = r[2 * j + 1] ^ 0x80808080u;
                const uint32_t b0 = kv8::two(lo, 0, 2, sc[0], sc[1]);
                const uint32_t b1 = kv8::two(hi, 0, 2, sc[2], sc[3]);
                qmm_frag::mma(o[4 * grp + 2 * j], a, b0, b1);
                const uint32_t b2 = kv8::two(lo, 1, 3, sc[0], sc[1]);
                const uint32_t b3 = kv8::two(hi, 1, 3, sc[2], sc[3]);
                qmm_frag::mma(o[4 * grp + 2 * j + 1], a, b2, b3);
            }
        }
    }
}

// Vectorized 64-bit (4 x bf16) epilogue write for kv8 permuted columns, bit-exact __fdiv_rn.
__device__ __forceinline__ void store_out_g8(__nv_bfloat16* OUT, const float (&oo)[8][2], float ll, int r, int H, int hk,
                                             int G, int g, int warp, int t) {
    if (g >= G) return;
    const long long row = (static_cast<long long>(r) * H + hk * G + g) * HD;
#pragma unroll
    for (int q = 0; q < 8; q += 2) {
        const __nv_bfloat162 p0 = __floats2bfloat162_rn(__fdiv_rn(oo[q][0], ll), __fdiv_rn(oo[q + 1][0], ll));
        const __nv_bfloat162 p1 = __floats2bfloat162_rn(__fdiv_rn(oo[q][1], ll), __fdiv_rn(oo[q + 1][1], ll));
        uint2 v;
        v.x = *reinterpret_cast<const uint32_t*>(&p0);
        v.y = *reinterpret_cast<const uint32_t*>(&p1);
        *reinterpret_cast<uint2*>(OUT + row + kv8::value_at(warp, q, 2 * t)) = v;
    }
}

}  // namespace fn_fused8

// G <= 8 exact kv8 fused prompt attention (sparse + dense): compact Row8 kt/vt double-buffer, 4 CTAs/SM, 4 barriers/tile,
// hoisted o *= alpha overlap before cp.async.wait, LDS.128 scales, pipelined ldmatrix/LDS/MMA (128 regs, 0 spill/stack).
extern "C" __global__ void __launch_bounds__(128, 4)
    fn_attn_fused8_g8_pipe(const __nv_bfloat16* __restrict__ Q, const uint8_t* __restrict__ KC,
                           const uint8_t* __restrict__ VC, const int* __restrict__ POS0, float* __restrict__ OUT_,
                           const int* __restrict__ IDS, const int* __restrict__ NKR, const int* __restrict__ SPR, int H,
                           int HK, int G, int CH, float SCALE, int IDW, int QSA) {
    using namespace fn_fused8;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    typedef __nv_bfloat16 Row[HD + 8];
    Row* qs = reinterpret_cast<Row*>(smem_raw);
    Row8* kt = reinterpret_cast<Row8*>(qs + 8);
    Row8* vt = kt + TK;
    __nv_bfloat16 (*ps)[TK + 8] = reinterpret_cast<__nv_bfloat16 (*)[TK + 8]>(vt + TK);
    __shared__ float red_m[4][8], red_l[4][8];
    __shared__ int key_ids[2][TK];
    __shared__ long long key_off[2][TK];

    const int r = blockIdx.x, hk = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    int n = POS0[0] + r + 1;
    bool sparse = false;
    if (QSA) {
        sparse = SPR[r] != 0;
        if (sparse) n = NKR[r];
    }
    if (n <= 0) return;

    for (int e = tid; e < 8 * (HD / 8); e += 128) {
        const int i = e >> 5, v = e & 31;
        qmm_frag::cp16z(&qs[i][8 * v], Q + (static_cast<long long>(r) * H + hk * G + min(i, G - 1)) * HD + 8 * v, i < G);
    }
    qmm_frag::commit();
    qmm_frag::wait<0>();
    __syncthreads();

    const long long rb = kv8::row_bytes(HK);
    const int v_col = tid & 15;
    const uint8_t* kc_codes = KC + hk * HD + 16 * v_col;
    const uint8_t* kc_scales = KC + HK * HD + hk * (HD / kv8::GROUP) * 2;
    const uint8_t* vc_codes = VC + hk * HD + 16 * v_col;
    const uint8_t* vc_scales = VC + HK * HD + hk * (HD / kv8::GROUP) * 2;
    const int* row_ids = sparse ? IDS + static_cast<long long>(r) * IDW : nullptr;
    const int idx_i = 2 * (t & 1);
    const uint32_t sel_lo = 0x7504u | (idx_i << 4);
    const uint32_t sel_hi = 0x7504u | ((idx_i + 1) << 4);

    float mm = -INFINITY, ll = 0.0f, oo[8][2] = {};
    const int c_end = (n + CH - 1) / CH;

    for (int cc = 0; cc < c_end; ++cc) {
        const int start = cc * CH;
        const int tiles = min(n - start, CH);
        float m = -INFINITY, l = 0.0f;
        float o[8][2] = {};

        if (tid < TK) {
            const int ki = start + tid;
            const int key = ki < n ? (sparse ? row_ids[ki] : ki) : -1;
            key_ids[0][tid] = key;
            key_off[0][tid] = key >= 0 ? static_cast<long long>(key) * rb : -1LL;
        }
        __syncthreads();
        load_kv8_128(kt, kc_codes, kc_scales, key_off[0], tid);

        for (int t0 = 0, it = 0; t0 < tiles; t0 += TK, ++it) {
            const int cur = it & 1, nxt = cur ^ 1;
            const bool ahead = t0 + TK < tiles;

            if (ahead && tid < TK) {
                const int ki = start + t0 + TK + tid;
                const int key = ki < n ? (sparse ? row_ids[ki] : ki) : -1;
                key_ids[nxt][tid] = key;
                key_off[nxt][tid] = key >= 0 ? static_cast<long long>(key) * rb : -1LL;
            }
            load_kv8_128(vt, vc_codes, vc_scales, key_off[cur], tid);
            qmm_frag::wait<1>();
            __syncthreads();

            float s[2] = {0.0f, 0.0f};
            qk_g8_smem(s, qs, kt, warp, lane, g, t, sel_lo, sel_hi);

            const int* keys = key_ids[cur];
            const int k0 = warp * 8 + 2 * t;
            s[0] = keys[k0] >= 0 ? __fmul_rn(s[0], SCALE) : -INFINITY;
            s[1] = keys[k0 + 1] >= 0 ? __fmul_rn(s[1], SCALE) : -INFINITY;
            float tile_m = fmaxf(s[0], s[1]);
            tile_m = fmaxf(tile_m, __shfl_xor_sync(0xffffffffu, tile_m, 1));
            tile_m = fmaxf(tile_m, __shfl_xor_sync(0xffffffffu, tile_m, 2));
            if (t == 0) red_m[warp][g] = tile_m;
            __syncthreads();

            if (ahead) load_kv8_128(kt, kc_codes, kc_scales, key_off[nxt], tid);

            const float tm = fmaxf(fmaxf(red_m[0][g], red_m[1][g]), fmaxf(red_m[2][g], red_m[3][g]));
            const bool active = tm != -INFINITY;
            const float next_m = active ? fmaxf(m, tm) : m;
            const float alpha = active ? (m == -INFINITY ? 0.0f : tf_exp(__fsub_rn(m, next_m))) : 1.0f;
            const float p0 = s[0] == -INFINITY ? 0.0f : tf_exp(__fsub_rn(s[0], next_m));
            const float p1 = s[1] == -INFINITY ? 0.0f : tf_exp(__fsub_rn(s[1], next_m));
            const __nv_bfloat162 pb = __floats2bfloat162_rn(p0, p1);
            *reinterpret_cast<uint32_t*>(&ps[g][k0]) = *reinterpret_cast<const uint32_t*>(&pb);
            float rows = __fadd_rn(p0, p1);
            rows = __fadd_rn(rows, __shfl_xor_sync(0xffffffffu, rows, 1));
            rows = __fadd_rn(rows, __shfl_xor_sync(0xffffffffu, rows, 2));
            if (t == 0) red_l[warp][g] = rows;

#pragma unroll
            for (int q = 0; q < 8; ++q) {
                o[q][0] = __fmul_rn(o[q][0], alpha);
                o[q][1] = __fmul_rn(o[q][1], alpha);
            }

            if (ahead) qmm_frag::wait<1>();
            else qmm_frag::wait<0>();
            __syncthreads();

            const float sum = __fadd_rn(__fadd_rn(__fadd_rn(red_l[0][g], red_l[1][g]), red_l[2][g]), red_l[3][g]);
            l = __fmaf_rn(l, alpha, sum);
            m = next_m;

            pv_g8(o, ps, vt, warp, lane, t);
            __syncthreads();
        }

        const bool active = l > 0.0f;
        const float next = active ? fmaxf(mm, m) : mm;
        const float a = active ? (mm == -INFINITY ? 0.0f : tf_exp(__fsub_rn(mm, next))) : 1.0f;
        const float bb = active ? tf_exp(__fsub_rn(m, next)) : 0.0f;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            oo[q][0] = __fmaf_rn(o[q][0], bb, __fmul_rn(oo[q][0], a));
            oo[q][1] = __fmaf_rn(o[q][1], bb, __fmul_rn(oo[q][1], a));
        }
        ll = __fmaf_rn(l, bb, __fmul_rn(ll, a));
        mm = next;
    }

    store_out_g8(reinterpret_cast<__nv_bfloat16*>(OUT_), oo, ll, r, H, hk, G, g, warp, t);
}

// Dense 2-row packed exact kv8 prompt attention (G <= 8, 128 thr, 100% M=16 TC, reverse CTA order for 48-SM GB10,
// compact Row8 kt/vt ping-pong, hoisted o *= alpha, LDS.128 scales, pipelined ldmatrix/MMA; 154 regs, 0 spill/stack).
extern "C" __global__ void __launch_bounds__(128, 3)
    fn_attn_fused8_g8_rows2(const __nv_bfloat16* __restrict__ Q, const uint8_t* __restrict__ KC,
                            const uint8_t* __restrict__ VC, const int* __restrict__ POS0, float* __restrict__ OUT_,
                            const int* __restrict__ IDS, const int* __restrict__ NKR, const int* __restrict__ SPR,
                            int M, int H, int HK, int G, int CH, float SCALE, int IDW, int QSA) {
    using namespace fn_fused8;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    typedef __nv_bfloat16 Row[HD + 8];
    Row* qs = reinterpret_cast<Row*>(smem_raw);
    Row8* kt = reinterpret_cast<Row8*>(qs + QR);
    Row8* vt = kt + TK;
    __nv_bfloat16 (*ps)[TK + 8] = reinterpret_cast<__nv_bfloat16 (*)[TK + 8]>(vt + TK);
    __shared__ float red_m[4][QR], red_l[4][QR];
    __shared__ long long key_off[2][TK];

    const int r0 = (gridDim.x - 1 - blockIdx.x) * 2, r1 = r0 + 1, hk = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int p0 = POS0[0];
    const int n2[2] = {r0 < M ? p0 + r0 + 1 : 0, r1 < M ? p0 + r1 + 1 : 0};
    const int nhi = max(n2[0], n2[1]);
    if (nhi <= 0) return;

    for (int e = tid; e < QR * (HD / 8); e += 128) {
        const int row_i = e >> 5, v = e & 31;
        const int h = row_i >> 3, qi = row_i & 7;
        const int rr = r0 + h;
        const bool live = rr < M && qi < G;
        qmm_frag::cp16z(&qs[row_i][8 * v], Q + (static_cast<long long>(min(rr, M - 1)) * H + hk * G + min(qi, G - 1)) * HD + 8 * v, live);
    }
    qmm_frag::commit();
    qmm_frag::wait<0>();
    __syncthreads();

    const long long rb = kv8::row_bytes(HK);
    const int v_col = tid & 15;
    const uint8_t* kc_codes = KC + hk * HD + 16 * v_col;
    const uint8_t* kc_scales = KC + HK * HD + hk * (HD / kv8::GROUP) * 2;
    const uint8_t* vc_codes = VC + hk * HD + 16 * v_col;
    const uint8_t* vc_scales = VC + HK * HD + hk * (HD / kv8::GROUP) * 2;
    const int idx_i = 2 * (t & 1);
    const uint32_t sel_lo = 0x7504u | (idx_i << 4);
    const uint32_t sel_hi = 0x7504u | ((idx_i + 1) << 4);

    float mm[2] = {-INFINITY, -INFINITY}, ll[2] = {0.0f, 0.0f}, oo[8][4] = {};
    const int c_end = (nhi + CH - 1) / CH;

    for (int cc = 0; cc < c_end; ++cc) {
        const int start = cc * CH;
        const int tiles = min(nhi - start, CH);
        float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
        float o[8][4] = {};

        if (tid < TK) {
            const int ki = start + tid;
            key_off[0][tid] = ki < nhi ? static_cast<long long>(ki) * rb : -1LL;
        }
        __syncthreads();
        load_kv8_128(kt, kc_codes, kc_scales, key_off[0], tid);

        for (int t0 = 0, it = 0; t0 < tiles; t0 += TK, ++it) {
            const int cur = it & 1, nxt = cur ^ 1;
            const bool ahead = t0 + TK < tiles;

            if (ahead && tid < TK) {
                const int ki = start + t0 + TK + tid;
                key_off[nxt][tid] = ki < nhi ? static_cast<long long>(ki) * rb : -1LL;
            }
            load_kv8_128(vt, vc_codes, vc_scales, key_off[cur], tid);
            qmm_frag::wait<1>();
            __syncthreads();

            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            qk_m16(s, qs, kt, warp, lane, g, t, sel_lo, sel_hi);

            const int k0 = warp * 8 + 2 * t;
            const int ki0 = start + t0 + k0;
            float tile_m[2] = {-INFINITY, -INFINITY};
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                s[2 * h] = ki0 < n2[h] ? __fmul_rn(s[2 * h], SCALE) : -INFINITY;
                s[2 * h + 1] = (ki0 + 1) < n2[h] ? __fmul_rn(s[2 * h + 1], SCALE) : -INFINITY;
                tile_m[h] = fmaxf(s[2 * h], s[2 * h + 1]);
                tile_m[h] = fmaxf(tile_m[h], __shfl_xor_sync(0xffffffffu, tile_m[h], 1));
                tile_m[h] = fmaxf(tile_m[h], __shfl_xor_sync(0xffffffffu, tile_m[h], 2));
                if (t == 0) red_m[warp][g + 8 * h] = tile_m[h];
            }
            __syncthreads();

            if (ahead) load_kv8_128(kt, kc_codes, kc_scales, key_off[nxt], tid);

            float next_m[2], alpha[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = g + 8 * h;
                const float tm = fmaxf(fmaxf(red_m[0][row], red_m[1][row]), fmaxf(red_m[2][row], red_m[3][row]));
                const bool active = tm != -INFINITY;
                next_m[h] = active ? fmaxf(m[h], tm) : m[h];
                alpha[h] = active ? (m[h] == -INFINITY ? 0.0f : tf_exp(__fsub_rn(m[h], next_m[h]))) : 1.0f;
                const float p0v = s[2 * h] == -INFINITY ? 0.0f : tf_exp(__fsub_rn(s[2 * h], next_m[h]));
                const float p1v = s[2 * h + 1] == -INFINITY ? 0.0f : tf_exp(__fsub_rn(s[2 * h + 1], next_m[h]));
                const __nv_bfloat162 pb = __floats2bfloat162_rn(p0v, p1v);
                *reinterpret_cast<uint32_t*>(&ps[row][k0]) = *reinterpret_cast<const uint32_t*>(&pb);
                float rows = __fadd_rn(p0v, p1v);
                rows = __fadd_rn(rows, __shfl_xor_sync(0xffffffffu, rows, 1));
                rows = __fadd_rn(rows, __shfl_xor_sync(0xffffffffu, rows, 2));
                if (t == 0) red_l[warp][row] = rows;
            }

#pragma unroll
            for (int q = 0; q < 8; ++q) {
                o[q][0] = __fmul_rn(o[q][0], alpha[0]);
                o[q][1] = __fmul_rn(o[q][1], alpha[0]);
                o[q][2] = __fmul_rn(o[q][2], alpha[1]);
                o[q][3] = __fmul_rn(o[q][3], alpha[1]);
            }

            if (ahead) qmm_frag::wait<1>();
            else qmm_frag::wait<0>();
            __syncthreads();

#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = g + 8 * h;
                const float sum = __fadd_rn(__fadd_rn(__fadd_rn(red_l[0][row], red_l[1][row]), red_l[2][row]), red_l[3][row]);
                l[h] = __fmaf_rn(l[h], alpha[h], sum);
                m[h] = next_m[h];
            }

            pv_m16(o, ps, vt, warp, lane, t);
            __syncthreads();
        }

#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const bool active = l[h] > 0.0f;
            const float next = active ? fmaxf(mm[h], m[h]) : mm[h];
            const float a = active ? (mm[h] == -INFINITY ? 0.0f : tf_exp(__fsub_rn(mm[h], next))) : 1.0f;
            const float bb = active ? tf_exp(__fsub_rn(m[h], next)) : 0.0f;
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                oo[q][2 * h] = __fmaf_rn(o[q][2 * h], bb, __fmul_rn(oo[q][2 * h], a));
                oo[q][2 * h + 1] = __fmaf_rn(o[q][2 * h + 1], bb, __fmul_rn(oo[q][2 * h + 1], a));
            }
            ll[h] = __fmaf_rn(l[h], bb, __fmul_rn(ll[h], a));
            mm[h] = next;
        }
    }

    __nv_bfloat16* OUT = reinterpret_cast<__nv_bfloat16*>(OUT_);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int rr = r0 + h;
        if (rr >= M || g >= G) continue;
        const long long row = (static_cast<long long>(rr) * H + hk * G + g) * HD;
#pragma unroll
        for (int q = 0; q < 8; q += 2) {
            const __nv_bfloat162 p0 = __floats2bfloat162_rn(__fdiv_rn(oo[q][2 * h], ll[h]), __fdiv_rn(oo[q + 1][2 * h], ll[h]));
            const __nv_bfloat162 p1 = __floats2bfloat162_rn(__fdiv_rn(oo[q][2 * h + 1], ll[h]), __fdiv_rn(oo[q + 1][2 * h + 1], ll[h]));
            uint2 v;
            v.x = *reinterpret_cast<const uint32_t*>(&p0);
            v.y = *reinterpret_cast<const uint32_t*>(&p1);
            *reinterpret_cast<uint2*>(OUT + row + kv8::value_at(warp, q, 2 * t)) = v;
        }
    }
}
