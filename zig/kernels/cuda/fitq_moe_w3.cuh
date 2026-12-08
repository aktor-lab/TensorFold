// Direct-from-sW MoE prefill (0 spills sm_80/86): gpre4_w3_seg (4w 30.5 KiB) & gpre8_w3_seg (8w 43.5 KiB).
#pragma once
#include "fitq_rf_pre.cuh"
#include "fitq_w3_dec.cuh"

namespace tf_fitq {

FQ_DEV void w3_cp_wait1() { asm volatile("cp.async.wait_group 1;" ::: "memory"); }

struct Pre4W3 {
    static constexpr int TOK = 64, CK = 64, BROW = 64, STAGES = 3;
    static constexpr int W_MAX_T6 = 12 * 512;   // 6144 B (t2..t6)
    static constexpr int W_MAX_ALL = 16 * 512;  // 8192 B (t2..plain8)
    static constexpr int B_BYTES = TOK * BROW;  // 4096 B
    static constexpr int STAGE_T6 = W_MAX_T6 + B_BYTES;    // 10240 B
    static constexpr int STAGE_ALL = W_MAX_ALL + B_BYTES;  // 12288 B
    static constexpr int TOK_OFF_T6 = STAGES * STAGE_T6;   // 30720 B
    static constexpr int TOK_OFF_ALL = STAGES * STAGE_ALL; // 36864 B
    static constexpr int SMEM_T6 = TOK_OFF_T6 + TOK * 8 + 16;   // 31248 B (30.5 KiB -> occ=3 sm_86, occ=4 sm_80)
    static constexpr int SMEM_ALL = TOK_OFF_ALL + TOK * 8 + 16; // 37392 B (36.5 KiB -> occ=2 sm_86, occ=4 sm_80)
};

struct Pre8W3 {
    static constexpr int TOK = 128, CK = 64, BROW = 64, STAGES = 3;
    static constexpr int W_T3P5 = (Fq10T3p5::WORDS / 4) * 512; // 7 * 512 = 3584 B
    static constexpr int W_T4 = (Fq10T4::WORDS / 4) * 512;     // 8 * 512 = 4096 B
    static constexpr int W_T5 = (Fq10T5::WORDS / 4) * 512;     // 10 * 512 = 5120 B
    static constexpr int W_MAX_T6 = 12 * 512;   // 6144 B
    static constexpr int W_MAX_ALL = 16 * 512;  // 8192 B
    static constexpr int B_BYTES = TOK * BROW;  // 8192 B
    static constexpr int STAGE_T6 = W_MAX_T6 + B_BYTES;    // 14336 B
    static constexpr int STAGE_ALL = W_MAX_ALL + B_BYTES;  // 16384 B
    static constexpr int TOK_OFF_T6 = STAGES * STAGE_T6;   // 43008 B
    static constexpr int TOK_OFF_ALL = STAGES * STAGE_ALL; // 49152 B
    static constexpr int SMEM_T3P5 = STAGES * (W_T3P5 + B_BYTES) + TOK * 12; // 36864 B (36.0 KiB -> occ=2 sm_120)
    static constexpr int SMEM_T4 = STAGES * (W_T4 + B_BYTES) + TOK * 12;     // 38400 B (37.5 KiB -> occ=2 sm_120)
    static constexpr int SMEM_T5 = STAGES * (W_T5 + B_BYTES) + TOK * 12;     // 41472 B (40.5 KiB -> occ=2 sm_120)
    static constexpr int SMEM_T6 = TOK_OFF_T6 + TOK * 12;  // 44544 B (43.5 KiB -> occ=2 sm_86, occ=3 sm_80)
    static constexpr int SMEM_ALL = TOK_OFF_ALL + TOK * 12;// 50688 B (49.5 KiB -> occ=2 sm_86/sm_80)
};

FQ_DEV int w3_bf_ucol(int ucol) {
    return ucol ^ ((ucol & 32) >> 3);
}

// Low-register 2-half B-load + dead-ws decode MMA step for 2x(MN) tile (0 spills on sm_80 & sm_86).
template <class Dec, int MN, int BROW, bool FULL_N = false>
FQ_DEV void w3_mma_step_2x(const uint4* __restrict__ sw, int wr, int lane,
                           const uint8_t* __restrict__ sb_c, int wn, int (&acc)[2][8][4]) {
    uint32_t a00[4], a10[4], a01[4], a11[4];
    if constexpr (std::is_same_v<Dec, T8>) {
        const uint4 u0 = sw[(4 * wr + 0) * 32 + lane];
        const uint4 u1 = sw[(4 * wr + 1) * 32 + lane];
        const uint4 u2 = sw[(4 * wr + 2) * 32 + lane];
        const uint4 u3 = sw[(4 * wr + 3) * 32 + lane];
        a00[0] = u0.x; a00[1] = u1.x; a00[2] = u0.y; a00[3] = u1.y;
        a01[0] = u0.z; a01[1] = u1.z; a01[2] = u0.w; a01[3] = u1.w;
        a10[0] = u2.x; a10[1] = u3.x; a10[2] = u2.y; a10[3] = u3.y;
        a11[0] = u2.z; a11[1] = u3.z; a11[2] = u2.w; a11[3] = u3.w;
    } else {
        W3Slice<Dec> ws;
        ws.load(sw, wr, lane);
        ws.decode(0, 0, a00);
        ws.decode(1, 0, a10);
        ws.decode(0, 1, a01);
        ws.decode(1, 1, a11);
    }
    // 2-wide B chunks (uint4 bb[2] = 8 regs instead of 16): saves 8 GPRs -> strict 0 spills on sm_80/86/120!
    constexpr int NCH = (MN + 1) / 2;
#pragma unroll
    for (int ch = 0; ch < NCH; ++ch) {
        const int k0 = 2 * ch;
        const int k1 = (k0 + 1 < MN) ? (k0 + 1) : -1;
        if constexpr (FULL_N && (MN % 2 == 0)) {
            const uint4 b0 = *reinterpret_cast<const uint4*>(sb_c + 8 * k0 * BROW);
            const uint4 b1 = *reinterpret_cast<const uint4*>(sb_c + 8 * (k0 + 1) * BROW);
            mma_u8(acc[0][k0], a00, b0.x, b0.y);
            mma_u8(acc[1][k0], a10, b0.x, b0.y);
            mma_u8(acc[0][k0], a01, b0.z, b0.w);
            mma_u8(acc[1][k0], a11, b0.z, b0.w);
            mma_u8(acc[0][k0 + 1], a00, b1.x, b1.y);
            mma_u8(acc[1][k0 + 1], a10, b1.x, b1.y);
            mma_u8(acc[0][k0 + 1], a01, b1.z, b1.w);
            mma_u8(acc[1][k0 + 1], a11, b1.z, b1.w);
        } else {
            uint4 b0 = (k0 < wn) ? *reinterpret_cast<const uint4*>(sb_c + 8 * k0 * BROW) : make_uint4(0u, 0u, 0u, 0u);
            uint4 b1 = (k1 >= 0 && k1 < wn) ? *reinterpret_cast<const uint4*>(sb_c + 8 * k1 * BROW) : make_uint4(0u, 0u, 0u, 0u);
            if (k0 < wn) {
                mma_u8(acc[0][k0], a00, b0.x, b0.y);
                mma_u8(acc[1][k0], a10, b0.x, b0.y);
                mma_u8(acc[0][k0], a01, b0.z, b0.w);
                mma_u8(acc[1][k0], a11, b0.z, b0.w);
            }
            if (k1 >= 0 && k1 < wn) {
                mma_u8(acc[0][k1], a00, b1.x, b1.y);
                mma_u8(acc[1][k1], a10, b1.x, b1.y);
                mma_u8(acc[0][k1], a01, b1.z, b1.w);
                mma_u8(acc[1][k1], a11, b1.z, b1.w);
            }
        }
    }
}

// Direct-from-sW 4x1 MoE prefill (128t, nth <= 64, 0 sA SMEM, 0 spills sm_80/86; reloads Seg after K-loop).
template <class Dec, bool SCATTER, int W_MAX = Pre4W3::W_MAX_T6>
FQ_DEV void gpre4_w3_seg(const Seg* __restrict__ segs, int per_u, int nth, float* __restrict__ y_f32, int ldy,
                         const int* __restrict__ members, const uint16_t* __restrict__ hdn_base) {
    constexpr int TOK = 64, BROW = 64, STAGES = 3;
    constexpr int B_BYTES = TOK * BROW;
    constexpr int STAGE = W_MAX + B_BYTES;
    constexpr int TOK_OFF = STAGES * STAGE;
    extern __shared__ uint4 smem[];
    uint8_t* sbase = reinterpret_cast<uint8_t*>(smem);
    float2* sTok = reinterpret_cast<float2*>(sbase + TOK_OFF);
    int2* sMeta = reinterpret_cast<int2*>(sbase + TOK_OFF + TOK * 8);
    const int tid = int(threadIdx.x), lane = tid & 31, w = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int wn = (nth + 7) >> 3;
    int nh;
    const uint4* wbase;
    const uint8_t* gsrc0;
    const uint8_t* gsrc1;
    {
        const int si = int(blockIdx.x) / per_u;
        const int blk = int(blockIdx.x) - si * per_u;
        if (tid == 0) sMeta[0] = make_int2(si, blk);
        const Seg* sp = segs + si;
        nh = sp->kt;
        if (tid < nth) {
            const int* tok_in = sp->tok_in;
            const int xr = tok_in ? tok_in[tid] : tid;
            sTok[tid] = make_float2(fmul(sp->c, i2f(sp->xsum[xr])), fmul(sp->xamax[xr], sp->g));
        } else if (tid < TOK) {
            sTok[tid] = make_float2(0.0f, 0.0f);
        }
        constexpr int WCH = Dec::WORDS / 4;
        wbase = reinterpret_cast<const uint4*>(sp->w) + size_t(blk) * nh * WCH * 32;
        const int r0 = tid >> 2, c16 = tid & 3;
        const int* tok_in = sp->tok_in;
        const int ldx = sp->ldx;
        const uint8_t* xq = reinterpret_cast<const uint8_t*>(sp->xq) + 16 * c16;
        const int xr0 = r0 < nth ? (tok_in ? tok_in[r0] : r0) : 0;
        const int xr1 = (r0 + 32) < nth ? (tok_in ? tok_in[r0 + 32] : (r0 + 32)) : 0;
        gsrc0 = xq + size_t(xr0) * ldx;
        gsrc1 = xq + size_t(xr1) * ldx;
    }

    auto sW = [&](int st) { return reinterpret_cast<uint4*>(sbase + st * STAGE); };
    auto sB = [&](int st) { return sbase + st * STAGE + W_MAX; };

    auto stage = [&](int h, int st) {
        const int r0 = int(threadIdx.x) >> 2, c16 = int(threadIdx.x) & 3;
        w3_stage_w<Dec, 128>(wbase, h, sW(st));
        uint8_t* b = sB(st) + r0 * BROW + 16 * c16;
        cp_async16(b, gsrc0 + 64 * h, (r0 < nth) ? 16 : 0);
        if (32 < nth) cp_async16(b + 32 * BROW, gsrc1 + 64 * h, (r0 + 32 < nth) ? 16 : 0);
    };

    int acc[2][8][4];
#pragma unroll
    for (int dj = 0; dj < 2; ++dj)
#pragma unroll
        for (int n = 0; n < 8; ++n)
#pragma unroll
            for (int r = 0; r < 4; ++r) acc[dj][n][r] = 0;

#pragma unroll
    for (int i = 0; i < STAGES - 1; ++i) {
        if (i < nh) stage(i, i);
        cp_async_commit();
    }

    auto run_loop = [&](auto max_n_tag) {
        constexpr int MN = decltype(max_n_tag)::value;
        int st = 0;
#pragma unroll 1
        for (int h = 0; h < nh; ++h) {
            w3_cp_wait1();
            __syncthreads();
            const int nf = h + STAGES - 1;
            const int nxt = (st == 0) ? 2 : (st - 1);
            if (nf < nh) stage(nf, nxt);
            cp_async_commit();
            w3_mma_step_2x<Dec, MN, BROW>(sW(st), w, lane, sB(st) + g * BROW + 16 * t, wn, acc);
            st = (st == 2) ? 0 : (st + 1);
        }
    };

    if (wn <= 5) run_loop(std::integral_constant<int, 5>{});
    else run_loop(std::integral_constant<int, 8>{});

    cp_async_wait0();
    __syncthreads();

    // Reload epilogue Seg metadata & blk from SMEM after K-loop -> 0 live prologue GPRs across K-loop!
    const int2 meta = sMeta[0];
    const int si = meta.x, blk = meta.y;
    const Seg s = segs[si];
    const bool bo1 = s.bo <= 1;
    const size_t first = SCATTER ? (size_t(s.out - hdn_base) / size_t(s.ldo)) : 0;

    if (bo1) {
        const int r_base = blk * 128 + 16 * g + 4 * w;
        const uint2 sv = epi_scales(s, r_base);
        const uint32_t sb = epi_signs(s, r_base);
        const float sc[4] = {
            h2f_bits(uint16_t(sv.x)), h2f_bits(uint16_t(sv.x >> 16)),
            h2f_bits(uint16_t(sv.y)), h2f_bits(uint16_t(sv.y >> 16))
        };
        uint32_t* sBF = reinterpret_cast<uint32_t*>(smem);
        const int ucol0 = w3_bf_ucol(8 * g + 2 * w);
        const int ucol1 = w3_bf_ucol(8 * g + 2 * w + 1);
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const int t0 = 8 * n + 2 * t;
            if (t0 < nth) {
                const float2 tk0 = sTok[t0];
                auto pack2 = [&](int v0, int v1, float cx, float mg, int ri) -> uint32_t {
                    float z0 = fneg_if(fmul(fsub(i2f(v0), cx), fmul(mg, sc[ri])), (sb >> ri) & 1u);
                    float z1 = fneg_if(fmul(fsub(i2f(v1), cx), fmul(mg, sc[ri + 1])), (sb >> (ri + 1)) & 1u);
                    return uint32_t(f2bf_bits(z0)) | (uint32_t(f2bf_bits(z1)) << 16);
                };
                sBF[t0 * 64 + ucol0] = pack2(acc[0][n][0], acc[0][n][2], tk0.x, tk0.y, 0);
                sBF[t0 * 64 + ucol1] = pack2(acc[1][n][0], acc[1][n][2], tk0.x, tk0.y, 2);
                if (t0 + 1 < nth) {
                    const float2 tk1 = sTok[t0 + 1];
                    sBF[(t0 + 1) * 64 + ucol0] = pack2(acc[0][n][1], acc[0][n][3], tk1.x, tk1.y, 0);
                    sBF[(t0 + 1) * 64 + ucol1] = pack2(acc[1][n][1], acc[1][n][3], tk1.x, tk1.y, 2);
                }
            }
        }
        __syncthreads();
        if constexpr (!SCATTER) {
            const bool aligned16 = ((s.ldo & 7) == 0) && ((reinterpret_cast<uintptr_t>(s.out) & 15) == 0) && ((blk * 128 + 128) <= s.N);
            if (aligned16) {
                const int lt = tid >> 4, c4 = tid & 15;
                const int sc4 = c4 ^ (c4 >> 3);
                const int out_col = blk * 128 + 8 * c4;
#pragma unroll 4
                for (int it = 0; it < 8; ++it) {
                    const int tok = lt + 8 * it;
                    if (tok >= nth) break;
                    const uint4 v = reinterpret_cast<const uint4*>(sBF + tok * 64)[sc4];
                    st_cs4(reinterpret_cast<uint4*>(s.out + size_t(tok) * s.ldo + out_col), v);
                }
            } else {
                const int row0 = blk * 128 + 4 * lane;
                const int u2s = w3_bf_ucol(lane * 2);
                for (int it = 0; it < 16; ++it) {
                    const int tok = w + 4 * it;
                    if (tok >= nth) break;
                    if (row0 < s.N) {
                        const uint2 v = *reinterpret_cast<const uint2*>(sBF + tok * 64 + u2s);
                        w3_st_cs2(reinterpret_cast<uint2*>(s.out + size_t(tok) * s.ldo + row0), v);
                    }
                }
            }
        } else {
            const int row0 = blk * 128 + 4 * lane;
            const int u2s = w3_bf_ucol(lane * 2);
            if (row0 < s.N) {
#pragma unroll 4
                for (int it = 0; it < 16; ++it) {
                    const int tok = w + 4 * it;
                    if (tok >= nth) break;
                    const uint2 v = *reinterpret_cast<const uint2*>(sBF + tok * 64 + u2s);
                    const int dst_p = members[first + tok];
                    st_cs4(reinterpret_cast<uint4*>(y_f32 + size_t(dst_p) * ldy + row0),
                           make_uint4(uint32_t(v.x & 0xFFFFu) << 16, v.x & 0xFFFF0000u,
                                      uint32_t(v.y & 0xFFFFu) << 16, v.y & 0xFFFF0000u));
                }
            }
        }
        return;
    }

    int* sI = reinterpret_cast<int*>(smem);
    const int row0 = blk * 128 + 4 * lane;
    const uint2 sv = epi_scales(s, row0);
    const uint32_t sb = epi_signs(s, row0);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int btok = 32 * half;
        if (btok < nth) {
#pragma unroll
            for (int dj = 0; dj < 2; ++dj)
#pragma unroll
                for (int dn = 0; dn < 4; ++dn)
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int n_idx = 4 * half + dn;
                        const int R = mrow(2 * w + dj, g, r >> 1), tok = 8 * n_idx + 2 * t + (r & 1);
                        if (tok < nth) sI[(tok - btok) * 132 + R] = acc[dj][n_idx][r];
                    }
            __syncthreads();
#pragma unroll 4
            for (int tt = 0; tt < 8; ++tt) {
                const int lt = 8 * w + tt, tok = btok + lt;
                if (tok >= nth) break;
                const int4 v = *reinterpret_cast<const int4*>(sI + lt * 132 + 4 * lane);
                const float2 tk = sTok[tok];
                epi_a8_rf_out<SCATTER>(s, tok, row0, sv, sb, tk.x, tk.y, lane, v, false, y_f32, ldy,
                                       SCATTER ? members[first + tok] : 0);
            }
            if (half == 0) __syncthreads();
        }
    }
}

// Direct-from-sW 4x2 Balanced MoE prefill (256 threads, 8 warps, nth <= 128, 0 sA SMEM, 0 spills, 0 stack frame).
template <class Dec, bool SCATTER, int W_MAX = Pre8W3::W_MAX_T6, bool UNI = false, bool SCATTER_BF16 = false>
FQ_DEV void gpre8_w3_seg(const Seg* __restrict__ sp, int blk, int nth, float* __restrict__ y_f32, int ldy,
                         const int* __restrict__ members, const uint16_t* __restrict__ hdn_base) {
    constexpr int TOK = 128, BROW = 64, STAGES = 3;
    static_assert(W_MAX >= (Dec::WORDS / 4) * 512, "Pre8W3 W_MAX smaller than compressed weight tile");
    constexpr int B_BYTES = TOK * BROW;
    constexpr int STAGE = W_MAX + B_BYTES;
    constexpr int TOK_OFF = STAGES * STAGE;
    extern __shared__ uint4 smem[];
    uint8_t* sbase = reinterpret_cast<uint8_t*>(smem);
    float2* sTok = reinterpret_cast<float2*>(sbase + TOK_OFF);
    uint32_t* sOff = reinterpret_cast<uint32_t*>(sbase + TOK_OFF + TOK * 8);
    const int tid = int(threadIdx.x), lane = tid & 31, w = tid >> 5;
    const int wr = w & 3, wc = w >> 2;
    const int g = lane >> 2, t = lane & 3;
    const int nh = sp->kt;

    const int tok_split = min(64, ((nth + 15) >> 4) << 3);
    const int wc_tok0 = wc ? tok_split : 0;
    const int wc_ntok = wc ? max(0, nth - tok_split) : min(nth, tok_split);
    const int wn = (wc_ntok + 7) >> 3;

    if (tid < TOK) {
        const int* tok_in = sp->tok_in;
        const int xr = tid < nth ? (tok_in ? tok_in[tid] : tid) : 0;
        sOff[tid] = uint32_t(xr) * uint32_t(sp->ldx);
        if (tid < nth) sTok[tid] = make_float2(fmul(sp->c, i2f(sp->xsum[xr])), fmul(sp->xamax[xr], sp->g));
        else sTok[tid] = make_float2(0.0f, 0.0f);
    }
    __syncthreads();

    auto sW = [&](int st) { return reinterpret_cast<uint4*>(sbase + st * STAGE); };
    auto sB = [&](int st) { return sbase + st * STAGE + W_MAX; };

    constexpr int WCH = Dec::WORDS / 4;
    const uint4* wbase = reinterpret_cast<const uint4*>(sp->w) + size_t(blk) * nh * WCH * 32;

    const int r0 = tid >> 2, c16 = tid & 3;
    const uint8_t* xb = reinterpret_cast<const uint8_t*>(sp->xq) + 16 * c16;
    const uint8_t* gsrc0 = xb + sOff[r0];
    const uint8_t* gsrc1 = xb + sOff[r0 + 64];
    const bool rv0 = (r0 < nth), rv1 = (r0 + 64 < nth);

    auto stage = [&](int h, int st) {
        w3_stage_w<Dec, 256>(wbase, h, sW(st));
        uint8_t* b = sB(st) + r0 * BROW + 16 * c16;
        cp_async16(b, gsrc0 + 64 * h, rv0 ? 16 : 0);
        if (64 < nth) cp_async16(b + 64 * BROW, gsrc1 + 64 * h, rv1 ? 16 : 0);
    };

    int acc[2][8][4];
#pragma unroll
    for (int dj = 0; dj < 2; ++dj)
#pragma unroll
        for (int n = 0; n < 8; ++n)
#pragma unroll
            for (int r = 0; r < 4; ++r) acc[dj][n][r] = 0;

#pragma unroll
    for (int i = 0; i < STAGES - 1; ++i) {
        if (i < nh) stage(i, i);
        cp_async_commit();
    }

    const int max_wn = (tok_split + 7) >> 3;
    auto run_loop = [&](auto max_n_tag, auto full_tag) {
        constexpr int MN = decltype(max_n_tag)::value;
        constexpr bool FULL_N = decltype(full_tag)::value;
        int st = 0;
#pragma unroll 1
        for (int h = 0; h < nh; ++h) {
            w3_cp_wait1();
            __syncthreads();
            const int nf = h + STAGES - 1;
            const int nxt = (st == 0) ? 2 : (st - 1);
            if (nf < nh) stage(nf, nxt);
            cp_async_commit();
            if (FULL_N || wn > 0) w3_mma_step_2x<Dec, MN, BROW, FULL_N>(sW(st), wr, lane, sB(st) + (wc_tok0 + g) * BROW + 16 * t, wn, acc);
            st = (st == 2) ? 0 : (st + 1);
        }
    };

    if constexpr (UNI) {
        if (nth == TOK) run_loop(std::integral_constant<int, 8>{}, std::true_type{});
        else if (max_wn <= 5) run_loop(std::integral_constant<int, 5>{}, std::false_type{});
        else run_loop(std::integral_constant<int, 8>{}, std::false_type{});
    } else {
        if (max_wn <= 5) run_loop(std::integral_constant<int, 5>{}, std::false_type{});
        else run_loop(std::integral_constant<int, 8>{}, std::false_type{});
    }

    cp_async_wait0();
    __syncthreads();

    const Seg s = *sp;
    const bool bo1 = s.bo <= 1;
    const size_t first = SCATTER ? (size_t(s.out - hdn_base) / size_t(s.ldo)) : 0;

    if (bo1) {
        const int r_base = blk * 128 + 16 * g + 4 * wr;
        const uint2 sv = epi_scales(s, r_base);
        const uint32_t sb = epi_signs(s, r_base);
        const float sc[4] = {
            h2f_bits(uint16_t(sv.x)), h2f_bits(uint16_t(sv.x >> 16)),
            h2f_bits(uint16_t(sv.y)), h2f_bits(uint16_t(sv.y >> 16))
        };
        uint32_t* sBF = reinterpret_cast<uint32_t*>(smem);
        const int ucol0 = w3_bf_ucol(8 * g + 2 * wr);
        const int ucol1 = w3_bf_ucol(8 * g + 2 * wr + 1);
        if (wn > 0) {
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                const int lt = 8 * n + 2 * t;
                if (lt < wc_ntok) {
                    const int t0 = wc_tok0 + lt;
                    const float2 tk0 = sTok[t0];
                    auto pack2 = [&](int v0, int v1, float cx, float mg, int ri) -> uint32_t {
                        float z0 = fneg_if(fmul(fsub(i2f(v0), cx), fmul(mg, sc[ri])), (sb >> ri) & 1u);
                        float z1 = fneg_if(fmul(fsub(i2f(v1), cx), fmul(mg, sc[ri + 1])), (sb >> (ri + 1)) & 1u);
                        return uint32_t(f2bf_bits(z0)) | (uint32_t(f2bf_bits(z1)) << 16);
                    };
                    sBF[t0 * 64 + ucol0] = pack2(acc[0][n][0], acc[0][n][2], tk0.x, tk0.y, 0);
                    sBF[t0 * 64 + ucol1] = pack2(acc[1][n][0], acc[1][n][2], tk0.x, tk0.y, 2);
                    if (lt + 1 < wc_ntok) {
                        const float2 tk1 = sTok[t0 + 1];
                        sBF[(t0 + 1) * 64 + ucol0] = pack2(acc[0][n][1], acc[0][n][3], tk1.x, tk1.y, 0);
                        sBF[(t0 + 1) * 64 + ucol1] = pack2(acc[1][n][1], acc[1][n][3], tk1.x, tk1.y, 2);
                    }
                }
            }
        }
        __syncthreads();
        if constexpr (!SCATTER) {
            const bool aligned16 = ((s.ldo & 7) == 0) && ((reinterpret_cast<uintptr_t>(s.out) & 15) == 0) && ((blk * 128 + 128) <= s.N);
            if (aligned16) {
                const int lt = tid >> 4, c4 = tid & 15;
                const int sc4 = c4 ^ (c4 >> 3);
                const int out_col = blk * 128 + 8 * c4;
#pragma unroll 4
                for (int it = 0; it < 8; ++it) {
                    const int tok = lt + 16 * it;
                    if (tok >= nth) break;
                    const uint4 v = reinterpret_cast<const uint4*>(sBF + tok * 64)[sc4];
                    st_cs4(reinterpret_cast<uint4*>(s.out + size_t(tok) * s.ldo + out_col), v);
                }
            } else {
                const int row0 = blk * 128 + 4 * lane;
                const int u2s = w3_bf_ucol(lane * 2);
                for (int it = 0; it < 16; ++it) {
                    const int tok = w + 8 * it;
                    if (tok >= nth) break;
                    if (row0 < s.N) {
                        const uint2 v = *reinterpret_cast<const uint2*>(sBF + tok * 64 + u2s);
                        w3_st_cs2(reinterpret_cast<uint2*>(s.out + size_t(tok) * s.ldo + row0), v);
                    }
                }
            }
        } else {
            const int row0 = blk * 128 + 4 * lane;
            const int u2s = w3_bf_ucol(lane * 2);
            if (row0 < s.N) {
#pragma unroll 4
                for (int it = 0; it < 16; ++it) {
                    const int tok = w + 8 * it;
                    if (tok >= nth) break;
                    const uint2 v = *reinterpret_cast<const uint2*>(sBF + tok * 64 + u2s);
                    const int dst_p = members[first + tok];
                    if constexpr (SCATTER_BF16) {
                        w3_st_cs2(reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(y_f32) + size_t(dst_p) * ldy + row0), v);
                    } else {
                        st_cs4(reinterpret_cast<uint4*>(y_f32 + size_t(dst_p) * ldy + row0),
                               make_uint4(uint32_t(v.x & 0xFFFFu) << 16, v.x & 0xFFFF0000u,
                                          uint32_t(v.y & 0xFFFFu) << 16, v.y & 0xFFFF0000u));
                    }
                }
            }
        }
        return;
    }

    if constexpr (UNI) {
        // Zero-conflict STS.128 / LDS.128 XOR-swizzled sI4[64][32] = 32 KiB (<= TOK_OFF for all codes).
        int4* sI4 = reinterpret_cast<int4*>(smem);
        const int row0 = blk * 128 + 4 * lane;
        const uint2 sv = epi_scales(s, row0);
        const uint32_t sb = epi_signs(s, row0);
        const float sc0 = h2f_bits(uint16_t(sv.x));
        const float sc1 = h2f_bits(uint16_t(sv.x >> 16));
        const float sc2 = h2f_bits(uint16_t(sv.y));
        const float sc3 = h2f_bits(uint16_t(sv.y >> 16));
        const int scol = (4 * g + wr) ^ t;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int btok = half ? tok_split : 0;
            const int hntok = half ? max(0, nth - tok_split) : min(nth, tok_split);
            if (hntok > 0) {
                if (wc == half && wn > 0) {
#pragma unroll
                    for (int n = 0; n < 8; ++n) {
                        const int lt0 = 8 * n + 2 * t;
                        if (lt0 < hntok) {
                            sI4[lt0 * 32 + scol] = make_int4(acc[0][n][0], acc[0][n][2], acc[1][n][0], acc[1][n][2]);
                            if (lt0 + 1 < hntok) {
                                sI4[(lt0 + 1) * 32 + scol] = make_int4(acc[0][n][1], acc[0][n][3], acc[1][n][1], acc[1][n][3]);
                            }
                        }
                    }
                }
                __syncthreads();
#pragma unroll 4
                for (int tt = 0; tt < 8; ++tt) {
                    const int lt = 8 * w + tt;
                    if (lt >= hntok) break;
                    const int4 v = sI4[lt * 32 + (lane ^ ((lt >> 1) & 3))];
                    const float2 tk = sTok[btok + lt];
                    float z[4] = {
                        fmul(fsub(i2f(v.x), tk.x), fmul(tk.y, sc0)),
                        fmul(fsub(i2f(v.y), tk.x), fmul(tk.y, sc1)),
                        fmul(fsub(i2f(v.z), tk.x), fmul(tk.y, sc2)),
                        fmul(fsub(i2f(v.w), tk.x), fmul(tk.y, sc3))
                    };
                    fwht_out(z, lane, s.bo);
                    if constexpr (SCATTER) {
                        if (row0 < s.N) {
                            const int dst_p = members[first + btok + lt];
                            if constexpr (SCATTER_BF16) {
                                const uint32_t p0 = uint32_t(f2bf_bits(fneg_if(z[0], sb & 1u))) |
                                                    (uint32_t(f2bf_bits(fneg_if(z[1], (sb >> 1) & 1u))) << 16);
                                const uint32_t p1 = uint32_t(f2bf_bits(fneg_if(z[2], (sb >> 2) & 1u))) |
                                                    (uint32_t(f2bf_bits(fneg_if(z[3], (sb >> 3) & 1u))) << 16);
                                w3_st_cs2(reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(y_f32) + size_t(dst_p) * ldy + row0),
                                          make_uint2(p0, p1));
                            } else {
                                const uint32_t b0 = uint32_t(f2bf_bits(fneg_if(z[0], sb & 1u))) << 16;
                                const uint32_t b1 = uint32_t(f2bf_bits(fneg_if(z[1], (sb >> 1) & 1u))) << 16;
                                const uint32_t b2 = uint32_t(f2bf_bits(fneg_if(z[2], (sb >> 2) & 1u))) << 16;
                                const uint32_t b3 = uint32_t(f2bf_bits(fneg_if(z[3], (sb >> 3) & 1u))) << 16;
                                st_cs4(reinterpret_cast<uint4*>(y_f32 + size_t(dst_p) * ldy + row0), make_uint4(b0, b1, b2, b3));
                            }
                        }
                    } else {
                        epi_store_sb(s, btok + lt, row0, sb, z);
                    }
                }
                if (half == 0 && nth > tok_split) __syncthreads();
            }
        }
        return;
    }

    int* sI = reinterpret_cast<int*>(smem);
    const int row0 = blk * 128 + 4 * lane;
    const uint2 sv = epi_scales(s, row0);
    const uint32_t sb = epi_signs(s, row0);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int btok = half ? tok_split : 0;
        const int hntok = half ? max(0, nth - tok_split) : min(nth, tok_split);
        if (hntok > 0) {
            if (wc == half && wn > 0) {
#pragma unroll
                for (int dj = 0; dj < 2; ++dj)
#pragma unroll
                    for (int n = 0; n < 8; ++n)
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            const int R = mrow(2 * wr + dj, g, r >> 1), lt = 8 * n + 2 * t + (r & 1);
                            if (lt < hntok) sI[lt * 132 + R] = acc[dj][n][r];
                        }
            }
            __syncthreads();
#pragma unroll 4
            for (int tt = 0; tt < 8; ++tt) {
                const int lt = 8 * w + tt;
                if (lt >= hntok) break;
                const int4 v = *reinterpret_cast<const int4*>(sI + lt * 132 + 4 * lane);
                const float2 tk = sTok[btok + lt];
                epi_a8_rf_out<SCATTER>(s, btok + lt, row0, sv, sb, tk.x, tk.y, lane, v, false, y_f32, ldy,
                                       SCATTER ? members[first + btok + lt] : 0);
            }
            if (half == 0) __syncthreads();
        }
    }
}

}  // namespace tf_fitq
