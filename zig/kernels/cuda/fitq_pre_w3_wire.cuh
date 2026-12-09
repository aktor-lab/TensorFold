// Direct-from-sW FITQ prefill kernel entrypoints (<= 49.5 KiB SMEM, occ >= 2 sm_80/86, 0 spills sm_80/86).
#pragma once
#include "fitq_dense_w3.cuh"

// ===== Dense Prefill: Upgraded 8w 2x4 (1-pass st_cs4 BF16 epilogue + L2 CTA swizzle, 48 KiB, occ=2) =====
extern "C" __global__ void __launch_bounds__(256, 2) tf_fitq_pre1c_w3(
    const tf_fitq::Seg* segs, int nseg, int rows, const uint4* tab, int nch2) {
    tf_fitq::gpre_dense_w3_2x4_body<tf_fitq::V_FULL, false>(segs, nseg, rows, tab, nch2);
}
extern "C" __global__ void __launch_bounds__(256, 2) tf_fitq_pre1c_w3_sums(
    const tf_fitq::Seg* segs, int nseg, int rows, const uint4* tab, int nch2) {
    tf_fitq::gpre_dense_w3_2x4_body<tf_fitq::V_ACC, false>(segs, nseg, rows, tab, nch2);
}
extern "C" __global__ void __launch_bounds__(256, 2) tf_fitq_pre_plain8_direct_w3(
    const tf_fitq::Seg* segs, int nseg, int rows) {
    tf_fitq::gpre_dense_w3_2x4_body<tf_fitq::V_FULL, true>(segs, nseg, rows, nullptr, 0);
}
extern "C" __global__ void __launch_bounds__(256, 2) tf_fitq_pre_plain8_direct_w3_sums(
    const tf_fitq::Seg* segs, int nseg, int rows) {
    tf_fitq::gpre_dense_w3_2x4_body<tf_fitq::V_ACC, true>(segs, nseg, rows, nullptr, 0);
}
extern "C" __global__ void __launch_bounds__(256, 2) tf_fitq_pre_plain8_hc_up_mix_d2048(
    const tf_fitq::Seg* segs, const uint16_t* norm, uint16_t* mixed, float* xsm, int rows) {
    tf_fitq::gpre_plain8_hc_up_mix_d2048_body(segs, norm, mixed, xsm, rows);
}

// ===== Dense Narrow-N / Large-K Split-K (non-atomic int4 slices, 48 KiB, occ=2) =====
extern "C" __global__ void __launch_bounds__(256, 2) tf_fitq_pre1c_sk_w3(
    const tf_fitq::Seg* segs, int nseg, int rows, const uint4* tab, int nch2,
    int nsplits, int* sk_buf, unsigned* sk_cnt) {
    tf_fitq::gpre_dense_w3_splitk_2x4_body<false>(segs, nseg, rows, tab, nch2, nsplits, sk_buf, sk_cnt);
}
extern "C" __global__ void __launch_bounds__(256, 2) tf_fitq_pre_plain8_sk_w3(
    const tf_fitq::Seg* segs, int nseg, int rows,
    int nsplits, int* sk_buf, unsigned* sk_cnt) {
    tf_fitq::gpre_dense_w3_splitk_2x4_body<true>(segs, nseg, rows, nullptr, 0, nsplits, sk_buf, sk_cnt);
}

// ===== MoE Prefill: 4-warp 4x1 direct-from-sW (30.75 KiB t2..t6 / 36.75 KiB all8, occ=4 sm_80 / occ=3 sm_86) =====
#define TF_W3_PRE4_CASE(ID, DEC, SC, WMAX) \
    case ID: tf_fitq::gpre4_w3_seg<tf_fitq::DEC, SC, WMAX>(segs, per_u, nth, y_f32, ldy, members, hdn_base); break;

#define TF_W3_PRE4_SW_L3(SC) \
    TF_W3_PRE4_CASE(0, SyAv4f4,  SC, tf_fitq::Pre4W3::W_MAX_T6) \
    TF_W3_PRE4_CASE(1, SyAvT2p5, SC, tf_fitq::Pre4W3::W_MAX_T6) \
    TF_W3_PRE4_CASE(2, SyAvT3,   SC, tf_fitq::Pre4W3::W_MAX_T6) \
    TF_W3_PRE4_CASE(3, Fq10T3p5, SC, tf_fitq::Pre4W3::W_MAX_T6) \
    TF_W3_PRE4_CASE(4, Fq10T4,   SC, tf_fitq::Pre4W3::W_MAX_T6) \
    TF_W3_PRE4_CASE(5, Fq10T5,   SC, tf_fitq::Pre4W3::W_MAX_T6)

#define TF_W3_PRE4_SW_T6(SC) \
    TF_W3_PRE4_SW_L3(SC) \
    TF_W3_PRE4_CASE(6, Fq10T6,   SC, tf_fitq::Pre4W3::W_MAX_T6)

#define TF_W3_PRE4_SW_ALL(SC) \
    TF_W3_PRE4_CASE(0, SyAv4f4,  SC, tf_fitq::Pre4W3::W_MAX_ALL) \
    TF_W3_PRE4_CASE(1, SyAvT2p5, SC, tf_fitq::Pre4W3::W_MAX_ALL) \
    TF_W3_PRE4_CASE(2, SyAvT3,   SC, tf_fitq::Pre4W3::W_MAX_ALL) \
    TF_W3_PRE4_CASE(3, Fq10T3p5, SC, tf_fitq::Pre4W3::W_MAX_ALL) \
    TF_W3_PRE4_CASE(4, Fq10T4,   SC, tf_fitq::Pre4W3::W_MAX_ALL) \
    TF_W3_PRE4_CASE(5, Fq10T5,   SC, tf_fitq::Pre4W3::W_MAX_ALL) \
    TF_W3_PRE4_CASE(6, Fq10T6,   SC, tf_fitq::Pre4W3::W_MAX_ALL) \
    TF_W3_PRE4_CASE(7, T8,       SC, tf_fitq::Pre4W3::W_MAX_ALL)

#define TF_W3_PRE4_KERN(NAME, MB, SW) \
    extern "C" __global__ void __launch_bounds__(128, MB) NAME##_rf( \
        const tf_fitq::Seg* segs, const uint8_t* codes, const int* live, int per_u) { \
        if (per_u <= 0) return; \
        const int nseg = *live, si = int(blockIdx.x) / per_u; \
        if (si >= nseg) return; \
        const tf_fitq::Seg* sp = segs + si; \
        const int nth = min(tf_fitq::Pre4W3::TOK, sp->ntok); \
        if (nth <= 0) return; \
        float* y_f32 = nullptr; int ldy = 0; const int* members = nullptr; const uint16_t* hdn_base = nullptr; \
        switch (codes[si]) { SW(false) default: break; } \
    } \
    extern "C" __global__ void __launch_bounds__(128, MB) NAME##_out( \
        const tf_fitq::Seg* segs, const uint8_t* codes, const int* live, int per_u, \
        float* y_f32, int ldy, const int* members, const uint16_t* hdn_base) { \
        if (per_u <= 0) return; \
        const int nseg = *live, si = int(blockIdx.x) / per_u; \
        if (si >= nseg) return; \
        const tf_fitq::Seg* sp = segs + si; \
        const int nth = min(tf_fitq::Pre4W3::TOK, sp->ntok); \
        if (nth <= 0) return; \
        switch (codes[si]) { SW(true) default: break; } \
    }

TF_W3_PRE4_KERN(tf_fitq_pre4_mix_l3_w3, 4, TF_W3_PRE4_SW_L3)
TF_W3_PRE4_KERN(tf_fitq_pre4_mix_t6_w3, 4, TF_W3_PRE4_SW_T6)
TF_W3_PRE4_KERN(tf_fitq_pre4_mix_w3,    4, TF_W3_PRE4_SW_ALL)

// ===== MoE Prefill: 8-warp 4x2 balanced tok_split direct-from-sW (43.5 KiB t2..t6 / 49.5 KiB all8, occ=2) =====
#define TF_W3_PRE8_CASE(ID, DEC, SC, WMAX) \
    case ID: tf_fitq::gpre8_w3_seg<tf_fitq::DEC, SC, WMAX>(sp, blk, nth, y_f32, ldy, members, hdn_base); break;

#define TF_W3_PRE8_SW_T6(SC) \
    TF_W3_PRE8_CASE(0, SyAv4f4,  SC, tf_fitq::Pre8W3::W_MAX_T6) \
    TF_W3_PRE8_CASE(1, SyAvT2p5, SC, tf_fitq::Pre8W3::W_MAX_T6) \
    TF_W3_PRE8_CASE(2, SyAvT3,   SC, tf_fitq::Pre8W3::W_MAX_T6) \
    TF_W3_PRE8_CASE(3, Fq10T3p5, SC, tf_fitq::Pre8W3::W_MAX_T6) \
    TF_W3_PRE8_CASE(4, Fq10T4,   SC, tf_fitq::Pre8W3::W_MAX_T6) \
    TF_W3_PRE8_CASE(5, Fq10T5,   SC, tf_fitq::Pre8W3::W_MAX_T6) \
    TF_W3_PRE8_CASE(6, Fq10T6,   SC, tf_fitq::Pre8W3::W_MAX_T6)

#define TF_W3_PRE8_SW_ALL(SC) \
    TF_W3_PRE8_CASE(0, SyAv4f4,  SC, tf_fitq::Pre8W3::W_MAX_ALL) \
    TF_W3_PRE8_CASE(1, SyAvT2p5, SC, tf_fitq::Pre8W3::W_MAX_ALL) \
    TF_W3_PRE8_CASE(2, SyAvT3,   SC, tf_fitq::Pre8W3::W_MAX_ALL) \
    TF_W3_PRE8_CASE(3, Fq10T3p5, SC, tf_fitq::Pre8W3::W_MAX_ALL) \
    TF_W3_PRE8_CASE(4, Fq10T4,   SC, tf_fitq::Pre8W3::W_MAX_ALL) \
    TF_W3_PRE8_CASE(5, Fq10T5,   SC, tf_fitq::Pre8W3::W_MAX_ALL) \
    TF_W3_PRE8_CASE(6, Fq10T6,   SC, tf_fitq::Pre8W3::W_MAX_ALL) \
    TF_W3_PRE8_CASE(7, T8,       SC, tf_fitq::Pre8W3::W_MAX_ALL)

#define TF_W3_PRE8_KERN(NAME, SW) \
    extern "C" __global__ void __launch_bounds__(256, 2) NAME##_rf( \
        const tf_fitq::Seg* segs, const uint8_t* codes, const int* live, const int* off_p, int per_u) { \
        if (per_u <= 0) return; \
        const int nseg = *live, si_l = int(blockIdx.x) / per_u; \
        if (si_l >= nseg) return; \
        const int si = (off_p ? *off_p : 0) + si_l; \
        const tf_fitq::Seg* sp = segs + si; \
        const int blk = int(blockIdx.x) - si_l * per_u, nth = min(tf_fitq::Pre8W3::TOK, sp->ntok); \
        if (nth <= 0) return; \
        float* y_f32 = nullptr; int ldy = 0; const int* members = nullptr; const uint16_t* hdn_base = nullptr; \
        switch (codes[si]) { SW(false) default: break; } \
    } \
    extern "C" __global__ void __launch_bounds__(256, 2) NAME##_out( \
        const tf_fitq::Seg* segs, const uint8_t* codes, const int* live, const int* off_p, int per_u, \
        float* y_f32, int ldy, const int* members, const uint16_t* hdn_base) { \
        if (per_u <= 0) return; \
        const int nseg = *live, si_l = int(blockIdx.x) / per_u; \
        if (si_l >= nseg) return; \
        const int si = (off_p ? *off_p : 0) + si_l; \
        const tf_fitq::Seg* sp = segs + si; \
        const int blk = int(blockIdx.x) - si_l * per_u, nth = min(tf_fitq::Pre8W3::TOK, sp->ntok); \
        if (nth <= 0) return; \
        switch (codes[si]) { SW(true) default: break; } \
    }

TF_W3_PRE8_KERN(tf_fitq_pre8_mix_t6_w3, TF_W3_PRE8_SW_T6)
TF_W3_PRE8_KERN(tf_fitq_pre8_mix_w3,    TF_W3_PRE8_SW_ALL)

// ===== Uniform MoE Prefill: specialized per-code 8-warp 4x2 direct-from-sW (34.5-40.5 KiB, occ=2, 0 spills) =====
#define TF_W3_PRE8_UNI_KERN(NAME, DEC, WBYTES) \
    extern "C" __global__ void __launch_bounds__(256, 2) tf_fitq_pre8_w3_##NAME##_rf( \
        const tf_fitq::Seg* segs, const int* counts, int nseg, int per_u) { \
        if (per_u <= 0 || nseg <= 0) return; \
        const int live = counts ? min(*counts, nseg) : nseg; \
        const int si = int(blockIdx.x) / per_u; \
        if (si >= live) return; \
        const tf_fitq::Seg* sp = segs + si; \
        const int blk = int(blockIdx.x) - si * per_u, nth = min(tf_fitq::Pre8W3::TOK, sp->ntok); \
        if (nth <= 0) return; \
        tf_fitq::gpre8_w3_seg<tf_fitq::DEC, false, WBYTES, true>(sp, blk, nth, nullptr, 0, nullptr, nullptr); \
    } \
    extern "C" __global__ void __launch_bounds__(256, 2) tf_fitq_pre8_w3_##NAME##_out( \
        const tf_fitq::Seg* segs, const int* counts, int nseg, int per_u, \
        float* y_f32, int ldy, const int* members, const uint16_t* hdn_base) { \
        if (per_u <= 0 || nseg <= 0) return; \
        const int live = counts ? min(*counts, nseg) : nseg; \
        const int si = int(blockIdx.x) / per_u; \
        if (si >= live) return; \
        const tf_fitq::Seg* sp = segs + si; \
        const int blk = int(blockIdx.x) - si * per_u, nth = min(tf_fitq::Pre8W3::TOK, sp->ntok); \
        if (nth <= 0) return; \
        tf_fitq::gpre8_w3_seg<tf_fitq::DEC, true, WBYTES, true, false>(sp, blk, nth, y_f32, ldy, members, hdn_base); \
    } \
    extern "C" __global__ void __launch_bounds__(256, 2) tf_fitq_pre8_w3_##NAME##_out_bf16( \
        const tf_fitq::Seg* segs, const int* counts, int nseg, int per_u, \
        float* y_bf16, int ldy, const int* members, const uint16_t* hdn_base) { \
        if (per_u <= 0 || nseg <= 0) return; \
        const int live = counts ? min(*counts, nseg) : nseg; \
        const int si = int(blockIdx.x) / per_u; \
        if (si >= live) return; \
        const tf_fitq::Seg* sp = segs + si; \
        const int blk = int(blockIdx.x) - si * per_u, nth = min(tf_fitq::Pre8W3::TOK, sp->ntok); \
        if (nth <= 0) return; \
        tf_fitq::gpre8_w3_seg<tf_fitq::DEC, true, WBYTES, true, true>(sp, blk, nth, y_bf16, ldy, members, hdn_base); \
    }

TF_W3_PRE8_UNI_KERN(t3p5, Fq10T3p5, tf_fitq::Pre8W3::W_T3P5)
TF_W3_PRE8_UNI_KERN(t4,   Fq10T4,   tf_fitq::Pre8W3::W_T4)
TF_W3_PRE8_UNI_KERN(t5,   Fq10T5,   tf_fitq::Pre8W3::W_T5)
