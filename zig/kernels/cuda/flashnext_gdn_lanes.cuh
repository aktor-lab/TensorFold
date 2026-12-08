// A shared pass's lanes, one launch a DeltaNet step (blockIdx.z the lane, each its lone launch's program). Each step
#include "common/glue_math.cuh"
namespace fn_lanes {
constexpr int MAXL = 16;
constexpr int MAXL_P = 64;
struct Lane {
    const __nv_bfloat16* proj;  // the lane's projection rows in the pass
    __nv_bfloat16* conv;        // its conv window
    float* state;               // its DeltaNet state (the chain's start)
    float* state_out;           // the window's end state (a spare); null: in place, or with a log none stored
    float* log;                 // its pending-row log (fn_late, whole heads only); null: none
    const unsigned* ctl;
    __nv_bfloat16* keep_proj;   // where its rollback keeps the rows and the conv window before them; null: none
    __nv_bfloat16* keep_hist;
    int row0, rows;             // its first row in the pass, its rows
};
struct Lanes {
    Lane l[MAXL];
    int n;
};
struct LanesP {
    Lane l[MAXL_P];
    int n;
};
struct PleLane {
    __nv_bfloat16* tail;
    __nv_bfloat16* keep_tail;   // where rollback saves pre-window tail (null: none)
    __nv_bfloat16* keep_nrow;   // where rollback saves window ple_nrow (null: none)
    int row0, rows;
};
struct PleLanes {
    PleLane l[MAXL_P];
    int n;
    int _pad[3];
};
// Whether NK, NV are the whole layer's heads: the pending-row log runs with those alone.
template <int NK, int NV> constexpr bool whole = NK == fn_gdn::NK && NV == fn_gdn::NV;
}  // namespace fn_lanes

// Each lane's rows and conv window into its keep (the lone pass's two copies), 16 bytes a thread.
template <int NK, int NV, typename Table>
static __device__ __forceinline__ void gdn_lanes_keep(const Table& t) {
    using namespace fn_gdn;
    constexpr int C = G<NK, NV>::C, PW = G<NK, NV>::PW;
    if (static_cast<int>(blockIdx.y) >= t.n) return;
    const fn_lanes::Lane& l = t.l[blockIdx.y];
    const long long nproj = (long long)l.rows * PW * 2 / 16, nhist = (long long)(TAPS - 1) * C * 2 / 16;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < nproj + nhist; i += (long long)gridDim.x * blockDim.x) {
        if (i < nproj) {
            if (l.keep_proj) reinterpret_cast<uint4*>(l.keep_proj)[i] = reinterpret_cast<const uint4*>(l.proj)[i];
        } else if (l.keep_hist) reinterpret_cast<uint4*>(l.keep_hist)[i - nproj] = reinterpret_cast<const uint4*>(l.conv)[i - nproj];
    }
}

// fn_gdn_front (or, with a log, fn_gdn_front_log) of every lane: grid (the widest lane's rows, NK + NV, lanes).
template <int NK, int NV, typename Table>
static __device__ __forceinline__ void gdn_lanes_front(
        const __nv_bfloat16* __restrict__ cw, const float* __restrict__ a_log, const float* __restrict__ dt_bias,
        float* __restrict__ qn, float* __restrict__ kn, float* __restrict__ v, float* __restrict__ gb, int log_rows,
        const Table& t) {
    using namespace fn_gdn;
    if (static_cast<int>(blockIdx.z) >= t.n) return;
    const fn_lanes::Lane& l = t.l[blockIdx.z];
    if ((int)blockIdx.x >= l.rows) return;
    float* q = qn + (size_t)l.row0 * NK * DK;
    if (l.log) {
        if constexpr (fn_lanes::whole<NK, NV>) {
            float* vl = l.log + (size_t)log_rows * NK * DK;
            gdn_front<NK, NV, true>(l.proj, l.conv, cw, a_log, dt_bias, q, l.log, vl, vl + (size_t)log_rows * NV * DV, l.ctl, log_rows);
        } else __trap();  // a rank's half takes no pending rows
    } else {
        gdn_front<NK, NV, false>(l.proj, l.conv, cw, a_log, dt_bias, q, kn + (size_t)l.row0 * NK * DK, v + (size_t)l.row0 * NV * DV,
                         gb + (size_t)l.row0 * NV * 2, nullptr, 1);
    }
}

// Every lane's chain (with a log fn_gdn_rows_late, else fn_gdn_rows_to or in place): grid (NV, DV / 16, lanes).
template <int NK, int NV, bool AllowLog = true, typename Table = fn_lanes::Lanes, GdnStateFmt FMT = GdnStateFmt::Fp32>
static __device__ __forceinline__ void gdn_lanes_chain(
        const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ v, const float* __restrict__ gb,
        float* __restrict__ ys, int log_rows, int store_above, const Table& t) {
    using namespace fn_gdn;
    if (static_cast<int>(blockIdx.z) >= t.n) return;
    const fn_lanes::Lane& l = t.l[blockIdx.z];
    // the late call's row offsets in 32 bits (a pass's rows fit): the undrafted path's setup then compiles as in
    if constexpr (AllowLog) if (l.log) {
        const unsigned r0 = (unsigned)l.row0;
        if constexpr (fn_lanes::whole<NK, NV>) gdn_rows_late<FMT>(qn + r0 * (NK * DK), l.log, l.ctl, log_rows, store_above, l.state, l.state_out, l.rows,
                                                                    ys + r0 * (NV * DV));
        else __trap();  // a rank's half takes no pending rows
        return;
    }
    gdn_rows<NK, NV, FMT>(qn + (size_t)l.row0 * NK * DK, kn + (size_t)l.row0 * NK * DK, v + (size_t)l.row0 * NV * DV,
                            gb + (size_t)l.row0 * NV * 2, l.state, l.state_out ? l.state_out : l.state, l.rows,
                            ys + (size_t)l.row0 * NV * DV);
}

// Every lane's conv window moved on past its rows: grid (C / 256 rounded up, lanes).
template <int NK, int NV, typename Table>
static __device__ __forceinline__ void gdn_lanes_shift(const Table& t) {
    using namespace fn_gdn;
    constexpr int C = G<NK, NV>::C, PW = G<NK, NV>::PW;
    if (static_cast<int>(blockIdx.y) >= t.n) return;
    const fn_lanes::Lane& l = t.l[blockIdx.y];
    shift_window(l.conv, l.proj, PW, l.rows, TAPS - 1, C);
}

// Batched rollback of all linear layers' conv windows + PLE n-gram tail across all lanes in one launch (16B
template <int NK, int NV>
static __device__ __forceinline__ void gdn_lanes_roll(
        const fn_lanes::LanesP* __restrict__ gdn_tabs, int n_linear,
        const fn_lanes::PleLanes* __restrict__ ple_tab, int ple_taps, int ple_wide) {
    using namespace fn_gdn;
    constexpr int C = G<NK, NV>::C, PW = G<NK, NV>::PW;
    constexpr int C_W = C * 2 / 16, PW_W = PW * 2 / 16;
    static_assert(C * 2 % 16 == 0 && PW * 2 % 16 == 0, "conv and proj widths are 16-byte aligned");
    const int lane = static_cast<int>(blockIdx.z);
    const int job = static_cast<int>(blockIdx.y);
    const int w = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    if (job < n_linear) {
        const fn_lanes::LanesP& t = gdn_tabs[job];
        if (lane >= t.n || w >= C_W) return;
        const fn_lanes::Lane& l = t.l[lane];
        uint4* __restrict__ dst = reinterpret_cast<uint4*>(l.keep_hist);
        const uint4* __restrict__ hist = reinterpret_cast<const uint4*>(l.conv);
        const uint4* __restrict__ rows = reinterpret_cast<const uint4*>(l.proj);
        const int keep = l.rows;
#pragma unroll
        for (int r = 0; r < TAPS - 1; ++r) {
            const int src = r + keep;
            dst[static_cast<long long>(r) * C_W + w] =
                src < TAPS - 1 ? hist[static_cast<long long>(src) * C_W + w]
                               : rows[static_cast<long long>(src - (TAPS - 1)) * PW_W + w];
        }
    } else if (job == n_linear) {
        if (lane >= ple_tab->n) return;
        const int wide_w = ple_wide * 2 / 16;
        if (w >= wide_w) return;
        const fn_lanes::PleLane& pl = ple_tab->l[lane];
        uint4* __restrict__ dst = reinterpret_cast<uint4*>(pl.tail);
        const uint4* __restrict__ hist = reinterpret_cast<const uint4*>(pl.keep_tail);
        const uint4* __restrict__ rows = reinterpret_cast<const uint4*>(pl.keep_nrow);
        const int keep = pl.rows;
        for (int r = 0; r < ple_taps; ++r) {
            const int src = r + keep;
            dst[static_cast<long long>(r) * wide_w + w] =
                src < ple_taps ? hist[static_cast<long long>(src) * wide_w + w]
                               : rows[static_cast<long long>(src - ple_taps) * wide_w + w];
        }
    }
}

#define FN_GDN_LANES(SUFFIX, NK_, NV_)                                                                                      \
    extern "C" __global__ void fn_gdn_lanes_keep##SUFFIX(const fn_lanes::Lanes t) { gdn_lanes_keep<NK_, NV_>(t); }          \
    extern "C" __global__ void fn_gdn_lanes_keep_p##SUFFIX(const fn_lanes::LanesP* t) { gdn_lanes_keep<NK_, NV_>(*t); }     \
    extern "C" __global__ void __launch_bounds__(256) fn_gdn_lanes_front##SUFFIX(                                           \
            const __nv_bfloat16* __restrict__ cw, const float* __restrict__ a_log, const float* __restrict__ dt_bias,       \
            float* __restrict__ qn, float* __restrict__ kn, float* __restrict__ v, float* __restrict__ gb, int log_rows,   \
            const fn_lanes::Lanes t) {                                                                                      \
        gdn_lanes_front<NK_, NV_>(cw, a_log, dt_bias, qn, kn, v, gb, log_rows, t);                                          \
    }                                                                                                                       \
    extern "C" __global__ void __launch_bounds__(256) fn_gdn_lanes_front_p##SUFFIX(                                         \
            const __nv_bfloat16* __restrict__ cw, const float* __restrict__ a_log, const float* __restrict__ dt_bias,       \
            float* __restrict__ qn, float* __restrict__ kn, float* __restrict__ v, float* __restrict__ gb, int log_rows,   \
            const fn_lanes::LanesP* t) {                                                                                    \
        gdn_lanes_front<NK_, NV_>(cw, a_log, dt_bias, qn, kn, v, gb, log_rows, *t);                                         \
    }                                                                                                                       \
    extern "C" __global__ void __launch_bounds__(128) fn_gdn_lanes_chain##SUFFIX(                                           \
            const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ v,                        \
            const float* __restrict__ gb, float* __restrict__ ys, int log_rows, int store_above, const fn_lanes::Lanes t) { \
        gdn_lanes_chain<NK_, NV_>(qn, kn, v, gb, ys, log_rows, store_above, t);                                             \
    }                                                                                                                       \
    extern "C" __global__ void __launch_bounds__(128) fn_gdn_lanes_chain_p##SUFFIX(                                         \
            const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ v,                        \
            const float* __restrict__ gb, float* __restrict__ ys, int log_rows, int store_above, const fn_lanes::LanesP* t) {\
        /* Qwen4 TP1's staged verify descriptors cannot carry a pending-row log. */                                        \
        gdn_lanes_chain<NK_, NV_, NV_ != 32>(qn, kn, v, gb, ys, log_rows, store_above, *t);                                 \
    }                                                                                                                       \
    extern "C" __global__ void __launch_bounds__(128) fn_gdn_lanes_chain_fp16s##SUFFIX(                                     \
            const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ v,                        \
            const float* __restrict__ gb, float* __restrict__ ys, int log_rows, int store_above, const fn_lanes::Lanes t) { \
        gdn_lanes_chain<NK_, NV_, fn_lanes::whole<NK_, NV_>, fn_lanes::Lanes, GdnStateFmt::Fp16Scaled>(qn, kn, v, gb, ys, log_rows, store_above, t); \
    }                                                                                                                       \
    extern "C" __global__ void __launch_bounds__(128) fn_gdn_lanes_chain_p_fp16s##SUFFIX(                                   \
            const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ v,                        \
            const float* __restrict__ gb, float* __restrict__ ys, int log_rows, int store_above, const fn_lanes::LanesP* t) {\
        gdn_lanes_chain<NK_, NV_, NV_ != 32, fn_lanes::LanesP, GdnStateFmt::Fp16Scaled>(qn, kn, v, gb, ys, log_rows, store_above, *t); \
    }                                                                                                                       \
    extern "C" __global__ void __launch_bounds__(128) fn_gdn_lanes_chain_fp8s##SUFFIX(                                      \
            const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ v,                        \
            const float* __restrict__ gb, float* __restrict__ ys, int log_rows, int store_above, const fn_lanes::Lanes t) { \
        gdn_lanes_chain<NK_, NV_, fn_lanes::whole<NK_, NV_>, fn_lanes::Lanes, GdnStateFmt::Fp8Scaled>(qn, kn, v, gb, ys, log_rows, store_above, t); \
    }                                                                                                                       \
    extern "C" __global__ void __launch_bounds__(128) fn_gdn_lanes_chain_p_fp8s##SUFFIX(                                    \
            const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ v,                        \
            const float* __restrict__ gb, float* __restrict__ ys, int log_rows, int store_above, const fn_lanes::LanesP* t) {\
        gdn_lanes_chain<NK_, NV_, NV_ != 32, fn_lanes::LanesP, GdnStateFmt::Fp8Scaled>(qn, kn, v, gb, ys, log_rows, store_above, *t); \
    }                                                                                                                       \
    extern "C" __global__ void fn_gdn_lanes_shift##SUFFIX(const fn_lanes::Lanes t) { gdn_lanes_shift<NK_, NV_>(t); }        \
    extern "C" __global__ void fn_gdn_lanes_shift_p##SUFFIX(const fn_lanes::LanesP* t) { gdn_lanes_shift<NK_, NV_>(*t); }   \
    extern "C" __global__ void __launch_bounds__(256) fn_gdn_lanes_roll_p##SUFFIX(                                          \
            const fn_lanes::LanesP* __restrict__ gdn_tabs, int n_linear,                                                    \
            const fn_lanes::PleLanes* __restrict__ ple_tab, int ple_taps, int ple_wide) {                                   \
        gdn_lanes_roll<NK_, NV_>(gdn_tabs, n_linear, ple_tab, ple_taps, ple_wide);                                          \
    }

// The whole layer's heads (fn_gdn_lanes_keep / front / chain / shift + _p twins), and one rank's 8 and 24 (_h8).
FN_GDN_LANES(, 16, FN_GDN_VALUE_HEADS)
FN_GDN_LANES(_h8, 8, 24)
#undef FN_GDN_LANES

// Batched PLE conv over all lanes (bit-identical to fn_ple_conv): grid (max_rows, ceil(wide/512), lanes), block 512.
extern "C" __global__ void __launch_bounds__(512) fn_ple_conv_lanes(
        const __nv_bfloat16* __restrict__ GATED, const float* __restrict__ PSS, const float* __restrict__ NC,
        const __nv_bfloat16* __restrict__ CW, const __nv_bfloat16* H, __nv_bfloat16* HOUT,
        __nv_bfloat16* __restrict__ NROW, float eps, int D, int S, int TAPS, int DIL,
        const fn_lanes::PleLanes* __restrict__ t) {
    if (static_cast<int>(blockIdx.z) >= t->n) return;
    const fn_lanes::PleLane& ln = t->l[blockIdx.z];
    const int r = static_cast<int>(blockIdx.x);
    if (r >= ln.rows) return;
    const int w = S * D, nt = (TAPS - 1) * DIL;
    const int e = static_cast<int>(blockIdx.y) * blockDim.x + static_cast<int>(threadIdx.x);
    if (e >= w) return;
    const int s = e / D;
    const float fd = static_cast<float>(D);
    const __nv_bfloat16* lg = GATED + static_cast<long long>(ln.row0) * w;
    const float* lpss = PSS + static_cast<long long>(ln.row0) * S;
    const __nv_bfloat16* lh = H + static_cast<long long>(ln.row0) * w;
    __nv_bfloat16* lhout = HOUT + static_cast<long long>(ln.row0) * w;
    __nv_bfloat16* lnrow = NROW + static_cast<long long>(ln.row0) * w;
    float acc = 0.0f;
    for (int k = 0; k < TAPS; ++k) {
        const int at = r + k * DIL;
        float xv;
        if (at < nt) {
            xv = __bfloat162float(ln.tail[static_cast<long long>(at) * w + e]);
        } else {
            const int rr = at - nt;
            const float rinv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(lpss[rr * S + s], fd), eps)));
            xv = tf_glue::rbf(__fmul_rn(__fmul_rn(__bfloat162float(lg[static_cast<long long>(rr) * w + e]), rinv), NC[e]));
        }
        acc = __fmaf_rn(__bfloat162float(CW[static_cast<long long>(e) * TAPS + k]), xv, acc);
    }
    const float act = tf_glue::rbf(tf_glue::tf_silu(tf_glue::rbf(acc)));
    const float g = __bfloat162float(lg[static_cast<long long>(r) * w + e]);
    const float ple = tf_glue::rbf(__fadd_rn(g, act));
    const long long at = static_cast<long long>(r) * w + e;
    lhout[at] = __float2bfloat16_rn(__fadd_rn(__bfloat162float(lh[at]), ple));
    const float rinv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(lpss[r * S + s], fd), eps)));
    const __nv_bfloat16 nv = __float2bfloat16_rn(__fmul_rn(__fmul_rn(g, rinv), NC[e]));
    lnrow[at] = nv;
    if (ln.keep_nrow) ln.keep_nrow[at] = nv;
}

// Batched PLE tail window shift over all lanes (bit-identical to fn_shift_window), optionally saving pre-window tail
extern "C" __global__ void fn_ple_shift_lanes(const __nv_bfloat16* __restrict__ NROW, int wide, int taps,
                                              const fn_lanes::PleLanes* __restrict__ t) {
    if (static_cast<int>(blockIdx.y) >= t->n) return;
    const fn_lanes::PleLane& ln = t->l[blockIdx.y];
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= wide) return;
    __nv_bfloat16 old[16];
    for (int j = 0; j < taps; ++j) old[j] = ln.tail[static_cast<long long>(j) * wide + ch];
    if (ln.keep_tail) {
        for (int j = 0; j < taps; ++j) ln.keep_tail[static_cast<long long>(j) * wide + ch] = old[j];
    }
    const __nv_bfloat16* rows = NROW + static_cast<long long>(ln.row0) * wide;
    for (int j = 0; j < taps; ++j) {
        const int src = j + ln.rows;
        ln.tail[static_cast<long long>(j) * wide + ch] = src < taps ? old[src] : rows[static_cast<long long>(src - taps) * wide + ch];
    }
}
