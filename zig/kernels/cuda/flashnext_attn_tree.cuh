// Tree-aware attention prep, QSA boundary-block scoring, and winning-path KV+IK compaction + QSA pool (included by flashnext_attn.cu).
#include "flashnext_tree.cuh"

template <bool KV8 = false>
__device__ __forceinline__ void fn_attn_prep_tree_body(
        const __nv_bfloat16* __restrict__ P, const fn_tree::Desc* __restrict__ tree,
        const float* __restrict__ QW, const float* __restrict__ KW,
        const float* __restrict__ IW, const float* __restrict__ INV,
        __nv_bfloat16* __restrict__ Q, __nv_bfloat16* __restrict__ KC,
        __nv_bfloat16* __restrict__ VC, __nv_bfloat16* __restrict__ IQ,
        __nv_bfloat16* __restrict__ IKC, float eps, int PW, int NQ, int NKV,
        int NI, int IHD, int HALF) {
    __shared__ float scratch[32];
    const int r = blockIdx.x, head = blockIdx.y, d = threadIdx.x;
    const int pos0 = tree->pos0;
    const int cache_slot = pos0 + r;
    const int rope_pos = pos0 + tree->depth[r];
    const long long row = static_cast<long long>(r) * PW;
    if (head >= NQ + NKV + NI) {
        const long long at = static_cast<long long>(cache_slot) * IHD;
        if (d < IHD) IKC[at + d] = P[row + NQ * 2 * HD + 2 * NKV * HD + NI * IHD + d];
        return;
    }
    const bool index = head >= NQ + NKV;
    const int width = index ? IHD : HD;
    const bool live = d < width;
    const long long src = row + (head < NQ ? head * 2 * HD
                                           : (head < NQ + NKV ? NQ * 2 * HD + (head - NQ) * HD
                                                              : NQ * 2 * HD + 2 * NKV * HD + (head - NQ - NKV) * IHD));
    const float* w = head < NQ ? QW : (head < NQ + NKV ? KW : IW);
    const float x = live ? bf(P[src + d]) : 0.0f;
    const float rinv = inv_rms(block_sum_serial(__fmul_rn(x, x), scratch), width, eps);
    if (!live) return;
    const int p = partner(d, HALF);
    const float xn = rbf(__fmul_rn(__fmul_rn(x, rinv), w[d]));
    const float xpn = rbf(__fmul_rn(__fmul_rn(bf(P[src + p]), rinv), w[p]));
    const __nv_bfloat16 out = __float2bfloat16_rn(rope(xn, xpn, d, HALF, rope_pos, INV));
    if (head < NQ) {
        Q[(static_cast<long long>(r) * NQ + head) * HD + d] = out;
    } else if (!index) {
        if constexpr (KV8) {
            const long long at = static_cast<long long>(cache_slot) * kv8::row_bytes(NKV);
            kv8::store(reinterpret_cast<uint8_t*>(KC) + at, head - NQ, NKV, d, __bfloat162float(out));
            kv8::store(reinterpret_cast<uint8_t*>(VC) + at, head - NQ, NKV, d,
                       bf(P[row + NQ * 2 * HD + NKV * HD + (head - NQ) * HD + d]));
        } else {
            const long long slot = static_cast<long long>(cache_slot) * NKV + head - NQ;
            KC[slot * HD + d] = out;
            VC[slot * HD + d] = P[row + NQ * 2 * HD + NKV * HD + (head - NQ) * HD + d];
        }
    } else {
        IQ[(static_cast<long long>(r) * NI + head - NQ - NKV) * IHD + d] = out;
    }
}

extern "C" __global__ void __launch_bounds__(256) fn_attn_prep_tree(
        const __nv_bfloat16* __restrict__ P, const fn_tree::Desc* __restrict__ tree,
        const float* __restrict__ QW, const float* __restrict__ KW,
        const float* __restrict__ IW, const float* __restrict__ INV,
        __nv_bfloat16* __restrict__ Q, __nv_bfloat16* __restrict__ KC,
        __nv_bfloat16* __restrict__ VC, __nv_bfloat16* __restrict__ IQ,
        __nv_bfloat16* __restrict__ IKC, float eps, int PW, int NQ, int NKV,
        int NI, int IHD, int HALF) {
    fn_attn_prep_tree_body<false>(P, tree, QW, KW, IW, INV, Q, KC, VC, IQ, IKC, eps, PW, NQ, NKV, NI, IHD, HALF);
}

extern "C" __global__ void __launch_bounds__(256) fn_attn_prep8_tree(
        const __nv_bfloat16* __restrict__ P, const fn_tree::Desc* __restrict__ tree,
        const float* __restrict__ QW, const float* __restrict__ KW,
        const float* __restrict__ IW, const float* __restrict__ INV,
        __nv_bfloat16* __restrict__ Q, uint8_t* __restrict__ KC,
        uint8_t* __restrict__ VC, __nv_bfloat16* __restrict__ IQ,
        __nv_bfloat16* __restrict__ IKC, float eps, int PW, int NQ, int NKV,
        int NI, int IHD, int HALF) {
    fn_attn_prep_tree_body<true>(P, tree, QW, KW, IW, INV, Q, reinterpret_cast<__nv_bfloat16*>(KC),
                                 reinterpret_cast<__nv_bfloat16*>(VC), IQ, IKC, eps, PW, NQ, NKV, NI, IHD, HALF);
}

// Prefix QSA scores for tree rows: scores all committed blocks b < pos0 / RATIO (0-ULP identical to fn_qsa_scores).
extern "C" __global__ void __launch_bounds__(256) fn_qsa_scores_tree_prefix(
        const __nv_bfloat16* __restrict__ IQ, const __nv_bfloat16* __restrict__ POOLED,
        const fn_tree::Desc* __restrict__ tree, float* __restrict__ SC, int NB, int HI,
        int RATIO, int TOP) {
    constexpr int DI = 128;
    __shared__ float qs[8][DI];
    const int r = blockIdx.x, j = blockIdx.y;
    const int pos0 = tree->pos0;
    const int complete_r = (pos0 + tree->depth[r] + 1) / RATIO;
    const int prefix_blocks = pos0 / RATIO;
    if (complete_r <= TOP || j * 64 >= prefix_blocks) return;
    for (int e = threadIdx.x; e < HI * DI; e += blockDim.x) {
        qs[e / DI][e % DI] = bf(IQ[static_cast<long long>(r) * HI * DI + e]);
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float scale = __fsqrt_rn(static_cast<float>(DI));
    uint2 raw[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int b = j * 64 + warp * 8 + i;
        raw[i] = b < prefix_blocks ? *reinterpret_cast<const uint2*>(POOLED + static_cast<long long>(b) * DI + 4 * lane)
                                   : make_uint2(0, 0);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int b = j * 64 + warp * 8 + i;
        if (b >= prefix_blocks) break;
        const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&raw[i]);
        float total = 0.0f;
        for (int h = 0; h < HI; ++h) {
            float part = 0.0f;
#pragma unroll
            for (int e = 0; e < 4; ++e) part = __fmaf_rn(bf(kb[e]), qs[h][4 * lane + e], part);
            total = __fadd_rn(total, fmaxf(warp_sum(part), 0.0f));
        }
        if (lane == 0) SC[static_cast<long long>(r) * NB + b] = __fdiv_rn(total, scale);
    }
}

// Boundary QSA scores for tree rows: computes exact on-the-fly pooled keys for block b = pos0/RATIO + blockIdx.y.
extern "C" __global__ void __launch_bounds__(128) fn_qsa_scores_tree_tail(
        const __nv_bfloat16* __restrict__ IQ, const __nv_bfloat16* __restrict__ IKC,
        const float* __restrict__ W, const float* __restrict__ INV,
        const fn_tree::Desc* __restrict__ tree, float* __restrict__ SC,
        float eps, int NB, int HI, int HALF, int RATIO, int TOP) {
    constexpr int DI = 128;
    __shared__ float scratch[32];
    __shared__ float xs[DI];
    __shared__ __nv_bfloat16 pooled_s[DI];
    __shared__ uint8_t anc_s[fn_tree::MAX_ROWS];

    const int r = blockIdx.x, d = threadIdx.x;
    const int pos0 = tree->pos0;
    const int depth = tree->depth[r];
    const int complete_r = (pos0 + depth + 1) / RATIO;
    const int b = (pos0 / RATIO) + static_cast<int>(blockIdx.y);
    if (complete_r <= TOP || b >= complete_r) return;

    if (d < fn_tree::MAX_ROWS) anc_s[d] = tree->anc[r][d];
    __syncthreads();

    float acc = 0.0f;
    for (int k = 0; k < RATIO; ++k) {
        const int lp = b * RATIO + k;
        const int slot = lp < pos0 ? lp : pos0 + static_cast<int>(anc_s[lp - pos0]);
        const float v = bf(IKC[static_cast<long long>(slot) * DI + d]);
        acc = k == 0 ? v : __fadd_rn(acc, v);
    }
    const float x = rbf(__fdiv_rn(acc, static_cast<float>(RATIO)));
    xs[d] = x;
    const float rinv = inv_rms(block_sum_serial(__fmul_rn(x, x), scratch), DI, eps);
    const int p = partner(d, HALF);
    const float xn = rbf(__fmul_rn(__fmul_rn(x, rinv), W[d]));
    const float xpn = rbf(__fmul_rn(__fmul_rn(xs[p], rinv), W[p]));
    pooled_s[d] = __float2bfloat16_rn(rope(xn, xpn, d, HALF, RATIO * b, INV));
    __syncthreads();

    if (d < 32) {
        const int lane = d;
        const float scale = __fsqrt_rn(static_cast<float>(DI));
        const __nv_bfloat16* iq_row = IQ + static_cast<long long>(r) * HI * DI;
        float total = 0.0f;
        for (int h = 0; h < HI; ++h) {
            const __nv_bfloat16* qh = iq_row + static_cast<long long>(h) * DI + 4 * lane;
            float part = 0.0f;
#pragma unroll
            for (int e = 0; e < 4; ++e) part = __fmaf_rn(bf(pooled_s[4 * lane + e]), bf(qh[e]), part);
            total = __fadd_rn(total, fmaxf(warp_sum(part), 0.0f));
        }
        if (lane == 0) SC[static_cast<long long>(r) * NB + b] = __fdiv_rn(total, scale);
    }
}

// One-launch winning-path compaction of KC, VC, IKC + exact QSA pooling across all attention layers.
extern "C" __global__ void __launch_bounds__(256) fn_attn_keep_tree(
        const fn_tree::AttnKeep ak, const fn_tree::KeepPath* __restrict__ kp,
        const float* __restrict__ INV, float eps, int HALF, int RATIO) {
    constexpr int DI = 128;
    __shared__ int path_s[fn_tree::MAX_ROWS];
    __shared__ float scratch[32];
    __shared__ float xs[DI];

    const int li = blockIdx.x, tid = threadIdx.x;
    if (li >= ak.n_layers) return;
    if (tid < fn_tree::MAX_ROWS) path_s[tid] = kp->path[tid];
    __syncthreads();

    const int pos0 = kp->pos0;
    const int kept = kp->kept;
    __nv_bfloat16* ikc = reinterpret_cast<__nv_bfloat16*>(ak.ikc[li]);

    // Step 1: Compact KC, VC, IKC in ascending depth order (path_s[d] >= d guarantees no overlap hazard).
    if (ak.kv8) {
        uint8_t* kc = reinterpret_cast<uint8_t*>(ak.kc[li]);
        uint8_t* vc = reinterpret_cast<uint8_t*>(ak.vc[li]);
        const long long rb = kv8::row_bytes(ak.kv_heads);
        const long long words = rb / 16;  // rb = kv_heads * (256 + 16) = kv_heads * 272 (exact multiple of 16)
        for (int d = 0; d < kept; ++d) {
            const int sr = path_s[d];
            if (sr == d) continue;
            const long long dst_off = static_cast<long long>(pos0 + d) * words;
            const long long src_off = static_cast<long long>(pos0 + sr) * words;
            for (long long w = tid; w < words; w += blockDim.x) {
                reinterpret_cast<uint4*>(kc)[dst_off + w] = reinterpret_cast<const uint4*>(kc)[src_off + w];
                reinterpret_cast<uint4*>(vc)[dst_off + w] = reinterpret_cast<const uint4*>(vc)[src_off + w];
            }
        }
    } else {
        __nv_bfloat16* kc = reinterpret_cast<__nv_bfloat16*>(ak.kc[li]);
        __nv_bfloat16* vc = reinterpret_cast<__nv_bfloat16*>(ak.vc[li]);
        const long long words = (static_cast<long long>(ak.kv_heads) * HD * 2) / 16;
        for (int d = 0; d < kept; ++d) {
            const int sr = path_s[d];
            if (sr == d) continue;
            const long long dst_off = static_cast<long long>(pos0 + d) * words;
            const long long src_off = static_cast<long long>(pos0 + sr) * words;
            for (long long w = tid; w < words; w += blockDim.x) {
                reinterpret_cast<uint4*>(kc)[dst_off + w] = reinterpret_cast<const uint4*>(kc)[src_off + w];
                reinterpret_cast<uint4*>(vc)[dst_off + w] = reinterpret_cast<const uint4*>(vc)[src_off + w];
            }
        }
    }
    const long long ik_words = (DI * 2) / 16;  // 16 uint4s per row
    for (int d = 0; d < kept; ++d) {
        const int sr = path_s[d];
        if (sr == d) continue;
        const long long dst_off = static_cast<long long>(pos0 + d) * ik_words;
        const long long src_off = static_cast<long long>(pos0 + sr) * ik_words;
        for (long long w = tid; w < ik_words; w += blockDim.x) {
            reinterpret_cast<uint4*>(ikc)[dst_off + w] = reinterpret_cast<const uint4*>(ikc)[src_off + w];
        }
    }
    __syncthreads();

    // Step 2: Pool newly completed 4-token blocks b in [pos0 / RATIO, (pos0 + kept) / RATIO).
    const int b0 = pos0 / RATIO;
    const int b1 = (pos0 + kept) / RATIO;
    __nv_bfloat16* pooled = reinterpret_cast<__nv_bfloat16*>(ak.pooled[li]);
    const float* W = reinterpret_cast<const float*>(ak.ik_scale[li]);
    for (int b = b0; b < b1; ++b) {
        float x = 0.0f;
        if (tid < DI) {
            const long long first = static_cast<long long>(RATIO) * b;
            float acc = bf(ikc[first * DI + tid]);
            for (int k = 1; k < RATIO; ++k) acc = __fadd_rn(acc, bf(ikc[(first + k) * DI + tid]));
            x = rbf(__fdiv_rn(acc, static_cast<float>(RATIO)));
            xs[tid] = x;
        }
        const float rinv = inv_rms(block_sum_serial(tid < DI ? __fmul_rn(x, x) : 0.0f, scratch), DI, eps);
        if (tid < DI) {
            const int p = partner(tid, HALF);
            const float xn = rbf(__fmul_rn(__fmul_rn(x, rinv), W[tid]));
            const float xpn = rbf(__fmul_rn(__fmul_rn(xs[p], rinv), W[p]));
            pooled[static_cast<long long>(b) * DI + tid] = __float2bfloat16_rn(rope(xn, xpn, tid, HALF, RATIO * b, INV));
        }
        __syncthreads();
    }
}
