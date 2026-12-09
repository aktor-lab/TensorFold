// Tree-aware GDN front/recurrence, path rollback, and QSA selection kernels (included by flashnext_batch.cu).
#include "flashnext_tree.cuh"

namespace fn_gdn_tree {
using namespace fn_gdn;

template <int NK, int NV>
static __device__ __forceinline__ float conv_act_tree(
        const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs,
        const __nv_bfloat16* __restrict__ cw, int r, int c, const fn_tree::Desc* __restrict__ tree) {
    constexpr int C = G<NK, NV>::C, PW = G<NK, NV>::PW;
    const int depth = tree->depth[r];
    float acc = 0.0f;
#pragma unroll
    for (int tap = 0; tap < TAPS; ++tap) {
        const int back = (TAPS - 1) - tap;
        float x;
        if (back > depth) {
            const int at = depth + tap;
            x = __bfloat162float(cs[at * C + c]);
        } else {
            const int rr = static_cast<int>(tree->anc[r][depth - back]);
            x = __bfloat162float(P[static_cast<size_t>(rr) * PW + c]);
        }
        acc = acc + __bfloat162float(cw[c * TAPS + tap]) * x;
    }
    return bf(acc / (1.0f + expf(-acc)));
}

template <int NK, int NV>
static __device__ __forceinline__ float conv_act_path(
        const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs,
        const __nv_bfloat16* __restrict__ cw, int r, int c, const int* __restrict__ path) {
    constexpr int C = G<NK, NV>::C, PW = G<NK, NV>::PW;
    float acc = 0.0f;
#pragma unroll
    for (int tap = 0; tap < TAPS; ++tap) {
        const int at = r + tap;
        float x;
        if (at < TAPS - 1) {
            x = __bfloat162float(cs[at * C + c]);
        } else {
            const int rr = path[at - (TAPS - 1)];
            x = __bfloat162float(P[static_cast<size_t>(rr) * PW + c]);
        }
        acc = acc + __bfloat162float(cw[c * TAPS + tap]) * x;
    }
    return bf(acc / (1.0f + expf(-acc)));
}

}  // namespace fn_gdn_tree

// Tree GDN front: conv1d along each row's ancestor chain + L2 norm + gates (0-ULP identical to sequential).
extern "C" __global__ void __launch_bounds__(256) fn_gdn_front_tree(
        const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs,
        const __nv_bfloat16* __restrict__ cw, const float* __restrict__ a_log,
        const float* __restrict__ dt_bias, float* __restrict__ qn, float* __restrict__ kn,
        float* __restrict__ v, float* __restrict__ gb, const fn_tree::Desc* __restrict__ tree) {
    using namespace fn_gdn;
    constexpr int C = G<16, FN_GDN_VALUE_HEADS>::C, PW = G<16, FN_GDN_VALUE_HEADS>::PW;
    const int r = blockIdx.x, u = blockIdx.y, t = threadIdx.x, warp = t >> 5, lane = t & 31;
    if (u < 16) {
        __shared__ float x[2][DK];
        const int hk = u;
        x[t / DK][t % DK] = fn_gdn_tree::conv_act_tree<16, FN_GDN_VALUE_HEADS>(
            P, cs, cw, r, t < DK ? hk * DK + t : 16 * DK + hk * DK + (t - DK), tree);
        __syncthreads();
        if (warp < 2) {
            float v4[4], ss = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                v4[i] = x[warp][lane * 4 + i];
                ss = ss + v4[i] * v4[i];
            }
            ss = warp_sum(ss);
            float inv = 1.0f / sqrtf(ss + 1e-6f);
            if (warp == 0) inv = inv * (1.0f / sqrtf((float)DK));
            float* dst = warp == 0 ? qn + ((size_t)r * 16 + hk) * DK : kn + ((size_t)r * 16 + hk) * DK;
#pragma unroll
            for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = v4[i] * inv;
        }
    } else {
        const int hv = u - 16;
        if (t < DV) {
            v[(size_t)r * FN_GDN_VALUE_HEADS * DV + hv * DV + t] =
                fn_gdn_tree::conv_act_tree<16, FN_GDN_VALUE_HEADS>(P, cs, cw, r, 2 * 16 * DK + hv * DV + t, tree);
        } else if (t == DV) {
            const float b = __bfloat162float(P[(size_t)r * PW + C + FN_GDN_VALUE_HEADS * DV + hv]);
            const float a = __bfloat162float(P[(size_t)r * PW + C + FN_GDN_VALUE_HEADS * DV + FN_GDN_VALUE_HEADS + hv]);
            gb[((size_t)r * FN_GDN_VALUE_HEADS + hv) * 2] = expf(-expf(a_log[hv]) * softplusf_(a + dt_bias[hv]));
            gb[((size_t)r * FN_GDN_VALUE_HEADS + hv) * 2 + 1] = bf(sigmoidf_(b));
        }
    }
}

// Winning-path GDN front for keepTree rollback: reads P[kp->path[r]] for r = 0..kept-1.
extern "C" __global__ void __launch_bounds__(256) fn_gdn_front_path(
        const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs,
        const __nv_bfloat16* __restrict__ cw, const float* __restrict__ a_log,
        const float* __restrict__ dt_bias, float* __restrict__ qn, float* __restrict__ kn,
        float* __restrict__ v, float* __restrict__ gb, const fn_tree::KeepPath* __restrict__ kp) {
    using namespace fn_gdn;
    constexpr int C = G<16, FN_GDN_VALUE_HEADS>::C, PW = G<16, FN_GDN_VALUE_HEADS>::PW;
    __shared__ int path_s[fn_tree::MAX_ROWS];
    const int t = threadIdx.x;
    if (t < fn_tree::MAX_ROWS) path_s[t] = kp->path[t];
    __syncthreads();
    const int r = blockIdx.x, u = blockIdx.y, warp = t >> 5, lane = t & 31;
    if (r >= kp->kept) return;
    if (u < 16) {
        __shared__ float x[2][DK];
        const int hk = u;
        x[t / DK][t % DK] = fn_gdn_tree::conv_act_path<16, FN_GDN_VALUE_HEADS>(
            P, cs, cw, r, t < DK ? hk * DK + t : 16 * DK + hk * DK + (t - DK), path_s);
        __syncthreads();
        if (warp < 2) {
            float v4[4], ss = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                v4[i] = x[warp][lane * 4 + i];
                ss = ss + v4[i] * v4[i];
            }
            ss = warp_sum(ss);
            float inv = 1.0f / sqrtf(ss + 1e-6f);
            if (warp == 0) inv = inv * (1.0f / sqrtf((float)DK));
            float* dst = warp == 0 ? qn + ((size_t)r * 16 + hk) * DK : kn + ((size_t)r * 16 + hk) * DK;
#pragma unroll
            for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = v4[i] * inv;
        }
    } else {
        const int hv = u - 16;
        const int pr = path_s[r];
        if (t < DV) {
            v[(size_t)r * FN_GDN_VALUE_HEADS * DV + hv * DV + t] =
                fn_gdn_tree::conv_act_path<16, FN_GDN_VALUE_HEADS>(P, cs, cw, r, 2 * 16 * DK + hv * DV + t, path_s);
        } else if (t == DV) {
            const float b = __bfloat162float(P[(size_t)pr * PW + C + FN_GDN_VALUE_HEADS * DV + hv]);
            const float a = __bfloat162float(P[(size_t)pr * PW + C + FN_GDN_VALUE_HEADS * DV + FN_GDN_VALUE_HEADS + hv]);
            gb[((size_t)r * FN_GDN_VALUE_HEADS + hv) * 2] = expf(-expf(a_log[hv]) * softplusf_(a + dt_bias[hv]));
            gb[((size_t)r * FN_GDN_VALUE_HEADS + hv) * 2 + 1] = bf(sigmoidf_(b));
        }
    }
}

// Winning-path GDN recurrence for graphed keepTree: reads kept count from device KeepPath.
extern "C" __global__ void __launch_bounds__(128) fn_gdn_rows_path(
        const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ v,
        const float* __restrict__ gb, float* state, const fn_tree::KeepPath* __restrict__ kp,
        float* __restrict__ ys_out) {
    gdn_rows<16, FN_GDN_VALUE_HEADS>(qn, kn, v, gb, state, state, kp->kept, ys_out);
}

// Tree GDN recurrence: exact 0-ULP sequential Strahler DFS using 4-slot 32 KiB SMEM stack (0 HBM state writes).
extern "C" __global__ void __launch_bounds__(128) fn_gdn_rows_tree(
        const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ v,
        const float* __restrict__ gb, const float* __restrict__ state_in,
        const fn_tree::Desc* __restrict__ tree, float* __restrict__ ys_out) {
    using namespace fn_gdn;
    constexpr int NK_ = 16, NV_ = FN_GDN_VALUE_HEADS;
    constexpr int T = 8, L = 32 / T;
    __shared__ float4 stash[fn_tree::MAX_SLOTS][L][128];
    __shared__ int dfs_order[fn_tree::MAX_ROWS];
    __shared__ int dfs_save[fn_tree::MAX_ROWS];
    __shared__ int dfs_load[fn_tree::MAX_ROWS];
    const int tid = threadIdx.x;
    if (tid < fn_tree::MAX_ROWS) {
        dfs_order[tid] = tree->dfs_order[tid];
        dfs_save[tid] = tree->dfs_save[tid];
        dfs_load[tid] = tree->dfs_load[tid];
    }
    const int rows = tree->rows;
    const int hv = blockIdx.x, hk = hv / (NV_ / NK_), row = blockIdx.y * 16 + tid / T, t = tid % T;
    const size_t sb = (size_t)hv * DV * DK + (size_t)row * DK;
    float s[L][4];
    const bool a16 = (reinterpret_cast<uintptr_t>(state_in) & 15) == 0;
#pragma unroll
    for (int l = 0; l < L; ++l) {
        if (a16) {
            const float4 a = gdn_r8::ldcs_f4(state_in + sb + (l * T + t) * 4);
            s[l][0] = a.x; s[l][1] = a.y; s[l][2] = a.z; s[l][3] = a.w;
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) s[l][i] = state_in[sb + (l * T + t) * 4 + i];
        }
    }
    __syncthreads();
    for (int step = 0; step < rows; ++step) {
        const int load_slot = dfs_load[step];
        if (load_slot >= 0) {
#pragma unroll
            for (int l = 0; l < L; ++l) {
                const float4 a = stash[load_slot][l][tid];
                s[l][0] = a.x; s[l][1] = a.y; s[l][2] = a.z; s[l][3] = a.w;
            }
        }
        const int r = dfs_order[step];
        float4 k4[L], q4[L];
#pragma unroll
        for (int l = 0; l < L; ++l) {
            k4[l] = *reinterpret_cast<const float4*>(kn + ((size_t)r * NK_ + hk) * DK + (l * T + t) * 4);
            q4[l] = *reinterpret_cast<const float4*>(qn + ((size_t)r * NK_ + hk) * DK + (l * T + t) * 4);
        }
        const float vv = v[(size_t)r * NV_ * DV + hv * DV + row];
        const float gg = gb[((size_t)r * NV_ + hv) * 2];
        const float bb = gb[((size_t)r * NV_ + hv) * 2 + 1];
        float x[L];
#pragma unroll
        for (int l = 0; l < L; ++l) {
            const float kk[4] = {k4[l].x, k4[l].y, k4[l].z, k4[l].w};
            float kv;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                s[l][i] = s[l][i] * gg;
                const float p = s[l][i] * kk[i];
                kv = i == 0 ? p : kv + p;
            }
            x[l] = kv;
        }
        const float delta = (vv - (gdn_tpr::tree<T>(x) + 0.0f)) * bb;
#pragma unroll
        for (int l = 0; l < L; ++l) {
            const float kk[4] = {k4[l].x, k4[l].y, k4[l].z, k4[l].w};
            const float qq[4] = {q4[l].x, q4[l].y, q4[l].z, q4[l].w};
            float o;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                s[l][i] = s[l][i] + kk[i] * delta;
                const float p = s[l][i] * qq[i];
                o = i == 0 ? p : o + p;
            }
            x[l] = o;
        }
        const float out_v = bf(gdn_tpr::tree<T>(x) + 0.0f);
        if (t == 0) ys_out[((size_t)r * NV_ + hv) * DV + row] = out_v;
        const int save_slot = dfs_save[step];
        if (save_slot >= 0) {
#pragma unroll
            for (int l = 0; l < L; ++l) {
                stash[save_slot][l][tid] = make_float4(s[l][0], s[l][1], s[l][2], s[l][3]);
            }
        }
    }
}

// Winning-path in-place conv-window + PLE-tail shift (1 launch for all linear layers + PLE tail, 0 B stack).
extern "C" __global__ void __launch_bounds__(256) fn_late_roll_path(
        const fn_roll::Jobs t, const fn_tree::KeepPath* __restrict__ kp) {
    __shared__ int path_s[fn_tree::MAX_ROWS];
    if (threadIdx.x < fn_tree::MAX_ROWS) path_s[threadIdx.x] = kp->path[threadIdx.x];
    __syncthreads();
    const fn_roll::Job& j = t.j[blockIdx.y];
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= j.c) return;
    const int keep = kp->kept;
    if (j.taps == 3) {
        __nv_bfloat16 n0, n1, n2;
        const int s0 = 0 + keep, s1 = 1 + keep, s2 = 2 + keep;
        n0 = s0 < 3 ? j.hist[(long long)s0 * j.c + ch] : j.rows[(long long)path_s[s0 - 3] * j.stride + ch];
        n1 = s1 < 3 ? j.hist[(long long)s1 * j.c + ch] : j.rows[(long long)path_s[s1 - 3] * j.stride + ch];
        n2 = s2 < 3 ? j.hist[(long long)s2 * j.c + ch] : j.rows[(long long)path_s[s2 - 3] * j.stride + ch];
        j.win[0LL * j.c + ch] = n0;
        j.win[1LL * j.c + ch] = n1;
        j.win[2LL * j.c + ch] = n2;
    } else if (j.taps == 9) {
        __nv_bfloat16 v0, v1, v2, v3, v4, v5, v6, v7, v8;
        auto pick = [&](int r) -> __nv_bfloat16 {
            const int src = r + keep;
            return src < 9 ? j.hist[(long long)src * j.c + ch] : j.rows[(long long)path_s[src - 9] * j.stride + ch];
        };
        v0 = pick(0); v1 = pick(1); v2 = pick(2);
        v3 = pick(3); v4 = pick(4); v5 = pick(5);
        v6 = pick(6); v7 = pick(7); v8 = pick(8);
        j.win[0LL * j.c + ch] = v0; j.win[1LL * j.c + ch] = v1; j.win[2LL * j.c + ch] = v2;
        j.win[3LL * j.c + ch] = v3; j.win[4LL * j.c + ch] = v4; j.win[5LL * j.c + ch] = v5;
        j.win[6LL * j.c + ch] = v6; j.win[7LL * j.c + ch] = v7; j.win[8LL * j.c + ch] = v8;
    }
}

// Tree-aware bit-exact QSA top-K selection + dense tree ancestor key-list builder (44 KiB dynamic SMEM).
// For both dense (complete <= top) and sparse (complete > top), emits SPR[r] = 1, NKR[r], and mapped cache slots in IDS[r].
extern "C" __global__ void __launch_bounds__(256)
fn_qsa_select_tree(const float* __restrict__ sc, const fn_tree::Desc* __restrict__ tree, int* __restrict__ ids,
                   int* __restrict__ nkr, int* __restrict__ spr, int nb, int idw, int top, int ratio) {
    constexpr int THREADS = 256, BINS = 2048, MAX_CAND = 4096, MAX_TOP = 1024;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    int* hist = reinterpret_cast<int*>(smem_raw);
    uint32_t* cand_k = reinterpret_cast<uint32_t*>(hist + BINS);
    int* cand_b = reinterpret_cast<int*>(cand_k + MAX_CAND);
    int* gt_b = cand_b + MAX_CAND;
    __shared__ int warp_sums[32];
    __shared__ uint32_t cut_s;
    __shared__ int need_s, cut_bin_s, bin_cnt_s, n_gt_s, n_cand_s;
    __shared__ uint8_t anc_s[fn_tree::MAX_ROWS];

    const int r = blockIdx.x;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, warps = THREADS >> 5;
    if (tid < fn_tree::MAX_ROWS) anc_s[tid] = tree->anc[r][tid];
    __syncthreads();

    const int pos0 = tree->pos0;
    const int depth = tree->depth[r];
    const int end = pos0 + depth + 1;
    const int complete = end / ratio;
    int* out = ids + static_cast<long long>(r) * idw;

    auto map_slot = [&](int logical_pos) -> int {
        return logical_pos < pos0 ? logical_pos : pos0 + static_cast<int>(anc_s[logical_pos - pos0]);
    };

    if (complete <= top) {
        for (int ki = tid; ki < pos0; ki += THREADS) out[ki] = ki;
        if (tid <= depth) out[pos0 + tid] = pos0 + static_cast<int>(anc_s[tid]);
        if (tid == 0) {
            nkr[r] = end;
            spr[r] = 1;
        }
        return;
    }

    const float* row = sc + static_cast<long long>(r) * nb;
    const bool aligned4 = (reinterpret_cast<uintptr_t>(row) & 15u) == 0u;
    const bool out_aligned4 = (ratio == 4) && ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u);

    // Pass 0: 11-bit top histogram.
    for (int i = tid; i < BINS; i += THREADS) hist[i] = 0;
    __syncthreads();
    const int n4 = complete >> 2;
    for (int i = tid; i < n4; i += THREADS * 2) {
        const float4 v0 = fn_qsa_load4(row, aligned4, i);
        const int i1 = i + THREADS;
        const float4 v1 = i1 < n4 ? fn_qsa_load4(row, aligned4, i1) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        atomicAdd(&hist[fn_qsa_key(v0.x) >> 21], 1);
        atomicAdd(&hist[fn_qsa_key(v0.y) >> 21], 1);
        atomicAdd(&hist[fn_qsa_key(v0.z) >> 21], 1);
        atomicAdd(&hist[fn_qsa_key(v0.w) >> 21], 1);
        if (i1 < n4) {
            atomicAdd(&hist[fn_qsa_key(v1.x) >> 21], 1);
            atomicAdd(&hist[fn_qsa_key(v1.y) >> 21], 1);
            atomicAdd(&hist[fn_qsa_key(v1.z) >> 21], 1);
            atomicAdd(&hist[fn_qsa_key(v1.w) >> 21], 1);
        }
    }
    if (tid < (complete & 3)) atomicAdd(&hist[fn_qsa_key(row[(n4 << 2) + tid]) >> 21], 1);
    __syncthreads();

    constexpr int PER_T = BINS / THREADS;
    int local_sum = 0;
    const int b_base = tid * PER_T;
#pragma unroll
    for (int j = 0; j < PER_T; ++j) {
        local_sum += hist[b_base + j];
    }
    int w_tot = local_sum;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) w_tot += __shfl_xor_sync(0xffffffffu, w_tot, o);
    if (lane == 0) warp_sums[warp] = w_tot;
    __syncthreads();
    if (warp == 0) {
        const int v = lane < warps ? warp_sums[lane] : 0;
        int suf = v;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int n = __shfl_down_sync(0xffffffffu, suf, o);
            if (lane + o < 32) suf += n;
        }
        if (lane < warps) warp_sums[lane] = suf - v;
    }
    __syncthreads();
    int above = local_sum;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_down_sync(0xffffffffu, above, o);
        if (lane + o < 32) above += v;
    }
    above = warp_sums[warp] + (above - local_sum);
    int best = -1, rest = 0, s = above;
#pragma unroll
    for (int j = PER_T - 1; j >= 0; --j) {
        const int cj = hist[b_base + j];
        if (best < 0 && s + cj >= top) {
            best = b_base + j;
            rest = top - s;
        }
        s += cj;
    }
    if (best >= 0 && above < top) {
        cut_bin_s = best;
        need_s = rest;
        bin_cnt_s = hist[best];
    }
    __syncthreads();

    const uint32_t cut_bin = static_cast<uint32_t>(cut_bin_s);
    const int need_rem = need_s, bin_cnt = bin_cnt_s;

    if (bin_cnt <= MAX_CAND && top <= MAX_TOP) {
        if (tid == 0) {
            n_gt_s = 0;
            n_cand_s = 0;
        }
        __syncthreads();
        for (int i = tid; i < n4; i += THREADS) {
            const float4 v = fn_qsa_load4(row, aligned4, i);
            const int b0 = i << 2;
            const uint32_t ks[4] = {fn_qsa_key(v.x), fn_qsa_key(v.y), fn_qsa_key(v.z), fn_qsa_key(v.w)};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t hi = ks[j] >> 21;
                if (hi > cut_bin) {
                    gt_b[atomicAdd(&n_gt_s, 1)] = b0 + j;
                } else if (hi == cut_bin) {
                    const int idx = atomicAdd(&n_cand_s, 1);
                    cand_k[idx] = ks[j];
                    cand_b[idx] = b0 + j;
                }
            }
        }
        if (tid < (complete & 3)) {
            const int b = (n4 << 2) + tid;
            const uint32_t k = fn_qsa_key(row[b]);
            const uint32_t hi = k >> 21;
            if (hi > cut_bin) {
                gt_b[atomicAdd(&n_gt_s, 1)] = b;
            } else if (hi == cut_bin) {
                const int idx = atomicAdd(&n_cand_s, 1);
                cand_k[idx] = k;
                cand_b[idx] = b;
            }
        }
        __syncthreads();

        const int n_gt = n_gt_s, n_cand = n_cand_s;
        if (bin_cnt == need_rem) {
            for (int i = tid; i < n_cand; i += THREADS) gt_b[n_gt + i] = cand_b[i];
            __syncthreads();
        } else {
            uint32_t cut = cut_bin << 21;
            int need = need_rem;
            for (int p = 0; p < 3; ++p) {
                const int shift = 14 - 7 * p;
                const uint32_t mask_hi = ~((1u << (shift + 7)) - 1u);
                hist[tid] = 0;
                __syncthreads();
                for (int i = tid; i < n_cand; i += THREADS) {
                    const uint32_t k = cand_k[i];
                    if ((k & mask_hi) == cut) atomicAdd(&hist[(k >> shift) & 0x7F], 1);
                }
                __syncthreads();
                if (tid < 32) fn_qsa_bin_cut(hist, need, cut, shift, &cut_s, &need_s);
                __syncthreads();
                cut = cut_s;
                need = need_s;
                __syncthreads();
            }
            if (tid == 0) {
                n_gt_s = n_gt;
                n_cand_s = 0;
            }
            __syncthreads();
            for (int i = tid; i < n_cand; i += THREADS) {
                const uint32_t k = cand_k[i];
                if (k > cut) {
                    gt_b[atomicAdd(&n_gt_s, 1)] = cand_b[i];
                    cand_b[i] = -1;
                } else if (k != cut) {
                    cand_b[i] = -1;
                }
            }
            __syncthreads();
            // cand_k is dead after the loop above; reuse it as eq_b with zero stack frame.
            int* eq_b = reinterpret_cast<int*>(cand_k);
            for (int i = tid; i < n_cand; i += THREADS) {
                const int b = cand_b[i];
                if (b >= 0) eq_b[atomicAdd(&n_cand_s, 1)] = b;
            }
            __syncthreads();
            const int n_eq = n_cand_s, cur_gt = n_gt_s;
            if (need > 0) {
                if (n_eq <= need) {
                    for (int i = tid; i < n_eq; i += THREADS) gt_b[cur_gt + i] = eq_b[i];
                } else {
                    int p2 = 1;
                    while (p2 < n_eq) p2 <<= 1;
                    for (int i = tid + n_eq; i < p2; i += THREADS) eq_b[i] = 0x7fffffff;
                    __syncthreads();
                    for (int size = 2; size <= p2; size <<= 1) {
                        for (int stride = size >> 1; stride > 0; stride >>= 1) {
                            for (int i = tid; i < (p2 >> 1); i += THREADS) {
                                const int pos = 2 * i - (i & (stride - 1));
                                const bool asc = ((pos & size) == 0);
                                const int a = eq_b[pos], b = eq_b[pos + stride];
                                if ((a > b) == asc) {
                                    eq_b[pos] = b;
                                    eq_b[pos + stride] = a;
                                }
                            }
                            __syncthreads();
                        }
                    }
                    for (int i = tid; i < need; i += THREADS) gt_b[cur_gt + i] = eq_b[i];
                }
            }
            __syncthreads();
        }
        int p2 = 1;
        while (p2 < top) p2 <<= 1;
        for (int i = tid + top; i < p2; i += THREADS) gt_b[i] = 0x7fffffff;
        __syncthreads();
        for (int size = 2; size <= p2; size <<= 1) {
            for (int stride = size >> 1; stride > 0; stride >>= 1) {
                for (int i = tid; i < (p2 >> 1); i += THREADS) {
                    const int pos = 2 * i - (i & (stride - 1));
                    const bool asc = ((pos & size) == 0);
                    const int a = gt_b[pos], b = gt_b[pos + stride];
                    if ((a > b) == asc) {
                        gt_b[pos] = b;
                        gt_b[pos + stride] = a;
                    }
                }
                __syncthreads();
            }
        }
        if (out_aligned4) {
            int4* out4 = reinterpret_cast<int4*>(out);
            for (int i = tid; i < top; i += THREADS) {
                const int b = gt_b[i] * 4;
                out4[i] = make_int4(map_slot(b), map_slot(b + 1), map_slot(b + 2), map_slot(b + 3));
            }
        } else {
            for (int i = tid; i < top; i += THREADS) {
                const int b = gt_b[i];
                for (int j = 0; j < ratio; ++j) out[i * ratio + j] = map_slot(b * ratio + j);
            }
        }
        if (tid < ratio) {
            const int tail = ratio * complete + tid;
            if (tail < end) out[top * ratio + tid] = map_slot(tail);
        }
        if (tid == 0) {
            nkr[r] = top * ratio + end - ratio * complete;
            spr[r] = 1;
        }
        return;
    }

    // Degenerate fallback (> 4096 elements in cut_bin).
    uint32_t cut = cut_bin << 21;
    int need = need_rem;
    for (int p = 0; p < 3; ++p) {
        const int shift = 14 - 7 * p;
        const uint32_t mask_hi = ~((1u << (shift + 7)) - 1u);
        hist[tid] = 0;
        __syncthreads();
        for (int i = tid; i < n4; i += THREADS) {
            const float4 v = fn_qsa_load4(row, aligned4, i);
            const uint32_t ks[4] = {fn_qsa_key(v.x), fn_qsa_key(v.y), fn_qsa_key(v.z), fn_qsa_key(v.w)};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if ((ks[j] & mask_hi) == cut) atomicAdd(&hist[(ks[j] >> shift) & 0x7F], 1);
            }
        }
        if (tid < (complete & 3)) {
            const uint32_t k = fn_qsa_key(row[(n4 << 2) + tid]);
            if ((k & mask_hi) == cut) atomicAdd(&hist[(k >> shift) & 0x7F], 1);
        }
        __syncthreads();
        if (tid < 32) fn_qsa_bin_cut(hist, need, cut, shift, &cut_s, &need_s);
        __syncthreads();
        cut = cut_s;
        need = need_s;
        __syncthreads();
    }
    const int steps = (complete + 32 * warps - 1) / (32 * warps);
    const int w0 = warp * steps * 32;
    const unsigned below = (1u << lane) - 1u;
    int na = 0, ne = 0;
    for (int st = 0; st < steps; ++st) {
        const int b = w0 + st * 32 + lane;
        const uint32_t k = b < complete ? fn_qsa_key(row[b]) : 0u;
        na += __popc(__ballot_sync(0xffffffffu, b < complete && k > cut));
        ne += __popc(__ballot_sync(0xffffffffu, b < complete && k == cut));
    }
    int total = 0;
    const int eq_before = __shfl_sync(0xffffffffu, fn_block_scan(lane == 0 ? ne : 0, warp_sums, &total), 0) - ne;
    const int take = max(0, min(ne, need - eq_before));
    const int mine = na + take;
    int place = __shfl_sync(0xffffffffu, fn_block_scan(lane == 0 ? mine : 0, warp_sums, &total), 0) - mine;
    int eq_seen = 0;
    for (int st = 0; st < steps; ++st) {
        const int b = w0 + st * 32 + lane;
        const uint32_t k = b < complete ? fn_qsa_key(row[b]) : 0u;
        const unsigned eq = __ballot_sync(0xffffffffu, b < complete && k == cut);
        const bool chosen = b < complete && (k > cut || (k == cut && eq_seen + __popc(eq & below) < take));
        const unsigned ch = __ballot_sync(0xffffffffu, chosen);
        if (chosen) {
            const int at = place + __popc(ch & below);
            if (out_aligned4) {
                *reinterpret_cast<int4*>(out + at * 4) = make_int4(map_slot(b * 4), map_slot(b * 4 + 1), map_slot(b * 4 + 2), map_slot(b * 4 + 3));
            } else {
                for (int j = 0; j < ratio; ++j) out[at * ratio + j] = map_slot(b * ratio + j);
            }
        }
        place += __popc(ch);
        eq_seen += __popc(eq);
    }
    if (tid < ratio) {
        const int tail = ratio * complete + tid;
        if (tail < end) out[top * ratio + tid] = map_slot(tail);
    }
    if (tid == 0) {
        nkr[r] = top * ratio + end - ratio * complete;
        spr[r] = 1;
    }
}
