// GPU-resident DFlash2 best-first tree selector and winning-path tap gather (included by glm_dflash.cu).

namespace df_tree {

struct NodeOut {
    unsigned int token;
    int parent;
    float joint_prob;
    float own_prob;
};

static_assert(sizeof(NodeOut) == 16, "df_tree::NodeOut must be 16 bytes");

}  // namespace df_tree

// Gather `n` winning-path tap rows from `src[path[i]]` into contiguous `dst[i]` (16-byte vectorized, 1 launch).
extern "C" __global__ void __launch_bounds__(256) df_gather_taps(
        const uint4* __restrict__ src, uint4* __restrict__ dst,
        const int* __restrict__ path, int n_rows, int row_u4) {
    glm_pdl::enter();
    const int r = blockIdx.x;
    if (r >= n_rows) return;
    const int sr = path[r];
    const long long dst_off = static_cast<long long>(r) * row_u4;
    const long long src_off = static_cast<long long>(sr) * row_u4;
    for (int i = blockIdx.y * blockDim.x + threadIdx.x; i < row_u4; i += gridDim.y * blockDim.x) {
        dst[dst_off + i] = src[src_off + i];
    }
}

// GPU-resident best-first DFlash2 tree selector (1 CTA of 512 threads = 16 warps for c=1).
// Expands up to `max_nodes` (<= 15) highest joint-probability nodes using device-resident pred/succ codebooks
// + exact full-vocab `tail_lse` softmax calibration, writing `max_nodes` 16-byte NodeOut records to `sel_out`.
extern "C" __global__ void __launch_bounds__(512) df_select_tree(
        const int* __restrict__ block_ids,
        const int* __restrict__ cand,
        const float* __restrict__ tail_lse,
        const float* __restrict__ g,
        const unsigned short* __restrict__ pred,
        const unsigned short* __restrict__ succ,
        int p_rows,
        int row_off,
        int max_nodes,
        int branch,
        float inv_temp,
        unsigned long long banded_mask,
        df_tree::NodeOut* __restrict__ sel_out) {
    glm_pdl::enter();
    constexpr int RANK = 256;
    constexpr int MAX_OPEN = 128;
    constexpr int BAND0_N = 98304;
    constexpr int BAND_SHIFT = 149632;
    const bool is_banded = (banded_mask & 1ULL) != 0ULL;

    __shared__ __align__(16) float pg[RANK];
    __shared__ float sc_sh[TOP];
    __shared__ float prob_sh[TOP];
    __shared__ int id_sh[TOP];

    __shared__ float open_joint[MAX_OPEN];
    __shared__ float open_own[MAX_OPEN];
    __shared__ int open_tok[MAX_OPEN];
    __shared__ int open_par[MAX_OPEN];
    __shared__ int open_dep[MAX_OPEN];

    __shared__ int open_n;
    __shared__ int cur_pred;
    __shared__ int cur_depth;
    __shared__ int cur_par;
    __shared__ float cur_joint;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) {
        open_n = 0;
        cur_pred = block_ids[0];
        cur_depth = 0;
        cur_par = -1;
        cur_joint = 1.0f;
    }
    __syncthreads();

    auto expand_current = [&]() {
        const int d = cur_depth;
        if (d >= p_rows) return;
        const int r = row_off + d;
        const int pv = cur_pred;
        if (tid < RANK) {
            pg[tid] = (pv >= 0 && pv != 0x7fffffff)
                ? bf16bits(__ldg(pred + static_cast<long long>(pv) * RANK + tid)) * g[static_cast<long long>(r) * RANK + tid]
                : 0.f;
        }
        __syncthreads();

        const int raw_id = cand[static_cast<long long>(r) * 2 * TOP + warp];
        const int id = (is_banded && raw_id >= BAND0_N && raw_id != 0x7fffffff) ? (raw_id + BAND_SHIFT) : raw_id;
        float dot = 0.f;
        if (id >= 0 && id != 0x7fffffff) {
            const uint4 sv = __ldg(reinterpret_cast<const uint4*>(succ + static_cast<long long>(id) * RANK) + lane);
            const float4 p0 = reinterpret_cast<const float4*>(pg)[2 * lane];
            const float4 p1 = reinterpret_cast<const float4*>(pg)[2 * lane + 1];
            dot = p0.x * bf16bits(static_cast<unsigned short>(sv.x & 0xffffu))
                + p0.y * bf16bits(static_cast<unsigned short>(sv.x >> 16))
                + p0.z * bf16bits(static_cast<unsigned short>(sv.y & 0xffffu))
                + p0.w * bf16bits(static_cast<unsigned short>(sv.y >> 16))
                + p1.x * bf16bits(static_cast<unsigned short>(sv.z & 0xffffu))
                + p1.y * bf16bits(static_cast<unsigned short>(sv.z >> 16))
                + p1.z * bf16bits(static_cast<unsigned short>(sv.w & 0xffffu))
                + p1.w * bf16bits(static_cast<unsigned short>(sv.w >> 16));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        }
        if (lane == 0) {
            sc_sh[warp] = __int_as_float(cand[static_cast<long long>(r) * 2 * TOP + TOP + warp]) + dot;
            id_sh[warp] = id;
        }
        __syncthreads();

        if (warp == 0) {
            const int my_id = (lane < TOP) ? id_sh[lane] : 0x7fffffff;
            const bool my_real = (lane < TOP) && (my_id >= 0 && my_id != 0x7fffffff);
            const float my_sc = my_real ? sc_sh[lane] * inv_temp : -INFINITY;
            float max_s = my_sc;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) max_s = fmaxf(max_s, __shfl_xor_sync(0xffffffffu, max_s, o));
            float m_ref = max_s;
            float tail_term = 0.f;
            if (tail_lse != nullptr && inv_temp == 1.0f) {
                const float m_t = tail_lse[2 * r];
                const float l_t = tail_lse[2 * r + 1];
                if (isfinite(m_t) && l_t > 0.f) {
                    m_ref = fmaxf(max_s, m_t);
                    tail_term = l_t * __expf(m_t - m_ref);
                }
            }
            const float num = my_real && isfinite(my_sc) ? __expf(my_sc - m_ref) : 0.f;
            float z16 = num;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) z16 += __shfl_xor_sync(0xffffffffu, z16, o);
            const float denom = z16 + tail_term;
            const float prob = (my_real && denom > 0.f) ? (num / denom) : 0.f;
            if (lane < TOP) prob_sh[lane] = prob;
            __syncwarp();
            if (lane == 0) {
                const int b_lim = branch < TOP ? branch : TOP;
                unsigned int taken = 0u;
                for (int bi = 0; bi < b_lim; ++bi) {
                    int best_m = -1;
                    float best_p = -1.f;
                    for (int m = 0; m < TOP; ++m) {
                        if ((taken & (1u << m)) != 0u) continue;
                        const int cid = id_sh[m];
                        if (cid < 0 || cid == 0x7fffffff) continue;
                        const float p = prob_sh[m];
                        if (!isfinite(p)) continue;
                        if (p > best_p) {
                            best_p = p;
                            best_m = m;
                        }
                    }
                    if (best_m < 0 || best_p <= 0.f) break;
                    taken |= (1u << best_m);
                    if (open_n < MAX_OPEN) {
                        const int idx = open_n++;
                        open_joint[idx] = cur_joint * best_p;
                        open_own[idx] = best_p;
                        open_tok[idx] = id_sh[best_m];
                        open_par[idx] = cur_par;
                        open_dep[idx] = d;
                    }
                }
            }
        }
        __syncthreads();
    };

    // Expand root (depth 0 after anchor).
    expand_current();

    for (int k = 0; k < max_nodes; ++k) {
        if (tid == 0) {
            if (open_n <= 0) {
                sel_out[k] = {0u, -1, 0.f, 0.f};
                cur_depth = p_rows;
            } else {
                int best = 0;
                for (int i = 1; i < open_n; ++i) {
                    const float aj = open_joint[i], bj = open_joint[best];
                    const bool better = (aj > bj) ||
                        (aj == bj && (open_par[i] < open_par[best] ||
                        (open_par[i] == open_par[best] && (open_tok[i] < open_tok[best] ||
                        (open_tok[i] == open_tok[best] && open_dep[i] < open_dep[best])))));
                    if (better) best = i;
                }
                const int tok = open_tok[best];
                const int par = open_par[best];
                const int dep = open_dep[best];
                const float jp = open_joint[best];
                const float op = open_own[best];
                --open_n;
                if (best != open_n) {
                    open_joint[best] = open_joint[open_n];
                    open_own[best] = open_own[open_n];
                    open_tok[best] = open_tok[open_n];
                    open_par[best] = open_par[open_n];
                    open_dep[best] = open_dep[open_n];
                }
                sel_out[k] = {static_cast<unsigned int>(tok), par, jp, op};
                cur_pred = tok;
                cur_depth = dep + 1;
                cur_par = k;
                cur_joint = jp;
            }
        }
        __syncthreads();
        if (k + 1 < max_nodes) expand_current();
    }
}
