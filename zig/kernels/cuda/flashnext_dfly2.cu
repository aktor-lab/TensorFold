// DFly2-QSA BF16 drafter CUDA kernels for Qwen4-35B-A3B (`qwen4_moe`, H=2048, 16Q/2KV, HD=256).
// Zero persistent drafter KV cache: reads target QSA KV caches (`bf16` or `kv8`) strictly read-only
// at committed top-2051 indices plus ephemeral intra-block `(k_loc, v_loc)`.
// Correctness-first: FP32 reductions/softmax, <= 1 KiB SMEM per CTA (sm_120 & sm_121 safe, 0 spills).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace fn_dfly2 {

typedef __nv_bfloat16 bf16;

constexpr int H = 2048;
constexpr int NQ = 16;
constexpr int NKV = 2;
constexpr int G = NQ / NKV;  // 8
constexpr int HD = 256;
constexpr int HALF = 32;     // partial_rotary_factor = 0.25 -> 64 rotated dims = 32 pairs
constexpr int BLOCK_S = 8;
constexpr int KV8_GROUP = 32;
constexpr long long KV8_ROW_BYTES = static_cast<long long>(NKV) * HD * (KV8_GROUP + 2) / KV8_GROUP;  // 544

__device__ __forceinline__ float bf(bf16 v) { return __bfloat162float(v); }
__device__ __forceinline__ bf16 tobf(float v) { return __float2bfloat16_rn(v); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float block_sum_256(float v, float* __restrict__ smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        total = lane < 8 ? smem[lane] : 0.0f;
        total = warp_sum(total);
        if (lane == 0) smem[0] = total;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float kv8_load(const uint8_t* __restrict__ cache, int key, int hk, int d) {
    const uint8_t* row = cache + static_cast<long long>(key) * KV8_ROW_BYTES;
    const int8_t code = static_cast<int8_t>(row[hk * HD + d]);
    const __half sc = reinterpret_cast<const __half*>(row + NKV * HD)[hk * (HD / KV8_GROUP) + (d >> 5)];
    return static_cast<float>(code) * __half2float(sc);
}

// 0. Vectorized in-graph gather of per-stream `prev_h` rows (`[B, 2048]` bf16) from staged pointer array.
// Grid: (B), Block: 256 (each thread copies 16 B = 8 bf16 -> 256 * 16 = 4096 B).
extern "C" __global__ void __launch_bounds__(256)
df2q_gather_prev_h(const unsigned long long* __restrict__ prev_h_ptrs, bf16* __restrict__ prev_h_batch) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const uint4* src = reinterpret_cast<const uint4*>(prev_h_ptrs[b]);
    uint4* dst = reinterpret_cast<uint4*>(prev_h_batch + static_cast<long long>(b) * H);
    dst[tid] = __ldg(src + tid);
}

// 1. Gemma RMSNorm over [nrows, H] using precomputed FP32 effective weights `eff_w = 1.0 + w`.
// Grid: (nrows), Block: 256 (8 cols/thread). `in_stride` allows reading stream 0 of [nrows, 4*H].
extern "C" __global__ void __launch_bounds__(256)
df2q_gemma_rmsnorm(const bf16* __restrict__ x, long long in_stride, const float* __restrict__ eff_w,
                   bf16* __restrict__ out, long long out_stride, float eps) {
    __shared__ float smem[8];
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const bf16* xr = x + static_cast<long long>(r) * in_stride;
    float ss = 0.0f;
    float vals[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float v = bf(xr[i * 256 + tid]);
        vals[i] = v;
        ss += v * v;
    }
    const float rinv = rsqrtf(block_sum_256(ss, smem) / static_cast<float>(H) + eps);
    bf16* yr = out + static_cast<long long>(r) * out_stride;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int col = i * 256 + tid;
        yr[col] = tobf(vals[i] * rinv * eff_w[col]);
    }
}

// 2. Fused residual add (`hidden += delta`) + Gemma RMSNorm (`out = norm(hidden)`).
// Grid: (nrows), Block: 256.
extern "C" __global__ void __launch_bounds__(256)
df2q_gemma_add_rmsnorm(bf16* __restrict__ hidden, const bf16* __restrict__ delta,
                       const float* __restrict__ eff_w, bf16* __restrict__ out, float eps) {
    __shared__ float smem[8];
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    bf16* hr = hidden + static_cast<long long>(r) * H;
    const bf16* dr = delta + static_cast<long long>(r) * H;
    float ss = 0.0f;
    float vals[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int col = i * 256 + tid;
        const float v = bf(tobf(bf(hr[col]) + bf(dr[col])));
        hr[col] = tobf(v);
        vals[i] = v;
        ss += v * v;
    }
    const float rinv = rsqrtf(block_sum_256(ss, smem) / static_cast<float>(H) + eps);
    bf16* yr = out + static_cast<long long>(r) * H;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int col = i * 256 + tid;
        yr[col] = tobf(vals[i] * rinv * eff_w[col]);
    }
}

// 3. Slot-0 anchor fusion + mask broadcast into `hidden[B, 8, H]`:
//    slot 0: `anchor_e[b] + (anchor_pos[b] > 0) * gate * eh_out[b]`
//    slots 1..7: `mask_embed` (precomputed stream-0 target embedding of mask_token_id=248077).
// Grid: (B, 8), Block: 256.
extern "C" __global__ void __launch_bounds__(256)
df2q_slot0_fuse(const bf16* __restrict__ anchor_e_streams, long long anchor_stride,
                const bf16* __restrict__ eh_out, const bf16* __restrict__ gate,
                const bf16* __restrict__ mask_embed, const int* __restrict__ anchor_pos,
                bf16* __restrict__ hidden) {
    const int b = blockIdx.x;
    const int s = blockIdx.y;
    const int tid = threadIdx.x;
    bf16* dst = hidden + (static_cast<long long>(b) * BLOCK_S + s) * H;
    if (s == 0) {
        const bool valid = anchor_pos[b] > 0;
        const bf16* ae = anchor_e_streams + static_cast<long long>(b) * anchor_stride;
        const bf16* eo = eh_out + static_cast<long long>(b) * H;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int col = i * 256 + tid;
            float v = bf(ae[col]);
            if (valid) v += bf(tobf(bf(gate[col]) * bf(eo[col])));
            dst[col] = tobf(v);
        }
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int col = i * 256 + tid;
            dst[col] = mask_embed[col];
        }
    }
}

// 4. Partial RoPE (factor 0.25 -> 32 frequency pairs) for positions `anchor_pos[b] + s` (`s = 0..7`).
// Grid: (B, 8), Block: 32.
extern "C" __global__ void __launch_bounds__(32)
df2q_rope_cos_sin(const int* __restrict__ anchor_pos, const float* __restrict__ inv_freq,
                  float* __restrict__ cos32, float* __restrict__ sin32) {
    const int b = blockIdx.x;
    const int s = blockIdx.y;
    const int d = threadIdx.x;  // 0..31
    const float pos = static_cast<float>(anchor_pos[b] + s);
    float sv, cv;
    sincosf(pos * inv_freq[d], &sv, &cv);
    const long long idx = (static_cast<long long>(b) * BLOCK_S + s) * HALF + d;
    cos32[idx] = cv;
    sin32[idx] = sv;
}

// 5. Trunk QKV split + Gemma q_norm/k_norm + partial RoPE (0.25):
//    Input `qkv`: [B*8, 9216] = [16 * 2 * 256 (Q|gate per head), 2 * 256 (K), 2 * 256 (V)]
//    Outputs: `q_out [B, 16, 8, 256]`, `gate_out [B, 8, 4096]`, `k_loc [B, 8, 2, 256]`, `v_loc [B, 8, 2, 256]`.
// Grid: (B * 8, 16 + 2 + 2), Block: 256 (one thread per head_dim feature).
extern "C" __global__ void __launch_bounds__(256)
df2q_qkv_norm_rope_split(const bf16* __restrict__ qkv, const float* __restrict__ q_norm_w,
                         const float* __restrict__ k_norm_w, const float* __restrict__ cos32,
                         const float* __restrict__ sin32, bf16* __restrict__ q_out,
                         bf16* __restrict__ gate_out, bf16* __restrict__ k_loc,
                         bf16* __restrict__ v_loc, float eps) {
    __shared__ float smem[8];
    __shared__ float normed[HD];
    const int row = blockIdx.x;  // b * 8 + s
    const int b = row / BLOCK_S;
    const int s = row % BLOCK_S;
    const int head = blockIdx.y;
    const int d = threadIdx.x;  // 0..255
    const bf16* src_row = qkv + static_cast<long long>(row) * (NQ * 2 * HD + 2 * NKV * HD);

    if (head >= NQ + NKV) {
        // Value heads (0..1): direct copy into v_loc[b, s, hk, d].
        const int hk = head - (NQ + NKV);
        v_loc[(static_cast<long long>(row) * NKV + hk) * HD + d] = src_row[NQ * 2 * HD + NKV * HD + hk * HD + d];
        return;
    }

    const bool is_q = head < NQ;
    const bf16* xptr = is_q ? (src_row + head * 2 * HD) : (src_row + NQ * 2 * HD + (head - NQ) * HD);
    if (is_q) {
        // Second half of each Q head chunk is sigmoid output gate.
        gate_out[(static_cast<long long>(row) * NQ + head) * HD + d] = src_row[head * 2 * HD + HD + d];
    }

    const float x = bf(xptr[d]);
    const float rinv = rsqrtf(block_sum_256(x * x, smem) / static_cast<float>(HD) + eps);
    const float w = is_q ? q_norm_w[d] : k_norm_w[d];
    const float xn = bf(tobf(x * rinv * w));
    normed[d] = xn;
    __syncthreads();

    float rot = xn;
    if (d < 2 * HALF) {
        const int i = d < HALF ? d : d - HALF;
        const int p = d < HALF ? d + HALF : d - HALF;
        const long long ci = static_cast<long long>(row) * HALF + i;
        const float cv = cos32[ci];
        const float sv = sin32[ci];
        const float xpn = normed[p];
        rot = d < HALF ? (xn * cv - xpn * sv) : (xpn * sv + xn * cv);
    }

    if (is_q) {
        q_out[((static_cast<long long>(b) * NQ + head) * BLOCK_S + s) * HD + d] = tobf(rot);
    } else {
        const int hk = head - NQ;
        k_loc[(static_cast<long long>(row) * NKV + hk) * HD + d] = tobf(rot);
    }
}

// 6. Direct read-only sparse-gather GQA over target QSA KV (`bf16` or `kv8`) + ephemeral local KV.
//    Supports BOTH bidirectional trunk (`s_q = 8, s_loc_active = 8`) and causal HC (`s_q = 1, s_loc_active = j + 1`).
//    Grid: (B, NQ=16, s_q), Block: 256 (1 thread per head_dim feature; < 1 KiB SMEM, 0 target KV writes).
template <bool KV8>
__device__ __forceinline__ void gqa_body(const bf16* __restrict__ q, const unsigned long long* __restrict__ kv_ptrs,
                                         const unsigned long long* __restrict__ idx_ptrs,
                                         const unsigned long long* __restrict__ count_ptrs,
                                         const bf16* __restrict__ k_loc, const bf16* __restrict__ v_loc,
                                         bf16* __restrict__ out, int s_q, int s_loc_active, int loc_stride,
                                         float scale) {
    __shared__ float smem[8];
    const int b = blockIdx.x;
    const int h = blockIdx.y;   // 0..15
    const int sq = blockIdx.z;  // 0..s_q-1
    const int d = threadIdx.x;  // 0..255
    const int hk = h / G;       // 0..1

    const long long q_off = ((static_cast<long long>(b) * NQ + h) * s_q + sq) * HD + d;
    const float qd = bf(q[q_off]);

    const void* kc_raw = reinterpret_cast<const void*>(kv_ptrs[2 * b]);
    const void* vc_raw = reinterpret_cast<const void*>(kv_ptrs[2 * b + 1]);
    const int* ids = reinterpret_cast<const int*>(idx_ptrs[b]);
    const int n_ctx = *reinterpret_cast<const int*>(count_ptrs[b]);

    float m = -INFINITY;
    float l = 0.0f;
    float acc = 0.0f;

    // Context keys from frozen read-only target QSA cache.
    for (int i = 0; i < n_ctx; ++i) {
        const int key = ids[i];
        if (key < 0) continue;
        float kd, vd;
        if constexpr (KV8) {
            kd = kv8_load(reinterpret_cast<const uint8_t*>(kc_raw), key, hk, d);
            vd = kv8_load(reinterpret_cast<const uint8_t*>(vc_raw), key, hk, d);
        } else {
            const long long koff = (static_cast<long long>(key) * NKV + hk) * HD + d;
            kd = bf(reinterpret_cast<const bf16*>(kc_raw)[koff]);
            vd = bf(reinterpret_cast<const bf16*>(vc_raw)[koff]);
        }
        const float score = block_sum_256(qd * kd, smem) * scale;
        const float new_m = fmaxf(m, score);
        const float alpha = (m == -INFINITY) ? 0.0f : expf(m - new_m);
        const float p = expf(score - new_m);
        l = l * alpha + p;
        acc = acc * alpha + p * vd;
        m = new_m;
    }

    // Ephemeral intra-block local keys [0 .. s_loc_active).
    for (int loc = 0; loc < s_loc_active; ++loc) {
        const long long loff = ((static_cast<long long>(b) * loc_stride + loc) * NKV + hk) * HD + d;
        const float kd = bf(k_loc[loff]);
        const float vd = bf(v_loc[loff]);
        const float score = block_sum_256(qd * kd, smem) * scale;
        const float new_m = fmaxf(m, score);
        const float alpha = (m == -INFINITY) ? 0.0f : expf(m - new_m);
        const float p = expf(score - new_m);
        l = l * alpha + p;
        acc = acc * alpha + p * vd;
        m = new_m;
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    out[q_off] = tobf(acc * inv_l);
}

extern "C" __global__ void __launch_bounds__(256)
df2q_gqa_bf16(const bf16* __restrict__ q, const unsigned long long* __restrict__ kv_ptrs,
              const unsigned long long* __restrict__ idx_ptrs, const unsigned long long* __restrict__ count_ptrs,
              const bf16* __restrict__ k_loc, const bf16* __restrict__ v_loc, bf16* __restrict__ out, int s_q,
              int s_loc_active, int loc_stride, float scale) {
    gqa_body<false>(q, kv_ptrs, idx_ptrs, count_ptrs, k_loc, v_loc, out, s_q, s_loc_active, loc_stride, scale);
}

extern "C" __global__ void __launch_bounds__(256)
df2q_gqa_kv8(const bf16* __restrict__ q, const unsigned long long* __restrict__ kv_ptrs,
             const unsigned long long* __restrict__ idx_ptrs, const unsigned long long* __restrict__ count_ptrs,
             const bf16* __restrict__ k_loc, const bf16* __restrict__ v_loc, bf16* __restrict__ out, int s_q,
             int s_loc_active, int loc_stride, float scale) {
    gqa_body<true>(q, kv_ptrs, idx_ptrs, count_ptrs, k_loc, v_loc, out, s_q, s_loc_active, loc_stride, scale);
}

// 6b. Opt-in split-K warp-cooperative GQA over read-only target QSA KV (`kv8` or `bf16`) + separate merge
//     that combines split partials in exact chunk order and folds ephemeral intra-block local BF16 keys.
//     Key properties:
//     - 1 CTA = 256 threads = 8 warps = all G=8 query heads sharing 1 KV head `hk` (8x KV reuse in L1).
//     - Each lane owns 8 contiguous features `d = lane*8 + 0..7` in a single KV8 scale group `grp = lane >> 2`:
//       1 coalesced `uint2` load + 1 `__half` scale load per key, 0 CTA barriers in the key loop.
//     - Fixed host grid `(B * NKV, s_q, n_splits)` independent of device `n_ctx` (100% CUDA-graph-safe).
//     - Exact FP32 online softmax & exact handling of `n_ctx == 0`, tail splits, `ids[i] < 0`, and `s_loc_active == 0`.
__device__ __forceinline__ float warp_sum_all(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float i8_byte(uint32_t w, int shift) {
    return static_cast<float>(static_cast<int8_t>((w >> shift) & 0xffu));
}

__device__ __forceinline__ void unpack_bf16_8(const uint4& raw, float (&out)[8]) {
    const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(pairs[i]);
        out[2 * i] = f.x;
        out[2 * i + 1] = f.y;
    }
}

__device__ __forceinline__ uint4 pack_bf16_8(const float (&in)[8]) {
    uint4 raw;
    __nv_bfloat162* pairs = reinterpret_cast<__nv_bfloat162*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) pairs[i] = __floats2bfloat162_rn(in[2 * i], in[2 * i + 1]);
    return raw;
}

template <bool KV8>
__device__ __forceinline__ void gqa_split_body(
    const bf16* __restrict__ q, const unsigned long long* __restrict__ kv_ptrs,
    const unsigned long long* __restrict__ idx_ptrs, const unsigned long long* __restrict__ count_ptrs,
    float* __restrict__ po, float* __restrict__ pm, float* __restrict__ pl, int s_q, int n_splits, float scale) {
    const int bh = blockIdx.x;  // b * NKV + hk
    const int b = bh / NKV;
    const int hk = bh % NKV;
    const int sq = blockIdx.y;  // 0 .. s_q-1
    const int sp = blockIdx.z;  // 0 .. n_splits-1
    const int warp = threadIdx.x >> 5;  // 0 .. 7 == g within GQA group
    const int lane = threadIdx.x & 31;  // 0 .. 31 -> features [lane*8 .. lane*8 + 7]
    const int h = hk * G + warp;        // 0 .. 15
    const int d0 = lane * 8;
    const int grp = lane >> 2;          // 0 .. 7 (KV8 scale group of 32 features)

    const long long head_base = ((static_cast<long long>(b) * NQ + h) * s_q + sq) * n_splits + sp;
    const int raw_n_ctx = *reinterpret_cast<const int*>(count_ptrs[b]);
    const int n_ctx = raw_n_ctx > 0 ? raw_n_ctx : 0;
    const int chunk = n_ctx > 0 ? (n_ctx + n_splits - 1) / n_splits : 0;
    const int i0 = sp * chunk;
    const int i1 = (i0 + chunk < n_ctx) ? (i0 + chunk) : n_ctx;

    if (i0 >= n_ctx || n_ctx == 0) {
        if (lane == 0) {
            pm[head_base] = -INFINITY;
            pl[head_base] = 0.0f;
        }
        return;
    }

    const long long q_off = ((static_cast<long long>(b) * NQ + h) * s_q + sq) * HD + d0;
    float qf[8];
    unpack_bf16_8(__ldg(reinterpret_cast<const uint4*>(q + q_off)), qf);

    const void* kc_raw = reinterpret_cast<const void*>(kv_ptrs[2 * b]);
    const void* vc_raw = reinterpret_cast<const void*>(kv_ptrs[2 * b + 1]);
    const int* ids = reinterpret_cast<const int*>(idx_ptrs[b]);

    float m = -INFINITY;
    float l = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int i = i0; i < i1; ++i) {
        const int key = __ldg(&ids[i]);
        if (key < 0) continue;

        float dot_lane = 0.0f;
        float vf[8];
        float vsc = 1.0f;

        if constexpr (KV8) {
            const uint8_t* krow = reinterpret_cast<const uint8_t*>(kc_raw) + static_cast<long long>(key) * KV8_ROW_BYTES;
            const uint8_t* vrow = reinterpret_cast<const uint8_t*>(vc_raw) + static_cast<long long>(key) * KV8_ROW_BYTES;
            const uint2 kw = __ldg(reinterpret_cast<const uint2*>(krow + hk * HD + d0));
            const float ksc = __half2float(__ldg(reinterpret_cast<const __half*>(krow + NKV * HD) + hk * 8 + grp));
            const uint2 vw = __ldg(reinterpret_cast<const uint2*>(vrow + hk * HD + d0));
            vsc = __half2float(__ldg(reinterpret_cast<const __half*>(vrow + NKV * HD) + hk * 8 + grp));

            dot_lane = qf[0] * i8_byte(kw.x, 0) + qf[1] * i8_byte(kw.x, 8) +
                       qf[2] * i8_byte(kw.x, 16) + qf[3] * i8_byte(kw.x, 24) +
                       qf[4] * i8_byte(kw.y, 0) + qf[5] * i8_byte(kw.y, 8) +
                       qf[6] * i8_byte(kw.y, 16) + qf[7] * i8_byte(kw.y, 24);
            dot_lane *= ksc;

            vf[0] = i8_byte(vw.x, 0);
            vf[1] = i8_byte(vw.x, 8);
            vf[2] = i8_byte(vw.x, 16);
            vf[3] = i8_byte(vw.x, 24);
            vf[4] = i8_byte(vw.y, 0);
            vf[5] = i8_byte(vw.y, 8);
            vf[6] = i8_byte(vw.y, 16);
            vf[7] = i8_byte(vw.y, 24);
        } else {
            const long long koff = (static_cast<long long>(key) * NKV + hk) * HD + d0;
            float kf[8];
            unpack_bf16_8(__ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const bf16*>(kc_raw) + koff)), kf);
            unpack_bf16_8(__ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const bf16*>(vc_raw) + koff)), vf);
#pragma unroll
            for (int u = 0; u < 8; ++u) dot_lane += qf[u] * kf[u];
        }

        const float score = warp_sum_all(dot_lane) * scale;
        const float new_m = fmaxf(m, score);
        const float alpha = (m == -INFINITY) ? 0.0f : expf(m - new_m);
        const float p = (score == -INFINITY) ? 0.0f : expf(score - new_m);
        l = l * alpha + p;
        const float pv = p * vsc;
#pragma unroll
        for (int u = 0; u < 8; ++u) acc[u] = acc[u] * alpha + pv * vf[u];
        m = new_m;
    }

    if (l > 0.0f) {
        float* po_dst = po + head_base * HD + d0;
        *reinterpret_cast<float4*>(po_dst) = make_float4(acc[0], acc[1], acc[2], acc[3]);
        *reinterpret_cast<float4*>(po_dst + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
    }
    if (lane == 0) {
        pm[head_base] = m;
        pl[head_base] = l;
    }
}

extern "C" __global__ void __launch_bounds__(256)
df2q_gqa_split_bf16(const bf16* __restrict__ q, const unsigned long long* __restrict__ kv_ptrs,
                    const unsigned long long* __restrict__ idx_ptrs, const unsigned long long* __restrict__ count_ptrs,
                    float* __restrict__ po, float* __restrict__ pm, float* __restrict__ pl, int s_q, int n_splits,
                    float scale) {
    gqa_split_body<false>(q, kv_ptrs, idx_ptrs, count_ptrs, po, pm, pl, s_q, n_splits, scale);
}

extern "C" __global__ void __launch_bounds__(256)
df2q_gqa_split_kv8(const bf16* __restrict__ q, const unsigned long long* __restrict__ kv_ptrs,
                   const unsigned long long* __restrict__ idx_ptrs, const unsigned long long* __restrict__ count_ptrs,
                   float* __restrict__ po, float* __restrict__ pm, float* __restrict__ pl, int s_q, int n_splits,
                   float scale) {
    gqa_split_body<true>(q, kv_ptrs, idx_ptrs, count_ptrs, po, pm, pl, s_q, n_splits, scale);
}

// 2-row-per-CTA split-K GQA for trunk (`s_q % 2 == 0`): shares every KV load across 2 query rows x 8 heads = 16 dots.
template <bool KV8>
__device__ __forceinline__ void gqa_split_q2_body(
    const bf16* __restrict__ q, const unsigned long long* __restrict__ kv_ptrs,
    const unsigned long long* __restrict__ idx_ptrs, const unsigned long long* __restrict__ count_ptrs,
    float* __restrict__ po, float* __restrict__ pm, float* __restrict__ pl, int s_q, int n_splits, float scale) {
    const int bh = blockIdx.x;  // b * NKV + hk
    const int b = bh / NKV;
    const int hk = bh % NKV;
    const int sq0 = blockIdx.y * 2;
    const int sp = blockIdx.z;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = hk * G + warp;
    const int d0 = lane * 8;
    const int grp = lane >> 2;

    const long long hb0 = ((static_cast<long long>(b) * NQ + h) * s_q + sq0) * n_splits + sp;
    const long long hb1 = hb0 + n_splits;
    const int raw_n_ctx = *reinterpret_cast<const int*>(count_ptrs[b]);
    const int n_ctx = raw_n_ctx > 0 ? raw_n_ctx : 0;
    const int chunk = n_ctx > 0 ? (n_ctx + n_splits - 1) / n_splits : 0;
    const int i0 = sp * chunk;
    const int i1 = (i0 + chunk < n_ctx) ? (i0 + chunk) : n_ctx;

    if (i0 >= n_ctx || n_ctx == 0) {
        if (lane == 0) {
            pm[hb0] = -INFINITY; pl[hb0] = 0.0f;
            pm[hb1] = -INFINITY; pl[hb1] = 0.0f;
        }
        return;
    }

    const long long q_off0 = ((static_cast<long long>(b) * NQ + h) * s_q + sq0) * HD + d0;
    const long long q_off1 = q_off0 + HD;
    float q0[8], q1[8];
    unpack_bf16_8(__ldg(reinterpret_cast<const uint4*>(q + q_off0)), q0);
    unpack_bf16_8(__ldg(reinterpret_cast<const uint4*>(q + q_off1)), q1);

    const void* kc_raw = reinterpret_cast<const void*>(kv_ptrs[2 * b]);
    const void* vc_raw = reinterpret_cast<const void*>(kv_ptrs[2 * b + 1]);
    const int* ids = reinterpret_cast<const int*>(idx_ptrs[b]);

    float m0 = -INFINITY, l0 = 0.0f, m1 = -INFINITY, l1 = 0.0f;
    float a0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float a1[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int i = i0; i < i1; ++i) {
        const int key = __ldg(&ids[i]);
        if (key < 0) continue;

        float dot0 = 0.0f, dot1 = 0.0f;
        if constexpr (KV8) {
            const uint8_t* krow = reinterpret_cast<const uint8_t*>(kc_raw) + static_cast<long long>(key) * KV8_ROW_BYTES;
            const uint2 kw = __ldg(reinterpret_cast<const uint2*>(krow + hk * HD + d0));
            const float ksc = __half2float(__ldg(reinterpret_cast<const __half*>(krow + NKV * HD) + hk * 8 + grp));
            const float k0 = i8_byte(kw.x, 0), k1 = i8_byte(kw.x, 8), k2 = i8_byte(kw.x, 16), k3 = i8_byte(kw.x, 24);
            const float k4 = i8_byte(kw.y, 0), k5 = i8_byte(kw.y, 8), k6 = i8_byte(kw.y, 16), k7 = i8_byte(kw.y, 24);
            dot0 = (q0[0]*k0 + q0[1]*k1 + q0[2]*k2 + q0[3]*k3 + q0[4]*k4 + q0[5]*k5 + q0[6]*k6 + q0[7]*k7) * ksc;
            dot1 = (q1[0]*k0 + q1[1]*k1 + q1[2]*k2 + q1[3]*k3 + q1[4]*k4 + q1[5]*k5 + q1[6]*k6 + q1[7]*k7) * ksc;
        } else {
            const long long koff = (static_cast<long long>(key) * NKV + hk) * HD + d0;
            float kf[8];
            unpack_bf16_8(__ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const bf16*>(kc_raw) + koff)), kf);
#pragma unroll
            for (int u = 0; u < 8; ++u) { dot0 += q0[u] * kf[u]; dot1 += q1[u] * kf[u]; }
        }

        const float s0 = warp_sum_all(dot0) * scale;
        const float nm0 = fmaxf(m0, s0);
        const float al0 = (m0 == -INFINITY) ? 0.0f : expf(m0 - nm0);
        const float p0 = (s0 == -INFINITY) ? 0.0f : expf(s0 - nm0);
        l0 = l0 * al0 + p0;
        m0 = nm0;

        const float s1 = warp_sum_all(dot1) * scale;
        const float nm1 = fmaxf(m1, s1);
        const float al1 = (m1 == -INFINITY) ? 0.0f : expf(m1 - nm1);
        const float p1 = (s1 == -INFINITY) ? 0.0f : expf(s1 - nm1);
        l1 = l1 * al1 + p1;
        m1 = nm1;

        if constexpr (KV8) {
            const uint8_t* vrow = reinterpret_cast<const uint8_t*>(vc_raw) + static_cast<long long>(key) * KV8_ROW_BYTES;
            const uint2 vw = __ldg(reinterpret_cast<const uint2*>(vrow + hk * HD + d0));
            const float vsc = __half2float(__ldg(reinterpret_cast<const __half*>(vrow + NKV * HD) + hk * 8 + grp));
            const float pv0 = p0 * vsc, pv1 = p1 * vsc;
            const float v0 = i8_byte(vw.x, 0), v1 = i8_byte(vw.x, 8), v2 = i8_byte(vw.x, 16), v3 = i8_byte(vw.x, 24);
            a0[0] = a0[0]*al0 + pv0*v0; a0[1] = a0[1]*al0 + pv0*v1; a0[2] = a0[2]*al0 + pv0*v2; a0[3] = a0[3]*al0 + pv0*v3;
            a1[0] = a1[0]*al1 + pv1*v0; a1[1] = a1[1]*al1 + pv1*v1; a1[2] = a1[2]*al1 + pv1*v2; a1[3] = a1[3]*al1 + pv1*v3;
            const float v4 = i8_byte(vw.y, 0), v5 = i8_byte(vw.y, 8), v6 = i8_byte(vw.y, 16), v7 = i8_byte(vw.y, 24);
            a0[4] = a0[4]*al0 + pv0*v4; a0[5] = a0[5]*al0 + pv0*v5; a0[6] = a0[6]*al0 + pv0*v6; a0[7] = a0[7]*al0 + pv0*v7;
            a1[4] = a1[4]*al1 + pv1*v4; a1[5] = a1[5]*al1 + pv1*v5; a1[6] = a1[6]*al1 + pv1*v6; a1[7] = a1[7]*al1 + pv1*v7;
        } else {
            const long long koff = (static_cast<long long>(key) * NKV + hk) * HD + d0;
            float vf[8];
            unpack_bf16_8(__ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const bf16*>(vc_raw) + koff)), vf);
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                a0[u] = a0[u] * al0 + p0 * vf[u];
                a1[u] = a1[u] * al1 + p1 * vf[u];
            }
        }
    }

    if (l0 > 0.0f) {
        float* dst = po + hb0 * HD + d0;
        *reinterpret_cast<float4*>(dst) = make_float4(a0[0], a0[1], a0[2], a0[3]);
        *reinterpret_cast<float4*>(dst + 4) = make_float4(a0[4], a0[5], a0[6], a0[7]);
    }
    if (l1 > 0.0f) {
        float* dst = po + hb1 * HD + d0;
        *reinterpret_cast<float4*>(dst) = make_float4(a1[0], a1[1], a1[2], a1[3]);
        *reinterpret_cast<float4*>(dst + 4) = make_float4(a1[4], a1[5], a1[6], a1[7]);
    }
    if (lane == 0) {
        pm[hb0] = m0; pl[hb0] = l0;
        pm[hb1] = m1; pl[hb1] = l1;
    }
}

extern "C" __global__ void __launch_bounds__(256)
df2q_gqa_split_bf16_q2(const bf16* __restrict__ q, const unsigned long long* __restrict__ kv_ptrs,
                       const unsigned long long* __restrict__ idx_ptrs, const unsigned long long* __restrict__ count_ptrs,
                       float* __restrict__ po, float* __restrict__ pm, float* __restrict__ pl, int s_q, int n_splits,
                       float scale) {
    gqa_split_q2_body<false>(q, kv_ptrs, idx_ptrs, count_ptrs, po, pm, pl, s_q, n_splits, scale);
}

extern "C" __global__ void __launch_bounds__(256)
df2q_gqa_split_kv8_q2(const bf16* __restrict__ q, const unsigned long long* __restrict__ kv_ptrs,
                      const unsigned long long* __restrict__ idx_ptrs, const unsigned long long* __restrict__ count_ptrs,
                      float* __restrict__ po, float* __restrict__ pm, float* __restrict__ pl, int s_q, int n_splits,
                      float scale) {
    gqa_split_q2_body<true>(q, kv_ptrs, idx_ptrs, count_ptrs, po, pm, pl, s_q, n_splits, scale);
}

// 4-row-per-CTA SMEM-tiled split-K GQA for trunk (`s_q % 4 == 0`):
// Cooperatively loads 16 target keys into SMEM once across all 8 GQA query heads and reuses them across 4 query rows
// (32x KV reuse per global load, register-resident BF16 Q, 0 spills, 100% CUDA-graph-safe).
template <bool KV8>
struct GqaSplitTileSmem {
    static constexpr int kTileK = 16;
    static constexpr int kRowBytes = KV8 ? 256 : 512;
    alignas(16) uint8_t k[kTileK][kRowBytes];
    alignas(16) uint8_t v[kTileK][kRowBytes];
    alignas(16) __half ks[kTileK][8];
    alignas(16) __half vs[kTileK][8];
    alignas(16) int keys[kTileK];
};

template <bool KV8>
__device__ __forceinline__ void gqa_split_q4_body(
    const bf16* __restrict__ q, const unsigned long long* __restrict__ kv_ptrs,
    const unsigned long long* __restrict__ idx_ptrs, const unsigned long long* __restrict__ count_ptrs,
    float* __restrict__ po, float* __restrict__ pm, float* __restrict__ pl, int s_q, int n_splits, float scale) {
    constexpr int kTileK = GqaSplitTileSmem<KV8>::kTileK;
    constexpr int kVecPerRow = GqaSplitTileSmem<KV8>::kRowBytes / 16;  // 16 (KV8) or 32 (BF16)
    __shared__ GqaSplitTileSmem<KV8> sm;

    const int bh = blockIdx.x;  // b * NKV + hk
    const int b = bh / NKV;
    const int hk = bh % NKV;
    const int sq0 = blockIdx.y * 4;
    const int sp = blockIdx.z;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h = hk * G + warp;
    const int d0 = lane * 8;
    const int grp = lane >> 2;

    const long long hb0 = ((static_cast<long long>(b) * NQ + h) * s_q + sq0) * n_splits + sp;
    const int raw_n_ctx = *reinterpret_cast<const int*>(count_ptrs[b]);
    const int n_ctx = raw_n_ctx > 0 ? raw_n_ctx : 0;
    const int chunk = n_ctx > 0 ? (n_ctx + n_splits - 1) / n_splits : 0;
    const int i0 = sp * chunk;
    const int i1 = (i0 + chunk < n_ctx) ? (i0 + chunk) : n_ctx;

    if (i0 >= n_ctx || n_ctx == 0) {
        if (lane == 0) {
#pragma unroll
            for (int qi = 0; qi < 4; ++qi) {
                pm[hb0 + static_cast<long long>(qi) * n_splits] = -INFINITY;
                pl[hb0 + static_cast<long long>(qi) * n_splits] = 0.0f;
            }
        }
        return;
    }

    const long long q_off0 = ((static_cast<long long>(b) * NQ + h) * s_q + sq0) * HD + d0;
    uint4 qb[4];
    float m[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float l[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4][8];
#pragma unroll
    for (int qi = 0; qi < 4; ++qi) {
        qb[qi] = __ldg(reinterpret_cast<const uint4*>(q + q_off0 + static_cast<long long>(qi) * HD));
#pragma unroll
        for (int u = 0; u < 8; ++u) acc[qi][u] = 0.0f;
    }

    const uint8_t* kc_u8 = reinterpret_cast<const uint8_t*>(kv_ptrs[2 * b]);
    const uint8_t* vc_u8 = reinterpret_cast<const uint8_t*>(kv_ptrs[2 * b + 1]);
    const bf16* kc_bf = reinterpret_cast<const bf16*>(kc_u8);
    const bf16* vc_bf = reinterpret_cast<const bf16*>(vc_u8);
    const int* ids = reinterpret_cast<const int*>(idx_ptrs[b]);

    auto q_dot = [&](int qi, float k0, float k1, float k2, float k3, float k4, float k5, float k6, float k7) -> float {
        const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&qb[qi]);
        const float2 p0 = __bfloat1622float2(pairs[0]);
        const float2 p1 = __bfloat1622float2(pairs[1]);
        const float2 p2 = __bfloat1622float2(pairs[2]);
        const float2 p3 = __bfloat1622float2(pairs[3]);
        return p0.x * k0 + p0.y * k1 + p1.x * k2 + p1.y * k3 + p2.x * k4 + p2.y * k5 + p3.x * k6 + p3.y * k7;
    };

    for (int it = i0; it < i1; it += kTileK) {
        const int n_tile = (i1 - it < kTileK) ? (i1 - it) : kTileK;
        if (tid < kTileK) {
            sm.keys[tid] = (tid < n_tile) ? __ldg(&ids[it + tid]) : -1;
        }
        __syncthreads();

        const int total_vecs = n_tile * kVecPerRow;
        for (int idx = tid; idx < total_vecs; idx += 256) {
            const int c = idx / kVecPerRow;
            const int j = idx - c * kVecPerRow;
            const int key = sm.keys[c];
            if (key >= 0) {
                if constexpr (KV8) {
                    const uint8_t* krow = kc_u8 + static_cast<long long>(key) * KV8_ROW_BYTES;
                    const uint8_t* vrow = vc_u8 + static_cast<long long>(key) * KV8_ROW_BYTES;
                    *reinterpret_cast<uint4*>(&sm.k[c][j * 16]) = __ldg(reinterpret_cast<const uint4*>(krow + hk * HD + j * 16));
                    *reinterpret_cast<uint4*>(&sm.v[c][j * 16]) = __ldg(reinterpret_cast<const uint4*>(vrow + hk * HD + j * 16));
                } else {
                    const long long koff = (static_cast<long long>(key) * NKV + hk) * HD + j * 8;
                    *reinterpret_cast<uint4*>(&sm.k[c][j * 16]) = __ldg(reinterpret_cast<const uint4*>(kc_bf + koff));
                    *reinterpret_cast<uint4*>(&sm.v[c][j * 16]) = __ldg(reinterpret_cast<const uint4*>(vc_bf + koff));
                }
            }
        }
        if constexpr (KV8) {
            if (tid < 2 * n_tile) {
                const bool is_v = tid >= n_tile;
                const int c = is_v ? (tid - n_tile) : tid;
                const int key = sm.keys[c];
                if (key >= 0) {
                    const uint8_t* row = (is_v ? vc_u8 : kc_u8) + static_cast<long long>(key) * KV8_ROW_BYTES;
                    const uint4 sc4 = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(row + NKV * HD) + hk * 8));
                    if (!is_v) {
                        *reinterpret_cast<uint4*>(&sm.ks[c][0]) = sc4;
                    } else {
                        *reinterpret_cast<uint4*>(&sm.vs[c][0]) = sc4;
                    }
                }
            }
        }
        __syncthreads();

        for (int t = 0; t < n_tile; ++t) {
            if (sm.keys[t] < 0) continue;
            if constexpr (KV8) {
                const float ksc = __half2float(sm.ks[t][grp]);
                const float vsc = __half2float(sm.vs[t][grp]);
                const uint2 kw = *reinterpret_cast<const uint2*>(&sm.k[t][d0]);
                const uint2 vw = *reinterpret_cast<const uint2*>(&sm.v[t][d0]);
                const float k0 = i8_byte(kw.x, 0), k1 = i8_byte(kw.x, 8), k2 = i8_byte(kw.x, 16), k3 = i8_byte(kw.x, 24);
                const float k4 = i8_byte(kw.y, 0), k5 = i8_byte(kw.y, 8), k6 = i8_byte(kw.y, 16), k7 = i8_byte(kw.y, 24);
                const float v0 = i8_byte(vw.x, 0), v1 = i8_byte(vw.x, 8), v2 = i8_byte(vw.x, 16), v3 = i8_byte(vw.x, 24);
                const float v4 = i8_byte(vw.y, 0), v5 = i8_byte(vw.y, 8), v6 = i8_byte(vw.y, 16), v7 = i8_byte(vw.y, 24);
#pragma unroll
                for (int qi = 0; qi < 4; ++qi) {
                    const float dot = q_dot(qi, k0, k1, k2, k3, k4, k5, k6, k7) * ksc;
                    const float s = warp_sum_all(dot) * scale;
                    const float nm = fmaxf(m[qi], s);
                    const float al = (m[qi] == -INFINITY) ? 0.0f : expf(m[qi] - nm);
                    const float p = (s == -INFINITY) ? 0.0f : expf(s - nm);
                    l[qi] = l[qi] * al + p;
                    m[qi] = nm;
                    const float pv = p * vsc;
                    acc[qi][0] = acc[qi][0] * al + pv * v0; acc[qi][1] = acc[qi][1] * al + pv * v1;
                    acc[qi][2] = acc[qi][2] * al + pv * v2; acc[qi][3] = acc[qi][3] * al + pv * v3;
                    acc[qi][4] = acc[qi][4] * al + pv * v4; acc[qi][5] = acc[qi][5] * al + pv * v5;
                    acc[qi][6] = acc[qi][6] * al + pv * v6; acc[qi][7] = acc[qi][7] * al + pv * v7;
                }
            } else {
                float kf[8], vf[8];
                unpack_bf16_8(*reinterpret_cast<const uint4*>(&sm.k[t][d0 * 2]), kf);
                unpack_bf16_8(*reinterpret_cast<const uint4*>(&sm.v[t][d0 * 2]), vf);
#pragma unroll
                for (int qi = 0; qi < 4; ++qi) {
                    const float dot = q_dot(qi, kf[0], kf[1], kf[2], kf[3], kf[4], kf[5], kf[6], kf[7]);
                    const float s = warp_sum_all(dot) * scale;
                    const float nm = fmaxf(m[qi], s);
                    const float al = (m[qi] == -INFINITY) ? 0.0f : expf(m[qi] - nm);
                    const float p = (s == -INFINITY) ? 0.0f : expf(s - nm);
                    l[qi] = l[qi] * al + p;
                    m[qi] = nm;
#pragma unroll
                    for (int u = 0; u < 8; ++u) acc[qi][u] = acc[qi][u] * al + p * vf[u];
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int qi = 0; qi < 4; ++qi) {
        const long long hb = hb0 + static_cast<long long>(qi) * n_splits;
        if (l[qi] > 0.0f) {
            float* dst = po + hb * HD + d0;
            *reinterpret_cast<float4*>(dst) = make_float4(acc[qi][0], acc[qi][1], acc[qi][2], acc[qi][3]);
            *reinterpret_cast<float4*>(dst + 4) = make_float4(acc[qi][4], acc[qi][5], acc[qi][6], acc[qi][7]);
        }
        if (lane == 0) {
            pm[hb] = m[qi];
            pl[hb] = l[qi];
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 2)
df2q_gqa_split_bf16_q4(const bf16* __restrict__ q, const unsigned long long* __restrict__ kv_ptrs,
                       const unsigned long long* __restrict__ idx_ptrs, const unsigned long long* __restrict__ count_ptrs,
                       float* __restrict__ po, float* __restrict__ pm, float* __restrict__ pl, int s_q, int n_splits,
                       float scale) {
    gqa_split_q4_body<false>(q, kv_ptrs, idx_ptrs, count_ptrs, po, pm, pl, s_q, n_splits, scale);
}

extern "C" __global__ void __launch_bounds__(256, 2)
df2q_gqa_split_kv8_q4(const bf16* __restrict__ q, const unsigned long long* __restrict__ kv_ptrs,
                      const unsigned long long* __restrict__ idx_ptrs, const unsigned long long* __restrict__ count_ptrs,
                      float* __restrict__ po, float* __restrict__ pm, float* __restrict__ pl, int s_q, int n_splits,
                      float scale) {
    gqa_split_q4_body<true>(q, kv_ptrs, idx_ptrs, count_ptrs, po, pm, pl, s_q, n_splits, scale);
}


// 6d. Single-pass Q_ROWS=8 Tensor Core m16n8k16 BF16 split-K GQA (128 threads, 4 warps, 0 spills).
//     Each warp owns 2 Q-heads across ALL D=256 (ZERO sm.s_part, 2 barriers/tile vs 5, 256-bit v8.b32 KV8 loads).
//     Grid: (B * NKV, 1, n_splits), Block: 128 (18,752 B SMEM, 2 CTAs/SM).
__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ uint32_t pack_bf16_pair_mma(float x, float y) {
    __nv_bfloat162 v = __floats2bfloat162_rn(x, y);
    return *reinterpret_cast<uint32_t*>(&v);
}

__device__ __forceinline__ void ld_nc_256_gqa(const void* ptr, uint32_t (&r)[8]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile("ld.global.nc.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]),
                   "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7])
                 : "l"(ptr));
#else
    const uint4 a = __ldg(reinterpret_cast<const uint4*>(ptr));
    const uint4 b = __ldg(reinterpret_cast<const uint4*>(ptr) + 1);
    r[0] = a.x; r[1] = a.y; r[2] = a.z; r[3] = a.w;
    r[4] = b.x; r[5] = b.y; r[6] = b.z; r[7] = b.w;
#endif
}

struct GqaMmaSmem {
    static constexpr int kTileK = 16;
    alignas(16) uint32_t k_bf[kTileK][132];
    alignas(16) uint32_t vt_bf[HD][10];
    alignas(16) int keys[kTileK];
};

template <bool KV8>
__device__ __forceinline__ void gqa_split_mma_body(
    const bf16* __restrict__ q, const unsigned long long* __restrict__ kv_ptrs,
    const unsigned long long* __restrict__ idx_ptrs, const unsigned long long* __restrict__ count_ptrs,
    float* __restrict__ po, float* __restrict__ pm, float* __restrict__ pl, int s_q, int n_splits, float scale) {
    constexpr int kTileK = 16;
    constexpr float kLog2E = 1.44269504088896340736f;
    constexpr float kInvLog2E = 0.69314718055994530942f;
    __shared__ GqaMmaSmem sm;

    const int bh = blockIdx.x, b = bh / NKV, hk = bh % NKV;
    const int sp = blockIdx.z;
    const int tid = threadIdx.x;
    const int wm = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;

    const int raw_n_ctx = *reinterpret_cast<const int*>(count_ptrs[b]);
    const int n_ctx = raw_n_ctx > 0 ? raw_n_ctx : 0;
    const int chunk = n_ctx > 0 ? (n_ctx + n_splits - 1) / n_splits : 0;
    const int i0 = sp * chunk;
    const int i1 = (i0 + chunk < n_ctx) ? (i0 + chunk) : n_ctx;

    const int h0 = hk * G + 2 * wm;
    const int h1 = h0 + 1;

    if (i0 >= n_ctx || n_ctx == 0) {
        if (tig == 0) {
            const long long hb_a = ((static_cast<long long>(b) * NQ + h0) * s_q + gid) * n_splits + sp;
            const long long hb_b = ((static_cast<long long>(b) * NQ + h1) * s_q + gid) * n_splits + sp;
            pm[hb_a] = -INFINITY; pl[hb_a] = 0.0f;
            pm[hb_b] = -INFINITY; pl[hb_b] = 0.0f;
        }
        return;
    }

    uint32_t qa[16][4];
    {
        const bf16* q_row0 = q + ((static_cast<long long>(b) * NQ + h0) * s_q + gid) * HD;
        const bf16* q_row1 = q + ((static_cast<long long>(b) * NQ + h1) * s_q + gid) * HD;
#pragma unroll
        for (int kt = 0; kt < 16; ++kt) {
            const int off0 = kt * 16 + tig * 2;
            const int off1 = off0 + 8;
            qa[kt][0] = __ldg(reinterpret_cast<const uint32_t*>(q_row0 + off0));
            qa[kt][1] = __ldg(reinterpret_cast<const uint32_t*>(q_row1 + off0));
            qa[kt][2] = __ldg(reinterpret_cast<const uint32_t*>(q_row0 + off1));
            qa[kt][3] = __ldg(reinterpret_cast<const uint32_t*>(q_row1 + off1));
        }
    }

    float acc[32][4];
#pragma unroll
    for (int nt = 0; nt < 32; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    const int* ids = reinterpret_cast<const int*>(idx_ptrs[b]);
    const int load_c = tid >> 3;
    const int load_g = tid & 7;
    const int k_pair_base = load_g * 16;
    const int d_off = load_g * 32;
    bf16* vt_base = reinterpret_cast<bf16*>(&sm.vt_bf[d_off][0]);

    for (int it = i0; it < i1; it += kTileK) {
        const int n_tile = (i1 - it < kTileK) ? (i1 - it) : kTileK;
        const int key = (load_c < n_tile) ? __ldg(&ids[it + load_c]) : -1;
        if (load_g == 0) sm.keys[load_c] = key;

        if (key >= 0) {
            if constexpr (KV8) {
                const uint8_t* kc_u8 = reinterpret_cast<const uint8_t*>(kv_ptrs[2 * b]);
                const uint8_t* vc_u8 = reinterpret_cast<const uint8_t*>(kv_ptrs[2 * b + 1]);
                const uint8_t* krow = kc_u8 + static_cast<long long>(key) * KV8_ROW_BYTES;
                const uint8_t* vrow = vc_u8 + static_cast<long long>(key) * KV8_ROW_BYTES;
                {
                    uint32_t kws[8];
                    ld_nc_256_gqa(krow + hk * HD + d_off, kws);
                    const float ksc = __half2float(__ldg(reinterpret_cast<const __half*>(krow + NKV * HD) + hk * 8 + load_g));
#pragma unroll
                    for (int w4 = 0; w4 < 8; ++w4) {
                        const uint32_t kw32 = kws[w4];
                        sm.k_bf[load_c][k_pair_base + 2 * w4] =
                            pack_bf16_pair_mma(static_cast<float>(static_cast<int8_t>(kw32 & 0xffu)) * ksc,
                                               static_cast<float>(static_cast<int8_t>((kw32 >> 8) & 0xffu)) * ksc);
                        sm.k_bf[load_c][k_pair_base + 2 * w4 + 1] =
                            pack_bf16_pair_mma(static_cast<float>(static_cast<int8_t>((kw32 >> 16) & 0xffu)) * ksc,
                                               static_cast<float>(static_cast<int8_t>((kw32 >> 24) & 0xffu)) * ksc);
                    }
                }
                {
                    uint32_t vws[8];
                    ld_nc_256_gqa(vrow + hk * HD + d_off, vws);
                    const float vsc = __half2float(__ldg(reinterpret_cast<const __half*>(vrow + NKV * HD) + hk * 8 + load_g));
#pragma unroll
                    for (int w4 = 0; w4 < 8; ++w4) {
                        const uint32_t vw32 = vws[w4];
                        const int dd = 4 * w4;
                        vt_base[(dd + 0) * 20 + load_c] = __float2bfloat16_rn(static_cast<float>(static_cast<int8_t>(vw32 & 0xffu)) * vsc);
                        vt_base[(dd + 1) * 20 + load_c] = __float2bfloat16_rn(static_cast<float>(static_cast<int8_t>((vw32 >> 8) & 0xffu)) * vsc);
                        vt_base[(dd + 2) * 20 + load_c] = __float2bfloat16_rn(static_cast<float>(static_cast<int8_t>((vw32 >> 16) & 0xffu)) * vsc);
                        vt_base[(dd + 3) * 20 + load_c] = __float2bfloat16_rn(static_cast<float>(static_cast<int8_t>((vw32 >> 24) & 0xffu)) * vsc);
                    }
                }
            } else {
                const bf16* kc_bf = reinterpret_cast<const bf16*>(kv_ptrs[2 * b]);
                const bf16* vc_bf = reinterpret_cast<const bf16*>(kv_ptrs[2 * b + 1]);
                const long long koff = (static_cast<long long>(key) * NKV + hk) * HD + d_off;
#pragma unroll
                for (int c = 0; c < 4; ++c)
                    *reinterpret_cast<uint4*>(&sm.k_bf[load_c][k_pair_base + c * 4]) = __ldg(reinterpret_cast<const uint4*>(kc_bf + koff + c * 8));
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const uint4 vv = __ldg(reinterpret_cast<const uint4*>(vc_bf + koff + c * 8));
                    const bf16* vp = reinterpret_cast<const bf16*>(&vv);
#pragma unroll
                    for (int dd = 0; dd < 8; ++dd) vt_base[(c * 8 + dd) * 20 + load_c] = vp[dd];
                }
            }
        } else {
#pragma unroll
            for (int p = 0; p < 16; ++p) sm.k_bf[load_c][k_pair_base + p] = 0u;
            const bf16 z = __float2bfloat16_rn(0.0f);
#pragma unroll
            for (int dd = 0; dd < 32; ++dd) vt_base[dd * 20 + load_c] = z;
        }
        __syncthreads();

        float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
        float s02 = 0.0f, s03 = 0.0f, s12 = 0.0f, s13 = 0.0f;
#pragma unroll
        for (int kt = 0; kt < 16; ++kt) {
            const int kp = kt * 8 + tig;
            mma_m16n8k16_bf16(s00, s01, s10, s11, qa[kt][0], qa[kt][1], qa[kt][2], qa[kt][3], sm.k_bf[gid][kp], sm.k_bf[gid][kp + 4]);
            mma_m16n8k16_bf16(s02, s03, s12, s13, qa[kt][0], qa[kt][1], qa[kt][2], qa[kt][3], sm.k_bf[gid + 8][kp], sm.k_bf[gid + 8][kp + 4]);
        }

        float al0, al1;
        uint32_t pa0, pa1, pa2, pa3;
        {
            const float sc_log2 = scale * kLog2E;
            const bool v0 = (sm.keys[2 * tig] >= 0);
            const bool v1 = (sm.keys[2 * tig + 1] >= 0);
            const bool v2 = (sm.keys[8 + 2 * tig] >= 0);
            const bool v3 = (sm.keys[8 + 2 * tig + 1] >= 0);
            s00 = v0 ? s00 * sc_log2 : -INFINITY;
            s01 = v1 ? s01 * sc_log2 : -INFINITY;
            s02 = v2 ? s02 * sc_log2 : -INFINITY;
            s03 = v3 ? s03 * sc_log2 : -INFINITY;
            float rmax = fmaxf(fmaxf(s00, s01), fmaxf(s02, s03));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
            const float nm = fmaxf(m0, rmax);
            al0 = (m0 == -INFINITY) ? 0.0f : exp2f(m0 - nm);
            const float p0 = (s00 == -INFINITY) ? 0.0f : exp2f(s00 - nm);
            const float p1 = (s01 == -INFINITY) ? 0.0f : exp2f(s01 - nm);
            const float p2 = (s02 == -INFINITY) ? 0.0f : exp2f(s02 - nm);
            const float p3 = (s03 == -INFINITY) ? 0.0f : exp2f(s03 - nm);
            float rsum = p0 + p1 + p2 + p3;
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 1);
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);
            l0 = fmaf(l0, al0, rsum);
            m0 = nm;
            pa0 = pack_bf16_pair_mma(p0, p1);
            pa2 = pack_bf16_pair_mma(p2, p3);

            s10 = v0 ? s10 * sc_log2 : -INFINITY;
            s11 = v1 ? s11 * sc_log2 : -INFINITY;
            s12 = v2 ? s12 * sc_log2 : -INFINITY;
            s13 = v3 ? s13 * sc_log2 : -INFINITY;
            float rmax1 = fmaxf(fmaxf(s10, s11), fmaxf(s12, s13));
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));
            const float nm1 = fmaxf(m1, rmax1);
            al1 = (m1 == -INFINITY) ? 0.0f : exp2f(m1 - nm1);
            const float q0 = (s10 == -INFINITY) ? 0.0f : exp2f(s10 - nm1);
            const float q1 = (s11 == -INFINITY) ? 0.0f : exp2f(s11 - nm1);
            const float q2 = (s12 == -INFINITY) ? 0.0f : exp2f(s12 - nm1);
            const float q3 = (s13 == -INFINITY) ? 0.0f : exp2f(s13 - nm1);
            float rsum1 = q0 + q1 + q2 + q3;
            rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 1);
            rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 2);
            l1 = fmaf(l1, al1, rsum1);
            m1 = nm1;
            pa1 = pack_bf16_pair_mma(q0, q1);
            pa3 = pack_bf16_pair_mma(q2, q3);
        }

        if (al0 != 1.0f || al1 != 1.0f) {
#pragma unroll
            for (int nt = 0; nt < 32; ++nt) {
                acc[nt][0] *= al0; acc[nt][1] *= al0;
                acc[nt][2] *= al1; acc[nt][3] *= al1;
            }
        }

#pragma unroll
        for (int nt = 0; nt < 32; ++nt) {
            const int d_col = nt * 8 + gid;
            mma_m16n8k16_bf16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], pa0, pa1, pa2, pa3,
                              sm.vt_bf[d_col][tig], sm.vt_bf[d_col][tig + 4]);
        }
        __syncthreads();
    }

    const long long hb_a = ((static_cast<long long>(b) * NQ + h0) * s_q + gid) * n_splits + sp;
    const long long hb_b = ((static_cast<long long>(b) * NQ + h1) * s_q + gid) * n_splits + sp;
    if (l0 > 0.0f) {
        float* dst0 = po + hb_a * HD;
#pragma unroll
        for (int nt = 0; nt < 32; ++nt)
            *reinterpret_cast<float2*>(dst0 + nt * 8 + 2 * tig) = make_float2(acc[nt][0], acc[nt][1]);
    }
    if (l1 > 0.0f) {
        float* dst1 = po + hb_b * HD;
#pragma unroll
        for (int nt = 0; nt < 32; ++nt)
            *reinterpret_cast<float2*>(dst1 + nt * 8 + 2 * tig) = make_float2(acc[nt][2], acc[nt][3]);
    }
    if (tig == 0) {
        pm[hb_a] = (m0 == -INFINITY) ? -INFINITY : m0 * kInvLog2E;
        pl[hb_a] = l0;
        pm[hb_b] = (m1 == -INFINITY) ? -INFINITY : m1 * kInvLog2E;
        pl[hb_b] = l1;
    }
}

extern "C" __global__ void __launch_bounds__(128, 2)
df2q_gqa_split_kv8_mma(const bf16* __restrict__ q, const unsigned long long* __restrict__ kv_ptrs,
                       const unsigned long long* __restrict__ idx_ptrs, const unsigned long long* __restrict__ count_ptrs,
                       float* __restrict__ po, float* __restrict__ pm, float* __restrict__ pl, int s_q, int n_splits, float scale) {
    gqa_split_mma_body<true>(q, kv_ptrs, idx_ptrs, count_ptrs, po, pm, pl, s_q, n_splits, scale);
}

extern "C" __global__ void __launch_bounds__(128, 2)
df2q_gqa_split_bf16_mma(const bf16* __restrict__ q, const unsigned long long* __restrict__ kv_ptrs,
                        const unsigned long long* __restrict__ idx_ptrs, const unsigned long long* __restrict__ count_ptrs,
                        float* __restrict__ po, float* __restrict__ pm, float* __restrict__ pl, int s_q, int n_splits, float scale) {
    gqa_split_mma_body<false>(q, kv_ptrs, idx_ptrs, count_ptrs, po, pm, pl, s_q, n_splits, scale);
}


// 6e. Single-query (s_q = 1) Tensor Core m16n8k16 BF16 split-K GQA for HC causal attention.
//     128 threads (4 wd warps x 64 head dims), 256-bit v8.b32 aligned KV8 loads, 127 regs, 0 spills.
//     Grid: (B * NKV, 1, n_splits), Block: 128.

struct GqaS1Smem {
    static constexpr int kTileK = 16;
    alignas(16) uint32_t k_bf[kTileK][132];
    alignas(16) uint32_t vt_bf[HD][10];
    alignas(16) float s_part[4][8][16];
    alignas(16) int keys[kTileK];
};

template <bool KV8>
__device__ __forceinline__ void gqa_split_s1_mma_body(
    const bf16* __restrict__ q, const unsigned long long* __restrict__ kv_ptrs,
    const unsigned long long* __restrict__ idx_ptrs, const unsigned long long* __restrict__ count_ptrs,
    float* __restrict__ po, float* __restrict__ pm, float* __restrict__ pl, int n_splits, float scale) {
    constexpr int kTileK = 16;
    constexpr float kLog2E = 1.44269504088896340736f;
    constexpr float kInvLog2E = 0.69314718055994530942f;
    __shared__ GqaS1Smem sm;

    const int bh = blockIdx.x, b = bh / NKV, hk = bh % NKV;
    const int sp = blockIdx.z;
    const int tid = threadIdx.x;
    const int wd = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;

    const int raw_n_ctx = *reinterpret_cast<const int*>(count_ptrs[b]);
    const int n_ctx = raw_n_ctx > 0 ? raw_n_ctx : 0;
    const int chunk = n_ctx > 0 ? (n_ctx + n_splits - 1) / n_splits : 0;
    const int i0 = sp * chunk;
    const int i1 = (i0 + chunk < n_ctx) ? (i0 + chunk) : n_ctx;

    const int h = hk * G + gid;
    const long long hb = (static_cast<long long>(b) * NQ + h) * n_splits + sp;

    if (i0 >= n_ctx || n_ctx == 0) {
        if (wd == 0 && tig == 0) { pm[hb] = -INFINITY; pl[hb] = 0.0f; }
        return;
    }

    uint32_t qa[4][2];
    {
        const int d_base = wd * 64;
        const bf16* q_row = q + (static_cast<long long>(b) * NQ + h) * HD + d_base;
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int off0 = kt * 16 + tig * 2;
            qa[kt][0] = __ldg(reinterpret_cast<const uint32_t*>(q_row + off0));
            qa[kt][1] = __ldg(reinterpret_cast<const uint32_t*>(q_row + off0 + 8));
        }
    }

    float acc[8][2];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) { acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; }
    float m = -INFINITY, l = 0.0f;

    const int* ids = reinterpret_cast<const int*>(idx_ptrs[b]);
    for (int it = i0; it < i1; it += kTileK) {
        const int n_tile = (i1 - it < kTileK) ? (i1 - it) : kTileK;
        {
            const int load_c = tid >> 3;
            const int load_g = tid & 7;
            const int key = (load_c < n_tile) ? __ldg(&ids[it + load_c]) : -1;
            if (load_g == 0) sm.keys[load_c] = key;
            const int k_pair_base = load_g * 16;
            const int d_off = load_g * 32;
            bf16* vt_base = reinterpret_cast<bf16*>(&sm.vt_bf[d_off][0]);
            if (key >= 0) {
                if constexpr (KV8) {
                    const uint8_t* kc_u8 = reinterpret_cast<const uint8_t*>(kv_ptrs[2 * b]);
                    const uint8_t* vc_u8 = reinterpret_cast<const uint8_t*>(kv_ptrs[2 * b + 1]);
                    const uint8_t* krow = kc_u8 + static_cast<long long>(key) * KV8_ROW_BYTES;
                    const uint8_t* vrow = vc_u8 + static_cast<long long>(key) * KV8_ROW_BYTES;
                    {
                        uint32_t kws[8];
                        ld_nc_256_gqa(krow + hk * HD + d_off, kws);
                        const float ksc = __half2float(__ldg(reinterpret_cast<const __half*>(krow + NKV * HD) + hk * 8 + load_g));
#pragma unroll
                        for (int w4 = 0; w4 < 8; ++w4) {
                            const uint32_t kw32 = kws[w4];
                            sm.k_bf[load_c][k_pair_base + 2 * w4] =
                                pack_bf16_pair_mma(static_cast<float>(static_cast<int8_t>(kw32 & 0xffu)) * ksc,
                                                   static_cast<float>(static_cast<int8_t>((kw32 >> 8) & 0xffu)) * ksc);
                            sm.k_bf[load_c][k_pair_base + 2 * w4 + 1] =
                                pack_bf16_pair_mma(static_cast<float>(static_cast<int8_t>((kw32 >> 16) & 0xffu)) * ksc,
                                                   static_cast<float>(static_cast<int8_t>((kw32 >> 24) & 0xffu)) * ksc);
                        }
                    }
                    {
                        uint32_t vws[8];
                        ld_nc_256_gqa(vrow + hk * HD + d_off, vws);
                        const float vsc = __half2float(__ldg(reinterpret_cast<const __half*>(vrow + NKV * HD) + hk * 8 + load_g));
#pragma unroll
                        for (int w4 = 0; w4 < 8; ++w4) {
                            const uint32_t vw32 = vws[w4];
                            const int dd = 4 * w4;
                            vt_base[(dd + 0) * 20 + load_c] = __float2bfloat16_rn(static_cast<float>(static_cast<int8_t>(vw32 & 0xffu)) * vsc);
                            vt_base[(dd + 1) * 20 + load_c] = __float2bfloat16_rn(static_cast<float>(static_cast<int8_t>((vw32 >> 8) & 0xffu)) * vsc);
                            vt_base[(dd + 2) * 20 + load_c] = __float2bfloat16_rn(static_cast<float>(static_cast<int8_t>((vw32 >> 16) & 0xffu)) * vsc);
                            vt_base[(dd + 3) * 20 + load_c] = __float2bfloat16_rn(static_cast<float>(static_cast<int8_t>((vw32 >> 24) & 0xffu)) * vsc);
                        }
                    }
                } else {
                    const bf16* kc_bf = reinterpret_cast<const bf16*>(kv_ptrs[2 * b]);
                    const bf16* vc_bf = reinterpret_cast<const bf16*>(kv_ptrs[2 * b + 1]);
                    const long long koff = (static_cast<long long>(key) * NKV + hk) * HD + d_off;
#pragma unroll
                    for (int c = 0; c < 4; ++c)
                        *reinterpret_cast<uint4*>(&sm.k_bf[load_c][k_pair_base + c * 4]) = __ldg(reinterpret_cast<const uint4*>(kc_bf + koff + c * 8));
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const uint4 vv = __ldg(reinterpret_cast<const uint4*>(vc_bf + koff + c * 8));
                        const bf16* vp = reinterpret_cast<const bf16*>(&vv);
#pragma unroll
                        for (int dd = 0; dd < 8; ++dd) vt_base[(c * 8 + dd) * 20 + load_c] = vp[dd];
                    }
                }
            } else {
#pragma unroll
                for (int p = 0; p < 16; ++p) sm.k_bf[load_c][k_pair_base + p] = 0u;
                const bf16 z = __float2bfloat16_rn(0.0f);
#pragma unroll
                for (int dd = 0; dd < 32; ++dd) vt_base[dd * 20 + load_c] = z;
            }
        }
        __syncthreads();

        float s0 = 0.0f, s1 = 0.0f, d2a = 0.0f, d3a = 0.0f;
        float s2 = 0.0f, s3 = 0.0f, d2b = 0.0f, d3b = 0.0f;
        {
            const int kb_pair0 = wd * 32 + tig;
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const int kp = kb_pair0 + kt * 8;
                mma_m16n8k16_bf16(s0, s1, d2a, d3a, qa[kt][0], 0u, qa[kt][1], 0u, sm.k_bf[gid][kp], sm.k_bf[gid][kp + 4]);
                mma_m16n8k16_bf16(s2, s3, d2b, d3b, qa[kt][0], 0u, qa[kt][1], 0u, sm.k_bf[gid + 8][kp], sm.k_bf[gid + 8][kp + 4]);
            }
        }
        sm.s_part[wd][gid][2 * tig]         = s0;
        sm.s_part[wd][gid][2 * tig + 1]     = s1;
        sm.s_part[wd][gid][8 + 2 * tig]     = s2;
        sm.s_part[wd][gid][8 + 2 * tig + 1] = s3;
        __syncthreads();

        s0 = sm.s_part[0][gid][2 * tig]         + sm.s_part[1][gid][2 * tig]         + sm.s_part[2][gid][2 * tig]         + sm.s_part[3][gid][2 * tig];
        s1 = sm.s_part[0][gid][2 * tig + 1]     + sm.s_part[1][gid][2 * tig + 1]     + sm.s_part[2][gid][2 * tig + 1]     + sm.s_part[3][gid][2 * tig + 1];
        s2 = sm.s_part[0][gid][8 + 2 * tig]     + sm.s_part[1][gid][8 + 2 * tig]     + sm.s_part[2][gid][8 + 2 * tig]     + sm.s_part[3][gid][8 + 2 * tig];
        s3 = sm.s_part[0][gid][8 + 2 * tig + 1] + sm.s_part[1][gid][8 + 2 * tig + 1] + sm.s_part[2][gid][8 + 2 * tig + 1] + sm.s_part[3][gid][8 + 2 * tig + 1];

        float al;
        uint32_t pa0, pa2;
        {
            const float sc_log2 = scale * kLog2E;
            s0 = (sm.keys[2 * tig] >= 0)         ? s0 * sc_log2 : -INFINITY;
            s1 = (sm.keys[2 * tig + 1] >= 0)     ? s1 * sc_log2 : -INFINITY;
            s2 = (sm.keys[8 + 2 * tig] >= 0)     ? s2 * sc_log2 : -INFINITY;
            s3 = (sm.keys[8 + 2 * tig + 1] >= 0) ? s3 * sc_log2 : -INFINITY;
            float rmax = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
            const float nm = fmaxf(m, rmax);
            al = (m == -INFINITY) ? 0.0f : exp2f(m - nm);
            const float p0 = (s0 == -INFINITY) ? 0.0f : exp2f(s0 - nm);
            const float p1 = (s1 == -INFINITY) ? 0.0f : exp2f(s1 - nm);
            const float p2 = (s2 == -INFINITY) ? 0.0f : exp2f(s2 - nm);
            const float p3 = (s3 == -INFINITY) ? 0.0f : exp2f(s3 - nm);
            float rsum = p0 + p1 + p2 + p3;
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 1);
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);
            l = fmaf(l, al, rsum);
            m = nm;
            pa0 = pack_bf16_pair_mma(p0, p1);
            pa2 = pack_bf16_pair_mma(p2, p3);
        }

        if (al != 1.0f) {
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) { acc[nt][0] *= al; acc[nt][1] *= al; }
        }

        const int d_base = wd * 64;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int d_col = d_base + nt * 8 + gid;
            float d2 = 0.0f, d3 = 0.0f;
            mma_m16n8k16_bf16(acc[nt][0], acc[nt][1], d2, d3, pa0, 0u, pa2, 0u,
                              sm.vt_bf[d_col][tig], sm.vt_bf[d_col][tig + 4]);
        }
        __syncthreads();
    }

    const int d_base = wd * 64;
    if (l > 0.0f) {
        float* dst = po + hb * HD + d_base;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
            *reinterpret_cast<float2*>(dst + nt * 8 + 2 * tig) = make_float2(acc[nt][0], acc[nt][1]);
    }
    if (wd == 0 && tig == 0) {
        pm[hb] = (m == -INFINITY) ? -INFINITY : m * kInvLog2E;
        pl[hb] = l;
    }
}

extern "C" __global__ void __launch_bounds__(128, 3)
df2q_gqa_split_kv8_s1_mma(const bf16* __restrict__ q, const unsigned long long* __restrict__ kv_ptrs,
                          const unsigned long long* __restrict__ idx_ptrs, const unsigned long long* __restrict__ count_ptrs,
                          float* __restrict__ po, float* __restrict__ pm, float* __restrict__ pl, int s_q, int n_splits, float scale) {
    (void)s_q;
    gqa_split_s1_mma_body<true>(q, kv_ptrs, idx_ptrs, count_ptrs, po, pm, pl, n_splits, scale);
}

extern "C" __global__ void __launch_bounds__(128, 3)
df2q_gqa_split_bf16_s1_mma(const bf16* __restrict__ q, const unsigned long long* __restrict__ kv_ptrs,
                           const unsigned long long* __restrict__ idx_ptrs, const unsigned long long* __restrict__ count_ptrs,
                           float* __restrict__ po, float* __restrict__ pm, float* __restrict__ pl, int s_q, int n_splits, float scale) {
    (void)s_q;
    gqa_split_s1_mma_body<false>(q, kv_ptrs, idx_ptrs, count_ptrs, po, pm, pl, n_splits, scale);
}

// 6f. SMEM-tiled cp.async K/V-overlapped split-K KV8 GQA for causal HC head (`s_q == 1`, `G == 8`).
//     256 threads (8 warps) cooperatively load 16 KV8 keys once into 8.5 KiB SMEM (4 CTAs/SM, 64 regs, 0 spills),
//     overlapping V cp.async with K dot product and reusing each key across all 8 query heads.
__device__ __forceinline__ void gqa_cp_async_cg_16(void* smem_ptr, const void* glob_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned smem_addr = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
#else
    *reinterpret_cast<uint4*>(smem_ptr) = __ldg(reinterpret_cast<const uint4*>(glob_ptr));
#endif
}
__device__ __forceinline__ void gqa_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
template <int N>
__device__ __forceinline__ void gqa_cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

struct GqaS1AsyncSmem {
    static constexpr int kTileK = 16;
    alignas(16) uint8_t k[kTileK][256];
    alignas(16) uint8_t v[kTileK][256];
    alignas(16) __half ks[kTileK][8];
    alignas(16) __half vs[kTileK][8];
    alignas(16) int keys[kTileK];
};

extern "C" __global__ void __launch_bounds__(256, 4)
df2q_gqa_split_kv8_s1_async(const bf16* __restrict__ q, const unsigned long long* __restrict__ kv_ptrs,
                            const unsigned long long* __restrict__ idx_ptrs, const unsigned long long* __restrict__ count_ptrs,
                            float* __restrict__ po, float* __restrict__ pm, float* __restrict__ pl, int s_q, int n_splits,
                            float scale) {
    constexpr int kTileK = GqaS1AsyncSmem::kTileK;
    __shared__ GqaS1AsyncSmem sm;
    const int bh = blockIdx.x, b = bh / NKV, hk = bh % NKV, sq = blockIdx.y, sp = blockIdx.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, h = hk * G + warp, d0 = lane * 8, grp = lane >> 2;
    const long long head_base = ((static_cast<long long>(b) * NQ + h) * s_q + sq) * n_splits + sp;
    const int raw_n_ctx = *reinterpret_cast<const int*>(count_ptrs[b]);
    const int n_ctx = raw_n_ctx > 0 ? raw_n_ctx : 0;
    const int chunk = n_ctx > 0 ? (n_ctx + n_splits - 1) / n_splits : 0;
    const int i0 = sp * chunk, i1 = (i0 + chunk < n_ctx) ? (i0 + chunk) : n_ctx;
    if (i0 >= n_ctx || n_ctx == 0) {
        if (lane == 0) { pm[head_base] = -INFINITY; pl[head_base] = 0.0f; }
        return;
    }
    const long long q_off = ((static_cast<long long>(b) * NQ + h) * s_q + sq) * HD + d0;
    float qf[8];
    unpack_bf16_8(__ldg(reinterpret_cast<const uint4*>(q + q_off)), qf);
    const float scale_log2 = scale * 1.4426950408889634f;
#pragma unroll
    for (int u = 0; u < 8; ++u) qf[u] *= scale_log2;

    const uint8_t* kc_u8 = reinterpret_cast<const uint8_t*>(kv_ptrs[2 * b]);
    const uint8_t* vc_u8 = reinterpret_cast<const uint8_t*>(kv_ptrs[2 * b + 1]);
    const int* ids = reinterpret_cast<const int*>(idx_ptrs[b]);

    float m = -INFINITY, l = 0.0f, acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const int c = tid >> 4;
    const int j = tid & 15;
    for (int it = i0; it < i1; it += kTileK) {
        const int n_tile = (i1 - it < kTileK) ? (i1 - it) : kTileK;
        if (tid < kTileK) sm.keys[tid] = (tid < n_tile) ? __ldg(&ids[it + tid]) : -1;
        __syncthreads();
        const int key = (c < n_tile) ? sm.keys[c] : -1;
        if (key >= 0) {
            const uint8_t* krow = kc_u8 + static_cast<long long>(key) * KV8_ROW_BYTES;
            gqa_cp_async_cg_16(&sm.k[c][j * 16], krow + hk * HD + j * 16);
            if (j == 0) gqa_cp_async_cg_16(&sm.ks[c][0], reinterpret_cast<const __half*>(krow + NKV * HD) + hk * 8);
        }
        gqa_cp_async_commit();
        if (key >= 0) {
            const uint8_t* vrow = vc_u8 + static_cast<long long>(key) * KV8_ROW_BYTES;
            gqa_cp_async_cg_16(&sm.v[c][j * 16], vrow + hk * HD + j * 16);
            if (j == 0) gqa_cp_async_cg_16(&sm.vs[c][0], reinterpret_cast<const __half*>(vrow + NKV * HD) + hk * 8);
        }
        gqa_cp_async_commit();
        gqa_cp_async_wait<1>();
        __syncthreads();

        float scores[kTileK];
        float tmax = -INFINITY;
#pragma unroll
        for (int t = 0; t < kTileK; ++t) {
            float sc = -INFINITY;
            if (t < n_tile && sm.keys[t] >= 0) {
                const uint2 kw = *reinterpret_cast<const uint2*>(&sm.k[t][d0]);
                const float ksc = __half2float(sm.ks[t][grp]);
                float dot = (qf[0]*i8_byte(kw.x, 0) + qf[1]*i8_byte(kw.x, 8) + qf[2]*i8_byte(kw.x, 16) + qf[3]*i8_byte(kw.x, 24) +
                             qf[4]*i8_byte(kw.y, 0) + qf[5]*i8_byte(kw.y, 8) + qf[6]*i8_byte(kw.y, 16) + qf[7]*i8_byte(kw.y, 24)) * ksc;
                sc = warp_sum_all(dot);
            }
            scores[t] = sc;
            tmax = fmaxf(tmax, sc);
        }
        gqa_cp_async_wait<0>();
        __syncthreads();
        if (tmax > -INFINITY) {
            const float new_m = fmaxf(m, tmax);
            const float alpha = (m == -INFINITY) ? 0.0f : exp2f(m - new_m);
            l *= alpha;
#pragma unroll
            for (int u = 0; u < 8; ++u) acc[u] *= alpha;
            m = new_m;
#pragma unroll
            for (int t = 0; t < kTileK; ++t) {
                const float sc = scores[t];
                if (sc > -INFINITY) {
                    const float p = exp2f(sc - m);
                    l += p;
                    const float pv = p * __half2float(sm.vs[t][grp]);
                    const uint2 vw = *reinterpret_cast<const uint2*>(&sm.v[t][d0]);
                    acc[0] += pv*i8_byte(vw.x, 0); acc[1] += pv*i8_byte(vw.x, 8);
                    acc[2] += pv*i8_byte(vw.x, 16); acc[3] += pv*i8_byte(vw.x, 24);
                    acc[4] += pv*i8_byte(vw.y, 0); acc[5] += pv*i8_byte(vw.y, 8);
                    acc[6] += pv*i8_byte(vw.y, 16); acc[7] += pv*i8_byte(vw.y, 24);
                }
            }
        }
        __syncthreads();
    }
    constexpr float kLn2 = 0.6931471805599453f;
    if (l > 0.0f) {
        float* dst = po + head_base * HD + d0;
        *reinterpret_cast<float4*>(dst) = make_float4(acc[0], acc[1], acc[2], acc[3]);
        *reinterpret_cast<float4*>(dst + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
    }
    if (lane == 0) { pm[head_base] = (m == -INFINITY) ? -INFINITY : (m * kLn2); pl[head_base] = l; }
}

// Fast 8-warp parallel deterministic split-K merge across n_splits in ascending split order,
// then warp 0 folds ephemeral intra-block local BF16 keys `[0 .. s_loc_active)` and stores BF16 `out`.
// Grid: (B, NQ=16, s_q), Block: 256 (8 warps, 8 features/lane, 8.25 KiB SMEM).
extern "C" __global__ void __launch_bounds__(256)
df2q_gqa_split_merge(const bf16* __restrict__ q, const float* __restrict__ po, const float* __restrict__ pm,
                     const float* __restrict__ pl, const bf16* __restrict__ k_loc, const bf16* __restrict__ v_loc,
                     bf16* __restrict__ out, int s_q, int n_splits, int s_loc_active, int loc_stride, float scale) {
    __shared__ float sm_acc[8][256];
    __shared__ float sm_m[8];
    __shared__ float sm_l[8];

    const int b = blockIdx.x;
    const int h = blockIdx.y;   // 0 .. 15
    const int sq = blockIdx.z;  // 0 .. s_q-1
    const int tid = threadIdx.x;
    const int warp = tid >> 5;  // 0 .. 7
    const int lane = tid & 31;  // 0 .. 31
    const int d0 = lane * 8;
    const int hk = h / G;       // 0 .. 1

    const long long base0 = ((static_cast<long long>(b) * NQ + h) * s_q + sq) * n_splits;
    const int chunk = (n_splits + 7) >> 3;
    const int sp_beg = warp * chunk;
    const int sp_end = (sp_beg + chunk < n_splits) ? (sp_beg + chunk) : n_splits;

    float m = -INFINITY;
    float l = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int sp = sp_beg; sp < sp_end; ++sp) {
        const long long hb = base0 + sp;
        const float cl = pl[hb];
        if (cl <= 0.0f) continue;
        const float cm = pm[hb];
        const float* po_src = po + hb * HD + d0;
        const float4 p0 = *reinterpret_cast<const float4*>(po_src);
        const float4 p1 = *reinterpret_cast<const float4*>(po_src + 4);
        const float next_m = fmaxf(m, cm);
        const float a = (m == -INFINITY) ? 0.0f : expf(m - next_m);
        const float bw = expf(cm - next_m);
        l = l * a + cl * bw;
        acc[0] = acc[0] * a + p0.x * bw;
        acc[1] = acc[1] * a + p0.y * bw;
        acc[2] = acc[2] * a + p0.z * bw;
        acc[3] = acc[3] * a + p0.w * bw;
        acc[4] = acc[4] * a + p1.x * bw;
        acc[5] = acc[5] * a + p1.y * bw;
        acc[6] = acc[6] * a + p1.z * bw;
        acc[7] = acc[7] * a + p1.w * bw;
        m = next_m;
    }

    *reinterpret_cast<float4*>(&sm_acc[warp][d0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    *reinterpret_cast<float4*>(&sm_acc[warp][d0 + 4]) = make_float4(acc[4], acc[5], acc[6], acc[7]);
    if (lane == 0) {
        sm_m[warp] = m;
        sm_l[warp] = l;
    }
    __syncthreads();

    if (warp != 0) return;

    float fm = -INFINITY;
    float fl = 0.0f;
    float fa[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        const float cl = sm_l[w];
        if (cl <= 0.0f) continue;
        const float cm = sm_m[w];
        const float4 p0 = *reinterpret_cast<const float4*>(&sm_acc[w][d0]);
        const float4 p1 = *reinterpret_cast<const float4*>(&sm_acc[w][d0 + 4]);
        const float next_m = fmaxf(fm, cm);
        const float a = (fm == -INFINITY) ? 0.0f : expf(fm - next_m);
        const float bw = expf(cm - next_m);
        fl = fl * a + cl * bw;
        fa[0] = fa[0] * a + p0.x * bw;
        fa[1] = fa[1] * a + p0.y * bw;
        fa[2] = fa[2] * a + p0.z * bw;
        fa[3] = fa[3] * a + p0.w * bw;
        fa[4] = fa[4] * a + p1.x * bw;
        fa[5] = fa[5] * a + p1.y * bw;
        fa[6] = fa[6] * a + p1.z * bw;
        fa[7] = fa[7] * a + p1.w * bw;
        fm = next_m;
    }

    const long long q_off = ((static_cast<long long>(b) * NQ + h) * s_q + sq) * HD + d0;
    if (s_loc_active > 0) {
        float qf[8];
        unpack_bf16_8(__ldg(reinterpret_cast<const uint4*>(q + q_off)), qf);
        for (int loc = 0; loc < s_loc_active; ++loc) {
            const long long loff = ((static_cast<long long>(b) * loc_stride + loc) * NKV + hk) * HD + d0;
            float kf[8], vf[8];
            unpack_bf16_8(__ldg(reinterpret_cast<const uint4*>(k_loc + loff)), kf);
            unpack_bf16_8(__ldg(reinterpret_cast<const uint4*>(v_loc + loff)), vf);
            float dot_lane = 0.0f;
#pragma unroll
            for (int u = 0; u < 8; ++u) dot_lane += qf[u] * kf[u];
            const float score = warp_sum_all(dot_lane) * scale;
            const float new_m = fmaxf(fm, score);
            const float alpha = (fm == -INFINITY) ? 0.0f : expf(fm - new_m);
            const float p = (score == -INFINITY) ? 0.0f : expf(score - new_m);
            fl = fl * alpha + p;
#pragma unroll
            for (int u = 0; u < 8; ++u) fa[u] = fa[u] * alpha + p * vf[u];
            fm = new_m;
        }
    }

    const float inv_l = (fl > 0.0f) ? (1.0f / fl) : 0.0f;
#pragma unroll
    for (int u = 0; u < 8; ++u) fa[u] *= inv_l;
    *reinterpret_cast<uint4*>(out + q_off) = pack_bf16_8(fa);
}

// 7. Attention output transpose [B, 16, 8, 256] -> [B, 8, 4096] with sigmoid output gate.
// Grid: (B * 8, 16), Block: 256.
extern "C" __global__ void __launch_bounds__(256)
df2q_attn_gate(const bf16* __restrict__ attn_out, const bf16* __restrict__ gate, bf16* __restrict__ o_in) {
    const int row = blockIdx.x;
    const int b = row / BLOCK_S;
    const int s = row % BLOCK_S;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    const float a = bf(attn_out[((static_cast<long long>(b) * NQ + h) * BLOCK_S + s) * HD + d]);
    const long long off = (static_cast<long long>(row) * NQ + h) * HD + d;
    const float g = bf(gate[off]);
    o_in[off] = tobf(a / (1.0f + expf(-g)));
}

// 8. SwiGLU over fused [gate | up] of width `2 * inter`: `out = silu(gate) * up`.
// Grid: (nrows, (inter + 255) / 256), Block: 256.
extern "C" __global__ void __launch_bounds__(256)
df2q_swiglu(const bf16* __restrict__ gu, bf16* __restrict__ out, int inter) {
    const int r = blockIdx.x;
    const int col = blockIdx.y * 256 + threadIdx.x;
    if (col >= inter) return;
    const bf16* row = gu + static_cast<long long>(r) * (2 * inter);
    const float g = bf(row[col]);
    const float u = bf(row[inter + col]);
    const float sg = g / (1.0f + expf(-g));
    out[static_cast<long long>(r) * inter + col] = tobf(sg * u);
}

// 9. HiddenStatesCorrectionQSA local KV split + Gemma k_norm + partial RoPE over all 8 slots.
//    Input `kv`: [B*8, 1024] = [k_in(512) | v_in(512)].
// Grid: (B * 8, 4), Block: 256 (heads 0..1 = K, 2..3 = V).
extern "C" __global__ void __launch_bounds__(256)
df2q_hc_kv_norm_rope(const bf16* __restrict__ kv, const float* __restrict__ k_norm_w,
                     const float* __restrict__ cos32, const float* __restrict__ sin32,
                     bf16* __restrict__ k_loc, bf16* __restrict__ v_loc, float eps) {
    __shared__ float smem[8];
    __shared__ float normed[HD];
    const int row = blockIdx.x;
    const int head = blockIdx.y;
    const int d = threadIdx.x;
    const bf16* src = kv + static_cast<long long>(row) * (2 * NKV * HD);
    if (head >= NKV) {
        const int hk = head - NKV;
        v_loc[(static_cast<long long>(row) * NKV + hk) * HD + d] = src[NKV * HD + hk * HD + d];
        return;
    }
    const float x = bf(src[head * HD + d]);
    const float rinv = rsqrtf(block_sum_256(x * x, smem) / static_cast<float>(HD) + eps);
    const float xn = bf(tobf(x * rinv * k_norm_w[d]));
    normed[d] = xn;
    __syncthreads();
    float rot = xn;
    if (d < 2 * HALF) {
        const int i = d < HALF ? d : d - HALF;
        const int p = d < HALF ? d + HALF : d - HALF;
        const long long ci = static_cast<long long>(row) * HALF + i;
        const float cv = cos32[ci];
        const float sv = sin32[ci];
        const float xpn = normed[p];
        rot = d < HALF ? (xn * cv - xpn * sv) : (xpn * sv + xn * cv);
    }
    k_loc[(static_cast<long long>(row) * NKV + head) * HD + d] = tobf(rot);
}

// 10. HC step `j` (`1..7`) fused add (`e_proj + h_proj_all[:, j-1]`), SwiGLU (`inter=2048`),
//     and Q-norm + partial RoPE (`hc_q1 [B, 16, 1, 256]`).
//     Grid: (B, 16 + 8), Block: 256 (y in 0..15 = Q heads, y in 16..23 = SwiGLU 2048 cols in 256-col tiles).
extern "C" __global__ void __launch_bounds__(256)
df2q_hc_add_swiglu_qnorm_rope(const bf16* __restrict__ e_proj, const bf16* __restrict__ h_proj_all,
                              const float* __restrict__ q_norm_w, const float* __restrict__ cos32,
                              const float* __restrict__ sin32, bf16* __restrict__ hc_swi,
                              bf16* __restrict__ hc_q1, int slot_j, int inter, float eps) {
    __shared__ float smem[8];
    __shared__ float normed[HD];
    const int b = blockIdx.x;
    const int part = blockIdx.y;
    const int tid = threadIdx.x;
    const int total_w = 2 * inter + NQ * HD;  // 8192
    const bf16* ep = e_proj + static_cast<long long>(b) * total_w;
    const bf16* hp = h_proj_all + (static_cast<long long>(b) * BLOCK_S + slot_j) * total_w;

    if (part >= NQ) {
        const int col = (part - NQ) * 256 + tid;
        if (col >= inter) return;
        const float g = bf(ep[col]) + bf(hp[col]);
        const float u = bf(ep[inter + col]) + bf(hp[inter + col]);
        const float sg = g / (1.0f + expf(-g));
        hc_swi[static_cast<long long>(b) * inter + col] = tobf(sg * u);
        return;
    }

    const int head = part;
    const int d = tid;
    const int q_base = 2 * inter + head * HD;
    const float x = bf(ep[q_base + d]) + bf(hp[q_base + d]);
    const float rinv = rsqrtf(block_sum_256(x * x, smem) / static_cast<float>(HD) + eps);
    const float xn = bf(tobf(x * rinv * q_norm_w[d]));
    normed[d] = xn;
    __syncthreads();
    float rot = xn;
    if (d < 2 * HALF) {
        const int i = d < HALF ? d : d - HALF;
        const int p = d < HALF ? d + HALF : d - HALF;
        const long long ci = (static_cast<long long>(b) * BLOCK_S + slot_j) * HALF + i;
        const float cv = cos32[ci];
        const float sv = sin32[ci];
        const float xpn = normed[p];
        rot = d < HALF ? (xn * cv - xpn * sv) : (xpn * sv + xn * cv);
    }
    hc_q1[(static_cast<long long>(b) * NQ + head) * HD + d] = tobf(rot);
}

// 11. HC 3-way residual add: `hc_h[b] = hidden_pre[b, slot_j] + down_out[b] + o_out[b]`.
// Grid: (B), Block: 256.
extern "C" __global__ void __launch_bounds__(256)
df2q_hc_add3(const bf16* __restrict__ hidden_pre, const bf16* __restrict__ down_out,
             const bf16* __restrict__ o_out, bf16* __restrict__ hc_h, int slot_j) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const bf16* hp = hidden_pre + (static_cast<long long>(b) * BLOCK_S + slot_j) * H;
    const bf16* d0 = down_out + static_cast<long long>(b) * H;
    const bf16* d1 = o_out + static_cast<long long>(b) * H;
    bf16* dst = hc_h + static_cast<long long>(b) * H;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int col = i * 256 + tid;
        dst[col] = tobf(bf(hp[col]) + bf(d0[col]) + bf(d1[col]));
    }
}

// 12. Optional D0c confidence head: `conf_out[b] = sigmoid(dot(conf_w, hc_h[b]) + conf_b)`.
// Grid: (B), Block: 256.
extern "C" __global__ void __launch_bounds__(256)
df2q_conf_sigmoid(const bf16* __restrict__ hc_h, const float* __restrict__ conf_w, float conf_b,
                  float* __restrict__ conf_out, int* __restrict__ gate, int first, float threshold) {
    __shared__ float smem[8];
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const bf16* xr = hc_h + static_cast<long long>(b) * H;
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int col = i * 256 + tid;
        acc += bf(xr[col]) * conf_w[col];
    }
    const float logit = block_sum_256(acc, smem) + conf_b;
    if (tid == 0) {
        const float prob = 1.0f / (1.0f + expf(-logit));
        conf_out[b] = prob;
        // Only B=1 uses this plan. A stream dependency separates each
        // write from the grouped matmul, argmax and next confidence update.
        if (gate && b == 0) {
            const bool alive = (first || gate[0]) &&
                               (__float_as_uint(prob) & 0x7fffffffu) < 0x7f800000u &&
                               prob >= threshold;
            gate[0] = alive ? 1 : 0;
            gate[1] = 0;  // matrix
            gate[2] = 0;  // member offset
            gate[3] = 1;  // row count
            gate[4] = 0;  // member
            gate[5] = (first ? 0 : gate[5]) + gate[0];
        }
    }
}

// 13. Greedy argmax over `[B, vocab]` BF16 logits -> `out_ids[B]` u32 (tie-breaks toward lower token ID).
//     128-bit uint4 vectorized (8 BF16 elements per load). Grid: (B), Block: 256.
extern "C" __global__ void __launch_bounds__(256)
df2q_argmax_vocab(const bf16* __restrict__ logits, unsigned int* __restrict__ out_ids, int vocab,
                  const unsigned int* __restrict__ id_map, const int* __restrict__ gate) {
    // All threads agree before reaching any barrier. A clipped slot
    // feeds a valid dummy embedding and never reads stale logits.
    if (gate && !gate[0]) {
        if (threadIdx.x == 0) out_ids[blockIdx.x] = 0u;
        return;
    }
    __shared__ float smem_v[8];
    __shared__ unsigned int smem_i[8];
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const bf16* row = logits + static_cast<long long>(b) * vocab;
    float best_v = -INFINITY;
    unsigned int best_i = 0u;
    const int vec_n = vocab >> 3;
    const uint4* row_v = reinterpret_cast<const uint4*>(row);
    for (int vc = tid; vc < vec_n; vc += 256) {
        const uint4 u = __ldg(row_v + vc);
        const bf16* vp = reinterpret_cast<const bf16*>(&u);
        const unsigned int base = static_cast<unsigned int>(vc << 3);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float v = bf(vp[k]);
            const unsigned int idx = base + static_cast<unsigned int>(k);
            if (v > best_v || (v == best_v && idx < best_i)) {
                best_v = v;
                best_i = idx;
            }
        }
    }
    for (int c = (vec_n << 3) + tid; c < vocab; c += 256) {
        const float v = bf(row[c]);
        if (v > best_v || (v == best_v && static_cast<unsigned int>(c) < best_i)) {
            best_v = v;
            best_i = static_cast<unsigned int>(c);
        }
    }
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
        const unsigned int oi = __shfl_down_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        smem_v[warp] = best_v;
        smem_i[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        best_v = lane < 8 ? smem_v[lane] : -INFINITY;
        best_i = lane < 8 ? smem_i[lane] : 0xffffffffu;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
            const unsigned int oi = __shfl_down_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) out_ids[b] = id_map ? id_map[best_i] : best_i;
    }
}

// 14. Capture QSA top-2051 selected indices from ephemeral `s.qids`/`s.qnk`/`s.qspr` into verify/prefill buffer.
//     Dense rows (`qspr == 0`) materialize `[0 .. end_pos)`; sparse rows copy `[0 .. qnk)` clamped strictly `< end_pos`.
//     Grid: (nrows), Block: 256.
extern "C" __global__ void __launch_bounds__(256)
df2q_capture_qsa_indices(const int* __restrict__ qids, const int* __restrict__ qnk, const int* __restrict__ qspr,
                         int* __restrict__ topk_out, int* __restrict__ counts_out, int src_row0, int nrows,
                         int dst_row0, int first_end_pos, int idw, int max_sel) {
    const int r = blockIdx.x;
    if (r >= nrows) return;
    const int sr = src_row0 + r;
    const int dr = dst_row0 + r;
    const int end_pos = first_end_pos + r;
    const bool sparse = qspr[sr] != 0;
    const int n = sparse ? min(qnk[sr], max_sel) : min(end_pos, max_sel);
    int* dst = topk_out + static_cast<long long>(dr) * max_sel;
    const int* src = qids + static_cast<long long>(sr) * idw;
    for (int i = threadIdx.x; i < max_sel; i += 256) {
        int val = -1;
        if (i < n) {
            if (!sparse) {
                val = i;
            } else {
                const int raw = src[i];
                val = (raw >= 0 && raw < end_pos) ? raw : -1;
            }
        }
        dst[i] = val;
    }
    if (threadIdx.x == 0) counts_out[dr] = n;
}

// 14b. CUDA-graph-safe variant of `df2q_capture_qsa_indices` that reads the tile's starting
//      position from device memory (`*pos_dev`, staged by `window_graph.stageWindow` before
//      every replay) instead of baking a host `first_end_pos` into the captured graph node.
//      Exact match to `df2q_capture_qsa_indices` when `*pos_dev == pos0 + r0` and `sr = src_row0 + r`:
//      `end_pos = (*pos_dev) + sr + 1`.
//      Grid: (nrows), Block: 256.
extern "C" __global__ void __launch_bounds__(256)
df2q_capture_qsa_indices_devpos(const int* __restrict__ qids, const int* __restrict__ qnk, const int* __restrict__ qspr,
                                const int* __restrict__ pos_dev, int* __restrict__ topk_out, int* __restrict__ counts_out,
                                int src_row0, int nrows, int dst_row0, int idw, int max_sel) {
    const int r = blockIdx.x;
    if (r >= nrows) return;
    const int sr = src_row0 + r;
    const int dr = dst_row0 + r;
    const int end_pos = (*pos_dev) + sr + 1;
    const bool sparse = qspr[sr] != 0;
    const int n = sparse ? min(qnk[sr], max_sel) : min(end_pos, max_sel);
    int* dst = topk_out + static_cast<long long>(dr) * max_sel;
    const int* src = qids + static_cast<long long>(sr) * idw;
    for (int i = threadIdx.x; i < max_sel; i += 256) {
        int val = -1;
        if (i < n) {
            if (!sparse) {
                val = i;
            } else {
                const int raw = src[i];
                val = (raw >= 0 && raw < end_pos) ? raw : -1;
            }
        }
        dst[i] = val;
    }
    if (threadIdx.x == 0) counts_out[dr] = n;
}


// 14c. CUDA-graph-safe shared-lanes QSA index capture reading device-staged `lanes_ints` (`li`)
//      uploaded by `cuda_batch_lanes.stageAttn`: `lane = li[4 * lanes_n + r]`, `end_pos = li[lane] + r + 1`.
//      Padded rows (`lane < 0`) are clean no-ops. Grid: (nrows), Block: 256.
extern "C" __global__ void __launch_bounds__(256)
df2q_capture_qsa_indices_lanes(const int* __restrict__ qids, const int* __restrict__ qnk, const int* __restrict__ qspr,
                               const int* __restrict__ li, int* __restrict__ topk_out, int* __restrict__ counts_out,
                               int nrows, int idw, int max_sel, int lanes_n) {
    const int r = blockIdx.x;
    if (r >= nrows) return;
    const int lane = li[4 * lanes_n + r];
    if (lane < 0) return;
    const int end_pos = li[lane] + r + 1;
    const bool sparse = qspr[r] != 0;
    const int n = sparse ? min(qnk[r], max_sel) : min(end_pos, max_sel);
    int* dst = topk_out + static_cast<long long>(r) * max_sel;
    const int* src = qids + static_cast<long long>(r) * idw;
    for (int i = threadIdx.x; i < max_sel; i += 256) {
        int val = -1;
        if (i < n) {
            if (!sparse) {
                val = i;
            } else {
                const int raw = src[i];
                val = (raw >= 0 && raw < end_pos) ? raw : -1;
            }
        }
        dst[i] = val;
    }
    if (threadIdx.x == 0) counts_out[r] = n;
}

// 15. Commit one stream's surviving `source_row = kept - 1` from verify capture into persistent `Dfly2Slot`,
//     strictly filtering/clamping every index `< committed_len` so rejected/future positions can never leak.
//     Grid: (5), Block: 256 (one CTA per upper QSA layer 23/27/31/35/39).
extern "C" __global__ void __launch_bounds__(256)
df2q_commit_qsa_indices(const int* __restrict__ verify_topk, const int* __restrict__ verify_counts,
                        int verify_row_cap, int source_row, int committed_len, int* __restrict__ slot_indices,
                        int* __restrict__ slot_counts, int max_sel) {
    const int li = blockIdx.x;  // 0..4
    const int* src = verify_topk + (static_cast<long long>(li) * verify_row_cap + source_row) * max_sel;
    int* dst = slot_indices + static_cast<long long>(li) * max_sel;
    const int raw_n = min(verify_counts[static_cast<long long>(li) * verify_row_cap + source_row], max_sel);
    for (int i = threadIdx.x; i < max_sel; i += 256) {
        int val = -1;
        if (i < raw_n) {
            const int idx = src[i];
            if (idx >= 0 && idx < committed_len) val = idx;
        }
        dst[i] = val;
    }
    if (threadIdx.x == 0) slot_counts[li] = raw_n;
}

// 15b. Batched multi-stream commit: commits all B streams' surviving hidden row + 5 upper QSA index lists
//      in a single launch via pinned CommitJob array (eliminates B serial D2D memcpys + B serial launches).
//      Grid: (B, 6), Block: 256 (`blockIdx.y` in 0..4 = QSA layer li, `blockIdx.y == 5` = hidden row uint4 copy).
struct CommitJob {
    unsigned long long slot_hidden;
    unsigned long long slot_indices;
    unsigned long long slot_counts;
    int verify_row_cap;
    int source_row;
    int committed_len;
    int _pad;
};

extern "C" __global__ void __launch_bounds__(256)
df2q_commit_rows_batch(const int* __restrict__ verify_topk, const int* __restrict__ verify_counts,
                       const bf16* __restrict__ verify_hidden, const CommitJob* __restrict__ jobs, int max_sel) {
    const int b = blockIdx.x;
    const int part = blockIdx.y;
    const CommitJob job = jobs[b];
    const int tid = threadIdx.x;
    if (part == 5) {
        const uint4* hsrc = reinterpret_cast<const uint4*>(verify_hidden + static_cast<long long>(job.source_row) * H);
        uint4* hdst = reinterpret_cast<uint4*>(job.slot_hidden);
        hdst[tid] = __ldg(hsrc + tid);
        return;
    }
    const int li = part;  // 0..4
    const int* src = verify_topk + (static_cast<long long>(li) * job.verify_row_cap + job.source_row) * max_sel;
    int* dst = reinterpret_cast<int*>(job.slot_indices) + static_cast<long long>(li) * max_sel;
    int* cnt_dst = reinterpret_cast<int*>(job.slot_counts);
    const int raw_n = min(verify_counts[static_cast<long long>(li) * job.verify_row_cap + job.source_row], max_sel);
    for (int i = tid; i < max_sel; i += 256) {
        int val = -1;
        if (i < raw_n) {
            const int idx = src[i];
            if (idx >= 0 && idx < job.committed_len) val = idx;
        }
        dst[i] = val;
    }
    if (tid == 0) cnt_dst[li] = raw_n;
}

// 16. Blackwell conditional-graph confidence head: writes `conf_out[0] = prob` and sets conditional handles.
//     Grid: (1), Block: 256.
extern "C" __global__ void __launch_bounds__(256)
df2q_conf_cond(const bf16* __restrict__ hc_h, const float* __restrict__ conf_w, float conf_b,
               float* __restrict__ conf_out, float threshold,
               unsigned long long lm_handle, unsigned long long next_step_handle, int has_next) {
    __shared__ float smem[8];
    const int tid = threadIdx.x;
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int col = i * 256 + tid;
        acc += bf(hc_h[col]) * conf_w[col];
    }
    const float logit = block_sum_256(acc, smem) + conf_b;
    if (tid == 0) {
        const float prob = 1.0f / (1.0f + expf(-logit));
        conf_out[0] = prob;
        const bool keep = ((__float_as_uint(prob) & 0x7fffffffu) < 0x7f800000u) && (prob >= threshold);
        const unsigned int v = keep ? 1u : 0u;
        cudaGraphSetConditional(static_cast<cudaGraphConditionalHandle>(lm_handle), v);
        if (has_next) cudaGraphSetConditional(static_cast<cudaGraphConditionalHandle>(next_step_handle), v);
    }
}

// 16b. Fused HC 3-way residual add + confidence head + Correlated-Survival Expected-Rate Conditional IF clipping.
//      Reads dynamic `*cum_clip_dev`, `*max_k_dev`, and `*surv_alpha_dev` from device DraftMeta so the c=1
//      conditional graph captures ONCE (cap_k=7) and adapts per round with ZERO recapture thrash & ZERO host sync.
//      Correlated Markov prefix survival (`surv_alpha >= 0`):
//        S_0 = p_0;  for j >= 1: p_cond_j = p_j + surv_alpha * (1 - p_j) * p_{j-1};  S_j = S_{j-1} * p_cond_j.
//      Supports flat threshold (`threshold > 0`), cumulative threshold (`cum_clip > 0`), and expected-rate
//      optimal stopping (`cum_clip < 0`: `rc = -cum_clip; S_j >= rc * exp_prev / (1 + rc * step_idx)`).
//      Grid: (1), Block: 256.
extern "C" __global__ void __launch_bounds__(256)
df2q_hc_add3_conf_cond(const bf16* __restrict__ hidden_pre, const bf16* __restrict__ down_out,
                       const bf16* __restrict__ o_out, bf16* __restrict__ hc_h, int slot_j,
                       const float* __restrict__ conf_w, float conf_b,
                       float* __restrict__ conf_base, int out_stride, int step_idx,
                       float threshold, const float* __restrict__ cum_clip_dev,
                       const unsigned int* __restrict__ max_k_dev,
                       const float* __restrict__ surv_alpha_dev,
                       unsigned long long lm_handle, unsigned long long next_step_handle, int has_next) {
    __shared__ float smem[8];
    const int tid = threadIdx.x;
    const bf16* hp = hidden_pre + static_cast<long long>(slot_j) * H;
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int col = i * 256 + tid;
        const bf16 hv = tobf(bf(hp[col]) + bf(down_out[col]) + bf(o_out[col]));
        hc_h[col] = hv;
        acc += bf(hv) * conf_w[col];
    }
    const float logit = block_sum_256(acc, smem) + conf_b;
    if (tid == 0) {
        const float prob = 1.0f / (1.0f + expf(-logit));
        conf_base[step_idx * out_stride] = prob;
        const float cum_clip = *cum_clip_dev;
        const int max_k = static_cast<int>(*max_k_dev);
        const float alpha = *surv_alpha_dev;
        float cum = prob;
        float exp_prev = 1.0f;
        if (step_idx > 0) {
            float p_prev = conf_base[0];
            float s_acc = p_prev;
            exp_prev += s_acc;
            for (int i = 1; i < step_idx; ++i) {
                const float pi = conf_base[i * out_stride];
                const float p_cond = pi + alpha * (1.0f - pi) * p_prev;
                s_acc *= p_cond;
                exp_prev += s_acc;
                p_prev = pi;
            }
            const float p_cond_cur = prob + alpha * (1.0f - prob) * p_prev;
            cum = s_acc * p_cond_cur;
        }
        bool cum_ok = true;
        if (cum_clip > 0.0f) {
            cum_ok = (cum >= cum_clip);
        } else if (cum_clip < 0.0f) {
            const float rc = -cum_clip;
            const float thresh = rc * exp_prev / (1.0f + rc * static_cast<float>(step_idx));
            cum_ok = (cum >= thresh);
        }
        const bool keep = (step_idx < max_k) &&
                          ((__float_as_uint(prob) & 0x7fffffffu) < 0x7f800000u) &&
                          (prob >= threshold) && cum_ok;
        const unsigned int v = keep ? 1u : 0u;
        const unsigned int next_v = (keep && (step_idx + 1 < max_k)) ? 1u : 0u;
        cudaGraphSetConditional(static_cast<cudaGraphConditionalHandle>(lm_handle), v);
        if (has_next) cudaGraphSetConditional(static_cast<cudaGraphConditionalHandle>(next_step_handle), next_v);
    }
}

// 16c. Fused batched HC 3-way residual add + optional D0c confidence sigmoid (B >= 1).
//      Eliminates 1 launch + 1 hc_h global read per HC step on batched graphs. Grid: (B), Block: 256.
extern "C" __global__ void __launch_bounds__(256)
df2q_hc_add3_conf_sigmoid(const bf16* __restrict__ hidden_pre, const bf16* __restrict__ down_out,
                          const bf16* __restrict__ o_out, bf16* __restrict__ hc_h, int slot_j,
                          const float* __restrict__ conf_w, float conf_b, float* __restrict__ conf_out) {
    __shared__ float smem[8];
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const bf16* hp = hidden_pre + (static_cast<long long>(b) * BLOCK_S + slot_j) * H;
    const bf16* d0 = down_out + static_cast<long long>(b) * H;
    const bf16* d1 = o_out + static_cast<long long>(b) * H;
    bf16* dst = hc_h + static_cast<long long>(b) * H;
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int col = i * 256 + tid;
        const bf16 hv = tobf(bf(hp[col]) + bf(d0[col]) + bf(d1[col]));
        dst[col] = hv;
        acc += bf(hv) * conf_w[col];
    }
    const float logit = block_sum_256(acc, smem) + conf_b;
    if (tid == 0) conf_out[b] = 1.0f / (1.0f + expf(-logit));
}

// 17. 2-bit exact-rescoring draft LM head screen over TensorFold W4A16 `head.bin` (H=2048, group=128).
//     Tiled 2-bit proxy layout: tiles of 32 rows, 32-weight 2-bit groups + FP16 scales (158.9 MB).
//     Rescores top candidates against exact W4A16 `head.bin` weights for ~100% exact top-1 and ZERO tau loss.
namespace scr {

constexpr int kPer = 4;        // candidates per 32-row tile
constexpr int kWarpTop = 6;    // deterministic top-6 per warp x 16 warps = 96 screen candidates (0 atomics)
constexpr int kMaxExtra = 64;  // per-stream exact-rescore high-ID + special tokens
constexpr int kMaxCand = 16 * kWarpTop + kMaxExtra;  // 160 exact rescored rows max
constexpr int kNw4 = H / 64;   // 32 uint4 weight words per row
constexpr int kNB = H / 32;    // 64 groups of 32 weights

struct __align__(16) X81 {
    int8_t qs[32];  // 16-byte aligned for 2x int4 128-bit L1 uniform-broadcast loads
    float d;
    float sum_d;    // d * sum(qs)
    float _pad0;
    float _pad1;
};
static_assert(sizeof(X81) == 48, "X81 must be 48 bytes (16-byte aligned)");

__device__ __forceinline__ int q2_level(float w, float sh) {
    return min(3, max(0, static_cast<int>(floorf(w / sh + 2.0f))));
}

// One thread per (row, 32-weight group g in 0..63): unpacks exact W4A16 `head.bin` weights and packs 2-bit proxy.
extern "C" __global__ void __launch_bounds__(256)
df2q_int4_screen_pack(const uint32_t* __restrict__ w_int4, const uint16_t* __restrict__ s_int4,
                      int n_rows, uint4* __restrict__ wq, uint16_t* __restrict__ sc) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n_rows) * kNB) return;
    const int row = static_cast<int>(idx / kNB);
    const int g = static_cast<int>(idx % kNB);
    const int kg = g >> 2;        // 0..15 (128-input GPTQ group)
    const int b = g & 3;          // 0..3  (32-input sub-group)
    const int nt = row >> 3;      // n / 8 tile
    const int c = row & 7;        // col within tile

    const float sc128 = __half2float(__ushort_as_half(s_int4[(static_cast<long long>(nt) * 16 + kg) * 8 + c]));
    float w[32];
    float amax = 1e-9f;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int lane = c * 4 + t;
        const uint32_t word = w_int4[((static_cast<long long>(nt) * 16 + kg) * 32 + lane) * 4 + b];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int q_even = static_cast<int>((word >> (4 * i)) & 0xFu) - 8;
            const int q_odd = static_cast<int>((word >> (4 * (i + 4))) & 0xFu) - 8;
            const float we = static_cast<float>(q_even) * sc128;
            const float wo = static_cast<float>(q_odd) * sc128;
            w[t * 8 + 2 * i] = we;
            w[t * 8 + 2 * i + 1] = wo;
            amax = fmaxf(amax, fmaxf(fabsf(we), fabsf(wo)));
        }
    }

    float best_s = amax / 1.5f, best_e = INFINITY;
    for (int it = 0; it < 6; ++it) {
        const float s = (amax / 1.5f) * (1.0f - 0.1f * static_cast<float>(it));
        const float sh = __half2float(__float2half(s));
        float e = 0.0f;
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            const float r = (static_cast<float>(q2_level(w[l], sh)) - 1.5f) * sh - w[l];
            e += r * r;
        }
        if (e < best_e) { best_e = e; best_s = s; }
    }
    __half hs = __float2half(best_s);
    const float sh = __half2float(hs);
    float ww = 0.0f, wr = 0.0f;
#pragma unroll
    for (int l = 0; l < 32; ++l) {
        const float r = (static_cast<float>(q2_level(w[l], sh)) - 1.5f) * sh;
        ww += w[l] * w[l];
        wr += w[l] * r;
    }
    if (wr > 0.0f) hs = __float2half(sh * sqrtf(ww / wr));

    const int tile = row >> 5, rlane = row & 31, w4 = g >> 1, hh = g & 1;
    uint32_t words[2] = {0u, 0u};
#pragma unroll
    for (int cc = 0; cc < 2; ++cc)
#pragma unroll
        for (int ii = 0; ii < 4; ++ii)
#pragma unroll
            for (int bb = 0; bb < 4; ++bb)
                words[cc] |= static_cast<uint32_t>(q2_level(w[cc * 16 + 4 * ii + bb], sh)) << (8 * bb + 2 * ii);
    // 256-bit v8.b32 layout:
    //   wq: [tiles][16 pairs][32 rlanes][2 uint4]  (32B aligned per lane, coalesced across 32 lanes)
    //   sc: [tiles][4 warps][32 rlanes][8 uint32]  (32B aligned per lane, coalesced across 32 lanes)
    const int pair = w4 >> 1, sub = w4 & 1;
    uint32_t* wd = reinterpret_cast<uint32_t*>(wq) +
                   (((static_cast<size_t>(tile) * (kNw4 / 2) + pair) * 32 + rlane) * 8) + sub * 4 + 2 * hh;
    wd[0] = words[0];
    wd[1] = words[1];
    const int wp = w4 >> 3, j = w4 & 7;
    sc[(((static_cast<size_t>(tile) * 4 + wp) * 32 + rlane) * 16) + j * 2 + hh] = __half_as_ushort(hs);
}

// Runtime L2-aware 256-bit v8.b32 loads:
//   CACHE_L2 == false (GB10 24 MiB L2, PRO 4500 64 MiB L2 with >=64K rows, PRO 6000 with 248K rows):
//     stream with L1::no_allocate.L2::evict_first.v8.b32 so KV cache is not evicted.
//   CACHE_L2 == true (PRO 6000 128 MiB L2 with <=98K rows, PRO 4500 with <=49K rows):
//     retain in L2 via ld.global.nc.v8.b32 (2.91x faster on HC steps 2..5!).
template <bool CACHE_L2>
__device__ __forceinline__ void ld_global_256_screen(const uint4* ptr, uint4& out0, uint4& out1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
    if constexpr (CACHE_L2) {
        asm volatile(
            "ld.global.nc.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
            : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3), "=r"(r4), "=r"(r5), "=r"(r6), "=r"(r7)
            : "l"(ptr));
    } else {
        asm volatile(
            "ld.global.L1::no_allocate.L2::evict_first.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
            : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3), "=r"(r4), "=r"(r5), "=r"(r6), "=r"(r7)
            : "l"(ptr));
    }
    out0 = make_uint4(r0, r1, r2, r3);
    out1 = make_uint4(r4, r5, r6, r7);
#else
    if constexpr (CACHE_L2) {
        out0 = __ldg(ptr);
        out1 = __ldg(ptr + 1);
    } else {
        out0 = __ldcs(ptr);
        out1 = __ldcs(ptr + 1);
    }
#endif
}

template <bool CACHE_L2>
__device__ __forceinline__ void ld_global_256_screen_u32(const uint32_t* ptr, uint32_t (&out)[8]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    if constexpr (CACHE_L2) {
        asm volatile(
            "ld.global.nc.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
            : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3]),
              "=r"(out[4]), "=r"(out[5]), "=r"(out[6]), "=r"(out[7])
            : "l"(ptr));
    } else {
        asm volatile(
            "ld.global.L1::no_allocate.L2::evict_first.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
            : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3]),
              "=r"(out[4]), "=r"(out[5]), "=r"(out[6]), "=r"(out[7])
            : "l"(ptr));
    }
#else
#pragma unroll
    for (int i = 0; i < 8; ++i) out[i] = CACHE_L2 ? __ldg(ptr + i) : __ldcs(ptr + i);
#endif
}

// Quantize BF16 `hc_h [B, 2048]` into `[B, 64]` X81 blocks (1 block = 32 values). Grid: (B), Block: 256.
extern "C" __global__ void __launch_bounds__(256)
df2q_quantize_q8_1_bf16(const bf16* __restrict__ x, X81* __restrict__ out) {
    const int b = blockIdx.x;
    const bf16* xb = x + static_cast<long long>(b) * H;
    X81* ob = out + static_cast<long long>(b) * kNB;
    const int warp = threadIdx.x >> 5;  // 0..7
    const int lane = threadIdx.x & 31;  // 0..31
    for (int g = warp; g < kNB; g += 8) {
        const float v = bf(xb[g * 32 + lane]);
        float amax = fabsf(v);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        const float d = amax / 127.0f;
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = __float2int_rn(v * inv);
        ob[g].qs[lane] = static_cast<int8_t>(q);
        int qsum = q;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
        if (lane == 0) {
            ob[g].d = d;
            ob[g].sum_d = d * static_cast<float>(qsum);
        }
    }
}

__device__ __forceinline__ float dp4a_w4_one(const uint4 wv, const uint32_t sv, const int* __restrict__ xib,
                                               const float* __restrict__ xddb, const float* __restrict__ xsb, int w4) {
    const int g0 = 2 * w4;
    const int g1 = g0 + 1;
    int P0 = 0, P1 = 0;
    {
        const int4 x0 = *reinterpret_cast<const int4*>(&xib[g0 * 8 + 0]);
        const int4 x1 = *reinterpret_cast<const int4*>(&xib[g0 * 8 + 4]);
        P0 = __dp4a(static_cast<int>(wv.x & 0x03030303u), x0.x, P0);
        P0 = __dp4a(static_cast<int>((wv.x >> 2) & 0x03030303u), x0.y, P0);
        P0 = __dp4a(static_cast<int>((wv.x >> 4) & 0x03030303u), x0.z, P0);
        P0 = __dp4a(static_cast<int>((wv.x >> 6) & 0x03030303u), x0.w, P0);
        P0 = __dp4a(static_cast<int>(wv.y & 0x03030303u), x1.x, P0);
        P0 = __dp4a(static_cast<int>((wv.y >> 2) & 0x03030303u), x1.y, P0);
        P0 = __dp4a(static_cast<int>((wv.y >> 4) & 0x03030303u), x1.z, P0);
        P0 = __dp4a(static_cast<int>((wv.y >> 6) & 0x03030303u), x1.w, P0);
    }
    {
        const int4 x0 = *reinterpret_cast<const int4*>(&xib[g1 * 8 + 0]);
        const int4 x1 = *reinterpret_cast<const int4*>(&xib[g1 * 8 + 4]);
        P1 = __dp4a(static_cast<int>(wv.z & 0x03030303u), x0.x, P1);
        P1 = __dp4a(static_cast<int>((wv.z >> 2) & 0x03030303u), x0.y, P1);
        P1 = __dp4a(static_cast<int>((wv.z >> 4) & 0x03030303u), x0.z, P1);
        P1 = __dp4a(static_cast<int>((wv.z >> 6) & 0x03030303u), x0.w, P1);
        P1 = __dp4a(static_cast<int>(wv.w & 0x03030303u), x1.x, P1);
        P1 = __dp4a(static_cast<int>((wv.w >> 2) & 0x03030303u), x1.y, P1);
        P1 = __dp4a(static_cast<int>((wv.w >> 4) & 0x03030303u), x1.z, P1);
        P1 = __dp4a(static_cast<int>((wv.w >> 6) & 0x03030303u), x1.w, P1);
    }
    const float sg0 = __half2float(__ushort_as_half(static_cast<unsigned short>(sv & 0xffffu)));
    const float sg1 = __half2float(__ushort_as_half(static_cast<unsigned short>(sv >> 16)));
    return sg0 * (xddb[g0] * static_cast<float>(P0) - 1.5f * xsb[g0]) +
           sg1 * (xddb[g1] * static_cast<float>(P1) - 1.5f * xsb[g1]);
}

// Score tiles of 32 rows using 256-bit v8.b32 runtime L2-aware 2-bit dp4a proxy (B=1). Grid: (n_tiles), Block: 128.
template <bool CACHE_L2>
__device__ __forceinline__ void int4_screen_score_b1_body(const uint4* __restrict__ wq, const uint32_t* __restrict__ sc,
                                                          const X81* __restrict__ x, int n_rows, int n_tiles,
                                                          float2* __restrict__ cand) {
    constexpr int NP = kNw4 / 8;  // 4 pairs per warp (= 8 w4s)
    __shared__ __align__(16) int xi[H / 4];
    __shared__ float xs[kNB], xdd[kNB];
    __shared__ float red[4][32];

    const int tile = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    uint4 w[2 * NP];
    uint32_t s[2 * NP];
    const size_t sc_base = (static_cast<size_t>(tile) * 4 + warp) * 32 + lane;
    ld_global_256_screen_u32<CACHE_L2>(sc + sc_base * 8, s);
#pragma unroll
    for (int p = 0; p < NP; ++p) {
        const size_t pair_idx = static_cast<size_t>(tile) * (kNw4 / 2) + warp * NP + p;
        ld_global_256_screen<CACHE_L2>(wq + (pair_idx * 32 + lane) * 2, w[2 * p], w[2 * p + 1]);
    }
    for (int i = tid; i < H / 4; i += 128) xi[i] = reinterpret_cast<const int*>(x[i >> 3].qs)[i & 7];
    if (tid < kNB) {
        xdd[tid] = x[tid].d;
        xs[tid] = x[tid].sum_d;
    }
    __syncthreads();

    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < 2 * NP; ++j) {
        acc += dp4a_w4_one(w[j], s[j], xi, xdd, xs, warp * (2 * NP) + j);
    }
    red[warp][lane] = acc;
    __syncthreads();
    if (warp != 0) return;

    const int row = tile * 32 + lane;
    float v = (row < n_rows) ? (red[0][lane] + red[1][lane] + red[2][lane] + red[3][lane]) : -INFINITY;
    (void)n_tiles;
#pragma unroll
    for (int k = 0; k < kPer; ++k) {
        float bv = v;
        int bi = lane;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) cand[tile * kPer + k] = make_float2(bv, __int_as_float(tile * 32 + bi));
        if (lane == bi) v = -INFINITY;
    }
}

extern "C" __global__ void __launch_bounds__(128)
df2q_int4_screen_score_b1_cs(const uint4* __restrict__ wq, const uint32_t* __restrict__ sc,
                             const X81* __restrict__ x, int n_rows, int n_tiles, float2* __restrict__ cand) {
    int4_screen_score_b1_body<false>(wq, sc, x, n_rows, n_tiles, cand);
}

extern "C" __global__ void __launch_bounds__(128)
df2q_int4_screen_score_b1_l2(const uint4* __restrict__ wq, const uint32_t* __restrict__ sc,
                             const X81* __restrict__ x, int n_rows, int n_tiles, float2* __restrict__ cand) {
    int4_screen_score_b1_body<true>(wq, sc, x, n_rows, n_tiles, cand);
}

// Single-pass batched 256-bit v8.b32 runtime L2-aware 2-bit dp4a proxy (MAX_B=4, 8, or 16; 0 spills, 1 weight pass!).
// Reads 16B-aligned X81 via 128-bit L1 uniform-broadcast __ldg (0 SMEM for xi -> 2/4/8 KiB SMEM total)
// and hoists 2-bit nibble unpacking + FP16 scale decode ONCE per 32-weight group across all MAX_B streams.
// Grid: (n_tiles), Block: 128.
template <int MAX_B, bool CACHE_L2>
__device__ __forceinline__ void int4_screen_score_batch_body(const uint4* __restrict__ wq, const uint32_t* __restrict__ sc,
                                                             const X81* __restrict__ x_batch, int B, int n_rows, int n_tiles,
                                                             float2* __restrict__ cand_batch) {
    constexpr int NP = kNw4 / 8;  // 4 pairs per warp (= 8 w4s = 16 groups)
    __shared__ float red[MAX_B][4][32];

    const int tile = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int nb = (B < MAX_B) ? B : MAX_B;
    const uint32_t* sc_ptr = sc + ((static_cast<size_t>(tile) * 4 + warp) * 32 + lane) * 8;

    float acc[MAX_B];
#pragma unroll
    for (int bi = 0; bi < MAX_B; ++bi) acc[bi] = 0.0f;

    auto do_group = [&](uint32_t wa, uint32_t wb, float sg, int g) {
        const int q0 = static_cast<int>(wa & 0x03030303u);
        const int q1 = static_cast<int>((wa >> 2) & 0x03030303u);
        const int q2 = static_cast<int>((wa >> 4) & 0x03030303u);
        const int q3 = static_cast<int>((wa >> 6) & 0x03030303u);
        const int q4 = static_cast<int>(wb & 0x03030303u);
        const int q5 = static_cast<int>((wb >> 2) & 0x03030303u);
        const int q6 = static_cast<int>((wb >> 4) & 0x03030303u);
        const int q7 = static_cast<int>((wb >> 6) & 0x03030303u);
#pragma unroll
        for (int bi = 0; bi < MAX_B; ++bi) {
            const X81* xg = x_batch + bi * kNB + g;
            const int4 x0 = __ldg(reinterpret_cast<const int4*>(&xg->qs[0]));
            const int4 x1 = __ldg(reinterpret_cast<const int4*>(&xg->qs[16]));
            const float2 ds = __ldg(reinterpret_cast<const float2*>(&xg->d));
            int P = 0;
            P = __dp4a(q0, x0.x, P); P = __dp4a(q1, x0.y, P);
            P = __dp4a(q2, x0.z, P); P = __dp4a(q3, x0.w, P);
            P = __dp4a(q4, x1.x, P); P = __dp4a(q5, x1.y, P);
            P = __dp4a(q6, x1.z, P); P = __dp4a(q7, x1.w, P);
            acc[bi] += sg * (ds.x * static_cast<float>(P) - 1.5f * ds.y);
        }
    };

#pragma unroll 1
    for (int p = 0; p < NP; ++p) {
        const size_t pair_idx = static_cast<size_t>(tile) * (kNw4 / 2) + warp * NP + p;
        uint4 w0, w1;
        ld_global_256_screen<CACHE_L2>(wq + (pair_idx * 32 + lane) * 2, w0, w1);
        const uint2 ss = __ldg(reinterpret_cast<const uint2*>(sc_ptr + 2 * p));
        const int g0 = (warp * (2 * NP) + 2 * p) * 2;
        if constexpr (MAX_B <= 8) {
            const float s0 = __half2float(__ushort_as_half(static_cast<unsigned short>(ss.x & 0xffffu)));
            const float s1 = __half2float(__ushort_as_half(static_cast<unsigned short>(ss.x >> 16)));
            const float s2 = __half2float(__ushort_as_half(static_cast<unsigned short>(ss.y & 0xffffu)));
            const float s3 = __half2float(__ushort_as_half(static_cast<unsigned short>(ss.y >> 16)));
            do_group(w0.x, w0.y, s0, g0 + 0);
            do_group(w0.z, w0.w, s1, g0 + 1);
            do_group(w1.x, w1.y, s2, g0 + 2);
            do_group(w1.z, w1.w, s3, g0 + 3);
        } else {
            const uint32_t ws_a[4] = {w0.x, w0.z, w1.x, w1.z};
            const uint32_t ws_b[4] = {w0.y, w0.w, w1.y, w1.w};
            const unsigned short sh[4] = {
                static_cast<unsigned short>(ss.x & 0xffffu), static_cast<unsigned short>(ss.x >> 16),
                static_cast<unsigned short>(ss.y & 0xffffu), static_cast<unsigned short>(ss.y >> 16),
            };
#pragma unroll 1
            for (int sub = 0; sub < 4; ++sub) {
                do_group(ws_a[sub], ws_b[sub], __half2float(__ushort_as_half(sh[sub])), g0 + sub);
            }
        }
    }

#pragma unroll
    for (int bi = 0; bi < MAX_B; ++bi) {
        if (bi < nb) red[bi][warp][lane] = acc[bi];
    }
    __syncthreads();

    const int row = tile * 32 + lane;
    for (int b = warp; b < nb; b += 4) {
        float v = (row < n_rows) ? (red[b][0][lane] + red[b][1][lane] + red[b][2][lane] + red[b][3][lane]) : -INFINITY;
        float2* cand = cand_batch + static_cast<size_t>(b) * n_tiles * kPer;
#pragma unroll
        for (int k = 0; k < kPer; ++k) {
            float bv = v;
            int bi = lane;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) cand[tile * kPer + k] = make_float2(bv, __int_as_float(tile * 32 + bi));
            if (lane == bi) v = -INFINITY;
        }
    }
}

// Single-pass 256-thread 2-tile-per-CTA union-SMEM streaming 2-bit dp4a proxy (MAX_B=4 or 8; 57 regs, 66.7% occ, 0 spills).
// Amortizes compact SMEM X81 staging (10/20 KiB) across 2 consecutive 32-row tiles, streams 1 weight pair at a time
// (256-bit v8.b32), hoists 2-bit nibble unpacking + FP16 scale decode ONCE across MAX_B, and pre-scales -1.5*sum_d.
// Grid: ((n_tiles + 1) / 2), Block: 256.
template <int MAX_B, bool CACHE_L2>
__device__ __forceinline__ void int4_screen_score_batch_2tile_body(
    const uint4* __restrict__ wq, const uint32_t* __restrict__ sc,
    const X81* __restrict__ x_batch, int B, int n_rows, int n_tiles,
    float2* __restrict__ cand_batch) {
    constexpr int NP = kNw4 / 8;  // 4 pairs per warp (= 8 w4s = 16 groups)
    constexpr int TILES_PER_CTA = 2;
    constexpr int NT = 128 * TILES_PER_CTA;
    union Smem {
        struct {
            __align__(16) int xi[MAX_B][H / 4];
            float2 xds[MAX_B][kNB];
        } x;
        float red[TILES_PER_CTA][MAX_B][4][32];
    };
    __shared__ Smem sm;

    const int tid = threadIdx.x;
    const int sub_tile = tid >> 7;
    const int local_tid = tid & 127;
    const int warp = local_tid >> 5;
    const int lane = local_tid & 31;
    const int tile = blockIdx.x * TILES_PER_CTA + sub_tile;
    const int nb = (B < MAX_B) ? B : MAX_B;

    uint32_t s[8];
    if (tile < n_tiles) {
        const size_t sc_base = (static_cast<size_t>(tile) * 4 + warp) * 32 + lane;
        ld_global_256_screen_u32<CACHE_L2>(sc + sc_base * 8, s);
    }

    const int total_i4 = nb * kNB * 2;
    for (int idx = tid; idx < total_i4; idx += NT) {
        const int half = idx & 1;
        const int bg = idx >> 1;
        const int b = bg / kNB;
        const int g = bg % kNB;
        const int4 v = __ldg(reinterpret_cast<const int4*>(&x_batch[bg].qs[half * 16]));
        *reinterpret_cast<int4*>(&sm.x.xi[b][g * 8 + half * 4]) = v;
    }
    const int total_g = nb * kNB;
    for (int idx = tid; idx < total_g; idx += NT) {
        const int b = idx / kNB;
        const int g = idx % kNB;
        const float2 ds = __ldg(reinterpret_cast<const float2*>(&x_batch[idx].d));
        sm.x.xds[b][g] = make_float2(ds.x, -1.5f * ds.y);
    }
    __syncthreads();

    float acc[MAX_B];
#pragma unroll
    for (int bi = 0; bi < MAX_B; ++bi) acc[bi] = 0.0f;

    if (tile < n_tiles) {
        auto do_group = [&](uint32_t wa, uint32_t wb, float sg, int g) {
            const int q0 = static_cast<int>(wa & 0x03030303u);
            const int q1 = static_cast<int>((wa >> 2) & 0x03030303u);
            const int q2 = static_cast<int>((wa >> 4) & 0x03030303u);
            const int q3 = static_cast<int>((wa >> 6) & 0x03030303u);
            const int q4 = static_cast<int>(wb & 0x03030303u);
            const int q5 = static_cast<int>((wb >> 2) & 0x03030303u);
            const int q6 = static_cast<int>((wb >> 4) & 0x03030303u);
            const int q7 = static_cast<int>((wb >> 6) & 0x03030303u);
#pragma unroll
            for (int bi = 0; bi < MAX_B; ++bi) {
                if (bi < nb) {
                    const int4 x0 = *reinterpret_cast<const int4*>(&sm.x.xi[bi][g * 8 + 0]);
                    const int4 x1 = *reinterpret_cast<const int4*>(&sm.x.xi[bi][g * 8 + 4]);
                    const float2 ds = sm.x.xds[bi][g];
                    int P = 0;
                    P = __dp4a(q0, x0.x, P); P = __dp4a(q1, x0.y, P);
                    P = __dp4a(q2, x0.z, P); P = __dp4a(q3, x0.w, P);
                    P = __dp4a(q4, x1.x, P); P = __dp4a(q5, x1.y, P);
                    P = __dp4a(q6, x1.z, P); P = __dp4a(q7, x1.w, P);
                    acc[bi] = fmaf(sg, fmaf(ds.x, static_cast<float>(P), ds.y), acc[bi]);
                }
            }
        };

#pragma unroll
        for (int p = 0; p < NP; ++p) {
            const size_t pair_idx = static_cast<size_t>(tile) * (kNw4 / 2) + warp * NP + p;
            uint4 w0, w1;
            ld_global_256_screen<CACHE_L2>(wq + (pair_idx * 32 + lane) * 2, w0, w1);
            const int g0 = (warp * (2 * NP) + 2 * p) * 2;
            const uint32_t sa = s[2 * p], sb = s[2 * p + 1];
            do_group(w0.x, w0.y, __half2float(__ushort_as_half(static_cast<unsigned short>(sa & 0xffffu))), g0 + 0);
            do_group(w0.z, w0.w, __half2float(__ushort_as_half(static_cast<unsigned short>(sa >> 16))), g0 + 1);
            do_group(w1.x, w1.y, __half2float(__ushort_as_half(static_cast<unsigned short>(sb & 0xffffu))), g0 + 2);
            do_group(w1.z, w1.w, __half2float(__ushort_as_half(static_cast<unsigned short>(sb >> 16))), g0 + 3);
        }
    }

    __syncthreads();
    if (tile < n_tiles) {
#pragma unroll
        for (int bi = 0; bi < MAX_B; ++bi) {
            if (bi < nb) sm.red[sub_tile][bi][warp][lane] = acc[bi];
        }
    }
    __syncthreads();

    if (tile < n_tiles) {
        const int row = tile * 32 + lane;
        for (int b = warp; b < nb; b += 4) {
            float v = (row < n_rows) ? (sm.red[sub_tile][b][0][lane] + sm.red[sub_tile][b][1][lane] + sm.red[sub_tile][b][2][lane] + sm.red[sub_tile][b][3][lane]) : -INFINITY;
            float2* cand = cand_batch + static_cast<size_t>(b) * n_tiles * kPer;
#pragma unroll
            for (int k = 0; k < kPer; ++k) {
                float bv = v;
                int bi = lane;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                    const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (lane == 0) cand[tile * kPer + k] = make_float2(bv, __int_as_float(tile * 32 + bi));
                if (lane == bi) v = -INFINITY;
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 4)
df2q_int4_screen_score_b4_cs(const uint4* __restrict__ wq, const uint32_t* __restrict__ sc,
                             const X81* __restrict__ x_batch, int B, int n_rows, int n_tiles,
                             float2* __restrict__ cand_batch) {
    int4_screen_score_batch_2tile_body<4, false>(wq, sc, x_batch, B, n_rows, n_tiles, cand_batch);
}

extern "C" __global__ void __launch_bounds__(256, 4)
df2q_int4_screen_score_b4_l2(const uint4* __restrict__ wq, const uint32_t* __restrict__ sc,
                             const X81* __restrict__ x_batch, int B, int n_rows, int n_tiles,
                             float2* __restrict__ cand_batch) {
    int4_screen_score_batch_2tile_body<4, true>(wq, sc, x_batch, B, n_rows, n_tiles, cand_batch);
}

extern "C" __global__ void __launch_bounds__(256, 4)
df2q_int4_screen_score_b8_cs(const uint4* __restrict__ wq, const uint32_t* __restrict__ sc,
                             const X81* __restrict__ x_batch, int B, int n_rows, int n_tiles,
                             float2* __restrict__ cand_batch) {
    int4_screen_score_batch_2tile_body<8, false>(wq, sc, x_batch, B, n_rows, n_tiles, cand_batch);
}

extern "C" __global__ void __launch_bounds__(256, 4)
df2q_int4_screen_score_b8_l2(const uint4* __restrict__ wq, const uint32_t* __restrict__ sc,
                             const X81* __restrict__ x_batch, int B, int n_rows, int n_tiles,
                             float2* __restrict__ cand_batch) {
    int4_screen_score_batch_2tile_body<8, true>(wq, sc, x_batch, B, n_rows, n_tiles, cand_batch);
}

extern "C" __global__ void __launch_bounds__(128, 3)
df2q_int4_screen_score_b16_cs(const uint4* __restrict__ wq, const uint32_t* __restrict__ sc,
                              const X81* __restrict__ x_batch, int B, int n_rows, int n_tiles,
                              float2* __restrict__ cand_batch) {
    int4_screen_score_batch_body<16, false>(wq, sc, x_batch, B, n_rows, n_tiles, cand_batch);
}

extern "C" __global__ void __launch_bounds__(128, 3)
df2q_int4_screen_score_b16_l2(const uint4* __restrict__ wq, const uint32_t* __restrict__ sc,
                              const X81* __restrict__ x_batch, int B, int n_rows, int n_tiles,
                              float2* __restrict__ cand_batch) {
    int4_screen_score_batch_body<16, true>(wq, sc, x_batch, B, n_rows, n_tiles, cand_batch);
}

// Per-stream CTA exact W4A16 rescore of deterministic scale-invariant top-96 2-bit screen candidates
// PLUS up to 64 per-stream high-ID / special tokens (`extra_rows`), outputting exact argmax token ID[b].
// Zero atomics, 100% deterministic, zero kDelta overflow cliffs, 0 spills.
// Grid: (B), Block: 512 (16 warps).
extern "C" __global__ void __launch_bounds__(512)
df2q_int4_screen_final(const uint32_t* __restrict__ w_int4, const uint16_t* __restrict__ s_int4,
                       const bf16* __restrict__ hc_h, int n_tiles, const float2* __restrict__ cand,
                       const unsigned int* __restrict__ extra_rows, const unsigned int* __restrict__ extra_cnt,
                       unsigned int* __restrict__ out_id) {
    __shared__ float x_f[H];
    __shared__ int list[kMaxCand];
    __shared__ float ex[kMaxCand];

    const int b = blockIdx.x;
    const bf16* xb = hc_h + static_cast<long long>(b) * H;
    const float2* cb = cand + static_cast<size_t>(b) * n_tiles * kPer;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    for (int i = tid; i < H; i += 512) x_f[i] = bf(xb[i]);

    // 1. Scale-invariant deterministic Top-3 per thread across strided slice of `n_cand` (0 atomics).
    const int n_cand = n_tiles * kPer;
    float v0 = -INFINITY, v1 = -INFINITY, v2 = -INFINITY;
    int r0 = -1, r1 = -1, r2 = -1;
    for (int i = tid; i < n_cand; i += 512) {
        const float2 cv = cb[i];
        const float sv = cv.x;
        const int sr = __float_as_int(cv.y);
        if (sv > v0 || (sv == v0 && sr < r0)) {
            v2 = v1; r2 = r1;
            v1 = v0; r1 = r0;
            v0 = sv; r0 = sr;
        } else if (sv > v1 || (sv == v1 && sr < r1)) {
            v2 = v1; r2 = r1;
            v1 = sv; r1 = sr;
        } else if (sv > v2 || (sv == v2 && sr < r2)) {
            v2 = sv; r2 = sr;
        }
    }

    // 2. Deterministic Top-6 per warp (16 warps * 6 = 96 screen candidates) with tie-break toward lower row id.
#pragma unroll
    for (int k = 0; k < kWarpTop; ++k) {
        float bv = v0;
        int br = r0;
        int bl = lane;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int orow = __shfl_xor_sync(0xffffffffu, br, o);
            const int ol = __shfl_xor_sync(0xffffffffu, bl, o);
            if (ov > bv || (ov == bv && orow < br)) {
                bv = ov; br = orow; bl = ol;
            }
        }
        if (lane == 0) list[warp * kWarpTop + k] = br;
        if (lane == bl) {
            v0 = v1; r0 = r1;
            v1 = v2; r1 = r2;
            v2 = -INFINITY; r2 = -1;
        }
    }

    // 2b. Append per-stream extra high-ID / special tokens (`extra_rows[b][0..n_extra)`).
    const int raw_extra = (extra_rows && extra_cnt) ? static_cast<int>(extra_cnt[b]) : 0;
    const int n_extra = (raw_extra < 0) ? 0 : ((raw_extra > kMaxExtra) ? kMaxExtra : raw_extra);
    if (tid < n_extra) {
        list[16 * kWarpTop + tid] = static_cast<int>(extra_rows[static_cast<size_t>(b) * kMaxExtra + tid]);
    }
    __syncthreads();
    const int n = 16 * kWarpTop + n_extra;

    // 3. Exact W4A16 dot product per candidate row (1 warp per row; each lane handles 2 GPTQ groups of 32 inputs).
    const int t = lane & 3;         // 0..3 (8-input sub-chunk within 32-input block)
    const int kg0 = lane >> 2;      // 0..7
    for (int idx = warp; idx < n; idx += 16) {
        const int row = list[idx];
        if (row < 0) {
            if (lane == 0) ex[idx] = -INFINITY;
            continue;
        }
        const int nt = row >> 3;
        const int c = row & 7;
        const int wlane = c * 4 + t;
        float sum = 0.0f;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int kg = kg0 + half * 8;
            const float sc128 = __half2float(__ushort_as_half(s_int4[(static_cast<long long>(nt) * 16 + kg) * 8 + c]));
            const uint4 words = *reinterpret_cast<const uint4*>(
                w_int4 + ((static_cast<long long>(nt) * 16 + kg) * 32 + wlane) * 4);
            const uint32_t ww[4] = {words.x, words.y, words.z, words.w};
            float gsum = 0.0f;
#pragma unroll
            for (int bb = 0; bb < 4; ++bb) {
                const uint32_t word = ww[bb];
                const int kb = kg * 128 + bb * 32 + t * 8;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float we = static_cast<float>(static_cast<int>((word >> (4 * i)) & 0xFu) - 8);
                    const float wo = static_cast<float>(static_cast<int>((word >> (4 * (i + 4))) & 0xFu) - 8);
                    gsum += we * x_f[kb + 2 * i] + wo * x_f[kb + 2 * i + 1];
                }
            }
            sum += gsum * sc128;
        }
        sum = warp_sum_all(sum);
        if (lane == 0) ex[idx] = sum;
    }
    __syncthreads();

    // 4. Deterministic exact argmax over the `n` rescored rows (lowest row id wins ties).
    if (warp == 0) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
        for (int i = lane; i < n; i += 32) {
            const float v = ex[i];
            const int r = list[i];
            if (r >= 0 && (v > bv || (v == bv && r < bi))) { bv = v; bi = r; }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) out_id[b] = (bi == 0x7fffffff) ? 0u : static_cast<unsigned int>(bi);
    }
}

}  // namespace scr

}  // namespace fn_dfly2
