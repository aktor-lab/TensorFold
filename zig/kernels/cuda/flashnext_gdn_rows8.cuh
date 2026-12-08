// fn_gdn_rows' and fn_gdn_rows_late's chain on 8 threads a state row: warp_sum's tree as gdn_tpr::tree<8>, same bits.
namespace gdn_r8 {
using namespace fn_gdn;
constexpr int T = 8, L = 32 / T;  // threads a state row; the warp_sum lanes l T + t a thread holds, 4 columns each
// A lane's partial over its 4 columns is warp_sum's (((0 + p0) + p1) + p2) + p3 without the first add: it differs
struct Step {
    float4 k[L];
    float v, g, b;
};
// Streaming 16-byte load/store for DeltaNet states: multi-lane state traffic (48 MiB/layer at 16u) exceeds L2, so
__device__ __forceinline__ float4 ldcs_f4(const float* p) {
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ void stcs_f4(float* p, float4 v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
}

// state_in to state_out through `rows` (LATE: after the log's pending ones; a null state_out stores no end state
template <int NK, int NV, bool LATE, GdnStateFmt FMT = GdnStateFmt::Fp32>
__device__ __forceinline__ void chain(const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ v,
                                      const float* __restrict__ gb, const unsigned* __restrict__ ctl, int log_rows,
                                      int store_above, const float* state_in, float* stash, float* state_out, int rows,
                                      float* __restrict__ ys_out) {
    const int hv = blockIdx.x, hk = hv / (NV / NK), row = blockIdx.y * 16 + threadIdx.x / T, t = threadIdx.x % T;
    const size_t sb = (size_t)hv * DV * DK + (size_t)row * DK;
    float s[L][4];
    // 16 bytes a state access when both states allow it (the engine's are 256-byte aligned), else 4
    const bool a16 = ((reinterpret_cast<uintptr_t>(state_in) | reinterpret_cast<uintptr_t>(state_out)) & 15) == 0;
    if constexpr (FMT == GdnStateFmt::Fp16Scaled) {
        gdn_fp16s::load_row<NV, DV, DK, T, true>(state_in, hv * DV + row, t, s);
    } else if constexpr (FMT == GdnStateFmt::Fp8Scaled) {
        gdn_fp8s::load_row<NV, DV, DK, T, true>(state_in, hv * DV + row, t, s);
    } else {
#pragma unroll
        for (int l = 0; l < L; ++l) {
            if (a16) {
                const float4 a = ldcs_f4(state_in + sb + (l * T + t) * 4);
                s[l][0] = a.x; s[l][1] = a.y; s[l][2] = a.z; s[l][3] = a.w;
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) s[l][i] = state_in[sb + (l * T + t) * 4 + i];
            }
        }
    }
    unsigned np = 0, at = 0;  // LATE: the pending rows and the log row of step 0, (first + p) % log_rows a step on
    if (LATE) {
        np = *ctl >> 16;
        at = (*ctl & 0xffffu) % (unsigned)log_rows;
    }
    const unsigned total = np + (unsigned)rows;
    Step cur;
    auto load = [&](unsigned a) {
#pragma unroll
        for (int l = 0; l < L; ++l) cur.k[l] = *reinterpret_cast<const float4*>(kn + ((size_t)a * NK + hk) * DK + (l * T + t) * 4);
        cur.v = v[(size_t)a * NV * DV + hv * DV + row];
        cur.g = gb[((size_t)a * NV + hv) * 2];
        cur.b = gb[((size_t)a * NV + hv) * 2 + 1];
    };
    if (total > 0) load(at);
    if constexpr (LATE) {  // the pending rows in a loop of their own, state only (no readout)
        // a step's decay and kv sum (x the row's partials), then its delta
        auto decay = [&]() {
            float x[L];
#pragma unroll
            for (int l = 0; l < L; ++l) {
                const float kk[4] = {cur.k[l].x, cur.k[l].y, cur.k[l].z, cur.k[l].w};
                float kv;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    s[l][i] = s[l][i] * cur.g;
                    const float p = s[l][i] * kk[i];
                    kv = i == 0 ? p : kv + p;
                }
                x[l] = kv;
            }
            return (cur.v - (gdn_tpr::tree<T>(x) + 0.0f)) * cur.b;
        };
        auto next = [&](unsigned p) {
            at = at + 1 == (unsigned)log_rows ? 0u : at + 1;
            if (p + 1 < total) load(at);
        };
        // the pending rows, state only
        for (unsigned p = 0; p < np; ++p) {
            const float delta = decay();
#pragma unroll
            for (int l = 0; l < L; ++l) {
                const float kk[4] = {cur.k[l].x, cur.k[l].y, cur.k[l].z, cur.k[l].w};
#pragma unroll
                for (int i = 0; i < 4; ++i) s[l][i] = s[l][i] + kk[i] * delta;
            }
            next(p);
        }
        if (np < total && (int)np > store_above) {
            if constexpr (FMT == GdnStateFmt::Fp16Scaled) {
                gdn_fp16s::store_row<NV, DV, DK, T, true>(stash, hv * DV + row, t, true, s);
            } else if constexpr (FMT == GdnStateFmt::Fp8Scaled) {
                gdn_fp8s::store_row<NV, DV, DK, T, true>(stash, hv * DV + row, t, true, s);
            } else {
#pragma unroll
                for (int l = 0; l < L; ++l)
#pragma unroll
                    for (int i = 0; i < 4; ++i) stash[sb + (l * T + t) * 4 + i] = s[l][i];
            }
        }
        for (unsigned p = np; p < total; ++p) {
            const int r = (int)(p - np);
            float4 q4[L];
#pragma unroll
            for (int l = 0; l < L; ++l) q4[l] = *reinterpret_cast<const float4*>(qn + ((size_t)r * NK + hk) * DK + (l * T + t) * 4);
            const float delta = decay();
            float x[L];
#pragma unroll
            for (int l = 0; l < L; ++l) {
                const float kk[4] = {cur.k[l].x, cur.k[l].y, cur.k[l].z, cur.k[l].w};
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
            const float o = bf(gdn_tpr::tree<T>(x) + 0.0f);
            if (t == 0) ys_out[((size_t)r * NV + hv) * DV + row] = o;
            next(p);
        }
    } else {
        for (unsigned p = 0; p < total; ++p) {
            if (LATE && p == np && (int)np > store_above) {
#pragma unroll
                for (int l = 0; l < L; ++l)
#pragma unroll
                    for (int i = 0; i < 4; ++i) stash[sb + (l * T + t) * 4 + i] = s[l][i];
            }
            const bool out = !LATE || p >= np;
            const int r = (int)(p - np);
            float4 q4[L] = {};
            if (out) {
#pragma unroll
                for (int l = 0; l < L; ++l) q4[l] = *reinterpret_cast<const float4*>(qn + ((size_t)r * NK + hk) * DK + (l * T + t) * 4);
            }
            float x[L];
#pragma unroll
            for (int l = 0; l < L; ++l) {
                const float kk[4] = {cur.k[l].x, cur.k[l].y, cur.k[l].z, cur.k[l].w};
                float kv;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    s[l][i] = s[l][i] * cur.g;
                    const float p = s[l][i] * kk[i];
                    kv = i == 0 ? p : kv + p;
                }
                x[l] = kv;
            }
            const float delta = (cur.v - (gdn_tpr::tree<T>(x) + 0.0f)) * cur.b;
#pragma unroll
            for (int l = 0; l < L; ++l) {
                const float kk[4] = {cur.k[l].x, cur.k[l].y, cur.k[l].z, cur.k[l].w};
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
            if (out) {
                const float o = bf(gdn_tpr::tree<T>(x) + 0.0f);
                if (t == 0) ys_out[((size_t)r * NV + hv) * DV + row] = o;
            }
            at = LATE ? (at + 1 == (unsigned)log_rows ? 0u : at + 1) : at + 1;
            if (p + 1 < total) load(at);
        }
    }
    if constexpr (LATE) {
        if (state_out == nullptr) return;
    }
    if constexpr (FMT == GdnStateFmt::Fp16Scaled) {
        gdn_fp16s::store_row<NV, DV, DK, T, true>(state_out, hv * DV + row, t, true, s);
    } else if constexpr (FMT == GdnStateFmt::Fp8Scaled) {
        gdn_fp8s::store_row<NV, DV, DK, T, true>(state_out, hv * DV + row, t, true, s);
    } else {
#pragma unroll
        for (int l = 0; l < L; ++l) {
            if (a16) stcs_f4(state_out + sb + (l * T + t) * 4, make_float4(s[l][0], s[l][1], s[l][2], s[l][3]));
            else {
#pragma unroll
                for (int i = 0; i < 4; ++i) state_out[sb + (l * T + t) * 4 + i] = s[l][i];
            }
        }
    }
}
}  // namespace gdn_r8
