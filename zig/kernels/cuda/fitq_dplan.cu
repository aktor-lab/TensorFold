// Phase 2 sm_120 FITQ expert offload: device-side LRU planner (fn_fitq_dplan) and zero-copy mapped-host
// miss copier (fn_fitq_dcopy). Both kernels are 100% CUDA-graph capturable with zero host sync on hits
// and misses, updating moe.W[e] in-place so decode and DFlash2 verify graphs stay intact.
#include <stdint.h>

#define FITQ_DPLAN_MAX_EXPERTS 512
#define FITQ_DPLAN_MAX_MISSES  128

struct __align__(8) FitqDplanLayout {
    uint32_t gu_w_off;
    uint32_t gu_srow_off;
    uint32_t gu_osign_off;
    uint32_t gu_osign_len;
    uint32_t dn_w_off;
    uint32_t dn_srow_off;
    uint32_t dn_osign_off;
    uint32_t dn_osign_len;
    uint32_t copy_bytes;
    uint32_t pad;
};

struct __align__(4) FitqDplanMiss {
    uint16_t expert;
    uint16_t slot;
};

struct __align__(8) FitqDplanState {
    uint32_t count;
    uint32_t cache_slots;
    uint32_t active_lines;
    uint32_t pinned_slots;
    uint32_t scratch_slots;
    uint32_t admit_uses;
    uint32_t miss_count;
    uint32_t pad0;
    uint64_t tick;
    uint64_t calls;
    uint64_t hits;
    uint64_t misses_total;
    uint64_t scratch_misses;
    uint64_t evictions;
    uint64_t dma_bytes;
    int32_t  slot_of[FITQ_DPLAN_MAX_EXPERTS];
    int32_t  expert_in_slot[FITQ_DPLAN_MAX_EXPERTS];
    uint64_t lru_stamp[FITQ_DPLAN_MAX_EXPERTS];
    uint32_t hit_count[FITQ_DPLAN_MAX_EXPERTS];
    FitqDplanMiss misses[FITQ_DPLAN_MAX_MISSES];
};

// Matches fitq_moe.cu's MoeW (40 bytes).
struct __align__(8) FitqMoeW {
    uint64_t w;
    uint64_t srow;
    uint64_t osign;
    float g;
    float c;
    int32_t bo;
    int32_t pad;
};

// 1 CTA, 1 warp (32 threads): deduplicates routed expert picks, updates device-side LRU / warm-pin /
// non-evicting fetch_scratch state, updates gu_W[e] and dn_W[e] in-place, and populates misses[].
extern "C" __global__ void __launch_bounds__(32, 1) fn_fitq_dplan(
    FitqDplanState* __restrict__ st,
    const FitqDplanLayout* __restrict__ layouts,
    FitqMoeW* __restrict__ gu_W,
    FitqMoeW* __restrict__ dn_W,
    uint64_t cache_base,
    const int32_t* __restrict__ picks,
    int32_t pairs,
    int32_t count,
    uint64_t line_bytes
) {
    const uint32_t lane = threadIdx.x;
    __shared__ uint32_t s_seen[FITQ_DPLAN_MAX_EXPERTS / 32];
    __shared__ uint16_t s_needed[FITQ_DPLAN_MAX_EXPERTS];
    __shared__ uint32_t s_num_needed;

    if (lane < (FITQ_DPLAN_MAX_EXPERTS / 32)) {
        s_seen[lane] = 0u;
    }
    if (lane == 0) {
        s_num_needed = 0u;
    }
    __syncwarp();

    for (int32_t i = (int32_t)lane; i < pairs; i += 32) {
        const int32_t e = picks[i];
        if (e >= 0 && e < count) {
            atomicOr(&s_seen[(uint32_t)e >> 5], 1u << ((uint32_t)e & 31u));
        }
    }
    __syncwarp();

    if (lane == 0) {
        uint32_t n = 0u;
        const uint32_t nwords = ((uint32_t)count + 31u) >> 5;
        for (uint32_t w = 0; w < nwords; ++w) {
            uint32_t mask = s_seen[w];
            while (mask != 0u) {
                const uint32_t bit = (uint32_t)(__ffs((int)mask) - 1);
                s_needed[n++] = (uint16_t)((w << 5) | bit);
                mask &= (mask - 1u);
            }
        }
        s_num_needed = n;
        st->calls += 1ULL;
    }
    __syncwarp();

    const uint32_t num_needed = s_num_needed;
    const uint32_t cache_slots = st->cache_slots;
    const uint32_t active_lines = (st->active_lines < cache_slots) ? st->active_lines : cache_slots;
    const uint32_t pinned_slots = (st->pinned_slots < active_lines) ? st->pinned_slots : active_lines;
    const uint32_t scratch_slots = st->scratch_slots;
    const uint32_t admit_uses = st->admit_uses;

    uint32_t miss_n = 0u;
    uint32_t scratch_used = 0u;

    for (uint32_t idx = 0; idx < num_needed; ++idx) {
        const uint32_t e = (uint32_t)s_needed[idx];
        int32_t cur = 0;
        uint32_t cold_flag = 0u;

        if (lane == 0) {
            uint32_t hc = st->hit_count[e];
            if (hc < 0xffffffffu) hc += 1u;
            st->hit_count[e] = hc;
            cur = st->slot_of[e];
            if (cur >= 0) {
                st->hits += 1ULL;
                const uint64_t t = st->tick + 1ULL;
                st->tick = t;
                st->lru_stamp[cur] = t;
            } else {
                st->misses_total += 1ULL;
                cold_flag = (hc < admit_uses && scratch_used < scratch_slots) ? 1u : 0u;
            }
        }
        cur = __shfl_sync(0xffffffffu, cur, 0);
        if (cur >= 0) continue;

        cold_flag = __shfl_sync(0xffffffffu, cold_flag, 0);
        uint32_t assigned_slot = 0u;

        if (cold_flag != 0u) {
            if (lane == 0) {
                assigned_slot = cache_slots + scratch_used;
                scratch_used += 1u;
                st->scratch_misses += 1ULL;
            }
        } else {
            // Warp-parallel LRU victim search across [pinned_slots, active_lines).
            uint64_t best_stamp = 0xffffffffffffffffULL;
            int32_t best_slot = -1;
            for (uint32_t s = pinned_slots + lane; s < active_lines; s += 32u) {
                const int32_t occ = st->expert_in_slot[s];
                if (occ >= 0) {
                    if ((s_seen[(uint32_t)occ >> 5] >> ((uint32_t)occ & 31u)) & 1u) {
                        continue;
                    }
                    const uint64_t stamp = st->lru_stamp[s];
                    if (best_slot < 0 || stamp < best_stamp) {
                        best_stamp = stamp;
                        best_slot = (int32_t)s;
                    }
                } else {
                    if (best_slot < 0 || 0ULL < best_stamp) {
                        best_stamp = 0ULL;
                        best_slot = (int32_t)s;
                    }
                }
            }
            for (int offset = 16; offset > 0; offset >>= 1) {
                const uint64_t o_stamp = __shfl_down_sync(0xffffffffu, best_stamp, offset);
                const int32_t o_slot = __shfl_down_sync(0xffffffffu, best_slot, offset);
                if (o_slot >= 0) {
                    if (best_slot < 0 || o_stamp < best_stamp || (o_stamp == best_stamp && o_slot < best_slot)) {
                        best_stamp = o_stamp;
                        best_slot = o_slot;
                    }
                }
            }
            if (lane == 0) {
                if (best_slot >= 0) {
                    const int32_t old = st->expert_in_slot[best_slot];
                    if (old >= 0) {
                        st->slot_of[old] = -1;
                        st->evictions += 1ULL;
                    }
                    st->slot_of[e] = best_slot;
                    st->expert_in_slot[best_slot] = (int32_t)e;
                    const uint64_t t = st->tick + 1ULL;
                    st->tick = t;
                    st->lru_stamp[best_slot] = t;
                    assigned_slot = (uint32_t)best_slot;
                } else {
                    assigned_slot = cache_slots + scratch_used;
                    if (scratch_used + 1u < scratch_slots) scratch_used += 1u;
                    st->scratch_misses += 1ULL;
                }
            }
        }

        if (lane == 0) {
            const FitqDplanLayout lo = layouts[e];
            const uint64_t va = cache_base + (uint64_t)assigned_slot * line_bytes;
            gu_W[e].w     = va + (uint64_t)lo.gu_w_off;
            gu_W[e].srow  = va + (uint64_t)lo.gu_srow_off;
            gu_W[e].osign = (lo.gu_osign_len != 0u) ? (va + (uint64_t)lo.gu_osign_off) : 0ULL;
            dn_W[e].w     = va + (uint64_t)lo.dn_w_off;
            dn_W[e].srow  = va + (uint64_t)lo.dn_srow_off;
            dn_W[e].osign = (lo.dn_osign_len != 0u) ? (va + (uint64_t)lo.dn_osign_off) : 0ULL;

            if (miss_n < FITQ_DPLAN_MAX_MISSES) {
                st->misses[miss_n].expert = (uint16_t)e;
                st->misses[miss_n].slot   = (uint16_t)assigned_slot;
                miss_n += 1u;
            }
            st->dma_bytes += (uint64_t)lo.copy_bytes;
        }
    }

    if (lane == 0) {
        st->miss_count = miss_n;
    }
}

// 64 CTAs x 256 threads: returns immediately when miss_count == 0 (all-hit fast path, ~1-2 us).
// On misses, cooperatively streams copy_bytes (16B-aligned uint4) from mapped pinned host RAM into VRAM slots.
extern "C" __global__ void __launch_bounds__(256, 2) fn_fitq_dcopy(
    const FitqDplanState* __restrict__ st,
    const FitqDplanLayout* __restrict__ layouts,
    uint64_t host_bank_dev,
    uint64_t cache_base,
    uint64_t line_bytes
) {
    const uint32_t nm = st->miss_count;
    if (nm == 0u) return;

    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;

    for (uint32_t m = 0u; m < nm; ++m) {
        const FitqDplanMiss mv = st->misses[m];
        const uint32_t nvec = layouts[mv.expert].copy_bytes >> 4;
        const uint4* __restrict__ src = reinterpret_cast<const uint4*>(
            host_bank_dev + (uint64_t)mv.expert * line_bytes
        );
        uint4* __restrict__ dst = reinterpret_cast<uint4*>(
            cache_base + (uint64_t)mv.slot * line_bytes
        );
        for (uint32_t i = tid; i < nvec; i += stride) {
            dst[i] = __ldg(src + i);
        }
    }
}
