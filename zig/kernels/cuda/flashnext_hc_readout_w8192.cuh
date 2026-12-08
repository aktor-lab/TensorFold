// Fused FITQ hyper-connection read-out for wide=8192, low=256, dims=2048, rot_in=4096/256 (Qwen4-35B-A3B).
// Fits 2 CTAs/SM inside 99 KiB Blackwell (sm_120) SMEM for both decode (1..16 rows) and verify (17..64 rows).
#pragma once

namespace fn_hro_w8192 {
using namespace tf_fitq;
using fn_hro::Args;
using fn_hro::EpiIn;
using fn_hro::epi_in;
using fn_hro::epi_vals;
using fn_hro::act_vals_lut;
using fn_hro::bsig_lut;
using fn_hro::ld_cg_u32;
using fn_hro::ld_acq;
using fn_hro::wait_ge;
using fn_hro::publish;
using fn_hro::count;
using fn_hro::dn_part;
using fn_hro::load_tiles;
using fn_hro::load_tiles_noblock;
using fn_hro::cta_rows;
using fn_hro::warp_rows_c;
using fn_hro::put_piece;
using fn_hro::put_piece2;
using fn_hro::pswz;
using fn_hro::xb_stride;
using fn_hro::JOB_ROWS;

constexpr int WIDE = 8192, LOW = 256, SS = 4, DM = 2048;
constexpr int DN_BS = 4096, DN_E = 16, DN_NB = WIDE / DN_BS;   // 2 Hadamard blocks of 4096, 16 vals/thread on 256 threads
constexpr int UP_BS = 256, UP_E = 8, UP_TR = LOW / UP_E;       // 1 block of 256 on 32 threads (1 warp)
constexpr int CH = TOKPAD, MAXR = 2 * CH, NT = 256, NW = NT / 32;
constexpr int UPB = WIDE / 128, MIXG = DM / 128;               // 64 up blocks; 16 mix groups (4 streams each)
constexpr int DN_MAXB = 2;                                     // 256 / 128 = 2 down blocks
constexpr int UP_KT = LOW / 64;                                // 4 k-tiles
constexpr int UP_Q4 = LOW / 16;                                // 16 uint4s per row
constexpr int XQS = LOW + 16;                                  // 272 B padded int8 row stride
constexpr int TAIL_SK = 8;

constexpr int CS = 32, C_ROW = 0, C_XQ = MAXR, C_DN = MAXR + 1, C_RD = MAXR + 2, C_MIX = MAXR + 3, C_N = 96;
constexpr int C_ACT = C_MIX + MIXG, C_TAIL = C_ACT + 1, C_PSS = 64;
static_assert(C_TAIL + MAXR / CH <= C_PSS && C_PSS + MAXR <= C_N && UPB % DN_NB == 0 && UPB >= CH * DN_NB &&
                  DN_BS == DN_E * NT && FJ == NW,
              "w8192 read-out geometry");

constexpr int SCR_CNT = C_N * CS * 4, SCR_BMAX = SCR_CNT, SCR_XSUM = SCR_BMAX + MAXR * 8 * 4, SCR_ACC = SCR_XSUM + MAXR * 4;
constexpr int SCR_TPART = SCR_ACC + MAXR * DN_MAXB * 128 * 4;
__host__ __device__ constexpr int hro_scratch() { return SCR_TPART + TAIL_SK * MAXR * SS * 4; }
static_assert(hro_scratch() <= fn_hro::hro_scratch(), "w8192 decode scratch fits kit.hro");

// actb aliases plane (never live simultaneously): dynamic SMEM = tile_bytes (32 KiB) + 8 KiB + 4.25 KiB = 45,312 B <= 48 KiB
constexpr int SM_PLANE = CH * 128 * 4, SM_WORK = CH * XQS;

constexpr int VMAXR = 4 * CH, VNCH = VMAXR / CH;
constexpr int V_DN_HALF = 64;  // 32 blk0 + 32 blk1 per half (all nk=4 exact)
constexpr int V_ROW = 0, V_XQ = VMAXR, V_DN = V_XQ + 2, V_ACT = V_DN + 2, V_MIX = V_ACT + 2;
constexpr int V_TAIL = V_MIX + 2 * MIXG, V_RD = V_TAIL + VNCH, V_MQ = V_RD + 1, V_PSS = V_MQ + 1, V_N = 192;
static_assert(V_PSS + VMAXR <= V_N && UPB == V_DN_HALF && V_DN_HALF == 2 * 32, "w8192 verify geometry");

constexpr int VS_BMAX = V_N * CS * 4, VS_XSUM = VS_BMAX + VMAXR * 8 * 4, VS_UAMAX = VS_XSUM + VMAXR * 4;
constexpr int VS_USUM = VS_UAMAX + VMAXR * 4, VS_XQU = VS_USUM + VMAXR * 4, VS_ACC = VS_XQU + VMAXR * LOW;
constexpr int VS_TPART = VS_ACC + VMAXR * DN_MAXB * 128 * 4;
__host__ __device__ constexpr int hro_v_scratch() { return VS_TPART + TAIL_SK * VMAXR * SS * 4; }
static_assert(hro_v_scratch() <= fn_hro::hro_v_scratch(), "w8192 verify scratch fits kit.hro");

// Exact inject tail (block_inject_weight, 4 x 8192 BF16) using ld.global.cg on a.norm when folded.
FQ_DEV void tail_task_w8192(const Args& a, int task, int maxr, float* part, unsigned* tcnt) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, sk = a.tail_sk;
    if (threadIdx.x >= 32) return;
    const int s = task % sk, rt = task / sk, r0 = rt * CH + g, r1 = r0 + 8;
    constexpr int KG = WIDE / 64;
    const int per = KG / sk, g0 = s * per;
    const uint32_t* x0 = reinterpret_cast<const uint32_t*>(a.norm + size_t(min(r0, a.rows - 1)) * WIDE) + t;
    const uint32_t* x1 = reinterpret_cast<const uint32_t*>(a.norm + size_t(min(r1, a.rows - 1)) * WIDE) + t;
    const bool v0 = r0 < a.rows, v1 = r1 < a.rows;
    const bool cg = a.h != nullptr;
    const uint2* w = reinterpret_cast<const uint2*>(a.tail_w) + lane;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (!(a.flags & 2)) {
        for (int i = lane; i < per * 8; i += 32) {
            const char* at = reinterpret_cast<const char*>(a.tail_w) + (size_t(g0 + i / 8) * 32 + (i / 2) % 4) * 256 + (i % 2) * 128;
            asm volatile("prefetch.global.L2 [%0];" ::"l"(at));
        }
    }
    for (int gi = g0; gi < g0 + per; ++gi) {
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int k2 = (gi * 64 + kt * 16) / 2;
            uint32_t af[4];
            if (cg) {
                af[0] = v0 ? ld_cg_u32(x0 + k2) : 0u;
                af[1] = v1 ? ld_cg_u32(x1 + k2) : 0u;
                af[2] = v0 ? ld_cg_u32(x0 + k2 + 4) : 0u;
                af[3] = v1 ? ld_cg_u32(x1 + k2 + 4) : 0u;
            } else {
                af[0] = v0 ? x0[k2] : 0u;
                af[1] = v1 ? x1[k2] : 0u;
                af[2] = v0 ? x0[k2 + 4] : 0u;
                af[3] = v1 ? x1[k2 + 4] : 0u;
            }
            const uint2 b = w[(size_t(gi) * 32 + kt) * 32];
            qmm_frag::mma(acc, af, b.x, b.y);
        }
    }
    if (t < 2) {
        if (v0) { part[(s * maxr + r0) * SS + 2 * t] = acc[0]; part[(s * maxr + r0) * SS + 2 * t + 1] = acc[1]; }
        if (v1) { part[(s * maxr + r1) * SS + 2 * t] = acc[2]; part[(s * maxr + r1) * SS + 2 * t + 1] = acc[3]; }
    }
    __threadfence();
    __syncwarp();
    unsigned old = 0;
    if (lane == 0) old = atomicAdd(tcnt + rt * CS, 1u);
    old = __shfl_sync(0xffffffffu, old, 0);
    if (old != unsigned(sk - 1)) return;
    __threadfence();
    if (lane == 0) tcnt[rt * CS] = 0u;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int q = lane + 32 * h, r = rt * CH + q / SS, c = q % SS;
        if (r >= a.rows) continue;
        float v = __ldcg(part + r * SS + c);
        for (int i = 1; i < sk; ++i) v = fadd(v, __ldcg(part + (i * maxr + r) * SS + c));
        v = rbf(fmul(rbf(v), 0.25f));
        a.inj[r * SS + c] = __bfloat16_as_ushort(__float2bfloat16_rn(fmul(2.0f, bsig_lut(f2bf_bits(v)))));
    }
}

// Load 16 normed bf16 values (u0, u1) for (row, blk), optionally folding hc_writeback (modes 1/2/3/4) and hc_normalize.
// Each 4096-element block owns 2 complete 2048-col streams, so pss reduction stays CTA-local (zero global pss barrier).
FQ_DEV void load_norm_u_w8192(const Args& a, int row, int blk, int base, uint4& u0, uint4& u1) {
    if (!a.h) {
        u0 = *reinterpret_cast<const uint4*>(a.norm + size_t(row) * WIDE + base);
        u1 = *reinterpret_cast<const uint4*>(a.norm + size_t(row) * WIDE + base + 8);
        return;
    }
    __shared__ float pss_s[2][8];
    const int lane = threadIdx.x & 31;
    const uint4 h0 = *reinterpret_cast<const uint4*>(a.h + size_t(row) * WIDE + base);
    const uint4 h1 = *reinterpret_cast<const uint4*>(a.h + size_t(row) * WIDE + base + 8);
    const uint32_t hw[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
    const int st = base >> 11;    // 0..3 (DM = 2048)
    const int lst = st & 1;       // 0..1 within this CTA
    const int d0 = base & 2047;   // 0..2032, step 16
    const int c = d0 >> 8;        // 0..7
    float hf[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        hf[2 * i] = bf2f_bits(uint16_t(hw[i]));
        hf[2 * i + 1] = bf2f_bits(uint16_t(hw[i] >> 16));
    }
    float tot = 0.0f;
    if (a.wb_mode != 0) {
        if (a.wb_mode == 1 || a.wb_mode == 2 || a.wb_mode == 4) {
            const float inj_v = bf2f_bits(a.wb_inj[row * SS + st]);
            float br[16];
            if (a.wb_mode == 1) {
                const uint4 b0 = *reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(a.wb_br) + size_t(row) * DM + d0);
                const uint4 b1 = *reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(a.wb_br) + size_t(row) * DM + d0 + 8);
                const uint32_t bw[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    br[2 * i] = bf2f_bits(uint16_t(bw[i]));
                    br[2 * i + 1] = bf2f_bits(uint16_t(bw[i] >> 16));
                }
            } else if (a.wb_mode == 2) {
                const float* bp = reinterpret_cast<const float*>(a.wb_br) + size_t(row) * DM + d0;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float4 fv = *reinterpret_cast<const float4*>(bp + 4 * q);
                    br[4 * q + 0] = rbf(fv.x); br[4 * q + 1] = rbf(fv.y);
                    br[4 * q + 2] = rbf(fv.z); br[4 * q + 3] = rbf(fv.w);
                }
            } else {
                float acc[16] = {};
                for (int k = 0; k <= a.wb_topk; ++k) {
                    const size_t at = size_t(row) * a.wb_slots + k;
                    const float wt = a.wb_wts[at];
                    const float* yp = reinterpret_cast<const float*>(a.wb_br) + at * DM + d0;
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float4 yv = *reinterpret_cast<const float4*>(yp + 4 * q);
                        acc[4 * q + 0] = __fmaf_rn(yv.x, wt, acc[4 * q + 0]);
                        acc[4 * q + 1] = __fmaf_rn(yv.y, wt, acc[4 * q + 1]);
                        acc[4 * q + 2] = __fmaf_rn(yv.z, wt, acc[4 * q + 2]);
                        acc[4 * q + 3] = __fmaf_rn(yv.w, wt, acc[4 * q + 3]);
                    }
                }
#pragma unroll
                for (int i = 0; i < 16; ++i) br[i] = rbf(acc[i]);
            }
            uint32_t hnew[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                hf[2 * i] = rbf(__fmaf_rn(br[2 * i], inj_v, hf[2 * i]));
                hf[2 * i + 1] = rbf(__fmaf_rn(br[2 * i + 1], inj_v, hf[2 * i + 1]));
                hnew[i] = uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(hf[2 * i]))) |
                          (uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(hf[2 * i + 1]))) << 16);
            }
            *reinterpret_cast<uint4*>(const_cast<uint16_t*>(a.h) + size_t(row) * WIDE + base) = make_uint4(hnew[0], hnew[1], hnew[2], hnew[3]);
            *reinterpret_cast<uint4*>(const_cast<uint16_t*>(a.h) + size_t(row) * WIDE + base + 8) = make_uint4(hnew[4], hnew[5], hnew[6], hnew[7]);
        }
        // Exact fn_hc_writeback_* pss order: 2 adjacent lanes = 32 cols (offset 16 via shfl_xor 1, then 8,4,2,1 in-thread)
        float ss[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) ss[i] = fmul(hf[i], hf[i]);
#pragma unroll
        for (int i = 0; i < 16; ++i) ss[i] = fadd(ss[i], __shfl_xor_sync(0xffffffffu, ss[i], 1));
#pragma unroll
        for (int i = 0; i < 8; ++i) ss[i] = fadd(ss[i], ss[i + 8]);
#pragma unroll
        for (int i = 0; i < 4; ++i) ss[i] = fadd(ss[i], ss[i + 4]);
#pragma unroll
        for (int i = 0; i < 2; ++i) ss[i] = fadd(ss[i], ss[i + 2]);
        const float red_q = fadd(ss[0], ss[1]);
        float pss_tot = 0.0f;
        const int half_base = lane & 16;
#pragma unroll
        for (int q = 0; q < 8; ++q) pss_tot = fadd(pss_tot, __shfl_sync(0xffffffffu, red_q, half_base + 2 * q));
        if ((lane & 15) == 0) {
            pss_s[lst][c] = pss_tot;
            const_cast<float*>(a.pss)[(size_t(row) * 8 + c) * SS + st] = pss_tot;
        }
        __syncthreads();
#pragma unroll
        for (int cc = 0; cc < 8; ++cc) tot = fadd(tot, pss_s[lst][cc]);
    } else {
        const float* ps = a.pss + size_t(row) * 8 * SS + st;
#pragma unroll
        for (int cc = 0; cc < 8; ++cc) tot = fadd(tot, ps[cc * SS]);
    }
    const float rinv = tf_common::rms_scale(tot, DM, a.eps);
    uint32_t ow[8];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float4 gv = *reinterpret_cast<const float4*>(a.nscale + base + 4 * q);
        const float gm[4] = {gv.x, gv.y, gv.z, gv.w};
        ow[2 * q] = uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(fmul(fmul(hf[4 * q + 0], rinv), gm[0])))) |
                    (uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(fmul(fmul(hf[4 * q + 1], rinv), gm[1])))) << 16);
        ow[2 * q + 1] = uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(fmul(fmul(hf[4 * q + 2], rinv), gm[2])))) |
                        (uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(fmul(fmul(hf[4 * q + 3], rinv), gm[3])))) << 16);
    }
    u0 = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    u1 = make_uint4(ow[4], ow[5], ow[6], ow[7]);
    *reinterpret_cast<uint4*>(const_cast<uint16_t*>(a.norm) + size_t(row) * WIDE + base) = u0;
    *reinterpret_cast<uint4*>(const_cast<uint16_t*>(a.norm) + size_t(row) * WIDE + base + 8) = u1;
    (void)blk;
}

// 4096-point FWHT + int8 quant on 256 threads (E=16, 16 KiB exch in hro_sm), exact bit-parity with tf_fitq_rot_4096_128.
FQ_DEV void rot_block4096(const Args& a, const Seg& dn, int row, int rblk, uint4 u0, uint4 u1, float* exch,
                          unsigned* row_cnt, unsigned* xq_cnt, float* bmax, int* xsum) {
    __shared__ float w_mx[NW];
    __shared__ int w_sum[NW];
    __shared__ float row_am;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int base = rblk * DN_BS + tid * DN_E;
    const uint32_t sg = a.isign_dn ? (a.isign_dn[base >> 5] >> (base & 31)) : 0u;
    const uint32_t ww[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
    float x[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        x[2 * i] = fneg_if(bf2f_bits(uint16_t(ww[i])), (sg >> (2 * i)) & 1u);
        x[2 * i + 1] = fneg_if(bf2f_bits(uint16_t(ww[i] >> 16)), (sg >> (2 * i + 1)) & 1u);
    }
    // Stages 1, 2, 4, 8 in-thread
#pragma unroll
    for (int h = 1; h < 16; h <<= 1)
#pragma unroll
        for (int k = 0; k < 16; ++k)
            if (!(k & h)) { const float p0 = x[k], p1 = x[k + h]; x[k] = fadd(p0, p1); x[k + h] = fsub(p0, p1); }
    // Stages 16, 32, 64, 128, 256 across warp
#pragma unroll
    for (int dl = 1; dl < 32; dl <<= 1) {
        const uint32_t upper = (lane & dl) ? 1u : 0u;
#pragma unroll
        for (int k = 0; k < 16; ++k) { const float y = __shfl_xor_sync(0xffffffffu, x[k], dl); x[k] = fadd(y, fneg_if(x[k], upper)); }
    }
    // Single 16 KiB exchange for stages 512, 1024, 2048 across 8 warps (512 positions = 2 per thread)
#pragma unroll
    for (int k = 0; k < 16; k += 4)
        *reinterpret_cast<float4*>(&exch[tid * 16 + k]) = make_float4(x[k], x[k + 1], x[k + 2], x[k + 3]);
    __syncthreads();
    float a0[8], a1[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        a0[k] = exch[k * 512 + tid];
        a1[k] = exch[k * 512 + tid + 256];
    }
#pragma unroll
    for (int h = 1; h < 8; h <<= 1)
#pragma unroll
        for (int k = 0; k < 8; ++k)
            if (!(k & h)) {
                const float p0 = a0[k], p1 = a0[k + h]; a0[k] = fadd(p0, p1); a0[k + h] = fsub(p0, p1);
                const float q0 = a1[k], q1 = a1[k + h]; a1[k] = fadd(q0, q1); a1[k + h] = fsub(q0, q1);
            }
    float m = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float v0 = fabsf(a0[k]), v1 = fabsf(a1[k]);
        m = fmaxf(m, v0 == v0 ? v0 : __int_as_float(0x7F800000));
        m = fmaxf(m, v1 == v1 ? v1 : __int_as_float(0x7F800000));
    }
    m = warp_max(m);
    if (lane == 0) w_mx[w] = m;
    __syncthreads();
    if (tid == 0) {
        float bm = w_mx[0];
        for (int i = 1; i < NW; ++i) bm = fmaxf(bm, w_mx[i]);
        bmax[row * 8 + rblk] = bm;
        __threadfence();
        atomicAdd(row_cnt, 1u);
        while (ld_acq(row_cnt) < unsigned(DN_NB)) {}
        row_am = fmaxf(__ldcg(bmax + row * 8), __ldcg(bmax + row * 8 + 1));
    }
    __syncthreads();
    const float amax = row_am;
    const bool bad = amax == __int_as_float(0x7F800000);
    const float s = amax > 0.f && !bad ? fdiv(127.f, amax) : 0.f;
    int8_t* dst = const_cast<int8_t*>(dn.xq) + size_t(row) * dn.ldx + rblk * DN_BS + tid;
    int sum = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint32_t r0 = f2u(fadd(fmul(bad ? 0.f : a0[k], s), 12582912.f));
        const uint32_t r1 = f2u(fadd(fmul(bad ? 0.f : a1[k], s), 12582912.f));
        dst[k * 512] = int8_t(r0 & 255u);
        dst[k * 512 + 256] = int8_t(r1 & 255u);
        sum += int(int8_t(r0 & 255u)) + int(int8_t(r1 & 255u));
    }
    sum = warp_isum(sum);
    if (lane == 0) w_sum[w] = sum;
    __syncthreads();
    if (tid == 0) {
        int tot = 0;
        for (int i = 0; i < NW; ++i) tot += w_sum[i];
        atomicAdd(xsum + row, tot);
    }
    publish(xq_cnt);
    __syncthreads();
}

FQ_DEV float row_amax_w8192(const float* bmax, int n) {
    const float am = fmaxf(__ldcg(bmax + n * 8), __ldcg(bmax + n * 8 + 1));
    return am == __int_as_float(0x7F800000) ? __int_as_float(0x7FFFFFFF) : am;
}

FQ_DEV void act_store_w8192(const Args& a, int n, int b, const uint16_t (&h)[4]) {
    const int lane = threadIdx.x & 31, row0 = b * 128 + 4 * lane;
    *reinterpret_cast<uint2*>(a.act + n * LOW + row0) =
        make_uint2(uint32_t(h[0]) | (uint32_t(h[1]) << 16), uint32_t(h[2]) | (uint32_t(h[3]) << 16));
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int q = 0; q < 4; ++q) sum = fadd(sum, __shfl_sync(0xffffffffu, bf2f_bits(h[q]), (lane & ~7) + j));
    if ((lane & 7) == 0) a.xs[n * (LOW / 32) + row0 / 32] = sum;
}

// Single-warp (w == 0) 256-point FWHT + int8 quant for HC up (exact parity with tf_fitq_rot_256_8).
FQ_DEV void up_rot256_warp0(const uint16_t* actb, const uint32_t* isign_up, int8_t* dst_xq, float* dst_amax, int* dst_sum) {
    if ((threadIdx.x >> 5) != 0) return;
    const int lane = threadIdx.x & 31, base = lane * UP_E;
    const uint32_t sg = isign_up ? (isign_up[base >> 5] >> (base & 31)) : 0u;
    const uint4 u = *reinterpret_cast<const uint4*>(actb + base);
    const uint32_t ww[4] = {u.x, u.y, u.z, u.w};
    float x[UP_E];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        x[2 * i] = fneg_if(bf2f_bits(uint16_t(ww[i])), (sg >> (2 * i)) & 1u);
        x[2 * i + 1] = fneg_if(bf2f_bits(uint16_t(ww[i] >> 16)), (sg >> (2 * i + 1)) & 1u);
    }
#pragma unroll
    for (int h = 1; h < UP_E; h <<= 1)
#pragma unroll
        for (int j = 0; j < UP_E; ++j)
            if (!(j & h)) { const float p0 = x[j], p1 = x[j + h]; x[j] = fadd(p0, p1); x[j + h] = fsub(p0, p1); }
#pragma unroll
    for (int dl = 1; dl < 32; dl <<= 1) {
        const uint32_t upper = (lane & dl) ? 1u : 0u;
#pragma unroll
        for (int j = 0; j < UP_E; ++j) {
            const float y = __shfl_xor_sync(0xffffffffu, x[j], dl);
            x[j] = fadd(y, fneg_if(x[j], upper));
        }
    }
    float m = 0.f;
#pragma unroll
    for (int j = 0; j < UP_E; ++j) {
        const float q = fabsf(x[j]);
        m = fmaxf(m, q == q ? q : __int_as_float(0x7F800000));
    }
    const float amax = warp_max(m);
    const bool bad = amax == __int_as_float(0x7F800000);
    const float s = amax > 0.f && !bad ? fdiv(127.f, amax) : 0.f;
    int sum = 0;
    uint32_t r[UP_E];
#pragma unroll
    for (int j = 0; j < UP_E; ++j) {
        r[j] = f2u(fadd(fmul(bad ? 0.f : x[j], s), 12582912.f));
        sum += int(int8_t(r[j] & 255u));
    }
    *reinterpret_cast<uint2*>(dst_xq + base) = make_uint2(
        __byte_perm(__byte_perm(r[0], r[1], 0x0040), __byte_perm(r[2], r[3], 0x0040), 0x5410),
        __byte_perm(__byte_perm(r[4], r[5], 0x0040), __byte_perm(r[6], r[7], 0x0040), 0x5410));
    sum = warp_isum(sum);
    if (lane == 0) {
        *dst_amax = amax;
        *dst_sum = sum;
    }
}

template <class Dec>
FQ_DEV void down_cta(const Args& a, const Seg& dn, unsigned* cnt, int* acc, uint4* tiles, int* plane, uint8_t* work) {
    constexpr int WCH = Dec::WORDS / 4;
    const int tid = threadIdx.x, lane = tid & 31, g = lane >> 2, t = lane & 3, rows = a.rows;
    const int nd = gridDim.x - UPB;
    int blk, k0, k1;
    dn_part(dn.N, dn.n128, dn.kt, blockIdx.x - UPB, nd, blk, k0, k1);
    const int nk = k1 - k0;
    if (nk > 0) load_tiles<WCH>(dn, blk, k0, k1, 32, tiles);
    wait_ge(cnt + C_XQ * CS, unsigned(rows * DN_NB));
    if (nk > 0) {
        const int xbs = xb_stride(nk);
        for (int c0 = 0; c0 < rows; c0 += CH) {
            const int cr = min(CH, rows - c0);
            if (c0 > 0) __syncthreads();
            for (int q = tid; q < cr * nk * 4; q += NT) {
                const int n = q / (nk * 4), c = q % (nk * 4);
                tf_common::cp16(work + n * xbs + 16 * c, reinterpret_cast<const uint4*>(dn.xq + size_t(c0 + n) * dn.ldx + k0 * KSPAN) + c);
            }
            tf_common::cp_commit();
            tf_common::cp_wait<0>();
            __syncthreads();
            cta_rows<Dec>(tiles, nk, 32, cr, true, plane, [&](int k, int n) {
                const int slot = 8 * n + g;
                return slot < cr ? *reinterpret_cast<const uint4*>(work + slot * xbs + k * KSPAN + 16 * t) : make_uint4(0u, 0u, 0u, 0u);
            });
            __syncthreads();
            for (int q = tid; q < cr * 128; q += NT) {
                const int n = q >> 7, r = q & 127;
                if (plane[q] != 0) red_add(acc + (c0 + n) * dn.n128 + blk * 128 + r, plane[q]);
            }
        }
    }
    publish(cnt + C_DN * CS);
    if (a.tail_w && nd - 1 - (blockIdx.x - UPB) < a.tail_sk * ((rows + CH - 1) / CH))
        tail_task_w8192(a, nd - 1 - (blockIdx.x - UPB), MAXR, reinterpret_cast<float*>(a.scratch + SCR_TPART), cnt + C_TAIL * CS);
}

template <class Dec>
FQ_DEV void up_cta(const Args& a, const Seg& dn, const Seg& up, unsigned* cnt, float* bmax, int* xsum, int* acc,
                   uint4* tiles, int* plane, uint8_t* work) {
    constexpr int WCH = Dec::WORDS / 4;
    __shared__ __align__(16) uint16_t m_usrow[128];
    __shared__ uint32_t m_uos[4];
    __shared__ float u_amax[CH];
    __shared__ int u_sum[CH];
    __shared__ unsigned flag;
    __shared__ __align__(16) float m_mix[NW][32];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3, rows = a.rows;
    const int ub = blockIdx.x, nd = gridDim.x - UPB;
    uint16_t* actb = reinterpret_cast<uint16_t*>(plane);  // aliases plane (never live together)
    int8_t* xqu = reinterpret_cast<int8_t*>(work);        // [CH][XQS]
    const bool items = ub < rows * DN_NB;
    if (!items) load_tiles<WCH>(up, ub, 0, up.kt, 32, tiles);
    for (int item = ub; item < rows * DN_NB; item += UPB) {
        const int row = item / DN_NB, rblk = item % DN_NB, base = rblk * DN_BS + tid * DN_E;
        uint4 u0, u1;
        load_norm_u_w8192(a, row, rblk, base, u0, u1);
        rot_block4096(a, dn, row, rblk, u0, u1, reinterpret_cast<float*>(tiles), cnt + (C_ROW + row) * CS, cnt + C_XQ * CS, bmax, xsum);
    }
    if (items) load_tiles<WCH>(up, ub, 0, up.kt, 32, tiles);
    if (tid < 64) reinterpret_cast<uint32_t*>(m_usrow)[tid] = reinterpret_cast<const uint32_t*>(up.srow + ub * 128)[tid];
    if (tid < 4) m_uos[tid] = up.osign ? up.osign[ub * 4 + tid] : 0u;

    int8_t* const uxq_g = const_cast<int8_t*>(dn.xq);
    float* const uamax_g = reinterpret_cast<float*>(uxq_g + MAXR * LOW);
    int* const usum_g = reinterpret_cast<int*>(uxq_g + MAXR * LOW + MAXR * 4);
    if (rows >= JOB_ROWS) {
        if (ub < rows) {
            const EpiIn de = (w < DN_MAXB) ? epi_in(dn, w, 0, dn.srow, dn.osign) : EpiIn{make_uint2(0u, 0u), 0u};
            wait_ge(cnt + C_DN * CS, unsigned(nd));
            if (w < DN_MAXB) {
                int* ap = acc + ub * dn.n128 + w * 128 + 4 * lane;
                const int4 v = ld_cg4(ap);
                *reinterpret_cast<int4*>(ap) = make_int4(0, 0, 0, 0);
                uint16_t h[4];
                act_vals_lut(dn, de, row_amax_w8192(bmax, ub), __ldcg(xsum + ub), v, h);
                act_store_w8192(a, ub, w, h);
                const int row0 = w * 128 + 4 * lane;
                *reinterpret_cast<uint2*>(actb + row0) =
                    make_uint2(uint32_t(h[0]) | (uint32_t(h[1]) << 16), uint32_t(h[2]) | (uint32_t(h[3]) << 16));
            }
            __syncthreads();
            up_rot256_warp0(actb, a.isign_up, uxq_g + ub * LOW, uamax_g + ub, usum_g + ub);
            publish(cnt + C_ACT * CS);
        }
        wait_ge(cnt + C_ACT * CS, unsigned(rows));
    }

    const int mg = ub % MIXG, quarter = ub / MIXG;
    unsigned* mc = cnt + (C_MIX + mg) * CS;
    int chunks = 0;
    for (int c0 = 0; c0 < rows; c0 += CH, ++chunks) {
        const int cr = min(CH, rows - c0);
        if (rows >= JOB_ROWS) {
            for (int q = tid; q < cr * UP_Q4; q += NT) {
                const int n = q >> 4, cc = q & 15;
                tf_common::cp16(xqu + n * XQS + 16 * cc, reinterpret_cast<const uint4*>(uxq_g + (c0 + n) * LOW) + cc);
            }
            tf_common::cp_commit();
            if (tid < cr) {
                u_amax[tid] = __ldcg(uamax_g + c0 + tid);
                u_sum[tid] = __ldcg(usum_g + c0 + tid);
            }
            tf_common::cp_wait<0>();
            __syncthreads();
        } else {
            const bool on = w < DN_MAXB;
            const EpiIn e = on ? epi_in(dn, w, 0, dn.srow, dn.osign) : EpiIn{make_uint2(0u, 0u), 0u};
            wait_ge(cnt + C_DN * CS, unsigned(nd));
            if (on) {
                const int row0 = w * 128 + 4 * lane;
                uint16_t h[4];
                act_vals_lut(dn, e, row_amax_w8192(bmax, 0), __ldcg(xsum), ld_cg4(acc + row0), h);
                *reinterpret_cast<uint2*>(actb + row0) =
                    make_uint2(uint32_t(h[0]) | (uint32_t(h[1]) << 16), uint32_t(h[2]) | (uint32_t(h[3]) << 16));
                if (ub == 0) act_store_w8192(a, 0, w, h);
            }
            __syncthreads();
            up_rot256_warp0(actb, a.isign_up, xqu, u_amax, u_sum);
            tf_common::cp_wait<0>();
            __syncthreads();
        }

        cta_rows<Dec>(tiles, UP_KT, 32, cr, true, plane, [&](int k, int n) {
            const int slot = 8 * n + g;
            return slot < cr ? *reinterpret_cast<const uint4*>(xqu + slot * XQS + k * KSPAN + 16 * t) : make_uint4(0u, 0u, 0u, 0u);
        });
        __syncthreads();
        const EpiIn ue = epi_in(up, ub, ub * 128, m_usrow, m_uos);
        for (int n = w; n < cr; n += NW) {
            const float amax = u_amax[n];
            float z[4];
            epi_vals(up, ue, amax == __int_as_float(0x7F800000) ? __int_as_float(0x7FFFFFFF) : amax, u_sum[n],
                     *reinterpret_cast<const int4*>(plane + n * 128 + 4 * lane), z);
            const int row0 = ub * 128 + 4 * lane;
            *reinterpret_cast<uint2*>(up.out + size_t(c0 + n) * up.ldo + row0) =
                make_uint2(uint32_t(f2bf_bits(z[0])) | (uint32_t(f2bf_bits(z[1])) << 16),
                           uint32_t(f2bf_bits(z[2])) | (uint32_t(f2bf_bits(z[3])) << 16));
        }

        const int nm = (cr + NW - 1) / NW;
        float nv[2][SS];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int stream = 0; stream < SS; ++stream) {
                const int n = w + NW * i;
                nv[i][stream] = i < nm && n < cr ? bf2f_bits(__ldcg(a.norm + (size_t(c0 + n) * SS + stream) * DM + mg * 128 + quarter * 32 + lane)) : 0.f;
            }
        publish(mc);
        wait_ge(mc, unsigned(SS * (chunks + 1)));
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int n = c0 + w + NW * i;
            if (i >= nm || w + NW * i >= cr) break;
            const int d = mg * 128 + quarter * 32 + lane;
            uint16_t uv[SS];
#pragma unroll
            for (int stream = 0; stream < SS; ++stream) uv[stream] = __ldcg(reinterpret_cast<const unsigned short*>(up.out) + (size_t(n) * SS + stream) * DM + d);
            float total = 0.0f;
#pragma unroll
            for (int stream = 0; stream < SS; ++stream) total = fadd(total, rbf(fmul(bsig_lut(uv[stream]), nv[i][stream])));
            const float mixed = rbf(fmul(total, 0.25f));
            a.mixed[size_t(n) * DM + d] = __bfloat16_as_ushort(__float2bfloat16_rn(mixed));
            m_mix[w][lane] = mixed;
            __syncwarp();
            if (lane == 0) {
                float vals[32];
#pragma unroll
                for (int k = 0; k < 32; k += 4) {
                    const float4 f = *reinterpret_cast<const float4*>(&m_mix[w][k]);
                    vals[k] = f.x; vals[k + 1] = f.y; vals[k + 2] = f.z; vals[k + 3] = f.w;
                }
                float sum = 0.0f;
#pragma unroll
                for (int k = 0; k < 32; ++k) sum = fadd(sum, vals[k]);
                a.xsm[size_t(n) * (DM / 32) + d / 32] = sum;
            }
            __syncwarp();
        }
    }
    const unsigned rd = count(cnt + C_RD * CS);
    if (tid == 0) {
        if (atomicAdd(mc, 1u) == unsigned(SS * (chunks + 1) - 1)) *mc = 0u;
        flag = rd == unsigned(UPB - 1) ? 1u : 0u;
    }
    __syncthreads();
    if (flag) {
        if (rows < JOB_ROWS) {
            for (int q = tid; q < rows * dn.n128 / 4; q += NT) reinterpret_cast<int4*>(acc)[q] = make_int4(0, 0, 0, 0);
        }
        if (tid < rows) { xsum[tid] = 0; cnt[(C_ROW + tid) * CS] = 0u; cnt[(C_PSS + tid) * CS] = 0u; }
        if (tid == 0) { cnt[C_XQ * CS] = 0u; cnt[C_DN * CS] = 0u; cnt[C_RD * CS] = 0u; cnt[C_ACT * CS] = 0u; }
    }
}

template <class Dec> FQ_DEV void readout(const Args& a) {
    extern __shared__ __align__(128) uint4 hro_sm[];
    unsigned* cnt = reinterpret_cast<unsigned*>(a.scratch);
    float* bmax = reinterpret_cast<float*>(a.scratch + SCR_BMAX);
    int* xsum = reinterpret_cast<int*>(a.scratch + SCR_XSUM);
    int* acc = reinterpret_cast<int*>(a.scratch + SCR_ACC);
    uint8_t* sm = reinterpret_cast<uint8_t*>(hro_sm);
    int* plane = reinterpret_cast<int*>(sm + a.tile_bytes);
    uint8_t* work = sm + a.tile_bytes + SM_PLANE;
    if (blockIdx.x >= UPB) fn_hro_w8192::down_cta<Dec>(a, a.dn, cnt, acc, hro_sm, plane, work);
    else fn_hro_w8192::up_cta<Dec>(a, a.dn, a.up, cnt, bmax, xsum, acc, hro_sm, plane, work);
}

// Verify path (17..64 rows, 2 CTAs/SM, 41,472 B dyn SMEM <= 48 KiB)
template <class Dec> FQ_DEV void readout_v(const Args& a) {
    constexpr int WCH = Dec::WORDS / 4;
    constexpr int TILE_BYTES = UP_KT * WCH * 32 * 16;  // 32,768 (plain8)
    extern __shared__ __align__(128) uint4 hro_sm[];
    __shared__ __align__(16) uint16_t m_usrow[128];
    __shared__ uint32_t m_uos[4];
    __shared__ float u_amax[2 * CH];
    __shared__ int u_sum[2 * CH];
    __shared__ unsigned flag;
    __shared__ int next_tk;

    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
    const int bid = blockIdx.x, G = gridDim.x, rows = a.rows;
    const int split_r = (rows + 1) >> 1;
    const int pr0 = split_r, pr1 = rows - split_r;

    unsigned* const cnt = reinterpret_cast<unsigned*>(a.scratch);
    float* const bmax = reinterpret_cast<float*>(a.scratch + VS_BMAX);
    int* const xsum = reinterpret_cast<int*>(a.scratch + VS_XSUM);
    uint8_t* const sm = reinterpret_cast<uint8_t*>(hro_sm);
    const Seg& dn = a.dn;
    const Seg& up = a.up;

    // 1. Staggered down producer (with G >= 128 and DN_NB = 2, all <=64 rows run in Wave 0)
    {
        const int r_wave0 = min(rows, G / DN_NB);
        const int r0 = bid / DN_NB, rb0 = bid % DN_NB;
        const bool has_w0 = (r0 < r_wave0);
        const int idx1 = bid - V_DN_HALF;
        const int r1 = r_wave0 + (idx1 >= 0 ? idx1 / DN_NB : 0);
        const int rb1 = idx1 >= 0 ? idx1 % DN_NB : 0;
        const bool has_w1 = (rows > r_wave0 && bid >= V_DN_HALF && r1 < rows);
        if (has_w0) {
            uint4 u0, u1;
            load_norm_u_w8192(a, r0, rb0, rb0 * DN_BS + tid * DN_E, u0, u1);
            rot_block4096(a, dn, r0, rb0, u0, u1, reinterpret_cast<float*>(sm), cnt + (V_ROW + r0) * CS,
                          cnt + (V_XQ + (r0 >= split_r ? 1 : 0)) * CS, bmax, xsum);
        }
        if (has_w1) {
            uint4 u0, u1;
            load_norm_u_w8192(a, r1, rb1, rb1 * DN_BS + tid * DN_E, u0, u1);
            rot_block4096(a, dn, r1, rb1, u0, u1, reinterpret_cast<float*>(sm), cnt + (V_ROW + r1) * CS,
                          cnt + (V_XQ + (r1 >= split_r ? 1 : 0)) * CS, bmax, xsum);
        }
    }

    int* const acc = reinterpret_cast<int*>(a.scratch + VS_ACC);

    // 2. Balanced 64-CTA/half down GEMM (2 blocks x 32 CTAs, nk=4 exact)
    if (bid < 2 * V_DN_HALF) {
        const int dh = (bid >= V_DN_HALF) ? 1 : 0;
        const int loc = dh ? (bid - V_DN_HALF) : bid;
        const int p0 = dh ? split_r : 0;
        const int pr = dh ? pr1 : pr0;
        const int blk = loc >> 5;
        const int k0 = UP_KT * (loc & 31);
        constexpr int XBS4 = xb_stride(UP_KT);
        uint8_t* xwork = sm + TILE_BYTES;

        load_tiles_noblock<WCH>(dn, blk, k0, k0 + UP_KT, 32, hro_sm);
        wait_ge(cnt + (V_XQ + dh) * CS, unsigned(pr * DN_NB));
        for (int q = tid; q < pr * UP_Q4; q += NT) {
            const int n = q >> 4, cc = q & 15;
            tf_common::cp16(xwork + n * XBS4 + 16 * cc, reinterpret_cast<const uint4*>(dn.xq + size_t(p0 + n) * dn.ldx + k0 * KSPAN) + cc);
        }
        tf_common::cp_commit();
        tf_common::cp_wait<0>();
        __syncthreads();

        int* dn_plane = reinterpret_cast<int*>(sm);
        if (pr <= CH) {
            int acc2[2][4] = {};
            warp_rows_c<Dec, 2, UP_KT>(hro_sm, 32, true, acc2, [&](int k, int n) {
                const int slot = 8 * n + g;
                return slot < pr ? *reinterpret_cast<const uint4*>(xwork + slot * XBS4 + k * KSPAN + 16 * t) : make_uint4(0u, 0u, 0u, 0u);
            });
            __syncthreads();
            put_piece2(acc2, pr, dn_plane);
        } else {
            int acc4[4][4] = {};
            warp_rows_c<Dec, 4, UP_KT>(hro_sm, 32, true, acc4, [&](int k, int n) {
                const int slot = 8 * n + g;
                return slot < pr ? *reinterpret_cast<const uint4*>(xwork + slot * XBS4 + k * KSPAN + 16 * t) : make_uint4(0u, 0u, 0u, 0u);
            });
            __syncthreads();
            put_piece<0>(acc4, pr, dn_plane);
            put_piece<1>(acc4, pr, dn_plane + CH * 128);
        }
        __syncthreads();
        const int n_el = pr * 128;
        for (int q = tid; q < n_el; q += NT) {
            const int nr = q >> 7, r = q & 127;
            const int n = (pr == 2 * CH) ? ((nr + loc) & (2 * CH - 1)) : ((nr + loc) % pr);
            const int v = dn_plane[n * 128 + r];
            const int col = r ^ pswz(n & 15);
            if (v != 0) red_add(acc + (p0 + n) * dn.n128 + blk * 128 + col, v);
        }
        publish(cnt + (V_DN + dh) * CS);
    }

    // Exact inject tail off critical path on dedicated non-up CTAs (bid >= 128)
    if (a.tail_w && bid >= 2 * V_DN_HALF) {
        const int n_tail = a.tail_sk * ((rows + CH - 1) / CH);
        const int n_tctas = G - 2 * V_DN_HALF;
        if (a.h) {
            wait_ge(cnt + (V_XQ + 0) * CS, unsigned(pr0 * DN_NB));
            wait_ge(cnt + (V_XQ + 1) * CS, unsigned(pr1 * DN_NB));
        }
        for (int tt = bid - 2 * V_DN_HALF; tt < n_tail; tt += n_tctas)
            tail_task_w8192(a, tt, VMAXR, reinterpret_cast<float*>(a.scratch + VS_TPART), cnt + V_TAIL * CS);
    }

    // 3 & 4. Split-half act_tok (inline acc zero) + overlapped up tiles + up GEMM (bid 0..63 and 64..127)
    if (bid < 2 * V_DN_HALF) {
        float* const uamax = reinterpret_cast<float*>(a.scratch + VS_UAMAX);
        int* const usum = reinterpret_cast<int*>(a.scratch + VS_USUM);
        int8_t* const uxq = reinterpret_cast<int8_t*>(a.scratch + VS_XQU);
        const int uh = (bid >= V_DN_HALF) ? 1 : 0;
        const int ub = uh ? (bid - V_DN_HALF) : bid;
        const int p0 = uh ? split_r : 0;
        const int pr = uh ? pr1 : pr0;
        int8_t* xqu = reinterpret_cast<int8_t*>(sm + TILE_BYTES);

        __syncthreads();
        load_tiles_noblock<WCH>(up, ub, 0, UP_KT, 32, hro_sm);
        if (tid < 64) reinterpret_cast<uint32_t*>(m_usrow)[tid] = reinterpret_cast<const uint32_t*>(up.srow + ub * 128)[tid];
        if (tid < 4) m_uos[tid] = up.osign ? up.osign[ub * 4 + tid] : 0u;

        if (ub < pr) {
            const EpiIn de = (w < DN_MAXB) ? epi_in(dn, w, 0, dn.srow, dn.osign) : EpiIn{make_uint2(0u, 0u), 0u};
            wait_ge(cnt + (V_DN + uh) * CS, unsigned(V_DN_HALF));
            uint16_t* stage = reinterpret_cast<uint16_t*>(xqu);
            if (w < DN_MAXB) {
                int* ap = acc + (p0 + ub) * dn.n128 + w * 128 + 4 * lane;
                const int4 v = ld_cg4(ap);
                *reinterpret_cast<int4*>(ap) = make_int4(0, 0, 0, 0);
                uint16_t h[4];
                act_vals_lut(dn, de, row_amax_w8192(bmax, p0 + ub), __ldcg(xsum + p0 + ub), v, h);
                act_store_w8192(a, p0 + ub, w, h);
                const int row0 = w * 128 + 4 * lane;
                *reinterpret_cast<uint2*>(stage + row0) =
                    make_uint2(uint32_t(h[0]) | (uint32_t(h[1]) << 16), uint32_t(h[2]) | (uint32_t(h[3]) << 16));
            }
            __syncthreads();
            up_rot256_warp0(stage, a.isign_up, uxq + (p0 + ub) * LOW, uamax + p0 + ub, usum + p0 + ub);
            publish(cnt + (V_ACT + uh) * CS);
        }

        wait_ge(cnt + (V_ACT + uh) * CS, unsigned(pr));
        for (int q = tid; q < pr * UP_Q4; q += NT) {
            const int n = q >> 4, cc = q & 15;
            tf_common::cp16(xqu + n * XQS + 16 * cc, reinterpret_cast<const uint4*>(uxq + (p0 + n) * LOW) + cc);
        }
        tf_common::cp_commit();
        if (tid < pr) {
            u_amax[tid] = __ldcg(uamax + p0 + tid);
            u_sum[tid] = __ldcg(usum + p0 + tid);
        }
        tf_common::cp_wait<0>();
        __syncthreads();

        int* up_plane = reinterpret_cast<int*>(sm);
        if (pr <= CH) {
            int acc2[2][4] = {};
            warp_rows_c<Dec, 2, UP_KT>(hro_sm, 32, true, acc2, [&](int k, int n) {
                const int slot = 8 * n + g;
                return slot < pr ? *reinterpret_cast<const uint4*>(xqu + slot * XQS + k * KSPAN + 16 * t) : make_uint4(0u, 0u, 0u, 0u);
            });
            __syncthreads();
            put_piece2(acc2, pr, up_plane);
        } else {
            int acc4[4][4] = {};
            warp_rows_c<Dec, 4, UP_KT>(hro_sm, 32, true, acc4, [&](int k, int n) {
                const int slot = 8 * n + g;
                return slot < pr ? *reinterpret_cast<const uint4*>(xqu + slot * XQS + k * KSPAN + 16 * t) : make_uint4(0u, 0u, 0u, 0u);
            });
            __syncthreads();
            put_piece<0>(acc4, pr, up_plane);
            put_piece<1>(acc4, pr, up_plane + CH * 128);
        }
        __syncthreads();
        const EpiIn ue = epi_in(up, ub, ub * 128, m_usrow, m_uos);
        for (int n = w; n < pr; n += NW) {
            const float amax = u_amax[n];
            float z[4];
            epi_vals(up, ue, amax == __int_as_float(0x7F800000) ? __int_as_float(0x7FFFFFFF) : amax, u_sum[n],
                     *reinterpret_cast<const int4*>(up_plane + n * 128 + ((4 * lane) ^ pswz(n & 15))), z);
            const int row0 = ub * 128 + 4 * lane;
            *reinterpret_cast<uint2*>(up.out + size_t(p0 + n) * up.ldo + row0) =
                make_uint2(uint32_t(f2bf_bits(z[0])) | (uint32_t(f2bf_bits(z[1])) << 16),
                           uint32_t(f2bf_bits(z[2])) | (uint32_t(f2bf_bits(z[3])) << 16));
        }
        publish(cnt + (V_MIX + uh * MIXG + (ub % MIXG)) * CS);
        __syncthreads();
    }

    // 5. Dynamic work-stealing mix_tail
    const int nq0 = (pr0 + 3) >> 2, nq1 = (pr1 + 3) >> 2;
    const int t0 = nq0 * MIXG, n_mix = (nq0 + nq1) * MIXG;
    for (;;) {
        if (tid == 0) next_tk = int(atomicAdd(cnt + V_MQ * CS, 1u));
        __syncthreads();
        const int tk = next_tk;
        if (tk >= n_mix) break;
        const int mh = (tk < t0) ? 0 : 1;
        const int ltk = mh ? (tk - t0) : tk;
        const int mg = ltk % MIXG, rq = ltk / MIXG;
        const int p0 = mh ? split_r : 0, lim = mh ? rows : split_r;
        const int n = p0 + rq * 4 + (w >> 1);
        const int hg = w & 1;
        const int d0 = mg * 128 + hg * 64 + 2 * lane;
        uint32_t nraw[SS];
        if (n < lim) {
#pragma unroll
            for (int st = 0; st < SS; ++st)
                nraw[st] = a.h ? ld_cg_u32(a.norm + (size_t(n) * SS + st) * DM + d0) : *reinterpret_cast<const uint32_t*>(a.norm + (size_t(n) * SS + st) * DM + d0);
        }
        wait_ge(cnt + (V_MIX + mh * MIXG + mg) * CS, unsigned(SS));
        if (n < lim) {
            uint32_t uraw[SS];
#pragma unroll
            for (int st = 0; st < SS; ++st)
                uraw[st] = ld_cg_u32(reinterpret_cast<const uint16_t*>(up.out) + (size_t(n) * SS + st) * DM + d0);
            float tot0 = 0.0f, tot1 = 0.0f;
#pragma unroll
            for (int st = 0; st < SS; ++st) {
                tot0 = fadd(tot0, rbf(fmul(bsig_lut(uint16_t(uraw[st])), bf2f_bits(uint16_t(nraw[st])))));
                tot1 = fadd(tot1, rbf(fmul(bsig_lut(uint16_t(uraw[st] >> 16)), bf2f_bits(uint16_t(nraw[st] >> 16)))));
            }
            const float m0 = rbf(fmul(tot0, 0.25f));
            const float m1 = rbf(fmul(tot1, 0.25f));
            *reinterpret_cast<uint32_t*>(a.mixed + size_t(n) * DM + d0) =
                uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(m0))) |
                (uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(m1))) << 16);
            float sum = 0.0f;
            const int base_l = lane & 16;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float v0 = __shfl_sync(0xffffffffu, m0, base_l + j);
                const float v1 = __shfl_sync(0xffffffffu, m1, base_l + j);
                sum = fadd(sum, v0);
                sum = fadd(sum, v1);
            }
            if ((lane & 15) == 0) a.xsm[size_t(n) * (DM / 32) + mg * 4 + hg * 2 + (lane >> 4)] = sum;
        }
        __syncthreads();
    }

    const unsigned rd = count(cnt + V_RD * CS);
    if (tid == 0) flag = (rd == unsigned(G - 1)) ? 1u : 0u;
    __syncthreads();
    if (flag) {
        if (tid < rows) { xsum[tid] = 0; cnt[(V_ROW + tid) * CS] = 0u; cnt[(V_PSS + tid) * CS] = 0u; }
        if (tid < 2) { cnt[(V_XQ + tid) * CS] = 0u; cnt[(V_DN + tid) * CS] = 0u; cnt[(V_ACT + tid) * CS] = 0u; }
        if (tid < 2 * MIXG) cnt[(V_MIX + tid) * CS] = 0u;
        if (tid == 0) { cnt[V_RD * CS] = 0u; cnt[V_MQ * CS] = 0u; }
    }
}

// ---- Non-cooperative zero-spin PDL 3-kernel pipeline for decode (1..16 rows, sm_90+ / sm_120) ----

FQ_DEV void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
FQ_DEV void pdl_launch() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
FQ_DEV uint4 ld_g16_post(const void* p) {
    uint4 r;
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory");
    return r;
}
FQ_DEV uint4 ld_cg16(const void* p) {
    uint4 r;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory");
    return r;
}
FQ_DEV float ld_cg_f32(const float* p) {
    float r;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(r) : "l"(p) : "memory");
    return r;
}
FQ_DEV int ld_cg_i32(const int* p) {
    int r;
    asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(r) : "l"(p) : "memory");
    return r;
}
FQ_DEV uint16_t ld_cg_u16(const uint16_t* p) {
    uint16_t r;
    asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(r) : "l"(p) : "memory");
    return r;
}
FQ_DEV uint16_t ld_g16_u16_post(const uint16_t* p) {
    uint16_t r;
    asm volatile("ld.global.u16 %0, [%1];" : "=h"(r) : "l"(p) : "memory");
    return r;
}

// Exact inject tail without prefetch (prefetch issued before pdl_wait in caller).
FQ_DEV void tail_task_w8192_nopf(const Args& a, int task, int maxr, float* part, unsigned* tcnt) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, sk = a.tail_sk;
    if (threadIdx.x >= 32) return;
    const int s = task % sk, rt = task / sk, r0 = rt * CH + g, r1 = r0 + 8;
    constexpr int KG = WIDE / 64;
    const int per = KG / sk, g0 = s * per;
    const uint32_t* x0 = reinterpret_cast<const uint32_t*>(a.norm + size_t(min(r0, a.rows - 1)) * WIDE) + t;
    const uint32_t* x1 = reinterpret_cast<const uint32_t*>(a.norm + size_t(min(r1, a.rows - 1)) * WIDE) + t;
    const bool v0 = r0 < a.rows, v1 = r1 < a.rows;
    const uint2* w = reinterpret_cast<const uint2*>(a.tail_w) + lane;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int gi = g0; gi < g0 + per; ++gi) {
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int k2 = (gi * 64 + kt * 16) / 2;
            uint32_t af[4];
            af[0] = v0 ? ld_cg_u32(x0 + k2) : 0u;
            af[1] = v1 ? ld_cg_u32(x1 + k2) : 0u;
            af[2] = v0 ? ld_cg_u32(x0 + k2 + 4) : 0u;
            af[3] = v1 ? ld_cg_u32(x1 + k2 + 4) : 0u;
            const uint2 b = w[(size_t(gi) * 32 + kt) * 32];
            qmm_frag::mma(acc, af, b.x, b.y);
        }
    }
    if (t < 2) {
        if (v0) { part[(s * maxr + r0) * SS + 2 * t] = acc[0]; part[(s * maxr + r0) * SS + 2 * t + 1] = acc[1]; }
        if (v1) { part[(s * maxr + r1) * SS + 2 * t] = acc[2]; part[(s * maxr + r1) * SS + 2 * t + 1] = acc[3]; }
    }
    __syncwarp();
    unsigned old = 0;
    if (lane == 0) old = arrive_acq_rel(tcnt + rt * CS, 1u);
    old = __shfl_sync(0xffffffffu, old, 0);
    if (old != unsigned(sk - 1)) return;
    if (lane == 0) tcnt[rt * CS] = 0u;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int q = lane + 32 * h, r = rt * CH + q / SS, c = q % SS;
        if (r >= a.rows) continue;
        float v = ld_cg_f32(part + r * SS + c);
        for (int i = 1; i < sk; ++i) v = fadd(v, ld_cg_f32(part + (i * maxr + r) * SS + c));
        v = rbf(fmul(rbf(v), 0.25f));
        a.inj[r * SS + c] = __bfloat16_as_ushort(__float2bfloat16_rn(fmul(2.0f, bsig_lut(f2bf_bits(v)))));
    }
}

// Kernel 1 (prod): 1 CTA/row (512 threads = both 4096-elem Hadamard halves), 0 global barriers, 0 SMEM bank conflicts.
FQ_DEV void pdl_prod_body(const Args& a) {
    pdl_wait();
    pdl_launch();
    extern __shared__ __align__(128) float sm_exch[];  // [2][4096] = 32 KiB
    __shared__ float pss_s[4][8];
    __shared__ float w_mx[16];
    __shared__ int w_sum[16];
    __shared__ float row_am;

    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int rblk = tid >> 8, ltid = tid & 255, lw = ltid >> 5;
    const int row = blockIdx.x;
    const int base = rblk * DN_BS + ltid * DN_E;

    uint4 u0, u1;
    if (!a.h) {
        u0 = ld_g16_post(a.norm + size_t(row) * WIDE + base);
        u1 = ld_g16_post(a.norm + size_t(row) * WIDE + base + 8);
    } else {
        const uint4 h0 = ld_g16_post(a.h + size_t(row) * WIDE + base);
        const uint4 h1 = ld_g16_post(a.h + size_t(row) * WIDE + base + 8);
        const uint32_t hw[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
        const int st = base >> 11;    // 0..3
        const int d0 = base & 2047;   // 0..2032, step 16
        const int c = d0 >> 8;        // 0..7
        float hf[16];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            hf[2 * i] = bf2f_bits(uint16_t(hw[i]));
            hf[2 * i + 1] = bf2f_bits(uint16_t(hw[i] >> 16));
        }
        float tot = 0.0f;
        if (a.wb_mode != 0) {
            if (a.wb_mode == 1 || a.wb_mode == 2 || a.wb_mode == 4) {
                const float inj_v = bf2f_bits(ld_g16_u16_post(a.wb_inj + row * SS + st));
                float br[16];
                if (a.wb_mode == 1) {
                    const uint4 b0 = ld_g16_post(reinterpret_cast<const uint16_t*>(a.wb_br) + size_t(row) * DM + d0);
                    const uint4 b1 = ld_g16_post(reinterpret_cast<const uint16_t*>(a.wb_br) + size_t(row) * DM + d0 + 8);
                    const uint32_t bw[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        br[2 * i] = bf2f_bits(uint16_t(bw[i]));
                        br[2 * i + 1] = bf2f_bits(uint16_t(bw[i] >> 16));
                    }
                } else if (a.wb_mode == 2) {
                    const float* bp = reinterpret_cast<const float*>(a.wb_br) + size_t(row) * DM + d0;
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const uint4 raw = ld_g16_post(bp + 4 * q);
                        br[4 * q + 0] = rbf(u2f(raw.x)); br[4 * q + 1] = rbf(u2f(raw.y));
                        br[4 * q + 2] = rbf(u2f(raw.z)); br[4 * q + 3] = rbf(u2f(raw.w));
                    }
                } else {
                    float acc[16] = {};
                    for (int k = 0; k <= a.wb_topk; ++k) {
                        const size_t at = size_t(row) * a.wb_slots + k;
                        const float wt = a.wb_wts[at];
                        const float* yp = reinterpret_cast<const float*>(a.wb_br) + at * DM + d0;
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const uint4 raw = ld_g16_post(yp + 4 * q);
                            acc[4 * q + 0] = __fmaf_rn(u2f(raw.x), wt, acc[4 * q + 0]);
                            acc[4 * q + 1] = __fmaf_rn(u2f(raw.y), wt, acc[4 * q + 1]);
                            acc[4 * q + 2] = __fmaf_rn(u2f(raw.z), wt, acc[4 * q + 2]);
                            acc[4 * q + 3] = __fmaf_rn(u2f(raw.w), wt, acc[4 * q + 3]);
                        }
                    }
#pragma unroll
                    for (int i = 0; i < 16; ++i) br[i] = rbf(acc[i]);
                }
                uint32_t hnew[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    hf[2 * i] = rbf(__fmaf_rn(br[2 * i], inj_v, hf[2 * i]));
                    hf[2 * i + 1] = rbf(__fmaf_rn(br[2 * i + 1], inj_v, hf[2 * i + 1]));
                    hnew[i] = uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(hf[2 * i]))) |
                              (uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(hf[2 * i + 1]))) << 16);
                }
                *reinterpret_cast<uint4*>(const_cast<uint16_t*>(a.h) + size_t(row) * WIDE + base) = make_uint4(hnew[0], hnew[1], hnew[2], hnew[3]);
                *reinterpret_cast<uint4*>(const_cast<uint16_t*>(a.h) + size_t(row) * WIDE + base + 8) = make_uint4(hnew[4], hnew[5], hnew[6], hnew[7]);
            }
            float ss[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) ss[i] = fmul(hf[i], hf[i]);
#pragma unroll
            for (int i = 0; i < 16; ++i) ss[i] = fadd(ss[i], __shfl_xor_sync(0xffffffffu, ss[i], 1));
#pragma unroll
            for (int i = 0; i < 8; ++i) ss[i] = fadd(ss[i], ss[i + 8]);
#pragma unroll
            for (int i = 0; i < 4; ++i) ss[i] = fadd(ss[i], ss[i + 4]);
#pragma unroll
            for (int i = 0; i < 2; ++i) ss[i] = fadd(ss[i], ss[i + 2]);
            const float red_q = fadd(ss[0], ss[1]);
            float pss_tot = 0.0f;
            const int half_base = lane & 16;
#pragma unroll
            for (int q = 0; q < 8; ++q) pss_tot = fadd(pss_tot, __shfl_sync(0xffffffffu, red_q, half_base + 2 * q));
            if ((lane & 15) == 0) {
                pss_s[st][c] = pss_tot;
                const_cast<float*>(a.pss)[(size_t(row) * 8 + c) * SS + st] = pss_tot;
            }
            __syncthreads();
#pragma unroll
            for (int cc = 0; cc < 8; ++cc) tot = fadd(tot, pss_s[st][cc]);
        } else {
            const float* ps = a.pss + size_t(row) * 8 * SS + st;
#pragma unroll
            for (int cc = 0; cc < 8; ++cc) tot = fadd(tot, ps[cc * SS]);
        }
        const float rinv = tf_common::rms_scale(tot, DM, a.eps);
        uint32_t ow[8];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float4 gv = *reinterpret_cast<const float4*>(a.nscale + base + 4 * q);
            const float gm[4] = {gv.x, gv.y, gv.z, gv.w};
            ow[2 * q] = uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(fmul(fmul(hf[4 * q + 0], rinv), gm[0])))) |
                        (uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(fmul(fmul(hf[4 * q + 1], rinv), gm[1])))) << 16);
            ow[2 * q + 1] = uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(fmul(fmul(hf[4 * q + 2], rinv), gm[2])))) |
                            (uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(fmul(fmul(hf[4 * q + 3], rinv), gm[3])))) << 16);
        }
        u0 = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        u1 = make_uint4(ow[4], ow[5], ow[6], ow[7]);
        *reinterpret_cast<uint4*>(const_cast<uint16_t*>(a.norm) + size_t(row) * WIDE + base) = u0;
        *reinterpret_cast<uint4*>(const_cast<uint16_t*>(a.norm) + size_t(row) * WIDE + base + 8) = u1;
    }

    const uint32_t sg = a.isign_dn ? (a.isign_dn[base >> 5] >> (base & 31)) : 0u;
    const uint32_t ww[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
    float x[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        x[2 * i] = fneg_if(bf2f_bits(uint16_t(ww[i])), (sg >> (2 * i)) & 1u);
        x[2 * i + 1] = fneg_if(bf2f_bits(uint16_t(ww[i] >> 16)), (sg >> (2 * i + 1)) & 1u);
    }
#pragma unroll
    for (int h = 1; h < 16; h <<= 1)
#pragma unroll
        for (int k = 0; k < 16; ++k)
            if (!(k & h)) { const float p0 = x[k], p1 = x[k + h]; x[k] = fadd(p0, p1); x[k + h] = fsub(p0, p1); }
#pragma unroll
    for (int dl = 1; dl < 32; dl <<= 1) {
        const uint32_t upper = (lane & dl) ? 1u : 0u;
#pragma unroll
        for (int k = 0; k < 16; ++k) { const float y = __shfl_xor_sync(0xffffffffu, x[k], dl); x[k] = fadd(y, fneg_if(x[k], upper)); }
    }
    // Zero-bank-conflict XOR-swizzled 16 KiB/half SMEM transpose
    float* exch = sm_exch + rblk * DN_BS;
    const int s4 = ((ltid >> 1) & 3) << 2;
#pragma unroll
    for (int k = 0; k < 16; k += 4)
        *reinterpret_cast<float4*>(&exch[ltid * 16 + (k ^ s4)]) = make_float4(x[k], x[k + 1], x[k + 2], x[k + 3]);
    __syncthreads();
    float a0[8], a1[8];
    const int r_lo = ltid >> 4;
    const int c_swz = (ltid & 15) ^ ((lw & 3) << 2);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        a0[k] = exch[(k * 32 + r_lo) * 16 + c_swz];
        a1[k] = exch[(k * 32 + 16 + r_lo) * 16 + c_swz];
    }
#pragma unroll
    for (int h = 1; h < 8; h <<= 1)
#pragma unroll
        for (int k = 0; k < 8; ++k)
            if (!(k & h)) {
                const float p0 = a0[k], p1 = a0[k + h]; a0[k] = fadd(p0, p1); a0[k + h] = fsub(p0, p1);
                const float q0 = a1[k], q1 = a1[k + h]; a1[k] = fadd(q0, q1); a1[k + h] = fsub(q0, q1);
            }
    float m = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float v0 = fabsf(a0[k]), v1 = fabsf(a1[k]);
        m = fmaxf(m, v0 == v0 ? v0 : __int_as_float(0x7F800000));
        m = fmaxf(m, v1 == v1 ? v1 : __int_as_float(0x7F800000));
    }
    m = warp_max(m);
    if (lane == 0) w_mx[w] = m;
    __syncthreads();
    if (tid == 0) {
        float am = w_mx[0];
#pragma unroll
        for (int i = 1; i < 16; ++i) am = fmaxf(am, w_mx[i]);
        row_am = am;
        float* bmax = reinterpret_cast<float*>(a.scratch + SCR_BMAX);
        bmax[row * 8 + 0] = am;
        bmax[row * 8 + 1] = am;
    }
    __syncthreads();
    const float amax = row_am;
    const bool bad = amax == __int_as_float(0x7F800000);
    const float s = amax > 0.f && !bad ? fdiv(127.f, amax) : 0.f;
    int8_t* dst = const_cast<int8_t*>(a.dn.xq) + size_t(row) * a.dn.ldx + rblk * DN_BS + ltid;
    int sum = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint32_t r0 = f2u(fadd(fmul(bad ? 0.f : a0[k], s), 12582912.f));
        const uint32_t r1 = f2u(fadd(fmul(bad ? 0.f : a1[k], s), 12582912.f));
        dst[k * 512] = int8_t(r0 & 255u);
        dst[k * 512 + 256] = int8_t(r1 & 255u);
        sum += int(int8_t(r0 & 255u)) + int(int8_t(r1 & 255u));
    }
    sum = warp_isum(sum);
    if (lane == 0) w_sum[w] = sum;
    __syncthreads();
    if (tid == 0) {
        int tot = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) tot += w_sum[i];
        int* xsum = reinterpret_cast<int*>(a.scratch + SCR_XSUM);
        xsum[row] = tot;
    }
}

// Single-warp 256-point FWHT + int8 quant reading a.act[row] coherently from global memory.
FQ_DEV void up_rot256_warp_global(const uint16_t* act_row, const uint32_t* isign_up, int8_t* dst_xq, float* dst_amax, int* dst_sum) {
    const int lane = threadIdx.x & 31, base = lane * UP_E;
    const uint32_t sg = isign_up ? (isign_up[base >> 5] >> (base & 31)) : 0u;
    const uint4 u = ld_cg16(act_row + base);
    const uint32_t ww[4] = {u.x, u.y, u.z, u.w};
    float x[UP_E];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        x[2 * i] = fneg_if(bf2f_bits(uint16_t(ww[i])), (sg >> (2 * i)) & 1u);
        x[2 * i + 1] = fneg_if(bf2f_bits(uint16_t(ww[i] >> 16)), (sg >> (2 * i + 1)) & 1u);
    }
#pragma unroll
    for (int h = 1; h < UP_E; h <<= 1)
#pragma unroll
        for (int j = 0; j < UP_E; ++j)
            if (!(j & h)) { const float p0 = x[j], p1 = x[j + h]; x[j] = fadd(p0, p1); x[j + h] = fsub(p0, p1); }
#pragma unroll
    for (int dl = 1; dl < 32; dl <<= 1) {
        const uint32_t upper = (lane & dl) ? 1u : 0u;
#pragma unroll
        for (int j = 0; j < UP_E; ++j) {
            const float y = __shfl_xor_sync(0xffffffffu, x[j], dl);
            x[j] = fadd(y, fneg_if(x[j], upper));
        }
    }
    float m = 0.f;
#pragma unroll
    for (int j = 0; j < UP_E; ++j) {
        const float q = fabsf(x[j]);
        m = fmaxf(m, q == q ? q : __int_as_float(0x7F800000));
    }
    const float amax = warp_max(m);
    const bool bad = amax == __int_as_float(0x7F800000);
    const float s = amax > 0.f && !bad ? fdiv(127.f, amax) : 0.f;
    int sum = 0;
    uint32_t r[UP_E];
#pragma unroll
    for (int j = 0; j < UP_E; ++j) {
        r[j] = f2u(fadd(fmul(bad ? 0.f : x[j], s), 12582912.f));
        sum += int(int8_t(r[j] & 255u));
    }
    *reinterpret_cast<uint2*>(dst_xq + base) = make_uint2(
        __byte_perm(__byte_perm(r[0], r[1], 0x0040), __byte_perm(r[2], r[3], 0x0040), 0x5410),
        __byte_perm(__byte_perm(r[4], r[5], 0x0040), __byte_perm(r[6], r[7], 0x0040), 0x5410));
    sum = warp_isum(sum);
    if (lane == 0) {
        *dst_amax = amax;
        *dst_sum = sum;
    }
}

// Kernel 2 (dn + act + up_rot256 + tail): 2*S_DN down CTAs (WPC = 128/S_DN warps, 1 k-tile/warp, register-direct weights
// preloaded before pdl_wait) + tail_sk tail CTAs. Zero spin-waits, zero weight SMEM.
template <int S_DN, int NT8, bool NOATOM_R1>
FQ_DEV void pdl_dn_body(const Args& a) {
    constexpr int WPC = 128 / S_DN;
    constexpr int PL = 8 * NT8 * RSTR;
    static_assert(128 % S_DN == 0 && WPC >= 1 && WPC <= 8, "S_DN divides 128");
    extern __shared__ __align__(128) int red[];
    __shared__ unsigned s_flag;

    pdl_launch();

    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int bid = blockIdx.x, rows = a.rows;
    const bool is_tail = bid >= 2 * S_DN;
    const int blk = is_tail ? 0 : (bid / S_DN);
    const int sp = is_tail ? 0 : (bid % S_DN);
    const int kt = sp * WPC + w;

    uint32_t wd[64];
    if (is_tail) {
        if (tid < 32 && !(a.flags & 2)) {
            const int task = bid - 2 * S_DN;
            const int sk = a.tail_sk, s = task % sk;
            constexpr int KG = WIDE / 64;
            const int per = KG / sk, g0 = s * per;
            for (int i = lane; i < per * 8; i += 32) {
                const char* at = reinterpret_cast<const char*>(a.tail_w) + (size_t(g0 + i / 8) * 32 + (i / 2) % 4) * 256 + (i % 2) * 128;
                asm volatile("prefetch.global.L2 [%0];" ::"l"(at));
            }
        }
    } else {
        const uint4* wp = reinterpret_cast<const uint4*>(a.dn.w) + (size_t(blk) * 128 + kt) * 16 * 32 + lane;
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            const uint4 v = ldg_stream16(wp + c * 32);
            wd[4 * c] = v.x; wd[4 * c + 1] = v.y; wd[4 * c + 2] = v.z; wd[4 * c + 3] = v.w;
        }
    }

    pdl_wait();

    unsigned* const cnt = reinterpret_cast<unsigned*>(a.scratch);
    if (is_tail) {
        tail_task_w8192_nopf(a, bid - 2 * S_DN, MAXR, reinterpret_cast<float*>(a.scratch + SCR_TPART), cnt + C_TAIL * CS);
        return;
    }

    uint4 bq[NT8];
#pragma unroll
    for (int n = 0; n < NT8; ++n) {
        const int slot = 8 * n + g;
        bq[n] = (slot < rows) ? ld_g16_post(a.dn.xq + size_t(slot) * a.dn.ldx + kt * KSPAN + 16 * t) : make_uint4(0u, 0u, 0u, 0u);
    }
    int acc_r[FJ][NT8][4];
#pragma unroll
    for (int j = 0; j < FJ; ++j)
#pragma unroll
        for (int n = 0; n < NT8; ++n)
#pragma unroll
            for (int r = 0; r < 4; ++r) acc_r[j][n][r] = 0;
#pragma unroll
    for (int f = 0; f < FF; ++f)
#pragma unroll
        for (int j = 0; j < FJ; ++j) {
            uint32_t af[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) af[i] = wd[REG(j, f, i)];
#pragma unroll
            for (int n = 0; n < NT8; ++n) mma_u8(acc_r[j][n], af, f ? bq[n].z : bq[n].x, f ? bq[n].w : bq[n].y);
        }

    int* wred = red + w * PL;
#pragma unroll
    for (int n = 0; n < NT8; ++n)
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int col = 8 * n + 2 * t + c;
            if (col < rows) {
#pragma unroll
                for (int q = 0; q < 4; ++q)
                    *reinterpret_cast<int4*>(wred + col * RSTR + ((16 * g + 4 * q) ^ rsw(col))) =
                        make_int4(acc_r[2 * q][n][c], acc_r[2 * q][n][2 + c], acc_r[2 * q + 1][n][c], acc_r[2 * q + 1][n][2 + c]);
            }
        }
    __syncthreads();

    int* const acc_g = reinterpret_cast<int*>(a.scratch + SCR_ACC);
    const bool use_noatom = NOATOM_R1 && (S_DN <= 32) && (rows == 1);
    if (use_noatom) {
        if (w == 0) {
            int4 vsum = make_int4(0, 0, 0, 0);
#pragma unroll
            for (int k = 0; k < WPC; ++k) {
                const int4 p = *reinterpret_cast<const int4*>(red + k * PL + ((4 * lane) ^ rsw(0)));
                vsum.x += p.x; vsum.y += p.y; vsum.z += p.z; vsum.w += p.w;
            }
            *reinterpret_cast<int4*>(acc_g + sp * 256 + blk * 128 + 4 * lane) = vsum;
        }
    } else {
        for (int n = w; n < rows; n += WPC) {
            int4 vsum = make_int4(0, 0, 0, 0);
#pragma unroll
            for (int k = 0; k < WPC; ++k) {
                const int4 p = *reinterpret_cast<const int4*>(red + k * PL + n * RSTR + ((4 * lane) ^ rsw(n)));
                vsum.x += p.x; vsum.y += p.y; vsum.z += p.z; vsum.w += p.w;
            }
            int* pa = acc_g + n * 256 + blk * 128 + 4 * lane;
            if (vsum.x != 0) red_add(pa, vsum.x);
            if (vsum.y != 0) red_add(pa + 1, vsum.y);
            if (vsum.z != 0) red_add(pa + 2, vsum.z);
            if (vsum.w != 0) red_add(pa + 3, vsum.w);
        }
    }
    __syncthreads();
    if (tid == 0) s_flag = (arrive_acq_rel(cnt + blk * CS, 1u) == unsigned(S_DN - 1)) ? 1u : 0u;
    __syncthreads();
    if (!s_flag) return;
    if (tid == 0) cnt[blk * CS] = 0u;

    const float* const bmax = reinterpret_cast<const float*>(a.scratch + SCR_BMAX);
    const int* const xsum = reinterpret_cast<const int*>(a.scratch + SCR_XSUM);
    const EpiIn de = epi_in(a.dn, blk, 0, a.dn.srow, a.dn.osign);
    if (use_noatom) {
        if (w == 0) {
            int4 v = make_int4(0, 0, 0, 0);
            for (int s = 0; s < S_DN; ++s) {
                int* ap = acc_g + s * 256 + blk * 128 + 4 * lane;
                const int4 p = ld_cg4(ap);
                if (s < CH) st_cg4(ap, make_int4(0, 0, 0, 0));
                v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w;
            }
            uint16_t h[4];
            act_vals_lut(a.dn, de, row_amax_w8192(bmax, 0), ld_cg_i32(xsum), v, h);
            act_store_w8192(a, 0, blk, h);
        }
    } else {
        for (int n = w; n < rows; n += WPC) {
            int* ap = acc_g + n * 256 + blk * 128 + 4 * lane;
            const int4 v = ld_cg4(ap);
            st_cg4(ap, make_int4(0, 0, 0, 0));
            uint16_t h[4];
            act_vals_lut(a.dn, de, row_amax_w8192(bmax, n), ld_cg_i32(xsum + n), v, h);
            act_store_w8192(a, n, blk, h);
        }
    }
    __syncthreads();
    if (tid == 0) s_flag = (arrive_acq_rel(cnt + 2 * CS, 1u) == 1u) ? 1u : 0u;
    __syncthreads();
    if (!s_flag) return;
    if (tid == 0) cnt[2 * CS] = 0u;

    int8_t* const uxq_g = const_cast<int8_t*>(a.dn.xq);
    float* const uamax_g = reinterpret_cast<float*>(uxq_g + CH * LOW);
    int* const usum_g = reinterpret_cast<int*>(uxq_g + CH * LOW + CH * 4);
    for (int n = w; n < rows; n += WPC) {
        up_rot256_warp_global(a.act + n * LOW, a.isign_up, uxq_g + n * LOW, uamax_g + n, usum_g + n);
    }
}

// Kernel 3 (up + fused mix + xsm): 64 CTAs (1 per 128-row up block), 4 warps/CTA (1 k-tile/warp), register-direct weights
// preloaded before pdl_wait. 4th stream arriver per mg runs fused mix + exact-order warp-shuffle xsm.
template <int NT8>
FQ_DEV void pdl_up_body(const Args& a) {
    constexpr int WPC = UP_KT;  // 4
    constexpr int PL = 8 * NT8 * RSTR;
    extern __shared__ __align__(128) int red[];
    __shared__ __align__(16) uint16_t m_usrow[128];
    __shared__ uint32_t m_uos[4];
    __shared__ float u_amax[CH];
    __shared__ int u_sum[CH];
    __shared__ unsigned s_flag;

    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int ub = blockIdx.x, rows = a.rows;
    const int mg = ub % MIXG;

    // Preload static read-only up weights + scales before pdl_wait
    const uint4* wp = reinterpret_cast<const uint4*>(a.up.w) + (size_t(ub) * UP_KT + w) * 16 * 32 + lane;
    uint32_t wd[64];
#pragma unroll
    for (int c = 0; c < 16; ++c) {
        const uint4 v = ldg_stream16(wp + c * 32);
        wd[4 * c] = v.x; wd[4 * c + 1] = v.y; wd[4 * c + 2] = v.z; wd[4 * c + 3] = v.w;
    }
    if (tid < 64) reinterpret_cast<uint32_t*>(m_usrow)[tid] = reinterpret_cast<const uint32_t*>(a.up.srow + ub * 128)[tid];
    if (tid < 4) m_uos[tid] = a.up.osign ? a.up.osign[ub * 4 + tid] : 0u;

    pdl_wait();

    const int8_t* const uxq_g = a.dn.xq;
    const float* const uamax_g = reinterpret_cast<const float*>(uxq_g + CH * LOW);
    const int* const usum_g = reinterpret_cast<const int*>(uxq_g + CH * LOW + CH * 4);
    if (tid < rows) {
        u_amax[tid] = ld_cg_f32(uamax_g + tid);
        u_sum[tid] = ld_cg_i32(usum_g + tid);
    }

    uint4 bq[NT8];
#pragma unroll
    for (int n = 0; n < NT8; ++n) {
        const int slot = 8 * n + g;
        bq[n] = (slot < rows) ? ld_g16_post(uxq_g + size_t(slot) * LOW + w * KSPAN + 16 * t) : make_uint4(0u, 0u, 0u, 0u);
    }
    int acc_r[FJ][NT8][4];
#pragma unroll
    for (int j = 0; j < FJ; ++j)
#pragma unroll
        for (int n = 0; n < NT8; ++n)
#pragma unroll
            for (int r = 0; r < 4; ++r) acc_r[j][n][r] = 0;
#pragma unroll
    for (int f = 0; f < FF; ++f)
#pragma unroll
        for (int j = 0; j < FJ; ++j) {
            uint32_t af[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) af[i] = wd[REG(j, f, i)];
#pragma unroll
            for (int n = 0; n < NT8; ++n) mma_u8(acc_r[j][n], af, f ? bq[n].z : bq[n].x, f ? bq[n].w : bq[n].y);
        }

    int* wred = red + w * PL;
#pragma unroll
    for (int n = 0; n < NT8; ++n)
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int col = 8 * n + 2 * t + c;
            if (col < rows) {
#pragma unroll
                for (int q = 0; q < 4; ++q)
                    *reinterpret_cast<int4*>(wred + col * RSTR + ((16 * g + 4 * q) ^ rsw(col))) =
                        make_int4(acc_r[2 * q][n][c], acc_r[2 * q][n][2 + c], acc_r[2 * q + 1][n][c], acc_r[2 * q + 1][n][2 + c]);
            }
        }
    __syncthreads();

    const EpiIn ue = epi_in(a.up, ub, ub * 128, m_usrow, m_uos);
    for (int n = w; n < rows; n += WPC) {
        int4 vsum = make_int4(0, 0, 0, 0);
#pragma unroll
        for (int k = 0; k < WPC; ++k) {
            const int4 p = *reinterpret_cast<const int4*>(red + k * PL + n * RSTR + ((4 * lane) ^ rsw(n)));
            vsum.x += p.x; vsum.y += p.y; vsum.z += p.z; vsum.w += p.w;
        }
        const float amax = u_amax[n];
        float z[4];
        epi_vals(a.up, ue, amax == __int_as_float(0x7F800000) ? __int_as_float(0x7FFFFFFF) : amax, u_sum[n], vsum, z);
        const int row0 = ub * 128 + 4 * lane;
        *reinterpret_cast<uint2*>(a.up.out + size_t(n) * a.up.ldo + row0) =
            make_uint2(uint32_t(f2bf_bits(z[0])) | (uint32_t(f2bf_bits(z[1])) << 16),
                       uint32_t(f2bf_bits(z[2])) | (uint32_t(f2bf_bits(z[3])) << 16));
    }
    __syncthreads();
    unsigned* const cnt = reinterpret_cast<unsigned*>(a.scratch);
    if (tid == 0) s_flag = (arrive_acq_rel(cnt + (C_MIX + mg) * CS, 1u) == unsigned(SS - 1)) ? 1u : 0u;
    __syncthreads();
    if (!s_flag) return;
    if (tid == 0) cnt[(C_MIX + mg) * CS] = 0u;

    const int d = mg * 128 + w * 32 + lane;
    for (int n = 0; n < rows; ++n) {
        uint16_t uv[SS], nv[SS];
#pragma unroll
        for (int st = 0; st < SS; ++st) {
            const size_t at = (size_t(n) * SS + st) * DM + d;
            uv[st] = ld_cg_u16(a.up.out + at);
            nv[st] = ld_g16_u16_post(a.norm + at);
        }
        float total = 0.0f;
#pragma unroll
        for (int st = 0; st < SS; ++st) total = fadd(total, rbf(fmul(bsig_lut(uv[st]), bf2f_bits(nv[st]))));
        const float mixed = rbf(fmul(total, 0.25f));
        a.mixed[size_t(n) * DM + d] = __bfloat16_as_ushort(__float2bfloat16_rn(mixed));
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < 32; ++k) sum = fadd(sum, __shfl_sync(0xffffffffu, mixed, k));
        if (lane == 0) a.xsm[size_t(n) * (DM / 32) + mg * 4 + w] = sum;
    }
}

// Kernel 3 variant (rows == 1 only, 128 CTAs = 64 up blocks x 2 K-splits, 2 warps/CTA): fills 128 SMs for up.w load.
FQ_DEV void pdl_up_r1_s2_body(const Args& a) {
    constexpr int WPC = 2;
    constexpr int PL = 8 * RSTR;
    extern __shared__ __align__(128) int red[];
    __shared__ __align__(16) uint16_t m_usrow[128];
    __shared__ uint32_t m_uos[4];
    __shared__ unsigned s_flag;

    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int ub = blockIdx.x >> 1, ks = blockIdx.x & 1;
    const int kt = ks * 2 + w;
    const int mg = ub % MIXG;

    const uint4* wp = reinterpret_cast<const uint4*>(a.up.w) + (size_t(ub) * UP_KT + kt) * 16 * 32 + lane;
    uint32_t wd[64];
#pragma unroll
    for (int c = 0; c < 16; ++c) {
        const uint4 v = ldg_stream16(wp + c * 32);
        wd[4 * c] = v.x; wd[4 * c + 1] = v.y; wd[4 * c + 2] = v.z; wd[4 * c + 3] = v.w;
    }
    reinterpret_cast<uint32_t*>(m_usrow)[tid] = reinterpret_cast<const uint32_t*>(a.up.srow + ub * 128)[tid];
    if (tid < 4) m_uos[tid] = a.up.osign ? a.up.osign[ub * 4 + tid] : 0u;

    pdl_wait();

    const int8_t* const uxq_g = a.dn.xq;
    const float* const uamax_g = reinterpret_cast<const float*>(uxq_g + CH * LOW);
    const int* const usum_g = reinterpret_cast<const int*>(uxq_g + CH * LOW + CH * 4);
    const uint4 bq = (g == 0) ? ld_g16_post(uxq_g + kt * KSPAN + 16 * t) : make_uint4(0u, 0u, 0u, 0u);

    int acc_r[FJ][4];
#pragma unroll
    for (int j = 0; j < FJ; ++j)
#pragma unroll
        for (int r = 0; r < 4; ++r) acc_r[j][r] = 0;
#pragma unroll
    for (int f = 0; f < FF; ++f)
#pragma unroll
        for (int j = 0; j < FJ; ++j) {
            uint32_t af[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) af[i] = wd[REG(j, f, i)];
            mma_u8(acc_r[j], af, f ? bq.z : bq.x, f ? bq.w : bq.y);
        }

    int* wred = red + w * PL;
    if (t == 0) {
#pragma unroll
        for (int q = 0; q < 4; ++q)
            *reinterpret_cast<int4*>(wred + ((16 * g + 4 * q) ^ rsw(0))) =
                make_int4(acc_r[2 * q][0], acc_r[2 * q][2], acc_r[2 * q + 1][0], acc_r[2 * q + 1][2]);
    }
    __syncthreads();

    int* const acc_g = reinterpret_cast<int*>(a.scratch + SCR_ACC);
    unsigned* const cnt = reinterpret_cast<unsigned*>(a.scratch);
    const int kcnt_idx = (ub < 32) ? ub : (32 + ub);  // [0..31] and [64..95], disjoint from C_MIX [35..50]
    if (w == 0) {
        int4 vsum = make_int4(0, 0, 0, 0);
#pragma unroll
        for (int k = 0; k < WPC; ++k) {
            const int4 p = *reinterpret_cast<const int4*>(red + k * PL + ((4 * lane) ^ rsw(0)));
            vsum.x += p.x; vsum.y += p.y; vsum.z += p.z; vsum.w += p.w;
        }
        int* pa = acc_g + ub * 128 + 4 * lane;
        if (vsum.x != 0) red_add(pa, vsum.x);
        if (vsum.y != 0) red_add(pa + 1, vsum.y);
        if (vsum.z != 0) red_add(pa + 2, vsum.z);
        if (vsum.w != 0) red_add(pa + 3, vsum.w);
    }
    __syncthreads();
    if (tid == 0) s_flag = (arrive_acq_rel(cnt + kcnt_idx * CS, 1u) == 1u) ? 1u : 0u;
    __syncthreads();
    if (!s_flag) return;
    if (tid == 0) cnt[kcnt_idx * CS] = 0u;
    if (w == 0) {
        int* ap = acc_g + ub * 128 + 4 * lane;
        const int4 vsum = ld_cg4(ap);
        st_cg4(ap, make_int4(0, 0, 0, 0));
        const EpiIn ue = epi_in(a.up, ub, ub * 128, m_usrow, m_uos);
        const float amax = ld_cg_f32(uamax_g);
        float z[4];
        epi_vals(a.up, ue, amax == __int_as_float(0x7F800000) ? __int_as_float(0x7FFFFFFF) : amax, ld_cg_i32(usum_g), vsum, z);
        const int row0 = ub * 128 + 4 * lane;
        *reinterpret_cast<uint2*>(a.up.out + row0) =
            make_uint2(uint32_t(f2bf_bits(z[0])) | (uint32_t(f2bf_bits(z[1])) << 16),
                       uint32_t(f2bf_bits(z[2])) | (uint32_t(f2bf_bits(z[3])) << 16));
    }
    __syncthreads();
    if (tid == 0) s_flag = (arrive_acq_rel(cnt + (C_MIX + mg) * CS, 1u) == unsigned(SS - 1)) ? 1u : 0u;
    __syncthreads();
    if (!s_flag) return;
    if (tid == 0) cnt[(C_MIX + mg) * CS] = 0u;

    for (int sub = 0; sub < 2; ++sub) {
        const int grp = w * 2 + sub;
        const int d = mg * 128 + grp * 32 + lane;
        uint16_t uv[SS], nv[SS];
#pragma unroll
        for (int st = 0; st < SS; ++st) {
            const size_t at = size_t(st) * DM + d;
            uv[st] = ld_cg_u16(a.up.out + at);
            nv[st] = ld_g16_u16_post(a.norm + at);
        }
        float total = 0.0f;
#pragma unroll
        for (int st = 0; st < SS; ++st) total = fadd(total, rbf(fmul(bsig_lut(uv[st]), bf2f_bits(nv[st]))));
        const float mixed = rbf(fmul(total, 0.25f));
        a.mixed[d] = __bfloat16_as_ushort(__float2bfloat16_rn(mixed));
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < 32; ++k) sum = fadd(sum, __shfl_sync(0xffffffffu, mixed, k));
        if (lane == 0) a.xsm[mg * 4 + grp] = sum;
    }
}

}  // namespace fn_hro_w8192

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
extern "C" __global__ void __launch_bounds__(fn_hro_w8192::NT, 2) fn_hc_readout_plain8_w8192(fn_hro::Args a) {
    fn_hro_w8192::readout<tf_fitq::T8>(a);
}
extern "C" __global__ void __launch_bounds__(fn_hro_w8192::NT, 2) fn_hc_readout_v_plain8_w8192(fn_hro::Args a) {
    fn_hro_w8192::readout_v<tf_fitq::T8>(a);
}
extern "C" __global__ void __launch_bounds__(512, 1) fn_hc_w8192_prod(fn_hro::Args a) {
    fn_hro_w8192::pdl_prod_body(a);
}
extern "C" __global__ void __launch_bounds__(128, 3) fn_hc_w8192_dn8_s32(fn_hro::Args a) {
    fn_hro_w8192::pdl_dn_body<32, 1, false>(a);
}
extern "C" __global__ void __launch_bounds__(128, 2) fn_hc_w8192_dn16_s32(fn_hro::Args a) {
    fn_hro_w8192::pdl_dn_body<32, 2, false>(a);
}
extern "C" __global__ void __launch_bounds__(64, 6) fn_hc_w8192_dn8_s64(fn_hro::Args a) {
    fn_hro_w8192::pdl_dn_body<64, 1, false>(a);
}
extern "C" __global__ void __launch_bounds__(64, 4) fn_hc_w8192_dn16_s64(fn_hro::Args a) {
    fn_hro_w8192::pdl_dn_body<64, 2, false>(a);
}
extern "C" __global__ void __launch_bounds__(256, 2) fn_hc_w8192_dn8_s16(fn_hro::Args a) {
    fn_hro_w8192::pdl_dn_body<16, 1, false>(a);
}
extern "C" __global__ void __launch_bounds__(128, 3) fn_hc_w8192_dn8_s32_noatom(fn_hro::Args a) {
    fn_hro_w8192::pdl_dn_body<32, 1, true>(a);
}
extern "C" __global__ void __launch_bounds__(128, 3) fn_hc_w8192_up8(fn_hro::Args a) {
    fn_hro_w8192::pdl_up_body<1>(a);
}
extern "C" __global__ void __launch_bounds__(128, 2) fn_hc_w8192_up16(fn_hro::Args a) {
    fn_hro_w8192::pdl_up_body<2>(a);
}
extern "C" __global__ void __launch_bounds__(64, 6) fn_hc_w8192_up8_s2(fn_hro::Args a) {
    fn_hro_w8192::pdl_up_r1_s2_body(a);
}
#else
extern "C" __global__ void __launch_bounds__(fn_hro_w8192::NT, 2) fn_hc_readout_plain8_w8192(fn_hro::Args a) { (void)a; }
extern "C" __global__ void __launch_bounds__(fn_hro_w8192::NT, 2) fn_hc_readout_v_plain8_w8192(fn_hro::Args a) { (void)a; }
extern "C" __global__ void __launch_bounds__(512, 1) fn_hc_w8192_prod(fn_hro::Args a) { (void)a; }
extern "C" __global__ void __launch_bounds__(128, 3) fn_hc_w8192_dn8_s32(fn_hro::Args a) { (void)a; }
extern "C" __global__ void __launch_bounds__(128, 2) fn_hc_w8192_dn16_s32(fn_hro::Args a) { (void)a; }
extern "C" __global__ void __launch_bounds__(64, 6) fn_hc_w8192_dn8_s64(fn_hro::Args a) { (void)a; }
extern "C" __global__ void __launch_bounds__(64, 4) fn_hc_w8192_dn16_s64(fn_hro::Args a) { (void)a; }
extern "C" __global__ void __launch_bounds__(256, 2) fn_hc_w8192_dn8_s16(fn_hro::Args a) { (void)a; }
extern "C" __global__ void __launch_bounds__(128, 3) fn_hc_w8192_dn8_s32_noatom(fn_hro::Args a) { (void)a; }
extern "C" __global__ void __launch_bounds__(128, 3) fn_hc_w8192_up8(fn_hro::Args a) { (void)a; }
extern "C" __global__ void __launch_bounds__(128, 2) fn_hc_w8192_up16(fn_hro::Args a) { (void)a; }
extern "C" __global__ void __launch_bounds__(64, 6) fn_hc_w8192_up8_s2(fn_hro::Args a) { (void)a; }
#endif
