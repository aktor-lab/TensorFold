// Planted contract controls for Qwen4 zero-spin BF16 hyper-connection decode kernels.
#pragma once

#define TF_HC_BF16_BODY_ONLY
#include "flashnext_hc_bf16.cuh"
#undef TF_HC_BF16_BODY_ONLY

extern "C" __global__ void __launch_bounds__(256, 4) tf_ctl_hc_bf16_wbn_q4(
    __nv_bfloat16* __restrict__ H, __nv_bfloat16* __restrict__ HOUT, float* __restrict__ PSS,
    const void* __restrict__ BR, const __nv_bfloat16* __restrict__ INJ,
    const float* __restrict__ Y, const float* __restrict__ WTS,
    const float* __restrict__ SCALE, __nv_bfloat16* __restrict__ NORM,
    long long RS, float eps, int wb_mode, int TOPK, int SLOTS, int WORLD) {
    fn_hc_bf16::wbn_body<2048, true>(H, HOUT, PSS, BR, INJ, Y, WTS, SCALE, NORM, RS, eps, wb_mode, TOPK, SLOTS, WORLD);
}

extern "C" __global__ void __launch_bounds__(32, 8) tf_ctl_hc_bf16_dn8_act_q4(
    const __nv_bfloat16* __restrict__ NORM, const unsigned char* __restrict__ W_DN,
    __nv_bfloat16* __restrict__ ACT, float* __restrict__ XS, __nv_bfloat16* __restrict__ INJ,
    float* __restrict__ PART, unsigned* __restrict__ CNT, int M, int has_inj) {
    fn_hc_bf16::dn8_body<2048, 256, true, true>(NORM, W_DN, ACT, XS, INJ, PART, CNT, M, has_inj);
}

extern "C" __global__ void __launch_bounds__(32, 8) tf_ctl_hc_bf16_dn8_q4(
    const __nv_bfloat16* __restrict__ NORM, const unsigned char* __restrict__ W_DN,
    float* __restrict__ PART, int M, int has_inj) {
    fn_hc_bf16::dn8_body<2048, 256, false, true>(NORM, W_DN, nullptr, nullptr, nullptr, PART, nullptr, M, has_inj);
}

extern "C" __global__ void __launch_bounds__(64, 4) tf_ctl_hc_bf16_dn16_q4(
    const __nv_bfloat16* __restrict__ NORM, const unsigned char* __restrict__ W_DN,
    float* __restrict__ PART, int M, int has_inj) {
    fn_hc_bf16::dn16_body<2048, 256, true>(NORM, W_DN, PART, M, has_inj);
}

extern "C" __global__ void __launch_bounds__(128, 4) tf_ctl_hc_bf16_up32_mix_q4(
    const __nv_bfloat16* __restrict__ ACT, const unsigned char* __restrict__ W_UP,
    const __nv_bfloat16* __restrict__ NORM, __nv_bfloat16* __restrict__ UP,
    __nv_bfloat16* __restrict__ MIXED, float* __restrict__ XSM,
    unsigned* __restrict__ CNT, int M) {
    fn_hc_bf16::up32_body<2048, 256, true, true>(ACT, W_UP, NORM, UP, MIXED, XSM, CNT, M);
}

extern "C" __global__ void __launch_bounds__(128, 4) tf_ctl_hc_bf16_up32_q4(
    const __nv_bfloat16* __restrict__ ACT, const unsigned char* __restrict__ W_UP,
    __nv_bfloat16* __restrict__ UP, int M) {
    fn_hc_bf16::up32_body<2048, 256, false, true>(ACT, W_UP, nullptr, UP, nullptr, nullptr, nullptr, M);
}
