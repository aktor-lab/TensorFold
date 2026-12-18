// FITQ activation producer instances (fitq_rot.cuh): tf_fitq_rot_<rot_in>_<E>, E values a thread.
#include "fitq_rot.cuh"

// Threads a block at most: E 8 serves D <= 8192, E 16 D <= 16384 (one block of 2048 on 128 threads), E 64 (blocks of
#define TF_FITQ_ROT(BS, E, MAXT)                                                                                        \
    extern "C" __global__ void __launch_bounds__(MAXT) tf_fitq_rot_##BS##_##E(const uint16_t* in, int ldi, int d,         \
            const uint32_t* isign, const int* sidx, int sstride, int8_t* xq, int ldq, float* xamax, int* xsum) {         \
        tf_fitq::fitq_pdl_wait();                                                                                        \
        tf_fitq::fitq_pdl_launch();                                                                                      \
        tf_fitq::rot_row<E, BS>(blockIdx.x, threadIdx.x, blockDim.x, tf_fitq::fitq_pdl_dep(in), ldi, d, isign,          \
                                sidx ? tf_fitq::fitq_pdl_dep(sidx) : nullptr, sstride, xq, ldq, xamax, xsum);            \
    }
#define TF_FITQ_ROT_NARROW(BS) TF_FITQ_ROT(BS, 8, 1024) TF_FITQ_ROT(BS, 16, 1024) TF_FITQ_ROT(BS, 128, 256)
TF_FITQ_ROT_NARROW(1) TF_FITQ_ROT_NARROW(2) TF_FITQ_ROT_NARROW(4) TF_FITQ_ROT_NARROW(8) TF_FITQ_ROT_NARROW(16)
TF_FITQ_ROT_NARROW(32) TF_FITQ_ROT_NARROW(64) TF_FITQ_ROT_NARROW(128) TF_FITQ_ROT_NARROW(256) TF_FITQ_ROT_NARROW(512)
TF_FITQ_ROT_NARROW(1024)
TF_FITQ_ROT(2048, 8, 1024) TF_FITQ_ROT(2048, 16, 128) TF_FITQ_ROT(2048, 64, 256) TF_FITQ_ROT(2048, 128, 256)
TF_FITQ_ROT(4096, 32, 128) TF_FITQ_ROT(4096, 128, 256)

// The producer of 1-16 rows spread over their Hadamard blocks (rot_spread): CTA r nb + b runs block b of row r, nb a
#define TF_FITQ_ROT_SPREAD(BS, E)                                                                                     \
    extern "C" __global__ void __launch_bounds__(BS / E) tf_fitq_rot_spread_##BS##_##E(const uint16_t* in, int ldi, int nb, \
            const uint32_t* isign, int8_t* xq, int ldq, float* xamax, int* xsum, unsigned* scr) {                     \
        tf_fitq::rot_spread<E, BS>(blockIdx.x / nb, blockIdx.x % nb, nb, threadIdx.x, in, ldi, isign, xq, ldq, xamax, xsum, scr); \
    }
TF_FITQ_ROT_SPREAD(512, 8) TF_FITQ_ROT_SPREAD(2048, 8)

struct RotMulti256 {
    const uint16_t* in[4];
    const uint32_t* isign[4];
    int8_t* xq[4];
    float* xamax[4];
    int* xsum[4];
    int n, ldi, d, ldq;
};

// Multi-input/multi-sign rot_256_8 producer: blockIdx.y selects slot [0..m.n), blockIdx.x selects row.
extern "C" __global__ void __launch_bounds__(1024) tf_fitq_rot_multi_256_8(const __grid_constant__ RotMulti256 m) {
    const int k = blockIdx.y;
    if (k >= m.n) return;
    tf_fitq::fitq_pdl_wait();
    tf_fitq::fitq_pdl_launch();
    tf_fitq::rot_row<8, 256>(blockIdx.x, threadIdx.x, blockDim.x, tf_fitq::fitq_pdl_dep(m.in[k]), m.ldi, m.d, m.isign[k], nullptr, 0, m.xq[k], m.ldq, m.xamax[k], m.xsum[k]);
}

// Multi-input/multi-sign rot_512_8 producer: blockIdx.y selects slot [0..m.n), blockIdx.x selects row.
extern "C" __global__ void __launch_bounds__(1024) tf_fitq_rot_multi_512_8(const __grid_constant__ RotMulti256 m) {
    const int k = blockIdx.y;
    if (k >= m.n) return;
    tf_fitq::fitq_pdl_wait();
    tf_fitq::fitq_pdl_launch();
    tf_fitq::rot_row<8, 512>(blockIdx.x, threadIdx.x, blockDim.x, tf_fitq::fitq_pdl_dep(m.in[k]), m.ldi, m.d, m.isign[k], nullptr, 0, m.xq[k], m.ldq, m.xamax[k], m.xsum[k]);
}

struct RotPairMulti4096 {
    const uint16_t* in_lo;
    const uint16_t* in_hi;
    const uint32_t* isign[3];
    int8_t* xq[3];
    float* xamax[3];
    int* xsum[3];
    int n, ld_lo, ld_hi, ldq;
};

// Split-input multi-sign rot_4096_32 producer: reads [in_lo[row], in_hi[row]] (2048 + 2048 bf16)
// directly for up to 3 distinct sign vectors in one launch (blockIdx.y = slot [0..m.n), blockIdx.x = row).
extern "C" __global__ void __launch_bounds__(128) tf_fitq_rot_pair_multi_4096_32(const __grid_constant__ RotPairMulti4096 m) {
    const int k = blockIdx.y;
    if (k >= m.n) return;
    tf_fitq::fitq_pdl_wait();
    tf_fitq::fitq_pdl_launch();
    tf_fitq::rot_row_pair_4096_32(
        blockIdx.x, threadIdx.x,
        tf_fitq::fitq_pdl_dep(m.in_lo), m.ld_lo,
        tf_fitq::fitq_pdl_dep(m.in_hi), m.ld_hi,
        m.isign[k], m.xq[k], m.ldq, m.xamax[k], m.xsum[k]);
}
