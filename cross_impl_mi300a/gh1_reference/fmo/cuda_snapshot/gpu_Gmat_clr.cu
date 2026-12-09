#include "static_mixed.cuh"

__global__ void gpu_Gmat_clr(
    double *G_b, double *Gkl_b, int64_t nao, int64_t num_Gkl) {
    const int64_t t0 = threadIdx.x;
    const int64_t b0 = blockIdx.x;
    const int64_t nt = blockDim.x;
    const int64_t gbase = b0 * nao * nao;
    const int64_t klbase = b0 * num_Gkl;
    __threadfence();
    for (int64_t i = t0; i < nao * nao; i += nt) {
        G_b[gbase + i] = 0.0;
    }
    for (int64_t i = t0; i < num_Gkl; i += nt) {
        Gkl_b[klbase + i] = 0.0;
    }
    __syncthreads();
    __threadfence();
}
