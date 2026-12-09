#include "static_mixed.cuh"

__global__ void gpu_Gmat_add(double *G_d, const double *G_b, int64_t nao) {
    const int64_t t0 = threadIdx.x;
    const int64_t b0 = blockIdx.x;
    const int64_t nt = blockDim.x;
    const int64_t nb = gridDim.x;
    __syncthreads();
    __threadfence();
    const int64_t stride = nt * nb;
    const int64_t n2 = nao * nao;
    for (int64_t i = t0 + b0 * nt; i < n2; i += stride) {
        double total = 0.0;
        for (int64_t j = 0; j < nb; ++j) {
            total += G_b[j * n2 + i];
        }
        G_d[i] = total;
    }
    __syncthreads();
    __threadfence();
}
