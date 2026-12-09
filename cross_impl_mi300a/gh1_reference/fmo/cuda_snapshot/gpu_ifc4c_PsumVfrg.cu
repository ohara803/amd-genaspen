#include "static_mixed.cuh"

__global__ void gpu_ifc4c_PsumVfrg(int64_t nao, double *V, double *VP) {
    const int64_t t0 = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nt = (int64_t)gridDim.x * blockDim.x;
    const int64_t ntri = (nao * nao + nao) / 2;
    __threadfence();
    for (int64_t i = t0; i < ntri; i += nt) {
        VP[i] += V[i];
        V[i] = 0.0;
    }
    __syncthreads();
    __threadfence();
}
