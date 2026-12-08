#include <hip/hip_runtime.h>

// COO SpMV kernel. Matrix Market indices are 1-based.
__global__ void spmv(const int* row, const int* col, const double* vals,
                     int nnz, const double* vec, double* res) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < static_cast<size_t>(nnz)) {
        atomicAdd(&res[row[i] - 1], vals[i] * vec[col[i] - 1]);
    }
}
