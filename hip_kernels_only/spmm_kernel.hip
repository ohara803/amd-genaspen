#include <hip/hip_runtime.h>

constexpr int NUM_VECS = 1024;

// COO SpMM kernel. Matrix Market indices are 1-based.
__global__ void spmm(const int* row, const int* col, const double* vals,
                     int nnz, const double* matrix, double* result) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < static_cast<size_t>(nnz)) {
        const int source = col[i] - 1;
        const int target = row[i] - 1;
        for (int j = 0; j < NUM_VECS; ++j) {
            atomicAdd(&result[static_cast<size_t>(target) * NUM_VECS + j],
                      vals[i] * matrix[static_cast<size_t>(source) * NUM_VECS + j]);
        }
    }
}
