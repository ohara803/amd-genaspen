// HIP kernel-only source.
#include <hip/hip_runtime.h>

__global__ void dot(double* a, double* b, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    double sum = 0.0;
    if (i < n) {
        sum += a[i] * b[i];
        b[i] = sum;
    }
}
