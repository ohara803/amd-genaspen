#include <stddef.h>

// Matrix-vector product Ap, implemented as a 1D three-point stencil.
__global__ void stencil_ap(const double* p, double* ap, size_t n)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    if (i == 0) {
        ap[i] = 2.0 * p[i] - p[i + 1];
    } else if (i + 1 == n) {
        ap[i] = 2.0 * p[i] - p[i - 1];
    } else {
        ap[i] = 2.0 * p[i] - p[i - 1] - p[i + 1];
    }
}
