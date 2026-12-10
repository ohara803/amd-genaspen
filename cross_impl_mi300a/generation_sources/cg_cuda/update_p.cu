#include <stddef.h>

// p <- z + beta*p.
__global__ void update_p(double* p, const double* z, double beta, size_t n)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = z[i] + beta * p[i];
}
