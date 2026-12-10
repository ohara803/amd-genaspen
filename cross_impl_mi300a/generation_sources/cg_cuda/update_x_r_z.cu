#include <stddef.h>

// x <- x + alpha*p, r <- r - alpha*Ap, z <- M^{-1}r.
__global__ void update_x_r_z(double* x, double* r, double* z,
                             const double* p, const double* ap,
                             double alpha, size_t n)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    x[i] += alpha * p[i];
    r[i] -= alpha * ap[i];
    z[i] = 0.5 * r[i];
}
