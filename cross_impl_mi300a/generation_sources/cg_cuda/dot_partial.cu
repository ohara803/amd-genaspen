#include <stddef.h>

// Each thread computes one partial dot product over at most eight elements.
// Neighboring GPU threads access neighboring elements for each loop iteration.
__global__ void dot_partial(const double* a, const double* b,
                            double* partial, size_t n)
{
    size_t output_index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t output_count = (n + 7) / 8;
    if (output_index >= output_count) return;

    double sum = 0.0;
    for (size_t k = 0; k < 8; ++k) {
        size_t i = output_index + k * output_count;
        if (i < n) sum += a[i] * b[i];
    }
    partial[output_index] = sum;
}
