#include <stddef.h>

// Each thread sums at most eight partial values using a coalesced mapping.
__global__ void reduce_partial(const double* input, double* output, size_t n)
{
    size_t output_index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t output_count = (n + 7) / 8;
    if (output_index >= output_count) return;

    double sum = 0.0;
    for (size_t k = 0; k < 8; ++k) {
        size_t i = output_index + k * output_count;
        if (i < n) sum += input[i];
    }
    output[output_index] = sum;
}
