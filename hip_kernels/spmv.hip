#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK_HIP(call) do { \
    hipError_t error_ = (call); \
    if (error_ != hipSuccess) { \
        std::fprintf(stderr, "HIP error: %s (%s:%d)\n", \
                     hipGetErrorString(error_), __FILE__, __LINE__); \
        std::exit(EXIT_FAILURE); \
    } \
} while (0)

#include "mi300a_power_sampler.hpp"

// COO SpMV port of kernels/spmv/spmv_kernel.cu. Indices remain 1-based.
__global__ void spmv(const int* row, const int* col, const double* vals,
                     int nnz, const double* vec, double* res) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < static_cast<size_t>(nnz)) {
        atomicAdd(&res[row[i] - 1], vals[i] * vec[col[i] - 1]);
    }
}

static long long parse_positive(const char* text, const char* name) {
    char* end = nullptr;
    const long long value = std::strtoll(text, &end, 10);
    if (!text[0] || *end != '\0' || value <= 0) {
        std::fprintf(stderr, "Invalid %s: %s\n", name, text);
        std::exit(EXIT_FAILURE);
    }
    return value;
}

int main(int argc, char** argv) {
    int nnz = 1 << 20;
    int iterations = 10;
    if (argc > 1) nnz = static_cast<int>(parse_positive(argv[1], "nnz"));
    if (argc > 2) iterations = static_cast<int>(parse_positive(argv[2], "iterations"));
    if (argc > 3) {
        std::fprintf(stderr, "Usage: %s [nnz] [iterations]\n", argv[0]);
        return EXIT_FAILURE;
    }

    const int dimension = nnz < (1 << 18) ? nnz : (1 << 18);
    std::vector<int> row(nnz), col(nnz);
    std::vector<double> vals(nnz, 1.0), vec(dimension, 2.0), result(dimension);
    for (int i = 0; i < nnz; ++i) {
        row[i] = i % dimension + 1;
        col[i] = (static_cast<unsigned long long>(i) * 17 % dimension) + 1;
    }

    int *d_row = nullptr, *d_col = nullptr;
    double *d_vals = nullptr, *d_vec = nullptr, *d_result = nullptr;
    CHECK_HIP(hipMalloc(&d_row, sizeof(int) * static_cast<size_t>(nnz)));
    CHECK_HIP(hipMalloc(&d_col, sizeof(int) * static_cast<size_t>(nnz)));
    CHECK_HIP(hipMalloc(&d_vals, sizeof(double) * static_cast<size_t>(nnz)));
    CHECK_HIP(hipMalloc(&d_vec, sizeof(double) * static_cast<size_t>(dimension)));
    CHECK_HIP(hipMalloc(&d_result, sizeof(double) * static_cast<size_t>(dimension)));
    CHECK_HIP(hipMemcpy(d_row, row.data(), sizeof(int) * static_cast<size_t>(nnz), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_col, col.data(), sizeof(int) * static_cast<size_t>(nnz), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_vals, vals.data(), sizeof(double) * static_cast<size_t>(nnz), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_vec, vec.data(), sizeof(double) * static_cast<size_t>(dimension), hipMemcpyHostToDevice));

    const dim3 block(256);
    const dim3 grid((static_cast<unsigned int>(nnz) + block.x - 1) / block.x);
    hipEvent_t start, stop;
    CHECK_HIP(hipEventCreate(&start));
    CHECK_HIP(hipEventCreate(&stop));

    float total_ms = 0.0f;
    Mi300aPowerSampler power_sampler("spmv", static_cast<size_t>(nnz), iterations);
    power_sampler.start();
    for (int iter = 0; iter < iterations; ++iter) {
        CHECK_HIP(hipMemset(d_result, 0, sizeof(double) * static_cast<size_t>(dimension)));
        CHECK_HIP(hipEventRecord(start));
        hipLaunchKernelGGL(spmv, grid, block, 0, 0,
                           d_row, d_col, d_vals, nnz, d_vec, d_result);
        CHECK_HIP(hipGetLastError());
        CHECK_HIP(hipEventRecord(stop));
        CHECK_HIP(hipEventSynchronize(stop));
        float ms = 0.0f;
        CHECK_HIP(hipEventElapsedTime(&ms, start, stop));
        total_ms += ms;
    }
    power_sampler.stop();

    CHECK_HIP(hipMemcpy(result.data(), d_result,
                        sizeof(double) * static_cast<size_t>(dimension),
                        hipMemcpyDeviceToHost));
    double checksum = 0.0;
    for (double value : result) checksum += value;
    const double expected = 2.0 * static_cast<double>(nnz);
    if (!std::isfinite(checksum) || std::fabs(checksum - expected) > expected * 1.0e-12) {
        std::fprintf(stderr, "Verification failed: checksum=%.17g expected=%.17g\n",
                     checksum, expected);
        return EXIT_FAILURE;
    }

    const double seconds = total_ms / 1000.0;
    const double gflops = 2.0 * nnz * iterations / seconds / 1.0e9;
    std::printf("kernel,problem size,iterations,total kernel time [s],avg kernel time [ms],GFLOP/s,TFLOP/s\n");
    std::printf("spmv,%d,%d,%.9f,%.9f,%.9f,%.9f\n", nnz, iterations,
                seconds, total_ms / iterations, gflops, gflops / 1000.0);
    std::printf("SPMV_SUCCESS nnz=%d iterations=%d avg_ms=%.6f GFLOP/s=%.6f checksum=%.0f\n",
                nnz, iterations, total_ms / iterations, gflops, checksum);

    CHECK_HIP(hipEventDestroy(start));
    CHECK_HIP(hipEventDestroy(stop));
    CHECK_HIP(hipFree(d_row));
    CHECK_HIP(hipFree(d_col));
    CHECK_HIP(hipFree(d_vals));
    CHECK_HIP(hipFree(d_vec));
    CHECK_HIP(hipFree(d_result));
    return EXIT_SUCCESS;
}
