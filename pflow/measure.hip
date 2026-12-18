// Adapted from the GH1 PFlow comparison driver. Reuse the project HIP kernels.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

static constexpr int rows = 742793;

static void check(hipError_t value)
{
    if (value != hipSuccess)
        throw std::runtime_error(hipGetErrorString(value));
}

template<class T>
std::vector<T> read_prefix(const std::string &file, size_t count)
{
    std::vector<T> result(count);
    std::ifstream input(file, std::ios::binary);
    if (!input.read(reinterpret_cast<char *>(result.data()), count * sizeof(T)))
        throw std::runtime_error("Invalid COO input: " + file);
    return result;
}

template<class T>
T *upload(const std::vector<T> &values)
{
    T *buffer;
    check(hipMalloc(&buffer, values.size() * sizeof(T)));
    check(hipMemcpy(buffer, values.data(), values.size() * sizeof(T), hipMemcpyHostToDevice));
    return buffer;
}

#include "coo_kernels.hpp"

int main(int argc, char **argv)
{
    try {
        if (argc != 6)
            throw std::runtime_error("Usage: pflow_hip INPUT_DIR spmv|spmm NNZ SECONDS MARKER_PREFIX");
        const std::string input = argv[1], kernel = argv[2], marker = argv[5];
        const int n = std::stoi(argv[3]);
        const double seconds = std::stod(argv[4]);
        if (n <= 0 || n > 37138461 || !std::isfinite(seconds) || seconds < 2 ||
            (kernel != "spmv" && kernel != "spmm"))
            throw std::runtime_error("Invalid case");
        const int width = kernel == "spmv" ? 1 : 1024;
        const size_t count = size_t(rows) * width;
        auto row = read_prefix<int32_t>(input + "/row.i32", n);
        auto col = read_prefix<int32_t>(input + "/col.i32", n);
        auto val = read_prefix<double>(input + "/vals.f64", n);
        std::vector<double> sum(rows), magnitude(rows);
        for (int i = 0; i < n; ++i) {
            sum.at(row[i]-1) += val[i];
            magnitude.at(row[i]-1) += std::abs(val[i]);
        }
        auto drow = upload(row);
        auto dcol = upload(col);
        auto dval = upload(val);
        auto x = upload(std::vector<double>(count, 1.0));
        double *y;
        check(hipMalloc(&y, count*sizeof(double)));
        hipStream_t stream;
        hipEvent_t start, stop;
        check(hipStreamCreate(&stream));
        check(hipEventCreate(&start));
        check(hipEventCreate(&stop));
        auto reset = [&] {
            check(hipMemsetAsync(y, 0, count*sizeof(double), stream));
            check(hipStreamSynchronize(stream));
        };
        auto launch = [&] {
            const int blocks = (n + 255)/256;
            if (width == 1)
                spmv<<<blocks, 256, 0, stream>>>(drow, dcol, dval, n, x, y);
            else
                spmm<<<blocks, 256, 0, stream>>>(drow, dcol, dval, n, x, y);
            check(hipGetLastError());
        };
        reset();
        launch();
        check(hipStreamSynchronize(stream));
        if (width == 1) {
            std::vector<double> observed_all(rows);
            check(hipMemcpy(observed_all.data(), y, rows*sizeof(double), hipMemcpyDeviceToHost));
            for (int r=0; r<rows; ++r)
                if (!std::isfinite(observed_all[r]) || std::abs(observed_all[r]-sum[r]) > 1e-11*std::max(1.,magnitude[r]))
                    throw std::runtime_error("Incorrect SpMV result");
        }
        std::vector<double> observed(width);
        for (int r = 0; r < rows; r += 11790) {
            check(hipMemcpy(observed.data(), y + size_t(r)*width, width*sizeof(double), hipMemcpyDeviceToHost));
            for (double actual : observed)
                if (!std::isfinite(actual) || std::abs(actual-sum[r]) > 1e-11 * std::max(1., magnitude[r]))
                    throw std::runtime_error("Incorrect SpMV/SpMM output");
        }

        double total_ms = 0;
        int iterations = 0;
        std::ofstream(marker + ".start").close();
        const auto wall_start = std::chrono::steady_clock::now();
        do {
            reset();
            check(hipEventRecord(start, stream));
            launch();
            check(hipEventRecord(stop, stream));
            check(hipEventSynchronize(stop));
            float elapsed_ms;
            check(hipEventElapsedTime(&elapsed_ms, start, stop));
            total_ms += elapsed_ms;
            ++iterations;
        } while (iterations < 5 ||
                 std::chrono::duration<double>(std::chrono::steady_clock::now()-wall_start).count() < seconds);
        std::ofstream(marker + ".stop").close();
        if (!(total_ms > 0))
            throw std::runtime_error("No elapsed GPU time");
        std::cout << iterations << ',' << std::setprecision(12) << total_ms / iterations << '\n';
        check(hipEventDestroy(start));
        check(hipEventDestroy(stop));
        check(hipStreamDestroy(stream));
        for (void *ptr : {static_cast<void *>(drow), static_cast<void *>(dcol), static_cast<void *>(dval),
                          static_cast<void *>(x), static_cast<void *>(y)})
            check(hipFree(ptr));
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
