#include <amd_smi/amdsmi.h>
#include <hip/hip_runtime.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#define CHECK_HIP(call) do { \
    const hipError_t e = (call); \
    if (e != hipSuccess) { \
        std::fprintf(stderr, "HIP error: %s: %s\n", #call, hipGetErrorString(e)); \
        std::exit(EXIT_FAILURE); \
    } \
} while (0)

#define CHECK_SMI(call) do { \
    const amdsmi_status_t s = (call); \
    if (s != AMDSMI_STATUS_SUCCESS) { \
        std::fprintf(stderr, "AMD SMI error: %s (status=%d)\n", #call, (int)s); \
        std::exit(EXIT_FAILURE); \
    } \
} while (0)

using Clock = std::chrono::steady_clock;
constexpr int kRepeats = 6;
constexpr int kPhases = 4 * kRepeats + 1;
constexpr auto kPhaseDuration = std::chrono::seconds(5);
constexpr auto kObserverInterval = std::chrono::milliseconds(500);
constexpr auto kTargetInterval = std::chrono::milliseconds(50);

enum class Condition : int { Control = 0, Power = 1, Telemetry = 2 };

struct ExtraStats {
    std::uint64_t calls = 0;
    std::uint64_t cpu_ns = 0;
    std::uint64_t wall_ns = 0;
};

struct PowerSample {
    int scenario;
    int phase;
    int condition;
    double offset_ms;
    double power_w;
};

__global__ void axpy_kernel(const double* x, double* y, std::size_t n) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = 2.5 * x[i] + y[i];
}

static std::uint64_t thread_cpu_ns() {
    timespec ts{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) != 0) {
        std::perror("clock_gettime");
        std::exit(EXIT_FAILURE);
    }
    return static_cast<std::uint64_t>(ts.tv_sec) * 1000000000ULL + ts.tv_nsec;
}

static const char* condition_name(Condition c) {
    switch (c) {
        case Condition::Control: return "control";
        case Condition::Power: return "power_50ms";
        case Condition::Telemetry: return "power_temp_50ms";
    }
    return "unknown";
}

static Condition phase_condition(int phase) {
    if (phase % 4 == 1) return Condition::Power;
    if (phase % 4 == 3) return Condition::Telemetry;
    return Condition::Control;
}

static amdsmi_processor_handle find_smi_gpu(int hip_gpu) {
    char pci[64] = {};
    CHECK_HIP(hipDeviceGetPCIBusId(pci, sizeof(pci), hip_gpu));
    unsigned long long domain = 0;
    unsigned bus = 0, device = 0, function = 0;
    if (std::sscanf(pci, "%llx:%x:%x.%x", &domain, &bus, &device, &function) != 4) {
        std::fprintf(stderr, "Cannot parse PCI BDF: %s\n", pci);
        std::exit(EXIT_FAILURE);
    }
    amdsmi_bdf_t bdf{};
    bdf.bdf.domain_number = domain;
    bdf.bdf.bus_number = bus;
    bdf.bdf.device_number = device;
    bdf.bdf.function_number = function;
    amdsmi_processor_handle gpu = nullptr;
    CHECK_SMI(amdsmi_get_processor_handle_from_bdf(bdf, &gpu));
    std::fprintf(stderr, "Measurement target: HIP GPU %d / PCI %s\n", hip_gpu, pci);
    return gpu;
}

static double read_power(amdsmi_processor_handle gpu) {
    amdsmi_power_info_t p{};
    CHECK_SMI(amdsmi_get_power_info(gpu, &p));
    if (p.current_socket_power == UINT32_MAX) {
        std::fprintf(stderr, "current_socket_power is unsupported\n");
        std::exit(EXIT_FAILURE);
    }
    return static_cast<double>(p.current_socket_power);
}

static void read_temperature(amdsmi_processor_handle gpu) {
    amdsmi_gpu_metrics_t metrics{};
    CHECK_SMI(amdsmi_get_gpu_metrics_info(gpu, &metrics));
}

static void run_scenario(int scenario, bool loaded, amdsmi_processor_handle gpu,
                         std::mutex& smi_mutex, std::vector<PowerSample>& samples,
                         std::array<ExtraStats, kPhases>& stats,
                         std::array<std::atomic<std::uint64_t>, kPhases>& launches,
                         double* x, double* y, std::size_t n) {
    std::atomic<int> phase{-1};
    std::atomic<int> condition{0};
    std::atomic<std::int64_t> phase_start_ns{0};
    std::atomic<bool> done{false};
    std::condition_variable control_cv;
    std::mutex control_mutex;

    auto ns_since_epoch = [](Clock::time_point t) {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count();
    };

    std::thread observer([&]() {
        auto next = Clock::now();
        while (!done.load(std::memory_order_acquire)) {
            next += kObserverInterval;
            const auto t0 = Clock::now();
            double power = 0.0;
            {
                std::lock_guard<std::mutex> lock(smi_mutex);
                power = read_power(gpu);
            }
            const auto t1 = Clock::now();
            const int p = phase.load(std::memory_order_acquire);
            const auto start_ns = phase_start_ns.load(std::memory_order_acquire);
            if (p >= 0 && p < kPhases) {
                const auto midpoint_ns = (ns_since_epoch(t0) + ns_since_epoch(t1)) / 2;
                samples.push_back({scenario, p, condition.load(std::memory_order_acquire),
                                   (midpoint_ns - start_ns) / 1.0e6, power});
            }
            std::this_thread::sleep_until(next);
        }
    });

    std::thread extra([&]() {
        auto next = Clock::now();
        while (!done.load(std::memory_order_acquire)) {
            const int p = phase.load(std::memory_order_acquire);
            const auto c = static_cast<Condition>(condition.load(std::memory_order_acquire));
            if (p < 0 || c == Condition::Control) {
                std::unique_lock<std::mutex> lock(control_mutex);
                control_cv.wait(lock, [&]() {
                    return done.load(std::memory_order_acquire) ||
                           (phase.load(std::memory_order_acquire) >= 0 &&
                            condition.load(std::memory_order_acquire) !=
                                static_cast<int>(Condition::Control));
                });
                next = Clock::now();
                continue;
            }
            next += kTargetInterval;
            const auto wall0 = Clock::now();
            const auto cpu0 = thread_cpu_ns();
            {
                std::lock_guard<std::mutex> lock(smi_mutex);
                (void)read_power(gpu);
                if (c == Condition::Telemetry) read_temperature(gpu);
            }
            const auto cpu1 = thread_cpu_ns();
            const auto wall1 = Clock::now();
            if (p == phase.load(std::memory_order_acquire)) {
                ++stats[p].calls;
                stats[p].cpu_ns += cpu1 - cpu0;
                stats[p].wall_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(wall1 - wall0).count();
            }
            const auto now = Clock::now();
            while (next <= now) next += kTargetInterval;
            std::this_thread::sleep_until(next);
        }
    });

    std::thread worker;
    if (loaded) {
        worker = std::thread([&]() {
            constexpr unsigned threads = 256;
            const unsigned blocks = static_cast<unsigned>((n + threads - 1) / threads);
            while (!done.load(std::memory_order_acquire)) {
                const int p = phase.load(std::memory_order_acquire);
                hipLaunchKernelGGL(axpy_kernel, dim3(blocks), dim3(threads), 0, 0, x, y, n);
                CHECK_HIP(hipGetLastError());
                CHECK_HIP(hipDeviceSynchronize());
                if (p >= 0 && p < kPhases && p == phase.load(std::memory_order_acquire)) {
                    launches[p].fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }

    std::this_thread::sleep_for(std::chrono::seconds(5));
    for (int p = 0; p < kPhases; ++p) {
        const auto start = Clock::now();
        phase_start_ns.store(ns_since_epoch(start), std::memory_order_release);
        condition.store(static_cast<int>(phase_condition(p)), std::memory_order_release);
        phase.store(p, std::memory_order_release);
        control_cv.notify_one();
        std::fprintf(stderr, "scenario=%s phase=%d condition=%s\n",
                     loaded ? "load" : "idle", p, condition_name(phase_condition(p)));
        std::this_thread::sleep_until(start + kPhaseDuration);
    }
    phase.store(-1, std::memory_order_release);
    done.store(true, std::memory_order_release);
    control_cv.notify_one();
    observer.join();
    extra.join();
    if (worker.joinable()) worker.join();
}

int main() {
    CHECK_HIP(hipSetDevice(0));
    CHECK_SMI(amdsmi_init(AMDSMI_INIT_AMD_GPUS));
    const auto gpu = find_smi_gpu(0);
    std::mutex smi_mutex;

    constexpr std::size_t n = 67'108'864;
    const std::size_t bytes = n * sizeof(double);
    double* x = nullptr;
    double* y = nullptr;
    CHECK_HIP(hipMalloc(&x, bytes));
    CHECK_HIP(hipMalloc(&y, bytes));
    CHECK_HIP(hipMemset(x, 0, bytes));
    CHECK_HIP(hipMemset(y, 0, bytes));

    std::vector<PowerSample> samples;
    samples.reserve(4096);
    std::array<std::array<ExtraStats, kPhases>, 2> stats{};
    std::array<std::array<std::atomic<std::uint64_t>, kPhases>, 2> launches{};
    for (auto& scenario : launches) for (auto& count : scenario) count.store(0);

    run_scenario(0, false, gpu, smi_mutex, samples, stats[0], launches[0], x, y, n);
    run_scenario(1, true, gpu, smi_mutex, samples, stats[1], launches[1], x, y, n);

    std::ofstream power_out("overhead_power.csv");
    power_out << "scenario,phase,condition,offset_ms,power_W\n" << std::fixed << std::setprecision(3);
    for (const auto& s : samples) {
        power_out << (s.scenario ? "load" : "idle") << ',' << s.phase << ','
                  << condition_name(static_cast<Condition>(s.condition)) << ','
                  << s.offset_ms << ',' << s.power_w << '\n';
    }

    std::ofstream stats_out("overhead_calls.csv");
    stats_out << "scenario,phase,condition,calls,cpu_ns,wall_ns,gpu_launches\n";
    for (int scenario = 0; scenario < 2; ++scenario) {
        for (int p = 0; p < kPhases; ++p) {
            const auto& s = stats[scenario][p];
            stats_out << (scenario ? "load" : "idle") << ',' << p << ','
                      << condition_name(phase_condition(p)) << ',' << s.calls << ','
                      << s.cpu_ns << ',' << s.wall_ns << ','
                      << launches[scenario][p].load() << '\n';
        }
    }

    CHECK_HIP(hipFree(x));
    CHECK_HIP(hipFree(y));
    CHECK_SMI(amdsmi_shut_down());
    std::puts("POWER_OVERHEAD_BENCHMARK_SUCCESS");
    return EXIT_SUCCESS;
}
