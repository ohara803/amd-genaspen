#define main gemm_regular_main
#include "../hip_kernels/gemm.hip"
#undef main

static long long cpu_ns(clockid_t clock) {
    timespec t{};
    if (clock_gettime(clock, &t) != 0) {
        std::perror("clock_gettime");
        std::exit(EXIT_FAILURE);
    }
    return t.tv_sec * 1000000000LL + t.tv_nsec;
}

int main(int argc, char** argv) {
    CHECK_HIP(hipSetDevice(0));
    if (argc == 2 && std::string(argv[1]) == "--device") {
        char pci[64]{};
        CHECK_HIP(hipDeviceGetPCIBusId(pci, sizeof(pci), 0));
        std::puts(pci);
        return EXIT_SUCCESS;
    }

    const std::string mode = argc > 1 ? argv[1] : "";
    if (argc != 4 || (mode != "off" && mode != "on")) {
        std::fprintf(stderr, "Usage: %s off|on N seconds\n", argv[0]);
        return EXIT_FAILURE;
    }
    const size_t n = parse_positive_ull(argv[2], "N");
    const auto duration = std::chrono::seconds(parse_positive_ull(argv[3], "seconds"));

    GemmWorkload workload;
    workload.buffers.allocate(GemmWorkload::array_counts(n));
    workload.configure(n);
    hipEvent_t start{}, stop{};
    CHECK_HIP(hipEventCreate(&start));
    CHECK_HIP(hipEventCreate(&stop));

    const auto run_gemm = [&]() {
        CHECK_HIP(hipEventRecord(start));
        workload.launch(n);
        CHECK_HIP(hipGetLastError());
        CHECK_HIP(hipDeviceSynchronize());
        CHECK_HIP(hipEventRecord(stop));
        CHECK_HIP(hipEventSynchronize(stop));
        float ms = 0.0f;
        CHECK_HIP(hipEventElapsedTime(&ms, start, stop));
        return ms;
    };

    amdsmi_processor_handle gpu = nullptr;
    TempSource temperature = TempSource::NONE;
    if (mode == "on") {
        CHECK_SMI(amdsmi_init(AMDSMI_INIT_AMD_GPUS));
        gpu = find_smi_gpu(0);
        temperature = find_temperature_source(gpu);
        std::fprintf(stderr, "Temperature source: %s\n", temperature_source_name(temperature));
    }

    const auto warmup_end = BenchmarkClock::now() + std::chrono::seconds(3);
    do {
        run_gemm();
    } while (BenchmarkClock::now() < warmup_end);

    std::vector<TelemetrySample> samples;
    if (gpu) samples.reserve(4096);
    std::atomic<bool> ready{false}, sampling{false}, finished{false};
    BenchmarkClock::time_point begin;
    long long sampler_cpu_ns = 0;
    std::thread sampler;
    if (gpu) {
        sampler = std::thread([&]() {
            ready.store(true, std::memory_order_release);
            while (!sampling.load(std::memory_order_acquire)) std::this_thread::yield();
            const auto cpu_start = cpu_ns(CLOCK_THREAD_CPUTIME_ID);
            auto next = begin;
            while (!finished.load(std::memory_order_acquire)) {
                const auto t0 = BenchmarkClock::now();
                amdsmi_power_info_t p{};
                const auto status = amdsmi_get_power_info(gpu, &p);
                const double temp = read_temperature(gpu, temperature);
                const auto t1 = BenchmarkClock::now();
                const double power = status == AMDSMI_STATUS_SUCCESS && p.current_socket_power != UINT32_MAX
                    ? static_cast<double>(p.current_socket_power) : std::nan("");
                const auto timestamp = t0 + (t1 - t0) / 2;
                samples.push_back({
                    std::chrono::duration<double, std::milli>(timestamp - begin).count(), power, temp
                });
                next += kPollInterval;
                while (next <= t1) next += kPollInterval;
                std::this_thread::sleep_until(next);
            }
            sampler_cpu_ns = cpu_ns(CLOCK_THREAD_CPUTIME_ID) - cpu_start;
        });
        while (!ready.load(std::memory_order_acquire)) std::this_thread::yield();
    }

    std::puts("measuring");
    std::fflush(stdout);
    const auto process_start = cpu_ns(CLOCK_PROCESS_CPUTIME_ID);
    const auto start_ns = cpu_ns(CLOCK_MONOTONIC);
    begin = BenchmarkClock::now();
    sampling.store(true, std::memory_order_release);
    size_t launches = 0;
    double total_ms = 0;
    do {
        total_ms += run_gemm();
        ++launches;
    } while (BenchmarkClock::now() - begin < duration);
    const auto end_ns = cpu_ns(CLOCK_MONOTONIC);
    const auto process_cpu_ns = cpu_ns(CLOCK_PROCESS_CPUTIME_ID) - process_start;
    finished.store(true, std::memory_order_release);
    if (sampler.joinable()) {
        sampler.join();
        CHECK_SMI(amdsmi_shut_down());
    }

    double output = 0;
    CHECK_HIP(hipMemcpy(&output, workload.buffers.device[2], sizeof(output), hipMemcpyDeviceToHost));
    const double expected = 0.25 * n * (n - 1);
    if (output != expected) {
        std::fprintf(stderr, "Wrong GEMM C[0]: %.17g, expected %.17g\n", output, expected);
        return EXIT_FAILURE;
    }

    size_t valid_power_samples = 0;
    if (gpu) std::fprintf(stderr, "time_ms,power_W,gpu_temp_C\n");
    for (const auto& sample : samples) {
        std::fprintf(stderr, "%.3f,%.3f,%.3f\n", sample.time_ms, sample.power_w, sample.temp_c);
        valid_power_samples += std::isfinite(sample.power_w);
    }
    if (gpu && valid_power_samples < 2) {
        std::fprintf(stderr, "Internal sampler did not record valid socket power\n");
        return EXIT_FAILURE;
    }

    std::printf("%s,%zu,%lld,%lld,%zu,%.9f,%lld,%lld,%zu,%zu\n", mode.c_str(), n,
                start_ns, end_ns, launches, total_ms / launches, process_cpu_ns,
                sampler_cpu_ns, samples.size(), valid_power_samples);
    CHECK_HIP(hipEventDestroy(start));
    CHECK_HIP(hipEventDestroy(stop));
    workload.buffers.release();
    return EXIT_SUCCESS;
}
