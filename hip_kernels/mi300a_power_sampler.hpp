#ifndef MI300A_POWER_SAMPLER_HPP
#define MI300A_POWER_SAMPLER_HPP

#include <amd_smi/amdsmi.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <limits>
#include <string>
#include <thread>
#include <vector>

class Mi300aPowerSampler {
 public:
  Mi300aPowerSampler(const char* kernel_name, size_t n, int iterations)
      : kernel_name_(kernel_name), n_(n), iterations_(iterations) {
    check_smi(amdsmi_init(AMDSMI_INIT_AMD_GPUS), "amdsmi_init");
    initialized_ = true;
    char pci[64] = {};
    CHECK_HIP(hipDeviceGetPCIBusId(pci, sizeof(pci), 0));
    unsigned long long domain = 0;
    unsigned bus = 0, device = 0, function = 0;
    if (std::sscanf(pci, "%llx:%x:%x.%x", &domain, &bus, &device, &function) != 4) {
      std::fprintf(stderr, "Cannot parse HIP PCI BDF: %s\n", pci);
      std::exit(EXIT_FAILURE);
    }
    amdsmi_bdf_t bdf{};
    bdf.bdf.domain_number = domain;
    bdf.bdf.bus_number = bus;
    bdf.bdf.device_number = device;
    bdf.bdf.function_number = function;
    check_smi(amdsmi_get_processor_handle_from_bdf(bdf, &gpu_),
              "amdsmi_get_processor_handle_from_bdf");
    std::fprintf(stderr, "Measurement target: HIP GPU 0 / PCI %s\n", pci);
    amdsmi_power_info_t initial{};
    check_smi(amdsmi_get_power_info(gpu_, &initial), "amdsmi_get_power_info");
    if (initial.current_socket_power == UINT32_MAX) {
      std::fprintf(stderr, "current_socket_power not supported\n");
      std::exit(EXIT_FAILURE);
    }
    temp_source_ = find_temperature_source();
    std::fprintf(stderr, "Temperature source: %s\n",
                 temp_source_name(temp_source_));
  }

  Mi300aPowerSampler(const Mi300aPowerSampler&) = delete;
  Mi300aPowerSampler& operator=(const Mi300aPowerSampler&) = delete;

  ~Mi300aPowerSampler() {
    if (worker_.joinable()) {
      stop_sampling_.store(true, std::memory_order_release);
      worker_.join();
    }
    if (initialized_) amdsmi_shut_down();
  }

  void start() {
    samples_.clear();
    samples_.reserve(4096);
    ready_.store(false, std::memory_order_relaxed);
    sampling_.store(false, std::memory_order_relaxed);
    stop_sampling_.store(false, std::memory_order_relaxed);
    worker_ = std::thread([this]() {
      ready_.store(true, std::memory_order_release);
      while (!sampling_.load(std::memory_order_acquire)) std::this_thread::yield();
      auto next = measure_begin_;
      while (!stop_sampling_.load(std::memory_order_acquire)) {
        const auto t0 = Clock::now();
        amdsmi_power_info_t info{};
        const amdsmi_status_t status = amdsmi_get_power_info(gpu_, &info);
        const double temperature = read_temperature();
        const auto t1 = Clock::now();
        const auto timestamp = t0 + (t1 - t0) / 2;
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const double power = status == AMDSMI_STATUS_SUCCESS &&
                                     info.current_socket_power != UINT32_MAX
                                 ? static_cast<double>(info.current_socket_power)
                                 : nan;
        samples_.push_back({
            std::chrono::duration<double, std::milli>(
                timestamp - measure_begin_).count(),
            power, temperature});
        next += std::chrono::milliseconds(50);
        const auto now = Clock::now();
        while (next <= now) next += std::chrono::milliseconds(50);
        std::this_thread::sleep_until(next);
      }
    });
    while (!ready_.load(std::memory_order_acquire)) std::this_thread::yield();
    measure_begin_ = Clock::now();
    sampling_.store(true, std::memory_order_release);
  }

  void stop() {
    const auto measure_end = Clock::now();
    stop_sampling_.store(true, std::memory_order_release);
    worker_.join();
    const std::string filename = make_filename();
    std::ofstream out(filename);
    if (!out) {
      std::fprintf(stderr, "Cannot open %s for writing\n", filename.c_str());
      std::exit(EXIT_FAILURE);
    }
    out << "time_ms,power_W,gpu_temp_C\n" << std::fixed << std::setprecision(3);
    const double end_ms = std::chrono::duration<double, std::milli>(
        measure_end - measure_begin_).count();
    size_t written = 0;
    for (const Sample& sample : samples_) {
      if (sample.time_ms < 0 || sample.time_ms > end_ms) continue;
      out << sample.time_ms << ',' << sample.power_w << ',' << sample.temp_c << '\n';
      ++written;
    }
    out.close();
    if (!out) {
      std::fprintf(stderr, "Failed to write %s\n", filename.c_str());
      std::exit(EXIT_FAILURE);
    }
    std::fprintf(stderr, "Saved %zu power/temperature samples to %s\n",
                 written, filename.c_str());
    if (written < 2) {
      std::fprintf(stderr,
                   "Warning: measurement too short for reliable 50 ms polling; "
                   "increase iterations.\n");
    }
  }

 private:
  using Clock = std::chrono::steady_clock;
  struct Sample { double time_ms, power_w, temp_c; };
  enum class TempSource { METRICS_HOTSPOT, METRICS_EDGE, NONE };

  static void check_smi(amdsmi_status_t status, const char* expression) {
    if (status == AMDSMI_STATUS_SUCCESS) return;
    const char* message = nullptr;
    amdsmi_status_code_to_string(status, &message);
    std::fprintf(stderr, "AMD SMI error: %s: %s (status=%d)\n", expression,
                 message ? message : "unknown", static_cast<int>(status));
    std::exit(EXIT_FAILURE);
  }

  static bool valid_temperature(double value) {
    return value > 0 && value < 150;
  }

  TempSource find_temperature_source() const {
    amdsmi_gpu_metrics_t metrics{};
    if (amdsmi_get_gpu_metrics_info(gpu_, &metrics) == AMDSMI_STATUS_SUCCESS) {
      if (valid_temperature(static_cast<double>(metrics.temperature_hotspot)))
        return TempSource::METRICS_HOTSPOT;
      if (valid_temperature(static_cast<double>(metrics.temperature_edge)))
        return TempSource::METRICS_EDGE;
    }
    return TempSource::NONE;
  }

  static const char* temp_source_name(TempSource source) {
    switch (source) {
      case TempSource::METRICS_HOTSPOT: return "GPU metrics: hotspot";
      case TempSource::METRICS_EDGE: return "GPU metrics: edge";
      default: return "unavailable (nan)";
    }
  }

  double read_temperature() const {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    if (temp_source_ == TempSource::NONE) return nan;
    amdsmi_gpu_metrics_t metrics{};
    if (amdsmi_get_gpu_metrics_info(gpu_, &metrics) != AMDSMI_STATUS_SUCCESS)
      return nan;
    const double value = static_cast<double>(
        temp_source_ == TempSource::METRICS_HOTSPOT
            ? metrics.temperature_hotspot : metrics.temperature_edge);
    return valid_temperature(value) ? value : nan;
  }

  std::string make_filename() const {
    const std::time_t now = std::chrono::system_clock::to_time_t(
        std::chrono::system_clock::now());
    std::tm local{};
    if (localtime_r(&now, &local) == nullptr) {
      std::fprintf(stderr, "Cannot convert execution time\n");
      std::exit(EXIT_FAILURE);
    }
    char timestamp[32] = {};
    if (std::strftime(timestamp, sizeof(timestamp), "%Y%m%d_%H%M%S", &local) == 0) {
      std::fprintf(stderr, "Cannot format execution time\n");
      std::exit(EXIT_FAILURE);
    }
    return std::string("power_") + kernel_name_ + "_" + timestamp +
           "_N" + std::to_string(n_) + "_iter" +
           std::to_string(iterations_) + ".csv";
  }

  std::string kernel_name_;
  size_t n_;
  int iterations_;
  bool initialized_ = false;
  amdsmi_processor_handle gpu_ = nullptr;
  TempSource temp_source_ = TempSource::NONE;
  std::vector<Sample> samples_;
  std::thread worker_;
  std::atomic<bool> ready_{false}, sampling_{false}, stop_sampling_{false};
  Clock::time_point measure_begin_{};
};

#endif
