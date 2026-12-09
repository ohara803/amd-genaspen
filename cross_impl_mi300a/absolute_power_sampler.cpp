#include <amd_smi/amdsmi.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <thread>
#include <vector>

static void check(amdsmi_status_t status, const char* operation) {
  if (status == AMDSMI_STATUS_SUCCESS) return;
  const char* message = nullptr;
  amdsmi_status_code_to_string(status, &message);
  std::fprintf(stderr, "AMD SMI %s failed: %s (%d)\n", operation,
               message ? message : "unknown", static_cast<int>(status));
  std::exit(EXIT_FAILURE);
}

static double monotonic_seconds() {
  struct timespec value {};
  if (clock_gettime(CLOCK_MONOTONIC, &value) != 0) {
    std::perror("clock_gettime");
    std::exit(EXIT_FAILURE);
  }
  return static_cast<double>(value.tv_sec) +
         1.0e-9 * static_cast<double>(value.tv_nsec);
}

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: absolute_power_sampler STOP_MARKER CSV\n");
    return EXIT_FAILURE;
  }
  const std::filesystem::path stop(argv[1]);
  std::ofstream output(argv[2]);
  if (!output) return EXIT_FAILURE;
  output << "monotonic_s,power_W\n" << std::setprecision(15);

  check(amdsmi_init(AMDSMI_INIT_AMD_GPUS), "init");
  uint32_t socket_count = 0;
  check(amdsmi_get_socket_handles(&socket_count, nullptr), "socket count");
  if (socket_count == 0) return EXIT_FAILURE;
  std::vector<amdsmi_socket_handle> sockets(socket_count);
  check(amdsmi_get_socket_handles(&socket_count, sockets.data()), "sockets");
  uint32_t gpu_count = 0;
  check(amdsmi_get_processor_handles(sockets.front(), &gpu_count, nullptr),
        "processor count");
  if (gpu_count == 0) return EXIT_FAILURE;
  std::vector<amdsmi_processor_handle> gpus(gpu_count);
  check(amdsmi_get_processor_handles(sockets.front(), &gpu_count, gpus.data()),
        "processors");

  while (!std::filesystem::exists(stop)) {
    amdsmi_power_info_t info {};
    if (amdsmi_get_power_info(gpus.front(), &info) == AMDSMI_STATUS_SUCCESS &&
        info.current_socket_power != UINT32_MAX) {
      output << monotonic_seconds() << ',' << info.current_socket_power << '\n';
      output.flush();
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  check(amdsmi_shut_down(), "shutdown");
  return EXIT_SUCCESS;
}
