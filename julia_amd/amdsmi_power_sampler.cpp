#include <amd_smi/amdsmi.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;

static void check(amdsmi_status_t status, const char* operation) {
    if (status == AMDSMI_STATUS_SUCCESS) return;
    const char* message = nullptr;
    amdsmi_status_code_to_string(status, &message);
    std::fprintf(stderr, "AMD SMI %s failed: %s (%d)\n", operation,
                 message ? message : "unknown", static_cast<int>(status));
    std::exit(EXIT_FAILURE);
}

int main(int argc, char** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: amdsmi_power_sampler START STOP CSV\n");
        return EXIT_FAILURE;
    }
    const std::filesystem::path start_marker(argv[1]);
    const std::filesystem::path stop_marker(argv[2]);
    std::ofstream out(argv[3]);
    if (!out) return EXIT_FAILURE;
    out << "time_ms,power_W\n";

    check(amdsmi_init(AMDSMI_INIT_AMD_GPUS), "init");
    uint32_t socket_count = 0;
    check(amdsmi_get_socket_handles(&socket_count, nullptr), "socket count");
    if (socket_count == 0) return EXIT_FAILURE;
    std::vector<amdsmi_socket_handle> sockets(socket_count);
    check(amdsmi_get_socket_handles(&socket_count, sockets.data()), "socket handle");
    uint32_t processor_count = 0;
    check(amdsmi_get_processor_handles(sockets.front(), &processor_count, nullptr),
          "processor count");
    if (processor_count == 0) return EXIT_FAILURE;
    std::vector<amdsmi_processor_handle> processors(processor_count);
    check(amdsmi_get_processor_handles(sockets.front(), &processor_count,
                                       processors.data()),
          "processor handle");
    amdsmi_processor_handle gpu = processors.front();

    while (!std::filesystem::exists(start_marker)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    const auto origin = Clock::now();
    while (!std::filesystem::exists(stop_marker)) {
        amdsmi_power_info_t power{};
        if (amdsmi_get_power_info(gpu, &power) == AMDSMI_STATUS_SUCCESS &&
            power.current_socket_power != UINT32_MAX) {
            const double ms = std::chrono::duration<double, std::milli>(
                Clock::now() - origin).count();
            out << ms << ',' << power.current_socket_power << '\n';
            out.flush();
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    check(amdsmi_shut_down(), "shutdown");
    return EXIT_SUCCESS;
}
