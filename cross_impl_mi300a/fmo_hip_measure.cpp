#define main gh1_cuda_main_not_used
#include "run_nonbatch_pipeline.cu"
#undef main

static double monotonic_now() {
  struct timespec value {};
  if (clock_gettime(CLOCK_MONOTONIC, &value) != 0) throw std::runtime_error("clock_gettime");
  return static_cast<double>(value.tv_sec) + 1.0e-9 * value.tv_nsec;
}

int main(int argc, char** argv) {
  try {
    if (argc != 6) throw std::runtime_error(
        "usage: fmo_hip_measure INPUT PHASE MIN_SECONDS RUNTIME_CSV INTERVAL_CSV");
    const std::string phase = argv[2];
    const double min_seconds = std::stod(argv[3]);
    State state(argv[1]);
    std::ofstream runtime(argv[4]), intervals(argv[5]);
    if (!runtime || !intervals) throw std::runtime_error("cannot create output");
    runtime << "implementation,family,kernel,phase,n,effective_n,iterations,runtime_ms\n";
    intervals << "kernel,iteration,start_monotonic_s,end_monotonic_s,mode\n";
    for (int k = 0; k < 6; ++k) {
      state.prepare(k);
      std::vector<double> samples;
      for (int sample = 0; sample < 7; ++sample) {
        state.restore(k);
        hipEvent_t begin, end;
        CHECK(hipEventCreate(&begin)); CHECK(hipEventCreate(&end));
        CHECK(hipEventRecord(begin)); state.launch(k); CHECK(hipEventRecord(end));
        CHECK(hipEventSynchronize(end));
        float ms = 0; CHECK(hipEventElapsedTime(&ms, begin, end));
        CHECK(hipEventDestroy(begin)); CHECK(hipEventDestroy(end));
        if (!(ms > 0 && std::isfinite(ms))) throw std::runtime_error("invalid runtime");
        samples.push_back(ms);
      }
      std::sort(samples.begin(), samples.end());
      const double median = samples[3];
      long long repetitions = std::max(3LL, std::min(200000LL,
          static_cast<long long>(std::ceil(min_seconds * 1000.0 / median))));
      const double started = monotonic_now();
      long long total_repetitions = 0;
      double stopped = started;
      // A synchronized single-launch time includes more host overhead than a
      // queued batch.  Extend whole batches until the observed monotonic
      // interval itself is long enough for the 50 ms power sampler.
      do {
        for (long long repeat = 0; repeat < repetitions; ++repeat) state.launch(k);
        CHECK(hipDeviceSynchronize());
        total_repetitions += repetitions;
        stopped = monotonic_now();
      } while (stopped - started < min_seconds);
      intervals << names[k] << ",1," << std::setprecision(12) << started << ','
                << stopped << ",repeat\n";
      runtime << "hip,fmo," << names[k] << ',' << phase << ',' << state.n << ','
              << state.n << ',' << total_repetitions << ',' << std::setprecision(12)
              << median << '\n';
      std::cout << "MEASURED,hip,fmo," << names[k] << ',' << state.n << ','
                << median << ',' << total_repetitions << std::endl;
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "ERROR: " << error.what() << std::endl;
    return 1;
  }
}
