#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <limits>
#include <string>

#define CUDA_CHECK(call) do { \
  cudaError_t status_ = (call); \
  if (status_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, \
                 cudaGetErrorString(status_)); \
    std::exit(EXIT_FAILURE); \
  } \
} while (0)

constexpr unsigned BLOCK_SIZE = 256;

__global__ void initialize(double *x, double *b, double *r, double *z,
                           double *p, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    x[i] = 0.0; b[i] = 1.0; r[i] = 1.0;
    z[i] = 0.5; p[i] = 0.5;
  }
}

__global__ void fill_p(double *p, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) p[i] = 0.5;
}

__global__ void stencil_ap(const double *p, double *ap, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  if (i == 0) ap[i] = 2.0 * p[i] - p[i + 1];
  else if (i + 1 == n) ap[i] = 2.0 * p[i] - p[i - 1];
  else ap[i] = 2.0 * p[i] - p[i - 1] - p[i + 1];
}

// Identical to the corrected Julia kernel: one logical thread consumes up to
// eight elements, while adjacent CUDA threads access adjacent elements for
// every k (coalesced across a warp).
__global__ void dot_partial(const double *a, const double *b,
                            double *partial, size_t n) {
  size_t output_index =
      (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t output_count = (n + 7) / 8;
  if (output_index >= output_count) return;
  double sum = 0.0;
  for (size_t k = 0; k < 8; ++k) {
    size_t i = output_index + k * output_count;
    if (i < n) sum += a[i] * b[i];
  }
  partial[output_index] = sum;
}

// The reduction uses the same coalesced eight-element mapping as Julia.
__global__ void reduce_partial(const double *input, double *output,
                               size_t n) {
  size_t output_index =
      (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t output_count = (n + 7) / 8;
  if (output_index >= output_count) return;
  double sum = 0.0;
  for (size_t k = 0; k < 8; ++k) {
    size_t i = output_index + k * output_count;
    if (i < n) sum += input[i];
  }
  output[output_index] = sum;
}

__global__ void update_x_r_z(double *x, double *r, double *z,
                             const double *p, const double *ap,
                             double alpha, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    x[i] += alpha * p[i];
    r[i] -= alpha * ap[i];
    z[i] = 0.5 * r[i];
  }
}

__global__ void update_p(double *p, const double *z,
                         double beta, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) p[i] = z[i] + beta * p[i];
}

static double monotonic_seconds() {
  struct timespec ts;
  if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
    std::perror("clock_gettime");
    std::exit(EXIT_FAILURE);
  }
  return (double)ts.tv_sec + 1.0e-9 * (double)ts.tv_nsec;
}

static unsigned grid_for(size_t n) {
  size_t blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
  if (blocks > std::numeric_limits<unsigned>::max()) {
    std::fprintf(stderr, "grid too large\n");
    std::exit(EXIT_FAILURE);
  }
  return (unsigned)blocks;
}

struct State {
  size_t n;
  size_t scratch_n;
  double *x, *b, *r, *z, *p, *ap, *scratch_a, *scratch_b;
};

static void allocate_state(State &s, size_t n) {
  s.n = n;
  s.scratch_n = (n + 7) / 8;
  size_t vector_bytes = n * sizeof(double);
  size_t scratch_bytes = s.scratch_n * sizeof(double);
  size_t free_bytes = 0, total_bytes = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
  long double required =
      6.0L * vector_bytes + 2.0L * scratch_bytes;
  if (required > (long double)free_bytes) {
    std::fprintf(stderr,
        "insufficient GPU memory: required=%.0Lf free=%zu\n",
        required, free_bytes);
    std::exit(EXIT_FAILURE);
  }
  CUDA_CHECK(cudaMalloc(&s.x, vector_bytes));
  CUDA_CHECK(cudaMalloc(&s.b, vector_bytes));
  CUDA_CHECK(cudaMalloc(&s.r, vector_bytes));
  CUDA_CHECK(cudaMalloc(&s.z, vector_bytes));
  CUDA_CHECK(cudaMalloc(&s.p, vector_bytes));
  CUDA_CHECK(cudaMalloc(&s.ap, vector_bytes));
  CUDA_CHECK(cudaMalloc(&s.scratch_a, scratch_bytes));
  CUDA_CHECK(cudaMalloc(&s.scratch_b, scratch_bytes));
}

static void free_state(State &s) {
  CUDA_CHECK(cudaFree(s.x)); CUDA_CHECK(cudaFree(s.b));
  CUDA_CHECK(cudaFree(s.r)); CUDA_CHECK(cudaFree(s.z));
  CUDA_CHECK(cudaFree(s.p)); CUDA_CHECK(cudaFree(s.ap));
  CUDA_CHECK(cudaFree(s.scratch_a)); CUDA_CHECK(cudaFree(s.scratch_b));
}

static void initialize_state(State &s) {
  initialize<<<grid_for(s.n), BLOCK_SIZE>>>(
      s.x, s.b, s.r, s.z, s.p, s.n);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
}

static void first_dot(State &s, const double *a, const double *b) {
  dot_partial<<<grid_for(s.scratch_n), BLOCK_SIZE>>>(
      a, b, s.scratch_a, s.n);
  CUDA_CHECK(cudaGetLastError());
}

static double full_dot(State &s, const double *a, const double *b) {
  first_dot(s, a, b);
  size_t remaining = s.scratch_n;
  double *input = s.scratch_a;
  double *output = s.scratch_b;
  while (remaining > 1) {
    size_t next = (remaining + 7) / 8;
    reduce_partial<<<grid_for(next), BLOCK_SIZE>>>(
        input, output, remaining);
    CUDA_CHECK(cudaGetLastError());
    remaining = next;
    std::swap(input, output);
  }
  double result = 0.0;
  CUDA_CHECK(cudaMemcpy(
      &result, input, sizeof(double), cudaMemcpyDeviceToHost));
  return result;
}

enum class Target { STENCIL, DOT, REDUCE, XRZ, UPDATEP };

static Target parse_target(const char *text) {
  if (std::strcmp(text, "stencil_ap") == 0) return Target::STENCIL;
  if (std::strcmp(text, "dot_partial") == 0) return Target::DOT;
  if (std::strcmp(text, "reduce_partial") == 0) return Target::REDUCE;
  if (std::strcmp(text, "update_x_r_z") == 0) return Target::XRZ;
  if (std::strcmp(text, "update_p") == 0) return Target::UPDATEP;
  std::fprintf(stderr, "unknown kernel: %s\n", text);
  std::exit(EXIT_FAILURE);
}

static const char *tag(Target t) {
  switch (t) {
    case Target::STENCIL: return "CG_stencil_ap";
    case Target::DOT: return "CG_dot_partial";
    case Target::REDUCE: return "CG_reduce_partial";
    case Target::XRZ: return "CG_update_x_r_z";
    case Target::UPDATEP: return "CG_update_p";
  }
  return "";
}

struct Replay {
  State *s;
  Target target;
  size_t effective_n;
  double alpha;
  double beta;
};

static Replay prepare(State &s, Target target) {
  initialize_state(s);
  const double rho = full_dot(s, s.r, s.z);
  Replay replay{&s, target, s.n, 0.0, 0.0};
  if (target == Target::STENCIL) return replay;

  stencil_ap<<<grid_for(s.n), BLOCK_SIZE>>>(s.p, s.ap, s.n);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  if (target == Target::DOT) return replay;

  if (target == Target::REDUCE) {
    first_dot(s, s.p, s.ap);
    CUDA_CHECK(cudaDeviceSynchronize());
    replay.effective_n = s.scratch_n;
    return replay;
  }

  const double p_ap = full_dot(s, s.p, s.ap);
  replay.alpha = rho / p_ap;
  if (!(p_ap > 0.0) || !std::isfinite(replay.alpha)) {
    std::fprintf(stderr, "invalid pAp/alpha\n");
    std::exit(EXIT_FAILURE);
  }
  if (target == Target::XRZ) return replay;

  update_x_r_z<<<grid_for(s.n), BLOCK_SIZE>>>(
      s.x, s.r, s.z, s.p, s.ap, replay.alpha, s.n);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  const double next_rho = full_dot(s, s.r, s.z);
  replay.beta = next_rho / rho;
  if (!std::isfinite(replay.beta)) {
    std::fprintf(stderr, "invalid beta\n");
    std::exit(EXIT_FAILURE);
  }
  return replay;
}

static void restore(Replay &r) {
  State &s = *r.s;
  if (r.target == Target::XRZ) {
    initialize_state(s);
  } else if (r.target == Target::UPDATEP) {
    fill_p<<<grid_for(s.n), BLOCK_SIZE>>>(s.p, s.n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
  }
}

static void launch(Replay &r) {
  State &s = *r.s;
  switch (r.target) {
    case Target::STENCIL:
      stencil_ap<<<grid_for(s.n), BLOCK_SIZE>>>(s.p, s.ap, s.n);
      break;
    case Target::DOT:
      dot_partial<<<grid_for(s.scratch_n), BLOCK_SIZE>>>(
          s.p, s.ap, s.scratch_a, s.n);
      break;
    case Target::REDUCE: {
      size_t outputs = (r.effective_n + 7) / 8;
      reduce_partial<<<grid_for(outputs), BLOCK_SIZE>>>(
          s.scratch_a, s.scratch_b, r.effective_n);
      break;
    }
    case Target::XRZ:
      update_x_r_z<<<grid_for(s.n), BLOCK_SIZE>>>(
          s.x, s.r, s.z, s.p, s.ap, r.alpha, s.n);
      break;
    case Target::UPDATEP:
      update_p<<<grid_for(s.n), BLOCK_SIZE>>>(
          s.p, s.z, r.beta, s.n);
      break;
  }
  CUDA_CHECK(cudaGetLastError());
}

static double reference_ms(Replay &r) {
  launch(r);
  CUDA_CHECK(cudaDeviceSynchronize());
  restore(r);
  cudaEvent_t begin, end;
  CUDA_CHECK(cudaEventCreate(&begin));
  CUDA_CHECK(cudaEventCreate(&end));
  CUDA_CHECK(cudaEventRecord(begin));
  launch(r);
  CUDA_CHECK(cudaEventRecord(end));
  CUDA_CHECK(cudaEventSynchronize(end));
  float elapsed = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&elapsed, begin, end));
  CUDA_CHECK(cudaEventDestroy(begin));
  CUDA_CHECK(cudaEventDestroy(end));
  restore(r);
  return (double)elapsed;
}

int main(int argc, char **argv) {
  if (argc != 4) {
    std::fprintf(stderr,
        "Usage: %s KERNEL PROBLEM_N ITERATIONS_OR_ZERO\n", argv[0]);
    return EXIT_FAILURE;
  }
  Target target = parse_target(argv[1]);
  unsigned long long parsed_n = std::strtoull(argv[2], nullptr, 10);
  long long requested_iterations = std::strtoll(argv[3], nullptr, 10);
  if (parsed_n < 3 || parsed_n > std::numeric_limits<size_t>::max() ||
      requested_iterations < 0) {
    std::fprintf(stderr, "invalid arguments\n");
    return EXIT_FAILURE;
  }

  State state{};
  allocate_state(state, (size_t)parsed_n);
  Replay replay = prepare(state, target);
  const double single_ms = reference_ms(replay);
  long long iterations = requested_iterations;
  if (iterations == 0) {
    double target_seconds = 1.2;
    const char *text = std::getenv("POWER_TARGET_SECONDS");
    if (text != nullptr && std::atof(text) > 0.0)
      target_seconds = std::atof(text);
    iterations = (long long)std::ceil(
        target_seconds * 1000.0 / single_ms);
    if (iterations < 1) iterations = 1;
  }
  std::fprintf(stderr,
      "[REFERENCE] kernel=%s problem_n=%zu effective_n=%zu "
      "single_ms=%.9f iterations=%lld alpha=%.17g beta=%.17g\n",
      tag(target), state.n, replay.effective_n, single_ms,
      iterations, replay.alpha, replay.beta);

  FILE *intervals = nullptr;
  const char *interval_path = std::getenv("POWER_INTERVAL_CSV");
  if (interval_path != nullptr && interval_path[0] != '\0') {
    intervals = std::fopen(interval_path, "w");
    if (intervals == nullptr) {
      std::perror("fopen POWER_INTERVAL_CSV");
      return EXIT_FAILURE;
    }
    std::fprintf(intervals,
        "kernel,iteration,start_monotonic_s,end_monotonic_s,mode\n");
  }

  const bool stateful =
      target == Target::XRZ || target == Target::UPDATEP;
  cudaEvent_t begin, end;
  CUDA_CHECK(cudaEventCreate(&begin));
  CUDA_CHECK(cudaEventCreate(&end));
  double repeated_ms = 0.0;

  if (stateful) {
    for (long long i = 0; i < iterations; ++i) {
      restore(replay);
      double start = monotonic_seconds();
      CUDA_CHECK(cudaEventRecord(begin));
      launch(replay);
      CUDA_CHECK(cudaEventRecord(end));
      CUDA_CHECK(cudaEventSynchronize(end));
      double stop = monotonic_seconds();
      float elapsed = 0.0f;
      CUDA_CHECK(cudaEventElapsedTime(&elapsed, begin, end));
      repeated_ms += elapsed;
      if (intervals)
        std::fprintf(intervals, "%s,%lld,%.9f,%.9f,strict\n",
                     tag(target), i + 1, start, stop);
    }
  } else {
    double start = monotonic_seconds();
    CUDA_CHECK(cudaEventRecord(begin));
    for (long long i = 0; i < iterations; ++i) launch(replay);
    CUDA_CHECK(cudaEventRecord(end));
    CUDA_CHECK(cudaEventSynchronize(end));
    double stop = monotonic_seconds();
    float elapsed = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed, begin, end));
    repeated_ms = elapsed;
    if (intervals)
      std::fprintf(intervals, "%s,1,%.9f,%.9f,strict\n",
                   tag(target), start, stop);
  }

  if (intervals) std::fclose(intervals);
  CUDA_CHECK(cudaEventDestroy(begin));
  CUDA_CHECK(cudaEventDestroy(end));
  std::fprintf(stderr,
      "[RESULT] kernel=%s problem_n=%zu effective_n=%zu iterations=%lld "
      "single_ms=%.9f repeated_s=%.9f avg_ms=%.9f\n",
      tag(target), state.n, replay.effective_n, iterations, single_ms,
      repeated_ms / 1000.0, repeated_ms / iterations);
  free_state(state);
  return EXIT_SUCCESS;
}
