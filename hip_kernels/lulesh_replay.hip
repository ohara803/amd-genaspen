#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

#ifndef REPLAY_ID
#error "Compile with -DREPLAY_ID=<0..12>"
#endif

#if REPLAY_ID == 0
#include "../hip_kernels_only/lulesh/fill_sig.hip"
#elif REPLAY_ID == 1
#include "../hip_kernels_only/lulesh/integrateStress.hip"
#elif REPLAY_ID == 2
#include "../hip_kernels_only/lulesh/acc_final_force.hip"
#elif REPLAY_ID == 3
#include "../hip_kernels_only/lulesh/hgc.hip"
#elif REPLAY_ID == 4
#include "../hip_kernels_only/lulesh/fb.hip"
#elif REPLAY_ID == 5
#include "../hip_kernels_only/lulesh/collect_final_force.hip"
#elif REPLAY_ID == 6
#include "../hip_kernels_only/lulesh/accelerationForNode.hip"
#elif REPLAY_ID == 7
#include "../hip_kernels_only/lulesh/applyAccelerationBoundaryConditionsForNodes.hip"
#elif REPLAY_ID == 8
#include "../hip_kernels_only/lulesh/calcVelocityForNodes.hip"
#elif REPLAY_ID == 9
#include "../hip_kernels_only/lulesh/calcPositionForNodes.hip"
#elif REPLAY_ID == 10
#include "../hip_kernels_only/lulesh/calcKinematicsForElems.hip"
#elif REPLAY_ID == 11
#include "../hip_kernels_only/lulesh/calcStrainRates.hip"
#elif REPLAY_ID == 12
#include "../hip_kernels_only/lulesh/calcMonotonicQGradientsForElems.hip"
#else
#error "REPLAY_ID must be in 0..12"
#endif

#define CHECK_HIP(call) do { \
  const hipError_t error_ = (call); \
  if (error_ != hipSuccess) { \
    std::fprintf(stderr, "HIP error: %s (%s:%d)\n", \
                 hipGetErrorString(error_), __FILE__, __LINE__); \
    std::exit(EXIT_FAILURE); \
  } \
} while (0)

#include "mi300a_power_sampler.hpp"

namespace {

constexpr unsigned int kThreads = 256;

const char* kernel_name() {
  static const char* names[] = {
    "fill_sig", "integrateStress", "acc_final_force", "hgc", "fb",
    "collect_final_force", "accelerationForNode",
    "applyAccelerationBoundaryConditionsForNodes", "calcVelocityForNodes",
    "calcPositionForNodes", "calcKinematicsForElems", "calcStrainRates",
    "calcMonotonicQGradientsForElems"
  };
  return names[REPLAY_ID];
}

long long parse_positive(const char* text, const char* name) {
  char* end = nullptr;
  const long long value = std::strtoll(text, &end, 10);
  if (!text[0] || *end != '\0' || value <= 0) {
    std::fprintf(stderr, "Invalid %s: %s\n", name, text);
    std::exit(EXIT_FAILURE);
  }
  return value;
}

__global__ void fill_real(Real_t* values, size_t count, Real_t value) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) values[i] = value;
}

__global__ void fill_int(Index_t* values, size_t count, Index_t value) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) values[i] = value;
}

__global__ void init_mesh(Real_t* x, Real_t* y, Real_t* z,
                          Real_t* xd, Real_t* yd, Real_t* zd,
                          size_t num_node, Index_t side_plus_one) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= num_node) return;
  const size_t plane = static_cast<size_t>(side_plus_one) * side_plus_one;
  const Index_t ix = static_cast<Index_t>(i % side_plus_one);
  const Index_t iy = static_cast<Index_t>((i / side_plus_one) % side_plus_one);
  const Index_t iz = static_cast<Index_t>(i / plane);
  x[i] = static_cast<Real_t>(ix);
  y[i] = static_cast<Real_t>(iy);
  z[i] = static_cast<Real_t>(iz);
  if (xd) xd[i] = Real_t(1.0e-4) * (Real_t(1.0) + ix);
  if (yd) yd[i] = Real_t(1.0e-4) * (Real_t(1.0) + iy);
  if (zd) zd[i] = Real_t(1.0e-4) * (Real_t(1.0) + iz);
}

__global__ void init_nodelist(Index_t* nodelist, size_t num_elem,
                              Index_t side, Index_t side_plus_one) {
  const size_t e = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e >= num_elem) return;
  const size_t plane = static_cast<size_t>(side) * side;
  const Index_t ex = static_cast<Index_t>(e % side);
  const Index_t ey = static_cast<Index_t>((e / side) % side);
  const Index_t ez = static_cast<Index_t>(e / plane);
  const Index_t base = ex + side_plus_one * (ey + side_plus_one * ez);
  const Index_t row = side_plus_one;
  const Index_t slab = side_plus_one * side_plus_one;
  Index_t* out = nodelist + 8 * e;
  out[0] = base;
  out[1] = base + 1;
  out[2] = base + row + 1;
  out[3] = base + row;
  out[4] = base + slab;
  out[5] = base + slab + 1;
  out[6] = base + slab + row + 1;
  out[7] = base + slab + row;
}

__global__ void init_node_elem_start(Index_t* starts, size_t num_node,
                                     size_t corners) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i <= num_node) {
    starts[i] = static_cast<Index_t>((corners * i) / num_node);
  }
}

__global__ void init_corner_list(Index_t* list, size_t corners) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < corners) list[i] = static_cast<Index_t>(i);
}

__global__ void init_symmetry(Index_t* values, size_t count, size_t num_node) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) values[i] = static_cast<Index_t>(i % num_node);
}

dim3 grid_for(size_t count) {
  return dim3(static_cast<unsigned int>((count + kThreads - 1) / kThreads));
}

std::vector<void*> allocations;

template <typename T>
T* device_alloc(size_t count) {
  if (count > std::numeric_limits<size_t>::max() / sizeof(T)) {
    std::fprintf(stderr, "Allocation overflow\n");
    std::exit(EXIT_FAILURE);
  }
  T* ptr = nullptr;
  CHECK_HIP(hipMalloc(&ptr, count * sizeof(T)));
  allocations.push_back(ptr);
  return ptr;
}

Real_t* real_array(size_t count, Real_t value = Real_t(1.0)) {
  Real_t* ptr = device_alloc<Real_t>(count);
  hipLaunchKernelGGL(fill_real, grid_for(count), dim3(kThreads), 0, 0,
                     ptr, count, value);
  CHECK_HIP(hipGetLastError());
  return ptr;
}

Index_t* int_array(size_t count, Index_t value = 0) {
  Index_t* ptr = device_alloc<Index_t>(count);
  hipLaunchKernelGGL(fill_int, grid_for(count), dim3(kThreads), 0, 0,
                     ptr, count, value);
  CHECK_HIP(hipGetLastError());
  return ptr;
}

struct MeshArrays {
  Real_t *x, *y, *z, *xd, *yd, *zd;
  Index_t* nodelist;
};

MeshArrays make_mesh(size_t num_node, size_t num_elem, Index_t side,
                     bool velocities) {
  MeshArrays m{};
  m.x = device_alloc<Real_t>(num_node);
  m.y = device_alloc<Real_t>(num_node);
  m.z = device_alloc<Real_t>(num_node);
  m.xd = velocities ? device_alloc<Real_t>(num_node) : nullptr;
  m.yd = velocities ? device_alloc<Real_t>(num_node) : nullptr;
  m.zd = velocities ? device_alloc<Real_t>(num_node) : nullptr;
  m.nodelist = device_alloc<Index_t>(8 * num_elem);
  hipLaunchKernelGGL(init_mesh, grid_for(num_node), dim3(kThreads), 0, 0,
                     m.x, m.y, m.z, m.xd, m.yd, m.zd, num_node, side + 1);
  hipLaunchKernelGGL(init_nodelist, grid_for(num_elem), dim3(kThreads), 0, 0,
                     m.nodelist, num_elem, side, side + 1);
  CHECK_HIP(hipGetLastError());
  return m;
}

struct NodeElem {
  Index_t* starts;
  Index_t* corners;
};

NodeElem make_node_elem(size_t num_node, size_t corner_count) {
  NodeElem m{device_alloc<Index_t>(num_node + 1),
             device_alloc<Index_t>(corner_count)};
  hipLaunchKernelGGL(init_node_elem_start, grid_for(num_node + 1),
                     dim3(kThreads), 0, 0,
                     m.starts, num_node, corner_count);
  hipLaunchKernelGGL(init_corner_list, grid_for(corner_count),
                     dim3(kThreads), 0, 0, m.corners, corner_count);
  CHECK_HIP(hipGetLastError());
  return m;
}

void validate_sample(const Real_t* ptr) {
  Real_t sample = 0;
  CHECK_HIP(hipMemcpy(&sample, ptr, sizeof(sample), hipMemcpyDeviceToHost));
  if (!std::isfinite(sample)) {
    std::fprintf(stderr, "Verification failed: non-finite output sample\n");
    std::exit(EXIT_FAILURE);
  }
}

}  // namespace

#define TIME_LAUNCH(...) do { \
  for (int warmup_ = 0; warmup_ < 3; ++warmup_) { __VA_ARGS__; } \
  CHECK_HIP(hipGetLastError()); \
  CHECK_HIP(hipDeviceSynchronize()); \
  power_sampler.start(); \
  CHECK_HIP(hipEventRecord(start)); \
  for (int iteration_ = 0; iteration_ < iterations; ++iteration_) { \
    __VA_ARGS__; \
  } \
  CHECK_HIP(hipGetLastError()); \
  CHECK_HIP(hipEventRecord(stop)); \
  CHECK_HIP(hipEventSynchronize(stop)); \
  power_sampler.stop(); \
  float elapsed_ms_ = 0.0f; \
  CHECK_HIP(hipEventElapsedTime(&elapsed_ms_, start, stop)); \
  total_kernel_ms = elapsed_ms_; \
} while (0)

// GH1's restore_before_each_iteration mode reports kernel-only runtime while
// its power trace covers the restore+kernel envelope.  The first loop obtains
// kernel-only HIP-event time.  The second loop is the uninterrupted power run.
#define TIME_LAUNCH_WITH_RESTORE(restore_call, kernel_call) do { \
  for (int warmup_ = 0; warmup_ < 3; ++warmup_) { \
    restore_call; \
    kernel_call; \
  } \
  CHECK_HIP(hipGetLastError()); \
  CHECK_HIP(hipDeviceSynchronize()); \
  for (int iteration_ = 0; iteration_ < iterations; ++iteration_) { \
    restore_call; \
    CHECK_HIP(hipEventRecord(start)); \
    kernel_call; \
    CHECK_HIP(hipEventRecord(stop)); \
    CHECK_HIP(hipEventSynchronize(stop)); \
    float iteration_ms_ = 0.0f; \
    CHECK_HIP(hipEventElapsedTime(&iteration_ms_, start, stop)); \
    total_kernel_ms += iteration_ms_; \
  } \
  power_sampler.start(); \
  for (int iteration_ = 0; iteration_ < iterations; ++iteration_) { \
    restore_call; \
    kernel_call; \
  } \
  CHECK_HIP(hipGetLastError()); \
  CHECK_HIP(hipDeviceSynchronize()); \
  power_sampler.stop(); \
  power_interpretation = "ENVELOPE_INCLUDES_RESTORE"; \
} while (0)

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "Usage: %s <mesh-side> <iterations>\n", argv[0]);
    return EXIT_FAILURE;
  }
  const long long side_ll = parse_positive(argv[1], "mesh-side");
  const long long iterations_ll = parse_positive(argv[2], "iterations");
  if (side_ll > 512 || iterations_ll > std::numeric_limits<int>::max()) {
    std::fprintf(stderr, "mesh-side or iterations exceeds supported range\n");
    return EXIT_FAILURE;
  }
  const Index_t side = static_cast<Index_t>(side_ll);
  const int iterations = static_cast<int>(iterations_ll);
  const size_t num_elem = static_cast<size_t>(side) * side * side;
  const size_t side_plus_one = static_cast<size_t>(side) + 1;
  const size_t num_node = side_plus_one * side_plus_one * side_plus_one;
  const size_t corner_count = 8 * num_elem;
  const size_t plane_count = side_plus_one * side_plus_one;
  if (num_elem > static_cast<size_t>(std::numeric_limits<Index_t>::max()) ||
      corner_count > static_cast<size_t>(std::numeric_limits<Index_t>::max())) {
    std::fprintf(stderr, "mesh is too large for LULESH Index_t\n");
    return EXIT_FAILURE;
  }

  hipEvent_t start, stop;
  CHECK_HIP(hipEventCreate(&start));
  CHECK_HIP(hipEventCreate(&stop));
  const dim3 elem_grid = grid_for(num_elem);
  const dim3 node_grid = grid_for(num_node);
  const dim3 plane_grid = grid_for(plane_count);
  const dim3 block(kThreads);
  Real_t* verified_output = nullptr;
  double total_kernel_ms = 0.0;
  const char* power_interpretation = "PURE_KERNEL";
  const std::string power_kernel_name = std::string("lulesh_") + kernel_name();
  Mi300aPowerSampler power_sampler(
      power_kernel_name.c_str(), static_cast<size_t>(side), iterations);

#if REPLAY_ID == 0
  Real_t* sigxx = real_array(num_elem, 0); Real_t* sigyy = real_array(num_elem, 0);
  Real_t* sigzz = real_array(num_elem, 0); Real_t* p = real_array(num_elem);
  Real_t* q = real_array(num_elem, Real_t(0.25));
  TIME_LAUNCH(hipLaunchKernelGGL(fill_sig, elem_grid, block, 0, 0,
                                 sigxx, sigyy, sigzz, p, q, (Index_t)num_elem));
  verified_output = sigxx;
#elif REPLAY_ID == 1
  MeshArrays m = make_mesh(num_node, num_elem, side, false);
  Real_t* fx = real_array(corner_count, 0); Real_t* fy = real_array(corner_count, 0);
  Real_t* fz = real_array(corner_count, 0); Real_t* sx = real_array(num_elem);
  Real_t* sy = real_array(num_elem); Real_t* sz = real_array(num_elem);
  Real_t* determ = real_array(num_elem, 0);
  TIME_LAUNCH(hipLaunchKernelGGL(integrateStress, elem_grid, block, 0, 0,
      fx, fy, fz, m.x, m.y, m.z, m.nodelist, sx, sy, sz, determ,
      (Index_t)num_elem));
  verified_output = determ;
#elif REPLAY_ID == 2 || REPLAY_ID == 5
  Real_t* fxe = real_array(corner_count); Real_t* fye = real_array(corner_count);
  Real_t* fze = real_array(corner_count); Real_t* fx = real_array(num_node, 0);
  Real_t* fy = real_array(num_node, 0); Real_t* fz = real_array(num_node, 0);
  NodeElem ne = make_node_elem(num_node, corner_count);
#if REPLAY_ID == 2
  TIME_LAUNCH(hipLaunchKernelGGL(acc_final_force, node_grid, block, 0, 0,
      fxe, fye, fze, fx, fy, fz, ne.starts, ne.corners, (Index_t)num_node));
#else
  TIME_LAUNCH_WITH_RESTORE(
      (hipMemsetAsync(fx, 0, num_node * sizeof(Real_t)),
       hipMemsetAsync(fy, 0, num_node * sizeof(Real_t)),
       hipMemsetAsync(fz, 0, num_node * sizeof(Real_t))),
      hipLaunchKernelGGL(collect_final_force, node_grid, block, 0, 0,
          fxe, fye, fze, fx, fy, fz, ne.starts, ne.corners,
          (Index_t)num_node));
#endif
  verified_output = fx;
#elif REPLAY_ID == 3
  MeshArrays m = make_mesh(num_node, num_elem, side, false);
  Real_t* dvdx = real_array(corner_count, 0); Real_t* dvdy = real_array(corner_count, 0);
  Real_t* dvdz = real_array(corner_count, 0); Real_t* x8n = real_array(corner_count, 0);
  Real_t* y8n = real_array(corner_count, 0); Real_t* z8n = real_array(corner_count, 0);
  Real_t* determ = real_array(num_elem); Real_t* volo = real_array(num_elem);
  Real_t* v = real_array(num_elem); int* error = device_alloc<int>(1);
  CHECK_HIP(hipMemset(error, 0xff, sizeof(int)));
  TIME_LAUNCH(hipLaunchKernelGGL(hgc, elem_grid, block, 0, 0,
      dvdx, dvdy, dvdz, x8n, y8n, z8n, determ, m.x, m.y, m.z, m.nodelist,
      volo, v, error, (Index_t)num_elem));
  verified_output = determ;
#elif REPLAY_ID == 4
  MeshArrays m = make_mesh(num_node, num_elem, side, true);
  Real_t* dvdx = real_array(corner_count, Real_t(0.01));
  Real_t* dvdy = real_array(corner_count, Real_t(0.01));
  Real_t* dvdz = real_array(corner_count, Real_t(0.01));
  Real_t* x8n = real_array(corner_count); Real_t* y8n = real_array(corner_count);
  Real_t* z8n = real_array(corner_count); Real_t* determ = real_array(num_elem);
  Real_t* ss = real_array(num_elem); Real_t* mass = real_array(num_elem);
  Real_t* gamma = real_array(32, Real_t(0.125));
  Real_t* fx = real_array(corner_count, 0); Real_t* fy = real_array(corner_count, 0);
  Real_t* fz = real_array(corner_count, 0);
  TIME_LAUNCH(hipLaunchKernelGGL(fb, elem_grid, block, 0, 0,
      dvdx, dvdy, dvdz, x8n, y8n, z8n, determ, m.xd, m.yd, m.zd, ss, mass,
      m.nodelist, gamma, fx, fy, fz, Real_t(3.0), (Index_t)num_elem));
  verified_output = fx;
#elif REPLAY_ID == 6
  Real_t* fx = real_array(num_node); Real_t* fy = real_array(num_node);
  Real_t* fz = real_array(num_node); Real_t* mass = real_array(num_node);
  Real_t* xdd = real_array(num_node, 0); Real_t* ydd = real_array(num_node, 0);
  Real_t* zdd = real_array(num_node, 0);
  TIME_LAUNCH(hipLaunchKernelGGL(accelerationForNode, node_grid, block, 0, 0,
      fx, fy, fz, mass, xdd, ydd, zdd, (Index_t)num_node));
  verified_output = xdd;
#elif REPLAY_ID == 7
  Index_t* sx = int_array(plane_count); Index_t* sy = int_array(plane_count);
  Index_t* sz = int_array(plane_count);
  hipLaunchKernelGGL(init_symmetry, plane_grid, block, 0, 0, sx, plane_count, num_node);
  hipLaunchKernelGGL(init_symmetry, plane_grid, block, 0, 0, sy, plane_count, num_node);
  hipLaunchKernelGGL(init_symmetry, plane_grid, block, 0, 0, sz, plane_count, num_node);
  Real_t* xdd = real_array(num_node); Real_t* ydd = real_array(num_node);
  Real_t* zdd = real_array(num_node);
  auto restore_boundary = [&]() {
    hipLaunchKernelGGL(fill_real, node_grid, block, 0, 0,
                       xdd, num_node, Real_t(1.0));
    hipLaunchKernelGGL(fill_real, node_grid, block, 0, 0,
                       ydd, num_node, Real_t(1.0));
    hipLaunchKernelGGL(fill_real, node_grid, block, 0, 0,
                       zdd, num_node, Real_t(1.0));
  };
  TIME_LAUNCH_WITH_RESTORE(
      restore_boundary(),
      hipLaunchKernelGGL(applyAccelerationBoundaryConditionsForNodes,
          plane_grid, block, 0, 0, sx, sy, sz, xdd, ydd, zdd,
          0, 0, 0, (Index_t)plane_count));
  verified_output = xdd;
#elif REPLAY_ID == 8
  Real_t* xd = real_array(num_node, Real_t(0.1));
  Real_t* yd = real_array(num_node, Real_t(0.1));
  Real_t* zd = real_array(num_node, Real_t(0.1));
  Real_t* xdd = real_array(num_node, Real_t(0.01));
  Real_t* ydd = real_array(num_node, Real_t(0.01));
  Real_t* zdd = real_array(num_node, Real_t(0.01));
  auto restore_velocity = [&]() {
    hipLaunchKernelGGL(fill_real, node_grid, block, 0, 0,
                       xd, num_node, Real_t(0.1));
    hipLaunchKernelGGL(fill_real, node_grid, block, 0, 0,
                       yd, num_node, Real_t(0.1));
    hipLaunchKernelGGL(fill_real, node_grid, block, 0, 0,
                       zd, num_node, Real_t(0.1));
  };
  TIME_LAUNCH_WITH_RESTORE(
      restore_velocity(),
      hipLaunchKernelGGL(calcVelocityForNodes, node_grid, block, 0, 0,
          xd, yd, zd, xdd, ydd, zdd, Real_t(1.0e-4), Real_t(1.0e-20),
          (Index_t)num_node));
  verified_output = xd;
#elif REPLAY_ID == 9
  Real_t* x = real_array(num_node); Real_t* y = real_array(num_node);
  Real_t* z = real_array(num_node); Real_t* xd = real_array(num_node, Real_t(0.1));
  Real_t* yd = real_array(num_node, Real_t(0.1));
  Real_t* zd = real_array(num_node, Real_t(0.1));
  auto restore_position = [&]() {
    hipLaunchKernelGGL(fill_real, node_grid, block, 0, 0,
                       x, num_node, Real_t(1.0));
    hipLaunchKernelGGL(fill_real, node_grid, block, 0, 0,
                       y, num_node, Real_t(1.0));
    hipLaunchKernelGGL(fill_real, node_grid, block, 0, 0,
                       z, num_node, Real_t(1.0));
  };
  TIME_LAUNCH_WITH_RESTORE(
      restore_position(),
      hipLaunchKernelGGL(calcPositionForNodes, node_grid, block, 0, 0,
          x, y, z, xd, yd, zd, Real_t(1.0e-7), (Index_t)num_node));
  verified_output = x;
#elif REPLAY_ID == 10
  MeshArrays m = make_mesh(num_node, num_elem, side, true);
  Real_t* volo = real_array(num_elem); Real_t* v = real_array(num_elem);
  Real_t* delv = real_array(num_elem, 0); Real_t* arealg = real_array(num_elem, 0);
  Real_t* dxx = real_array(num_elem, 0); Real_t* dyy = real_array(num_elem, 0);
  Real_t* dzz = real_array(num_elem, 0); Real_t* vnew = real_array(num_elem, 0);
  TIME_LAUNCH(hipLaunchKernelGGL(calcKinematicsForElems, elem_grid, block, 0, 0,
      m.xd, m.yd, m.zd, m.x, m.y, m.z, m.nodelist, volo, v, delv, arealg,
      dxx, dyy, dzz, vnew, Real_t(1.0e-7), (Index_t)num_elem));
  verified_output = vnew;
#elif REPLAY_ID == 11
  Real_t* dxx = real_array(num_elem, Real_t(0.3));
  Real_t* dyy = real_array(num_elem, Real_t(0.2));
  Real_t* dzz = real_array(num_elem, Real_t(0.1));
  Real_t* vnew = real_array(num_elem); Real_t* vdov = real_array(num_elem, 0);
  int* error = device_alloc<int>(1); CHECK_HIP(hipMemset(error, 0xff, sizeof(int)));
  auto restore_strain = [&]() {
    hipLaunchKernelGGL(fill_real, elem_grid, block, 0, 0,
                       dxx, num_elem, Real_t(0.3));
    hipLaunchKernelGGL(fill_real, elem_grid, block, 0, 0,
                       dyy, num_elem, Real_t(0.2));
    hipLaunchKernelGGL(fill_real, elem_grid, block, 0, 0,
                       dzz, num_elem, Real_t(0.1));
    hipLaunchKernelGGL(fill_real, elem_grid, block, 0, 0,
                       vdov, num_elem, Real_t(0.0));
    CHECK_HIP(hipMemsetAsync(error, 0xff, sizeof(int)));
  };
  TIME_LAUNCH_WITH_RESTORE(
      restore_strain(),
      hipLaunchKernelGGL(calcStrainRates, elem_grid, block, 0, 0,
          dxx, dyy, dzz, vnew, vdov, error, (Index_t)num_elem));
  verified_output = vdov;
#elif REPLAY_ID == 12
  MeshArrays m = make_mesh(num_node, num_elem, side, true);
  Real_t* volo = real_array(num_elem); Real_t* vnew = real_array(num_elem);
  Real_t* dve = real_array(num_elem, 0); Real_t* dxe = real_array(num_elem, 0);
  Real_t* dvz = real_array(num_elem, 0); Real_t* dxz = real_array(num_elem, 0);
  Real_t* dvx = real_array(num_elem, 0); Real_t* dxx = real_array(num_elem, 0);
  TIME_LAUNCH(hipLaunchKernelGGL(calcMonotonicQGradientsForElems,
      elem_grid, block, 0, 0, m.xd, m.yd, m.zd, m.x, m.y, m.z, m.nodelist,
      volo, dve, dxe, dvz, dxz, dvx, dxx, vnew, (Index_t)num_elem));
  verified_output = dve;
#endif

  validate_sample(verified_output);
  const double total_s = total_kernel_ms / 1000.0;
  const double average_ms = total_kernel_ms / iterations;
  std::printf("power_interpretation=%s\n", power_interpretation);
  std::printf("kernel,problem size,iterations,total kernel time [s],avg kernel time [ms],GFLOP/s,TFLOP/s\n");
  std::printf("%s,%d,%d,%.9f,%.9f,0,0\n", kernel_name(), side,
              iterations, total_s, average_ms);
  std::printf("LULESH_REPLAY_SUCCESS kernel=%s n=%d iterations=%d avg_ms=%.9f\n",
              kernel_name(), side, iterations, average_ms);

  CHECK_HIP(hipEventDestroy(start));
  CHECK_HIP(hipEventDestroy(stop));
  for (void* ptr : allocations) CHECK_HIP(hipFree(ptr));
  return EXIT_SUCCESS;
}

