#include <cuda_runtime.h>
#include <stdint.h>

#include "XSbench_header.h"

// Kernel-only extraction of Simulation.cu::lookup and its device dependencies.
// Host initialization, CPU verification, CLI handling, timing, and NVMON
// regions intentionally remain in the full XSBench program.

static __device__ __forceinline__ long xsbench_grid_search(
    long n, double quarry, const double *values)
{
    long lower_limit = 0;
    long upper_limit = n - 1;
    long length = upper_limit - lower_limit;

    while (length > 1) {
        long examination_point = lower_limit + length / 2;
        if (values[examination_point] > quarry)
            upper_limit = examination_point;
        else
            lower_limit = examination_point;
        length = upper_limit - lower_limit;
    }

    return lower_limit;
}

static __device__ __forceinline__ long xsbench_grid_search_nuclide(
    double quarry, const NuclideGridPoint *grid, long low, long high)
{
    long lower_limit = low;
    long upper_limit = high;
    long length = upper_limit - lower_limit;

    while (length > 1) {
        long examination_point = lower_limit + length / 2;
        if (grid[examination_point].energy > quarry)
            upper_limit = examination_point;
        else
            lower_limit = examination_point;
        length = upper_limit - lower_limit;
    }

    return lower_limit;
}

static __device__ __forceinline__ double xsbench_lcg_random_double(
    uint64_t *seed)
{
    const uint64_t modulus = 9223372036854775808ULL;
    const uint64_t multiplier = 2806196910506780709ULL;
    *seed = (multiplier * (*seed) + 1ULL) % modulus;
    return (double)(*seed) / (double)modulus;
}

static __device__ __forceinline__ uint64_t xsbench_fast_forward_lcg(
    uint64_t seed, uint64_t n)
{
    const uint64_t modulus = 9223372036854775808ULL;
    uint64_t multiplier = 2806196910506780709ULL;
    uint64_t increment = 1ULL;
    uint64_t new_multiplier = 1ULL;
    uint64_t new_increment = 0ULL;

    n %= modulus;
    while (n > 0) {
        if (n & 1ULL) {
            new_multiplier *= multiplier;
            new_increment = new_increment * multiplier + increment;
        }
        increment *= multiplier + 1ULL;
        multiplier *= multiplier;
        n >>= 1;
    }

    return (new_multiplier * seed + new_increment) % modulus;
}

static __device__ __forceinline__ int xsbench_pick_mat(uint64_t *seed)
{
    const double distribution[12] = {
        0.140, 0.052, 0.275, 0.134, 0.154, 0.064,
        0.066, 0.055, 0.008, 0.015, 0.025, 0.013
    };
    double roll = xsbench_lcg_random_double(seed);

    for (int i = 0; i < 12; ++i) {
        double running = 0.0;
        for (int j = i; j > 0; --j)
            running += distribution[j];
        if (roll < running)
            return i;
    }

    return 0;
}

static __device__ __forceinline__ void xsbench_calculate_micro_xs(
    double particle_energy,
    int nuclide,
    long n_isotopes,
    long n_gridpoints,
    const double *unionized_energy,
    const int *index_grid,
    const NuclideGridPoint *nuclide_grid,
    long index,
    double *xs_vector,
    int grid_type,
    int hash_bins)
{
    long low_index;

    if (grid_type == NUCLIDE) {
        long offset = nuclide * n_gridpoints;
        index = xsbench_grid_search_nuclide(
            particle_energy,
            nuclide_grid,
            offset,
            offset + n_gridpoints - 1);
        low_index = index == n_gridpoints - 1 ? index - 1 : index;
    }
    else if (grid_type == UNIONIZED) {
        int grid_index = index_grid[index * n_isotopes + nuclide];
        if (grid_index == n_gridpoints - 1)
            low_index = nuclide * n_gridpoints + grid_index - 1;
        else
            low_index = nuclide * n_gridpoints + grid_index;
    }
    else {
        int lower_hash_index = index_grid[index * n_isotopes + nuclide];
        int upper_hash_index;
        if (index == hash_bins - 1)
            upper_hash_index = n_gridpoints - 1;
        else
            upper_hash_index =
                index_grid[(index + 1) * n_isotopes + nuclide] + 1;

        double low_energy =
            nuclide_grid[nuclide * n_gridpoints + lower_hash_index].energy;
        double high_energy =
            nuclide_grid[nuclide * n_gridpoints + upper_hash_index].energy;
        long lower;
        if (particle_energy <= low_energy)
            lower = nuclide * n_gridpoints;
        else if (particle_energy >= high_energy)
            lower = nuclide * n_gridpoints + n_gridpoints - 1;
        else {
            long offset = nuclide * n_gridpoints;
            lower = xsbench_grid_search_nuclide(
                particle_energy,
                nuclide_grid,
                offset + lower_hash_index,
                offset + upper_hash_index);
        }

        low_index = lower % n_gridpoints == n_gridpoints - 1 ?
            lower - 1 : lower;
    }

    const NuclideGridPoint low = nuclide_grid[low_index];
    const NuclideGridPoint high = nuclide_grid[low_index + 1];
    double factor = (high.energy - particle_energy) /
                    (high.energy - low.energy);

    xs_vector[0] = high.total_xs -
        factor * (high.total_xs - low.total_xs);
    xs_vector[1] = high.elastic_xs -
        factor * (high.elastic_xs - low.elastic_xs);
    xs_vector[2] = high.absorbtion_xs -
        factor * (high.absorbtion_xs - low.absorbtion_xs);
    xs_vector[3] = high.fission_xs -
        factor * (high.fission_xs - low.fission_xs);
    xs_vector[4] = high.nu_fission_xs -
        factor * (high.nu_fission_xs - low.nu_fission_xs);

    (void)unionized_energy;
}

static __device__ __forceinline__ void xsbench_calculate_macro_xs(
    double particle_energy,
    int material,
    long n_isotopes,
    long n_gridpoints,
    const int *num_nucs,
    const double *concentrations,
    const double *unionized_energy,
    const int *index_grid,
    const NuclideGridPoint *nuclide_grid,
    const int *materials,
    double *macro_xs_vector,
    int grid_type,
    int hash_bins,
    int max_num_nucs)
{
    long index = -1;
    for (int channel = 0; channel < 5; ++channel)
        macro_xs_vector[channel] = 0.0;

    if (grid_type == UNIONIZED)
        index = xsbench_grid_search(
            n_isotopes * n_gridpoints,
            particle_energy,
            unionized_energy);
    else if (grid_type == HASH)
        index = particle_energy * hash_bins;

    for (int j = 0; j < num_nucs[material]; ++j) {
        double micro_xs_vector[5];
        int offset = material * max_num_nucs + j;
        int nuclide = materials[offset];
        double concentration = concentrations[offset];

        xsbench_calculate_micro_xs(
            particle_energy,
            nuclide,
            n_isotopes,
            n_gridpoints,
            unionized_energy,
            index_grid,
            nuclide_grid,
            index,
            micro_xs_vector,
            grid_type,
            hash_bins);

        for (int channel = 0; channel < 5; ++channel)
            macro_xs_vector[channel] +=
                micro_xs_vector[channel] * concentration;
    }
}

// CUDA: Simulation.cu::lookup
__global__ void lookup(
    const int *__restrict__ num_nucs,
    const double *__restrict__ concentrations,
    const int *__restrict__ materials,
    const NuclideGridPoint *__restrict__ nuclide_grid,
    int *__restrict__ verification,
    const double *__restrict__ unionized_energy,
    const int *__restrict__ index_grid,
    int n_lookups,
    long n_isotopes,
    long n_gridpoints,
    int grid_type,
    int hash_bins,
    int max_num_nucs)
{
    int lookup_index = threadIdx.x + blockIdx.x * blockDim.x;
    if (lookup_index >= n_lookups)
        return;

    uint64_t seed = xsbench_fast_forward_lcg(
        STARTING_SEED, 2ULL * (uint64_t)lookup_index);
    double particle_energy = xsbench_lcg_random_double(&seed);
    int material = xsbench_pick_mat(&seed);
    double macro_xs_vector[5] = {0.0};

    xsbench_calculate_macro_xs(
        particle_energy,
        material,
        n_isotopes,
        n_gridpoints,
        num_nucs,
        concentrations,
        unionized_energy,
        index_grid,
        nuclide_grid,
        materials,
        macro_xs_vector,
        grid_type,
        hash_bins,
        max_num_nucs);

    double maximum = -1.0;
    int maximum_index = 0;
    for (int channel = 0; channel < 5; ++channel) {
        if (macro_xs_vector[channel] > maximum) {
            maximum = macro_xs_vector[channel];
            maximum_index = channel;
        }
    }
    verification[lookup_index] = maximum_index + 1;
}
