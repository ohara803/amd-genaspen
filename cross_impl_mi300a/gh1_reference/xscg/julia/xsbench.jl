#!/usr/bin/env julia
# XSBench CUDA-corresponding Julia implementation.
# Initialization and CPU verification are intentionally outside NVMON regions.

using CUDA
using Printf

const XSBENCH_THREADS = 256
const XSBENCH_KERNEL_TAG = "XSBENCH_lookup"

const XSBENCH_STARTING_SEED = UInt64(1070)
const XSBENCH_LCG_A = UInt64(2806196910506780709)
const XSBENCH_LCG_MASK = (UInt64(1) << 63) - UInt64(1)

const XSBENCH_UNIONIZED = Int32(0)
const XSBENCH_NUCLIDE = Int32(1)
const XSBENCH_HASH = Int32(2)

struct XSNuclideGridPoint
    energy::Float64
    total_xs::Float64
    elastic_xs::Float64
    absorbtion_xs::Float64
    fission_xs::Float64
    nu_fission_xs::Float64
end

@inline function xs_lcg_random(seed::UInt64)
    next_seed = (XSBENCH_LCG_A * seed + UInt64(1)) & XSBENCH_LCG_MASK
    return next_seed, Float64(next_seed) / 9223372036854775808.0
end

@inline function xs_fast_forward(seed::UInt64, n::UInt64)
    a = XSBENCH_LCG_A
    c = UInt64(1)
    a_new = UInt64(1)
    c_new = UInt64(0)

    while n > UInt64(0)
        if (n & UInt64(1)) != UInt64(0)
            a_new *= a
            c_new = c_new * a + c
        end
        c *= a + UInt64(1)
        a *= a
        n >>= 1
    end

    return (a_new * seed + c_new) & XSBENCH_LCG_MASK
end

@inline function xs_pick_mat(roll::Float64)
    roll < 0.052 && return 1
    roll < 0.275 + 0.052 && return 2
    roll < 0.134 + 0.275 + 0.052 && return 3
    roll < 0.154 + 0.134 + 0.275 + 0.052 && return 4
    roll < 0.064 + 0.154 + 0.134 + 0.275 + 0.052 && return 5
    roll < 0.066 + 0.064 + 0.154 + 0.134 + 0.275 + 0.052 && return 6
    roll < 0.055 + 0.066 + 0.064 + 0.154 + 0.134 + 0.275 + 0.052 && return 7
    roll < 0.008 + 0.055 + 0.066 + 0.064 + 0.154 + 0.134 + 0.275 + 0.052 && return 8
    roll < 0.015 + 0.008 + 0.055 + 0.066 + 0.064 + 0.154 + 0.134 + 0.275 + 0.052 && return 9
    roll < 0.025 + 0.015 + 0.008 + 0.055 + 0.066 + 0.064 + 0.154 + 0.134 + 0.275 + 0.052 && return 10
    roll < 0.013 + 0.025 + 0.015 + 0.008 + 0.055 + 0.066 + 0.064 + 0.154 + 0.134 + 0.275 + 0.052 && return 11
    return 0
end

@inline function xs_grid_search(n::Int, quarry::Float64, values)
    lower = 0
    upper = n - 1
    length = upper - lower
    while length > 1
        point = lower + length ÷ 2
        if values[point + 1] > quarry
            upper = point
        else
            lower = point
        end
        length = upper - lower
    end
    return lower
end

@inline function xs_grid_search_nuclide(
    quarry::Float64, grid, low::Int, high::Int
)
    lower = low
    upper = high
    length = upper - lower
    while length > 1
        point = lower + length ÷ 2
        if grid[point + 1].energy > quarry
            upper = point
        else
            lower = point
        end
        length = upper - lower
    end
    return lower
end

@inline function xs_micro_xs(
    p_energy::Float64,
    nuc::Int,
    n_isotopes::Int,
    n_gridpoints::Int,
    unionized_energy,
    index_grid,
    nuclide_grid,
    idx::Int,
    grid_type::Int32,
    hash_bins::Int,
)
    low_idx = 0
    if grid_type == XSBENCH_NUCLIDE
        offset = nuc * n_gridpoints
        found = xs_grid_search_nuclide(
            p_energy, nuclide_grid, offset, offset + n_gridpoints - 1
        )
        low_idx = found == n_gridpoints - 1 ? found - 1 : found
    elseif grid_type == XSBENCH_UNIONIZED
        grid_idx = Int(index_grid[idx * n_isotopes + nuc + 1])
        low_idx = grid_idx == n_gridpoints - 1 ?
            nuc * n_gridpoints + grid_idx - 1 :
            nuc * n_gridpoints + grid_idx
    else
        u_low = Int(index_grid[idx * n_isotopes + nuc + 1])
        u_high = idx == hash_bins - 1 ?
            n_gridpoints - 1 :
            Int(index_grid[(idx + 1) * n_isotopes + nuc + 1]) + 1
        e_low = nuclide_grid[nuc * n_gridpoints + u_low + 1].energy
        e_high = nuclide_grid[nuc * n_gridpoints + u_high + 1].energy
        lower = if p_energy <= e_low
            nuc * n_gridpoints
        elseif p_energy >= e_high
            nuc * n_gridpoints + n_gridpoints - 1
        else
            offset = nuc * n_gridpoints
            xs_grid_search_nuclide(
                p_energy, nuclide_grid, offset + u_low, offset + u_high
            )
        end
        low_idx = lower % n_gridpoints == n_gridpoints - 1 ? lower - 1 : lower
    end

    low = nuclide_grid[low_idx + 1]
    high = nuclide_grid[low_idx + 2]
    f = (high.energy - p_energy) / (high.energy - low.energy)
    return (
        high.total_xs - f * (high.total_xs - low.total_xs),
        high.elastic_xs - f * (high.elastic_xs - low.elastic_xs),
        high.absorbtion_xs - f * (high.absorbtion_xs - low.absorbtion_xs),
        high.fission_xs - f * (high.fission_xs - low.fission_xs),
        high.nu_fission_xs - f * (high.nu_fission_xs - low.nu_fission_xs),
    )
end

@inline function xs_macro_xs(
    p_energy::Float64,
    mat::Int,
    n_isotopes::Int,
    n_gridpoints::Int,
    num_nucs,
    concs,
    unionized_energy,
    index_grid,
    nuclide_grid,
    mats,
    grid_type::Int32,
    hash_bins::Int,
    max_num_nucs::Int,
)
    idx = if grid_type == XSBENCH_UNIONIZED
        xs_grid_search(n_isotopes * n_gridpoints, p_energy, unionized_energy)
    elseif grid_type == XSBENCH_HASH
        trunc(Int, p_energy * Float64(hash_bins))
    else
        -1
    end

    macro_1 = 0.0
    macro_2 = 0.0
    macro_3 = 0.0
    macro_4 = 0.0
    macro_5 = 0.0
    count = Int(num_nucs[mat + 1])
    for j in 0:(count - 1)
        offset = mat * max_num_nucs + j + 1
        nuc = Int(mats[offset])
        concentration = concs[offset]
        micro = xs_micro_xs(
            p_energy,
            nuc,
            n_isotopes,
            n_gridpoints,
            unionized_energy,
            index_grid,
            nuclide_grid,
            idx,
            grid_type,
            hash_bins,
        )
        macro_1 += micro[1] * concentration
        macro_2 += micro[2] * concentration
        macro_3 += micro[3] * concentration
        macro_4 += micro[4] * concentration
        macro_5 += micro[5] * concentration
    end
    return (macro_1, macro_2, macro_3, macro_4, macro_5)
end

function xsbench_lookup_kernel!(
    num_nucs,
    concs,
    mats,
    nuclide_grid,
    verification,
    unionized_energy,
    index_grid,
    n_lookups::Int,
    n_isotopes::Int,
    n_gridpoints::Int,
    grid_type::Int32,
    hash_bins::Int,
    max_num_nucs::Int,
)
    lookup_index = (blockIdx().x - 1) * blockDim().x + threadIdx().x - 1
    if lookup_index < n_lookups
        seed = xs_fast_forward(
            XSBENCH_STARTING_SEED, UInt64(2) * UInt64(lookup_index)
        )
        seed, p_energy = xs_lcg_random(seed)
        seed, material_roll = xs_lcg_random(seed)
        mat = xs_pick_mat(material_roll)
        macro_xs = xs_macro_xs(
            p_energy,
            mat,
            n_isotopes,
            n_gridpoints,
            num_nucs,
            concs,
            unionized_energy,
            index_grid,
            nuclide_grid,
            mats,
            grid_type,
            hash_bins,
            max_num_nucs,
        )
        max_value = -1.0
        max_index = 0
        for channel in 1:5
            if macro_xs[channel] > max_value
                max_value = macro_xs[channel]
                max_index = channel - 1
            end
        end
        verification[lookup_index + 1] = Int32(max_index + 1)
    end
    return nothing
end

const USE_LIKWID = get(ENV, "LIKWID_NVMON", "0") == "1"
const NVMON_ACTIVE = Ref(false)

module NvmonMarker

const liblikwid = joinpath(
    get(ENV, "LIKWID_LIB", "/home/k43012/likwid-5.5.1-range-backend/lib"),
    "liblikwid.so",
)

function check_status(code, operation)
    code == 0 || error("LIKWID $(operation) failed: code=$(code)")
end

init() = ccall((:nvmon_markerInit, liblikwid), Cvoid, ())

function registerregion(tag::AbstractString)
    code = ccall((:nvmon_markerRegisterRegion, liblikwid), Cint, (Cstring,), tag)
    check_status(code, "registerregion")
end

function startregion(tag::AbstractString)
    code = ccall((:nvmon_markerStartRegion, liblikwid), Cint, (Cstring,), tag)
    check_status(code, "startregion")
end

function stopregion(tag::AbstractString)
    code = ccall((:nvmon_markerStopRegion, liblikwid), Cint, (Cstring,), tag)
    check_status(code, "stopregion")
end

close() = ccall((:nvmon_markerClose, liblikwid), Cvoid, ())

end # module NvmonMarker

Base.@kwdef mutable struct XSOptions
    simulation_method::Symbol = :history
    n_isotopes::Int = 355
    n_gridpoints::Int = 11303
    lookups::Int = 34
    particles::Int = 500_000
    hm::String = "large"
    grid_type::Int32 = XSBENCH_UNIONIZED
    hash_bins::Int = 10_000
    binary_mode::Symbol = :none
    kernel_id::Int = 0
    kernel_repeat::Int = 1
end

struct XSSimulationData
    num_nucs::Vector{Int32}
    concs::Vector{Float64}
    mats::Vector{Int32}
    unionized_energy::Vector{Float64}
    index_grid::Vector{Int32}
    nuclide_grid::Vector{XSNuclideGridPoint}
    max_num_nucs::Int
end

function cli_error(message="")
    isempty(message) || println(stderr, "Error: ", message)
    println(stderr, "Usage: julia xsbench.jl -m event [options]")
    println(stderr, "  -s small|large|XL|XXL  -g gridpoints  -l lookups")
    println(stderr, "  -G unionized|nuclide|hash  -h hash_bins  -r repeats")
    return 4
end

function parse_cli(args)
    opts = XSOptions()
    default_lookups = true
    default_particles = true
    user_gridpoints = false
    i = 1

    while i <= length(args)
        flag = args[i]
        i == length(args) && return nothing, cli_error("missing value for $(flag)")
        value = args[i + 1]
        i += 2

        if flag == "-g"
            opts.n_gridpoints = parse(Int, value)
            user_gridpoints = true
        elseif flag == "-m"
            if value == "history"
                opts.simulation_method = :history
            elseif value == "event"
                opts.simulation_method = :event
                if default_lookups && default_particles
                    opts.lookups *= opts.particles
                    opts.particles = 0
                end
            else
                return nothing, cli_error("invalid simulation method")
            end
        elseif flag == "-l"
            opts.lookups = parse(Int, value)
            default_lookups = false
        elseif flag == "-h"
            opts.hash_bins = parse(Int, value)
        elseif flag == "-p"
            opts.particles = parse(Int, value)
            default_particles = false
        elseif flag == "-s"
            opts.hm = value
        elseif flag == "-G"
            opts.grid_type = value == "unionized" ? XSBENCH_UNIONIZED :
                value == "nuclide" ? XSBENCH_NUCLIDE :
                value == "hash" ? XSBENCH_HASH : Int32(-1)
        elseif flag == "-b"
            opts.binary_mode = value == "read" ? :read :
                value == "write" ? :write : :invalid
        elseif flag == "-k"
            opts.kernel_id = parse(Int, value)
        elseif flag == "-r"
            opts.kernel_repeat = parse(Int, value)
        else
            return nothing, cli_error("unknown option $(flag)")
        end
    end

    lowercase_hm = lowercase(opts.hm)
    lowercase_hm in ("small", "large", "xl", "xxl") ||
        return nothing, cli_error("invalid benchmark size")
    opts.hm = lowercase_hm == "xl" ? "XL" : lowercase_hm == "xxl" ? "XXL" : lowercase_hm
    opts.n_isotopes = lowercase_hm == "small" ? 68 : 355
    if lowercase_hm == "xl" && !user_gridpoints
        opts.n_gridpoints = 238_847
    elseif lowercase_hm == "xxl" && !user_gridpoints
        opts.n_gridpoints = trunc(Int, 238_847 * 2.1)
    end

    opts.n_gridpoints >= 2 || return nothing, cli_error("gridpoints must be at least 2")
    opts.lookups >= 1 || return nothing, cli_error("lookups must be positive")
    opts.hash_bins >= 1 || return nothing, cli_error("hash bins must be positive")
    opts.kernel_repeat >= 1 || return nothing, cli_error("repeat count must be positive")
    opts.grid_type >= 0 || return nothing, cli_error("invalid grid type")
    opts.binary_mode == :none || return nothing, cli_error("binary mode is not implemented")
    opts.kernel_id == 0 || return nothing, cli_error("only kernel ID 0 is implemented")
    return opts, 0
end

function format_integer(value::Integer)
    chars = collect(string(value))
    output = IOBuffer()
    for (i, char) in enumerate(chars)
        i > 1 && (length(chars) - i + 1) % 3 == 0 && print(output, ',')
        print(output, char)
    end
    return String(take!(output))
end

function grid_type_name(grid_type)
    grid_type == XSBENCH_UNIONIZED && return "Unionized Grid"
    grid_type == XSBENCH_NUCLIDE && return "Nuclide Grid"
    return "Hash"
end

function estimated_memory_mb(opts)
    grid_points = Float64(opts.n_isotopes) * Float64(opts.n_gridpoints)
    bytes = grid_points * sizeof(XSNuclideGridPoint)
    if opts.grid_type == XSBENCH_UNIONIZED
        bytes += grid_points * sizeof(Float64)
        bytes += grid_points * Float64(opts.n_isotopes) * sizeof(Int32)
    elseif opts.grid_type == XSBENCH_HASH
        bytes += Float64(opts.hash_bins) * Float64(opts.n_isotopes) * sizeof(Int32)
    end
    return ceil(Int, bytes / 1024.0^2)
end

function print_inputs(opts)
    println("                                  INPUT SUMMARY")
    println("="^80)
    println("Simulation Method:            Event Based")
    @printf("Grid Type:                    %s\n", grid_type_name(opts.grid_type))
    println("Materials:                    12")
    @printf("H-M Benchmark Size:           %s\n", opts.hm)
    @printf("Total Nuclides:               %d\n", opts.n_isotopes)
    @printf("Gridpoints (per Nuclide):     %s\n", format_integer(opts.n_gridpoints))
    if opts.grid_type == XSBENCH_HASH
        @printf("Hash Bins:                    %s\n", format_integer(opts.hash_bins))
    elseif opts.grid_type == XSBENCH_UNIONIZED
        @printf(
            "Unionized Energy Gridpoints:  %s\n",
            format_integer(opts.n_isotopes * opts.n_gridpoints),
        )
    end
    @printf("Total XS Lookups:             %s\n", format_integer(opts.lookups))
    @printf("Est. Memory Usage (MB):       %s\n", format_integer(estimated_memory_mb(opts)))
    println("Binary File Mode:             Off")
    println("="^80)
    println("                         INITIALIZATION - DO NOT PROFILE")
    println("="^80)
end

function load_materials(n_isotopes)
    num_nucs = Int32[34, 5, 4, 4, 27, 21, 21, 21, 21, 21, 9, 9]
    if n_isotopes != 68
        num_nucs[1] = 321
    end
    max_num_nucs = maximum(Int, num_nucs)
    mats = zeros(Int32, 12 * max_num_nucs)

    small_fuel = Int32[
        58, 59, 60, 61, 40, 42, 43, 44, 45, 46, 1, 2, 3, 7, 8, 9, 10,
        29, 57, 47, 48, 0, 62, 15, 33, 34, 52, 53, 54, 55, 56, 18, 23, 41,
    ]
    fuel = n_isotopes == 68 ? small_fuel : vcat(small_fuel, Int32.(68:354))
    material_lists = (
        fuel,
        Int32[63, 64, 65, 66, 67],
        Int32[24, 41, 4, 5],
        Int32[24, 41, 4, 5],
        Int32[19,20,21,22,35,36,37,38,39,25,27,28,29,30,31,32,26,49,50,51,11,12,13,14,6,16,17],
        Int32[24,41,4,5,19,20,21,22,35,36,37,38,39,25,49,50,51,11,12,13,14],
        Int32[24,41,4,5,19,20,21,22,35,36,37,38,39,25,49,50,51,11,12,13,14],
        Int32[24,41,4,5,19,20,21,22,35,36,37,38,39,25,49,50,51,11,12,13,14],
        Int32[24,41,4,5,19,20,21,22,35,36,37,38,39,25,49,50,51,11,12,13,14],
        Int32[24,41,4,5,19,20,21,22,35,36,37,38,39,25,49,50,51,11,12,13,14],
        Int32[24, 41, 4, 5, 63, 64, 65, 66, 67],
        Int32[24, 41, 4, 5, 63, 64, 65, 66, 67],
    )
    for mat in 0:11
        values = material_lists[mat + 1]
        copyto!(mats, mat * max_num_nucs + 1, values, 1, length(values))
    end

    concs = zeros(Float64, length(mats))
    seed = XSBENCH_STARTING_SEED * XSBENCH_STARTING_SEED
    for mat in 0:11
        for j in 0:(Int(num_nucs[mat + 1]) - 1)
            seed, value = xs_lcg_random(seed)
            concs[mat * max_num_nucs + j + 1] = value
        end
    end
    return num_nucs, mats, concs, max_num_nucs
end

function initialize_data(opts)
    grid_length = opts.n_isotopes * opts.n_gridpoints
    nuclide_grid = Vector{XSNuclideGridPoint}(undef, grid_length)
    seed = UInt64(42)
    for i in eachindex(nuclide_grid)
        seed, energy = xs_lcg_random(seed)
        seed, total = xs_lcg_random(seed)
        seed, elastic = xs_lcg_random(seed)
        seed, absorption = xs_lcg_random(seed)
        seed, fission = xs_lcg_random(seed)
        seed, nu_fission = xs_lcg_random(seed)
        nuclide_grid[i] = XSNuclideGridPoint(
            energy, total, elastic, absorption, fission, nu_fission
        )
    end
    for isotope in 0:(opts.n_isotopes - 1)
        first = isotope * opts.n_gridpoints + 1
        last = first + opts.n_gridpoints - 1
        sort!(view(nuclide_grid, first:last); by=point -> point.energy)
    end

    unionized_energy = Float64[]
    index_grid = Int32[]
    if opts.grid_type == XSBENCH_UNIONIZED
        unionized_energy = sort!([point.energy for point in nuclide_grid])
        index_grid = Vector{Int32}(undef, length(unionized_energy) * opts.n_isotopes)
        idx_low = zeros(Int, opts.n_isotopes)
        energy_high = [
            nuclide_grid[isotope * opts.n_gridpoints + 2].energy
            for isotope in 0:(opts.n_isotopes - 1)
        ]
        for e in 0:(length(unionized_energy) - 1)
            energy = unionized_energy[e + 1]
            for isotope in 0:(opts.n_isotopes - 1)
                if energy >= energy_high[isotope + 1] &&
                   idx_low[isotope + 1] != opts.n_gridpoints - 2
                    idx_low[isotope + 1] += 1
                    energy_high[isotope + 1] = nuclide_grid[
                        isotope * opts.n_gridpoints + idx_low[isotope + 1] + 2
                    ].energy
                end
                index_grid[e * opts.n_isotopes + isotope + 1] =
                    Int32(idx_low[isotope + 1])
            end
        end
    elseif opts.grid_type == XSBENCH_HASH
        index_grid = Vector{Int32}(undef, opts.hash_bins * opts.n_isotopes)
        for e in 0:(opts.hash_bins - 1)
            energy = Float64(e) / Float64(opts.hash_bins)
            for isotope in 0:(opts.n_isotopes - 1)
                offset = isotope * opts.n_gridpoints
                index_grid[e * opts.n_isotopes + isotope + 1] = Int32(
                    xs_grid_search_nuclide(
                        energy,
                        nuclide_grid,
                        offset,
                        offset + opts.n_gridpoints - 1,
                    ) - offset
                )
            end
        end
    end

    num_nucs, mats, concs, max_num_nucs = load_materials(opts.n_isotopes)
    return XSSimulationData(
        num_nucs,
        concs,
        mats,
        unionized_energy,
        index_grid,
        nuclide_grid,
        max_num_nucs,
    )
end

function launch_lookup!(device, opts)
    blocks = cld(opts.lookups, XSBENCH_THREADS)
    CUDA.@cuda threads=XSBENCH_THREADS blocks=blocks xsbench_lookup_kernel!(
        device.num_nucs,
        device.concs,
        device.mats,
        device.nuclide_grid,
        device.verification,
        device.unionized_energy,
        device.index_grid,
        opts.lookups,
        opts.n_isotopes,
        opts.n_gridpoints,
        opts.grid_type,
        opts.hash_bins,
        device.max_num_nucs,
    )
    return nothing
end

function run_gpu(opts, data)
    unionized_host = isempty(data.unionized_energy) ? [0.0] : data.unionized_energy
    index_host = isempty(data.index_grid) ? Int32[0] : data.index_grid
    device = (
        num_nucs=CuArray(data.num_nucs),
        concs=CuArray(data.concs),
        mats=CuArray(data.mats),
        nuclide_grid=CuArray(data.nuclide_grid),
        verification=CuArray{Int32}(undef, opts.lookups),
        unionized_energy=CuArray(unionized_host),
        index_grid=CuArray(index_host),
        max_num_nucs=data.max_num_nucs,
    )

    # JIT compilation and first-use runtime work stay outside NVMON.
    launch_lookup!(device, opts)
    CUDA.synchronize()
    start_event = CUDA.CuEvent()
    stop_event = CUDA.CuEvent()
    CUDA.record(start_event)
    CUDA.record(stop_event)
    CUDA.synchronize(stop_event)
    CUDA.elapsed(start_event, stop_event)

    marker_initialized = false
    total_kernel_seconds = 0.0
    try
        if USE_LIKWID
            NvmonMarker.init()
            marker_initialized = true
            NvmonMarker.registerregion(XSBENCH_KERNEL_TAG)
            NVMON_ACTIVE[] = true
        end

        for _ in 1:opts.kernel_repeat
            CUDA.record(start_event)
            NVMON_ACTIVE[] && NvmonMarker.startregion(XSBENCH_KERNEL_TAG)
            completed = false
            try
                launch_lookup!(device, opts)
                CUDA.record(stop_event)
                CUDA.synchronize(stop_event)
                completed = true
            finally
                if NVMON_ACTIVE[]
                    completed || CUDA.synchronize()
                    NvmonMarker.stopregion(XSBENCH_KERNEL_TAG)
                end
            end
            total_kernel_seconds += Float64(CUDA.elapsed(start_event, stop_event))
        end

        checksum = sum(UInt64, Array(device.verification))
        return checksum, total_kernel_seconds
    finally
        NVMON_ACTIVE[] = false
        if marker_initialized
            CUDA.synchronize()
            NvmonMarker.close()
        end
    end
end

function run_reference(opts, data)
    verification = Vector{Int32}(undef, opts.lookups)
    unionized = isempty(data.unionized_energy) ? [0.0] : data.unionized_energy
    index_grid = isempty(data.index_grid) ? Int32[0] : data.index_grid
    for lookup_index in 0:(opts.lookups - 1)
        seed = xs_fast_forward(
            XSBENCH_STARTING_SEED, UInt64(2) * UInt64(lookup_index)
        )
        seed, p_energy = xs_lcg_random(seed)
        seed, material_roll = xs_lcg_random(seed)
        mat = xs_pick_mat(material_roll)
        macro_xs = xs_macro_xs(
            p_energy,
            mat,
            opts.n_isotopes,
            opts.n_gridpoints,
            data.num_nucs,
            data.concs,
            unionized,
            index_grid,
            data.nuclide_grid,
            data.mats,
            opts.grid_type,
            opts.hash_bins,
            data.max_num_nucs,
        )
        max_value = -1.0
        max_index = 0
        for channel in 1:5
            if macro_xs[channel] > max_value
                max_value = macro_xs[channel]
                max_index = channel - 1
            end
        end
        verification[lookup_index + 1] = Int32(max_index + 1)
    end
    return sum(UInt64, verification)
end

function print_results(opts, kernel_time, gpu_checksum, cpu_checksum)
    avg_launch_ms = opts.kernel_repeat > 0 ?
        kernel_time * 1000.0 / Float64(opts.kernel_repeat) : 0.0

    println("problem size, # of iterations, kernel time [s]")
    @printf("%d,%d,%.9f\n", opts.lookups, opts.kernel_repeat, kernel_time)
    println(
        "problem size, iterations, total time [s], " *
        "avg iteration kernel time [ms], GFLOP/s, TFLOP/s"
    )
    @printf(
        "%d,%d,%.9f,%.9f,%.9f,%.9f\n",
        opts.lookups,
        opts.kernel_repeat,
        kernel_time,
        avg_launch_ms,
        0.0,
        0.0,
    )
    println(
        "kernel, # of launches, kernel time [s], " *
        "avg launch time [ms]"
    )
    @printf(
        "%s,%d,%.9f,%.9f\n",
        XSBENCH_KERNEL_TAG,
        opts.kernel_repeat,
        kernel_time,
        avg_launch_ms,
    )

    if gpu_checksum == cpu_checksum
        @printf(stderr, "verification_checksum=%d,valid=true\n", gpu_checksum)
    else
        @printf(
            stderr,
            "verification_checksum=%d,reference_checksum=%d,valid=false\n",
            gpu_checksum,
            cpu_checksum,
        )
    end
end

function main(args=ARGS)
    opts, status = try
        parse_cli(args)
    catch err
        println(stderr, "Error: ", err)
        return cli_error()
    end
    status == 0 || return status
    opts.simulation_method == :event || begin
        println(stderr, "History-based simulation not implemented in CUDA/Julia; use -m event.")
        return 1
    end
    CUDA.functional() || error("CUDA is not functional")

    data = initialize_data(opts)
    gpu_checksum, kernel_time = run_gpu(opts, data)
    cpu_checksum = run_reference(opts, data)

    print_results(opts, kernel_time, gpu_checksum, cpu_checksum)
    return gpu_checksum == cpu_checksum ? 0 : 1
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(main(ARGS))
end
