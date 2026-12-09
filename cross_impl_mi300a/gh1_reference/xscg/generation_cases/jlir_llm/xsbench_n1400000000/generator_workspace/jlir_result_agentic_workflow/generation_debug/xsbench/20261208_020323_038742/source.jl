using CUDA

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
        low_idx = if grid_idx == n_gridpoints - 1
            nuc * n_gridpoints + grid_idx - 1
        else
            nuc * n_gridpoints + grid_idx
        end
    else
        u_low = Int(index_grid[idx * n_isotopes + nuc + 1])
        u_high = if idx == hash_bins - 1
            n_gridpoints - 1
        else
            Int(index_grid[(idx + 1) * n_isotopes + nuc + 1]) + 1
        end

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

# CUDA: Simulation.cu::lookup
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
