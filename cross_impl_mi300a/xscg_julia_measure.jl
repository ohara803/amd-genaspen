using AMDGPU
using Printf
using Statistics

if ARGS[2] == "cg"
    include(joinpath(ARGS[1], "cg.jl"))
elseif ARGS[2] == "xsbench"
    include(joinpath(ARGS[1], "xsbench.jl"))
else
    error("family must be cg or xsbench")
end

function monotonic_seconds()
    value = Ref{NTuple{2,Clong}}((0, 0))
    ccall(:clock_gettime, Cint, (Cint, Ref{NTuple{2,Clong}}), 1, value) == 0 ||
        error("clock_gettime failed")
    Float64(value[][1]) + 1e-9 * Float64(value[][2])
end

function measure_launch(launch, min_seconds)
    launch(); AMDGPU.synchronize()
    samples = Float64[]
    for _ in 1:7
        started = time_ns(); launch(); AMDGPU.synchronize()
        push!(samples, (time_ns() - started) / 1e6)
    end
    runtime_ms = median(samples)
    iterations = clamp(ceil(Int, min_seconds * 1000 / runtime_ms), 1, 200_000)
    begin_s = monotonic_seconds()
    total_iterations = 0
    end_s = begin_s
    while end_s - begin_s < min_seconds
        for _ in 1:iterations
            launch()
        end
        AMDGPU.synchronize()
        total_iterations += iterations
        end_s = monotonic_seconds()
    end
    return runtime_ms, total_iterations, begin_s, end_s
end

function allocate_cg(kernel, n)
    scratch_n = cld(n, 8)
    arrays = Any[]
    for length in (n, n, n, n, n, n, scratch_n, scratch_n)
        push!(arrays, ROCArray{Float64}(undef, length))
    end
    x, b, r, z, p, ap, scratch_a, scratch_b = arrays
    fill!(x, 0.0); fill!(b, 1.0); fill!(r, 1.0); fill!(z, 0.5)
    fill!(p, 0.5); fill!(ap, 0.25); fill!(scratch_a, 0.125); fill!(scratch_b, 0.0)
    launch, effective = if kernel == "stencil_ap"
        (() -> launch_stencil_ap!(p, ap, n)), n
    elseif kernel == "dot_partial"
        (() -> launch_dot_partial!(p, ap, scratch_a, n)), n
    elseif kernel == "reduce_partial"
        (() -> launch_reduce_partial!(scratch_a, scratch_b, scratch_n)), scratch_n
    elseif kernel == "update_x_r_z"
        (() -> launch_update_x_r_z!(x, r, z, p, ap, 0.5, n)), n
    elseif kernel == "update_p"
        (() -> launch_update_p!(p, z, 0.5, n)), n
    else
        error("unknown CG kernel $kernel")
    end
    return arrays, launch, effective
end

function allocate_xsbench(n)
    opts = XSOptions(simulation_method=:event, n_isotopes=355, n_gridpoints=11303,
        lookups=n, particles=0, hm="large", grid_type=XSBENCH_UNIONIZED,
        hash_bins=10_000, kernel_repeat=1)
    data = initialize_data(opts)
    unionized = isempty(data.unionized_energy) ? [0.0] : data.unionized_energy
    indices = isempty(data.index_grid) ? Int32[0] : data.index_grid
    arrays = Any[
        ROCArray(data.num_nucs), ROCArray(data.concs), ROCArray(data.mats),
        ROCArray(data.nuclide_grid), ROCArray{Int32}(undef, n),
        ROCArray(unionized), ROCArray(indices),
    ]
    device = (num_nucs=arrays[1], concs=arrays[2], mats=arrays[3],
        nuclide_grid=arrays[4], verification=arrays[5],
        unionized_energy=arrays[6], index_grid=arrays[7],
        max_num_nucs=data.max_num_nucs)
    return arrays, (() -> launch_lookup!(device, opts)), n
end

function main()
    length(ARGS) == 8 || error(
        "usage: xscg_julia_measure.jl PORT FAMILY KERNEL N PHASE MIN_SECONDS RUNTIME INTERVAL")
    _, family, kernel = ARGS[1:3]
    n, phase, min_seconds = parse(Int, ARGS[4]), ARGS[5], parse(Float64, ARGS[6])
    runtime_path, interval_path = ARGS[7:8]
    AMDGPU.functional() || error("AMDGPU is not functional")
    arrays, launch, effective = family == "cg" ? allocate_cg(kernel, n) : allocate_xsbench(n)
    runtime_ms, iterations, begin_s, end_s = measure_launch(launch, min_seconds)
    label = family == "cg" ? "CG_$(kernel)" : "XSBENCH_lookup"
    open(runtime_path, "w") do io
        println(io, "implementation,family,kernel,phase,n,effective_n,iterations,runtime_ms")
        @printf(io, "julia,xscg,%s,%s,%d,%d,%d,%.12f\n",
                label, phase, n, effective, iterations, runtime_ms)
    end
    open(interval_path, "w") do io
        println(io, "kernel,iteration,start_monotonic_s,end_monotonic_s,mode")
        @printf(io, "%s,1,%.12f,%.12f,repeat\n", label, begin_s, end_s)
    end
    @printf("MEASURED,julia,xscg,%s,%d,%.12f,%d\n", label, n, runtime_ms, iterations)
    for array in arrays
        AMDGPU.unsafe_free!(array)
    end
end

main()
