#!/usr/bin/env julia

include(joinpath(@__DIR__, "..", "..", "julia_kernels", "ver2.0", "xsbench.jl"))

using CUDA
using Printf

function power_monotonic_seconds()
    ts = Ref{NTuple{2,Clong}}((0, 0))
    rc = ccall(:clock_gettime, Cint, (Cint, Ref{NTuple{2,Clong}}), Cint(1), ts)
    rc == 0 || error("clock_gettime(CLOCK_MONOTONIC) failed")
    return Float64(ts[][1]) + 1.0e-9 * Float64(ts[][2])
end

function gpu_temperature()
    gpu = get(ENV, "GPU_INDEX", "0")
    command = `nvidia-smi -i $gpu --query-gpu=temperature.gpu --format=csv,noheader,nounits`
    value = tryparse(Float64, strip(first(split(read(command, String), '\n'))))
    value === nothing && error("invalid GPU temperature")
    return value
end

function thermal_gate()
    baseline_text = get(ENV, "POWER_BASELINE_TEMP_C", "")
    baseline_mode = get(ENV, "POWER_BASELINE_MODE", "provided")
    if baseline_mode == "fresh"
        settle = parse(Float64, get(ENV, "POWER_BASELINE_SETTLE_SEC", "10"))
        @printf(stderr, "[BASELINE] post-allocation settle=%.3fs\n", settle)
        sleep(settle)
        baseline = gpu_temperature()
        @printf(stderr, "[BASELINE] post-allocation temperature=%.2fC\n", baseline)
    else
        isempty(baseline_text) && return (NaN, NaN, NaN, 0.0)
        baseline = parse(Float64, baseline_text)
    end
    tolerance = parse(Float64, get(ENV, "POWER_COOL_TOL_C", "3"))
    minimum = parse(Float64, get(ENV, "POWER_COOL_MIN_SEC", "1"))
    maximum = parse(Float64, get(ENV, "POWER_COOL_MAX_SEC", "900"))
    poll = parse(Float64, get(ENV, "POWER_COOL_POLL_SEC", "1"))
    required = parse(Int, get(ENV, "POWER_COOL_STABLE_READS", "2"))
    start = time()
    sleep(minimum)
    stable = 0
    while true
        temperature = gpu_temperature()
        stable = temperature <= baseline + tolerance ? stable + 1 : 0
        waited = time() - start
        @printf(stderr, "[THERMAL] wait=%.3fs temperature=%.2fC baseline=%.2fC threshold=%.2fC stable=%d/%d\n",
            waited, temperature, baseline, baseline + tolerance, stable, required)
        stable >= required && return (baseline, temperature, NaN, waited)
        waited >= maximum && error("GPU cooling timeout after $(maximum)s")
        sleep(poll)
    end
end

function write_power_interval(path, tag, begin_s, end_s)
    isempty(path) && return
    mkpath(dirname(path))
    open(path, "w") do io
        println(io, "kernel,iteration,start_monotonic_s,end_monotonic_s,mode")
        @printf(io, "%s,1,%.9f,%.9f,strict\n", tag, begin_s, end_s)
    end
end

function xsbench_device_data(data, lookups)
    unionized_host = isempty(data.unionized_energy) ? [0.0] : data.unionized_energy
    index_host = isempty(data.index_grid) ? Int32[0] : data.index_grid
    return (
        num_nucs=CuArray(data.num_nucs),
        concs=CuArray(data.concs),
        mats=CuArray(data.mats),
        nuclide_grid=CuArray(data.nuclide_grid),
        verification=CuArray{Int32}(undef, lookups),
        unionized_energy=CuArray(unionized_host),
        index_grid=CuArray(index_host),
        max_num_nucs=data.max_num_nucs,
    )
end

function free_xsbench_device!(device)
    for array in (
        device.num_nucs,
        device.concs,
        device.mats,
        device.nuclide_grid,
        device.verification,
        device.unionized_energy,
        device.index_grid,
    )
        CUDA.unsafe_free!(array)
    end
end

function xsbench_validation_samples(device, lookups)
    return Int32[
        CUDA.@allowscalar(device.verification[index])
        for index in unique((1, cld(lookups, 2), lookups))
    ]
end

function measure_xsbench(lookups, iterations; marker=USE_LIKWID)
    opts = XSOptions(
        simulation_method=:event,
        n_isotopes=355,
        n_gridpoints=11303,
        lookups=lookups,
        particles=0,
        hm="large",
        grid_type=XSBENCH_UNIONIZED,
        hash_bins=10_000,
        kernel_repeat=1,
    )

    data = initialize_data(opts)
    device = xsbench_device_data(data, lookups)
    marker_initialized = false
    marker_started = false
    try
        # Compile and exercise the exact launch outside the measured interval.
        launch_lookup!(device, opts)
        CUDA.synchronize()
        # At billion-lookup sizes the first post-JIT traversal can leave a
        # second-launch page/cache transient.  A second unmeasured traversal
        # makes the following *single* reference launch representative; no
        # repeated-interval average is used for model normalization.
        launch_lookup!(device, opts)
        CUDA.synchronize()
        start_event = CUDA.CuEvent()
        stop_event = CUDA.CuEvent()
        CUDA.record(start_event)
        CUDA.record(stop_event)
        CUDA.synchronize(stop_event)
        CUDA.elapsed(start_event, stop_event)

        # The model runtime is one post-warmup launch, matching LULESH's
        # reference_kernel_ms.  The repeated interval below is power-only.
        CUDA.record(start_event)
        launch_lookup!(device, opts)
        CUDA.record(stop_event)
        CUDA.synchronize(stop_event)
        reference_s = Float64(CUDA.elapsed(start_event, stop_event))
        reference_s > 0.0 || error("invalid single-launch time")
        reference_samples = xsbench_validation_samples(device, lookups)

        baseline_temp, before_temp, _, cool_wait = thermal_gate()

        if marker
            NvmonMarker.init()
            marker_initialized = true
            NvmonMarker.registerregion(XSBENCH_KERNEL_TAG)
            NvmonMarker.startregion(XSBENCH_KERNEL_TAG)
            marker_started = true
        end

        marker_begin = power_monotonic_seconds()
        marker_end = marker_begin
        total_seconds = 0.0
        try
            CUDA.record(start_event)
            for _ in 1:iterations
                launch_lookup!(device, opts)
            end
            CUDA.record(stop_event)
            CUDA.synchronize(stop_event)
            total_seconds = Float64(CUDA.elapsed(start_event, stop_event))
        finally
            CUDA.synchronize()
            marker_end = power_monotonic_seconds()
        end

        if marker_started
            NvmonMarker.stopregion(XSBENCH_KERNEL_TAG)
            marker_started = false
        end
        if marker_initialized
            NvmonMarker.close()
            marker_initialized = false
        end
        write_power_interval(
            get(ENV, "POWER_INTERVAL_CSV", get(ENV, "XS_INTERVAL_CSV", "")),
            XSBENCH_KERNEL_TAG, marker_begin, marker_end
        )
        actual_samples = xsbench_validation_samples(device, lookups)
        actual_samples == reference_samples || error(
            "XSBench replay validation failed: actual=$actual_samples reference=$reference_samples"
        )
        after_temp = isfinite(baseline_temp) ? gpu_temperature() : NaN

        repeated_avg_ms = total_seconds * 1000.0 / Float64(iterations)
        println("problem size, iterations, reference launch [ms], repeated kernel time [s]")
        @printf("%d,%d,%.9f,%.9f\n", lookups, iterations, reference_s * 1000.0, total_seconds)
        println("kernel,problem_n,effective_n,iterations,reference_kernel_ms,total_repeated_kernel_s,repeated_average_kernel_ms,mode,state_reset_in_marker,validated,baseline_temp_C,before_temp_C,after_temp_C,cooling_wait_s")
        @printf("%s,%d,%d,%d,%.9f,%.9f,%.9f,strict,false,true,%.2f,%.2f,%.2f,%.3f\n",
            XSBENCH_KERNEL_TAG, lookups, lookups, iterations,
            reference_s * 1000.0, total_seconds, repeated_avg_ms,
            baseline_temp, before_temp, after_temp, cool_wait)
        println(stderr, "[VALIDATED] unchanged real inputs; samples=", actual_samples)
        return reference_s
    finally
        if marker_started
            try
                CUDA.synchronize()
                NvmonMarker.stopregion(XSBENCH_KERNEL_TAG)
            catch err
                println(stderr, "Warning: failed to stop XSBench region: ", err)
            end
        end
        if marker_initialized
            try
                NvmonMarker.close()
            catch err
                println(stderr, "Warning: failed to close NVMON: ", err)
            end
        end
        free_xsbench_device!(device)
    end
end

function xsbench_driver_main(args=ARGS)
    length(args) == 2 || begin
        println(stderr, "Usage: julia xsbench_power_driver.jl LOOKUPS ITERATIONS")
        return 2
    end
    lookups = tryparse(Int, args[1])
    iterations = tryparse(Int, args[2])
    lookups !== nothing && lookups > 0 || error("LOOKUPS must be positive")
    iterations !== nothing && iterations > 0 || error("ITERATIONS must be positive")
    CUDA.functional() || error("CUDA is not functional")
    measure_xsbench(lookups, iterations)
    return 0
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(xsbench_driver_main())
end
