#!/usr/bin/env julia

include(joinpath(@__DIR__, "..", "..", "julia_kernels", "ver2.0", "cg.jl"))

using CUDA
using Printf

function gpu_temperature()
    gpu = get(ENV, "GPU_INDEX", "0")
    command = `nvidia-smi -i $gpu --query-gpu=temperature.gpu --format=csv,noheader,nounits`
    value = tryparse(Float64, strip(first(split(read(command, String), '\n'))))
    value === nothing && error("invalid GPU temperature")
    return value
end

"""Run the real CG prefix and stop before the target's first timed launch."""
function prepare_cg_replay(kernel, problem_n)
    haskey(CG_POWER_KERNELS, kernel) || error("unknown CG kernel: $kernel")
    state = allocate_full_cg_state(problem_n)
    try
        if kernel == "stencil_ap"
            launch = () -> launch_stencil_ap!(state.p, state.ap, problem_n)
            result_arrays = (state.ap,)
            effective_n = problem_n
            scalar_description = "none"
        else
            launch_stencil_ap!(state.p, state.ap, problem_n)
            if kernel == "dot_partial"
                launch = () -> launch_dot_partial!(
                    state.p, state.ap, state.scratch_a, problem_n
                )
                result_arrays = (state.scratch_a,)
                effective_n = problem_n
                scalar_description = "none"
            elseif kernel == "reduce_partial"
                launch_dot_partial!(state.p, state.ap, state.scratch_a, problem_n)
                effective_n = cld(problem_n, 8)
                launch = () -> launch_reduce_partial!(
                    state.scratch_a, state.scratch_b, effective_n
                )
                result_arrays = (state.scratch_b,)
                scalar_description = "none"
            else
                p_ap = dot_product!(
                    state.p, state.ap, state.scratch_a, state.scratch_b,
                    problem_n, nothing
                )
                (p_ap > 0.0 && isfinite(p_ap)) || error("CG breakdown: pAp=$p_ap")
                alpha = state.rho / p_ap
                if kernel == "update_x_r_z"
                    launch = () -> launch_update_x_r_z!(
                        state.x, state.r, state.z, state.p, state.ap,
                        alpha, problem_n
                    )
                    result_arrays = (state.x, state.r, state.z)
                    effective_n = problem_n
                    scalar_description = @sprintf("alpha=%.17g", alpha)
                else
                    launch_update_x_r_z!(
                        state.x, state.r, state.z, state.p, state.ap,
                        alpha, problem_n
                    )
                    next_rho = dot_product!(
                        state.r, state.z, state.scratch_a, state.scratch_b,
                        problem_n, nothing
                    )
                    isfinite(next_rho) || error("non-finite residual: $next_rho")
                    beta = next_rho / state.rho
                    launch = () -> launch_update_p!(state.p, state.z, beta, problem_n)
                    result_arrays = (state.p,)
                    effective_n = problem_n
                    scalar_description = @sprintf(
                        "alpha=%.17g;beta=%.17g", alpha, beta
                    )
                end
            end
        end
        CUDA.synchronize()
        return (
            kernel=kernel, problem_n=problem_n, effective_n=effective_n,
            state=state, launch=launch, result_arrays=result_arrays,
            scalar_description=scalar_description,
        )
    catch
        free_cg_arrays!(state.arrays)
        rethrow()
    end
end

"""Restore target inputs that the target itself mutates, outside its marker."""
function restore_cg_replay!(replay)
    state = replay.state
    if replay.kernel == "update_x_r_z"
        # Exact first-iteration input: x=0, r=1, z=0.5, p=0.5.
        # The benchmark setup kernel avoids memory-heavy snapshot arrays.
        launch_initialize!(
            state.x, state.b, state.r, state.z, state.p, replay.problem_n
        )
    elseif replay.kernel == "update_p"
        # At the first update_p, p is still the initialized 0.5 vector.
        # Prefix-derived z and beta remain unchanged.
        fill!(state.p, 0.5)
    end
    return nothing
end

function replay_validation_samples(replay)
    values = Float64[]
    for array in replay.result_arrays
        n = length(array)
        for index in unique((1, cld(n, 2), n))
            push!(values, CUDA.@allowscalar array[index])
        end
    end
    return values
end

"""LULESH-style warm-up followed by one launch on restored real inputs."""
function reference_launch!(replay)
    replay.launch()
    CUDA.synchronize()
    restore_cg_replay!(replay)
    CUDA.synchronize()

    start_event = CUDA.CuEvent()
    stop_event = CUDA.CuEvent()
    CUDA.record(start_event)
    replay.launch()
    CUDA.record(stop_event)
    CUDA.synchronize(stop_event)
    reference_s = Float64(CUDA.elapsed(start_event, stop_event))
    reference_s > 0.0 || error("invalid single-launch time")
    expected = replay_validation_samples(replay)

    restore_cg_replay!(replay)
    CUDA.synchronize()
    return reference_s, expected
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

const CG_POWER_KERNELS = Dict(
    "stencil_ap" => "CG_stencil_ap",
    "dot_partial" => "CG_dot_partial",
    "reduce_partial" => "CG_reduce_partial",
    "update_x_r_z" => "CG_update_x_r_z",
    "update_p" => "CG_update_p",
)

function free_cg_arrays!(arrays)
    for array in arrays
        try
            CUDA.unsafe_free!(array)
        catch
            # Preserve the original error while cleaning a partial allocation.
        end
    end
    return nothing
end

"""Create exactly the live state used immediately before CG's first iteration."""
function allocate_full_cg_state(problem_n)
    scratch_count = cld(problem_n, 8)
    required_bytes = checked_allocation_bytes(problem_n, scratch_count)
    free_bytes = CUDA.free_memory()
    required_bytes <= free_bytes || error(
        "insufficient GPU memory: required=$(required_bytes) free=$(free_bytes)"
    )
    arrays = Any[]
    try
        x = CuArray{Float64}(undef, problem_n); push!(arrays, x)
        b = CuArray{Float64}(undef, problem_n); push!(arrays, b)
        r = CuArray{Float64}(undef, problem_n); push!(arrays, r)
        z = CuArray{Float64}(undef, problem_n); push!(arrays, z)
        p = CuArray{Float64}(undef, problem_n); push!(arrays, p)
        ap = CuArray{Float64}(undef, problem_n); push!(arrays, ap)
        scratch_a = CuArray{Float64}(undef, scratch_count); push!(arrays, scratch_a)
        scratch_b = CuArray{Float64}(undef, scratch_count); push!(arrays, scratch_b)

        launch_initialize!(x, b, r, z, p, problem_n)
        rho = dot_product!(r, z, scratch_a, scratch_b, problem_n, nothing)
        # Match cg.jl's warm-up on the live problem state.
        launch_stencil_ap!(p, ap, problem_n)
        dot_product!(p, ap, scratch_a, scratch_b, problem_n, nothing)
        CUDA.synchronize()
        return (
            arrays=arrays, x=x, b=b, r=r, z=z, p=p, ap=ap,
            scratch_a=scratch_a, scratch_b=scratch_b, rho=rho,
            required_bytes=required_bytes,
        )
    catch
        free_cg_arrays!(arrays)
        rethrow()
    end
end

function power_monotonic_seconds()
    ts = Ref{NTuple{2,Clong}}((0, 0))
    rc = ccall(:clock_gettime, Cint, (Cint, Ref{NTuple{2,Clong}}), Cint(1), ts)
    rc == 0 || error("clock_gettime(CLOCK_MONOTONIC) failed")
    return Float64(ts[][1]) + 1.0e-9 * Float64(ts[][2])
end

function write_cg_intervals(path, intervals)
    isempty(path) && return
    mkpath(dirname(path))
    open(path, "w") do io
        println(io, "kernel,iteration,start_monotonic_s,end_monotonic_s,mode")
        for (tag, repetition, start_s, stop_s, mode) in intervals
            @printf(io, "%s,%d,%.9f,%.9f,%s\n", tag, repetition, start_s, stop_s, mode)
        end
    end
end

function measure_cg_target(kernel, problem_n, iterations; marker=USE_LIKWID)
    haskey(CG_POWER_KERNELS, kernel) || error("unknown CG kernel: $kernel")
    warmup_once()
    replay = prepare_cg_replay(kernel, problem_n)
    tag = CG_POWER_KERNELS[kernel]
    stateful = kernel in ("update_x_r_z", "update_p")
    intervals = Tuple{String,Int,Float64,Float64,String}[]
    marker_initialized = false
    marker_started = false
    try
        reference_s, expected = reference_launch!(replay)
        @printf(stderr, "[REFERENCE] kernel=%s single_ms=%.9f %s\n",
            tag, reference_s * 1000.0, replay.scalar_description)
        baseline_temp, before_temp, _, cool_wait = thermal_gate()

        if marker
            NvmonMarker.init()
            marker_initialized = true
            NvmonMarker.registerregion(tag)
        end

        repeated_s = 0.0
        start_event = CUDA.CuEvent()
        stop_event = CUDA.CuEvent()
        if stateful
            # LULESH strict replay: restore and synchronize before each marker.
            for repetition in 1:iterations
                restore_cg_replay!(replay)
                CUDA.synchronize()
                if marker
                    NvmonMarker.startregion(tag)
                    marker_started = true
                end
                begin_s = power_monotonic_seconds()
                try
                    CUDA.record(start_event)
                    replay.launch()
                    CUDA.record(stop_event)
                    CUDA.synchronize(stop_event)
                    repeated_s += Float64(CUDA.elapsed(start_event, stop_event))
                finally
                    CUDA.synchronize()
                    end_s = power_monotonic_seconds()
                    if marker_started
                        NvmonMarker.stopregion(tag)
                        marker_started = false
                    end
                    push!(intervals, (tag, repetition, begin_s, end_s, "strict"))
                end
            end
        else
            # These targets overwrite an output they do not read. Their real
            # input arrays remain unchanged across launches.
            if marker
                NvmonMarker.startregion(tag)
                marker_started = true
            end
            begin_s = power_monotonic_seconds()
            try
                CUDA.record(start_event)
                for _ in 1:iterations
                    replay.launch()
                end
                CUDA.record(stop_event)
                CUDA.synchronize(stop_event)
                repeated_s = Float64(CUDA.elapsed(start_event, stop_event))
            finally
                CUDA.synchronize()
                end_s = power_monotonic_seconds()
                if marker_started
                    NvmonMarker.stopregion(tag)
                    marker_started = false
                end
                push!(intervals, (tag, 1, begin_s, end_s, "strict"))
            end
        end

        if marker_initialized
            NvmonMarker.close()
            marker_initialized = false
        end

        actual = replay_validation_samples(replay)
        all(isequal.(actual, expected)) || error(
            "strict replay validation failed: actual=$actual expected=$expected"
        )
        write_cg_intervals(
            get(ENV, "POWER_INTERVAL_CSV", get(ENV, "CG_INTERVAL_CSV", "")),
            intervals,
        )
        after_temp = isfinite(baseline_temp) ? gpu_temperature() : NaN
        repeated_avg_ms = repeated_s * 1000.0 / Float64(iterations)
        println("problem size, effective size, iterations, reference launch [ms], repeated kernel time [s]")
        @printf("%d,%d,%d,%.9f,%.9f\n",
            problem_n, replay.effective_n, iterations, reference_s * 1000.0, repeated_s)
        println("kernel,problem_n,effective_n,iterations,reference_kernel_ms,total_repeated_kernel_s,repeated_average_kernel_ms,mode,state_reset_in_marker,validated,baseline_temp_C,before_temp_C,after_temp_C,cooling_wait_s")
        @printf("%s,%d,%d,%d,%.9f,%.9f,%.9f,strict,false,true,%.2f,%.2f,%.2f,%.3f\n",
            tag, problem_n, replay.effective_n, iterations, reference_s * 1000.0,
            repeated_s, repeated_avg_ms, baseline_temp, before_temp,
            after_temp, cool_wait)
        @printf(stderr, "[VALIDATED] real-prefix replay samples=%s\n", repr(actual))
        return reference_s
    finally
        if marker_started
            try
                CUDA.synchronize()
                NvmonMarker.stopregion(tag)
            catch err
                println(stderr, "Warning: failed to stop CG region: ", err)
            end
        end
        if marker_initialized
            try
                NvmonMarker.close()
            catch err
                println(stderr, "Warning: failed to close NVMON: ", err)
            end
        end
        free_cg_arrays!(replay.state.arrays)
    end
end

function cg_driver_main(args=ARGS)
    length(args) in (3, 4) || begin
        println(stderr, "Usage: julia cg_power_driver.jl KERNEL PROBLEM_N ITERATIONS [strict]")
        return 2
    end
    kernel = args[1]
    problem_n = tryparse(Int, args[2])
    iterations = tryparse(Int, args[3])
    mode = length(args) == 4 ? args[4] : "strict"
    haskey(CG_POWER_KERNELS, kernel) || error(
        "KERNEL must be one of $(join(sort(collect(keys(CG_POWER_KERNELS))), ','))"
    )
    problem_n !== nothing && problem_n >= 3 || error("PROBLEM_N must be >= 3")
    iterations !== nothing && iterations > 0 || error("ITERATIONS must be positive")
    mode == "strict" || error("only LULESH-style strict replay is supported")
    CUDA.functional() || error("CUDA is not functional")
    measure_cg_target(kernel, problem_n, iterations)
    return 0
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(cg_driver_main())
end
