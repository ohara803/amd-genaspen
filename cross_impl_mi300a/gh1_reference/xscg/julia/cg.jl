using CUDA
using Printf

const THREADS = 256

const KERNEL_STENCIL_AP = 1
const KERNEL_DOT_PARTIAL = 2
const KERNEL_REDUCE_PARTIAL = 3
const KERNEL_UPDATE_X_R_Z = 4
const KERNEL_UPDATE_P = 5

const CG_KERNEL_NAMES = (
    "CG_stencil_ap",
    "CG_dot_partial",
    "CG_reduce_partial",
    "CG_update_x_r_z",
    "CG_update_p",
)

# Setup-only kernel. It intentionally has no NVMON region.
function initialize_kernel!(x, b, r, z, p, n)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x

    if i <= n
        x[i] = 0.0
        b[i] = 1.0
        r[i] = 1.0
        z[i] = 0.5 * r[i]
        p[i] = z[i]
    end

    return nothing
end

function stencil_ap_kernel!(p, ap, n)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x

    if i <= n
        if i == 1
            ap[i] = 2.0 * p[i] - p[i + 1]
        elseif i == n
            ap[i] = 2.0 * p[i] - p[i - 1]
        else
            ap[i] = 2.0 * p[i] - p[i - 1] - p[i + 1]
        end
    end

    return nothing
end

function update_x_r_z_kernel!(x, r, z, p, ap, alpha, n)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x

    if i <= n
        x[i] += alpha * p[i]
        r[i] -= alpha * ap[i]
        z[i] = 0.5 * r[i]
    end

    return nothing
end

function update_p_kernel!(p, z, beta, n)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x

    if i <= n
        p[i] = z[i] + beta * p[i]
    end

    return nothing
end

function dot_partial_kernel!(a, b, partial, n)
    output_index = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    output_count = cld(n, 8)

    if output_index <= output_count
        sum = 0.0
        for k in 0:7
            i = output_index + k * output_count
            if i <= n
                sum += a[i] * b[i]
            end
        end
        partial[output_index] = sum
    end

    return nothing
end

function reduce_partial_kernel!(input, output, n)
    output_index = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    output_count = cld(n, 8)

    if output_index <= output_count
        sum = 0.0
        for k in 0:7
            i = output_index + k * output_count
            if i <= n
                sum += input[i]
            end
        end
        output[output_index] = sum
    end

    return nothing
end

const USE_LIKWID = get(ENV, "LIKWID_NVMON", "0") == "1"
const NVMON_ACTIVE = Ref(false)

module NvmonMarker

const liblikwid = joinpath(
    get(ENV, "LIKWID_LIB", "/home/k43012/likwid-5.5.1-range-backend/lib"),
    "liblikwid.so"
)

function check_status(code, operation)
    code == 0 || error("LIKWID $(operation) failed: code=$(code)")
    return nothing
end

function init()
    ccall((:nvmon_markerInit, liblikwid), Cvoid, ())
    return nothing
end

function registerregion(tag::AbstractString)
    code = ccall(
        (:nvmon_markerRegisterRegion, liblikwid),
        Cint,
        (Cstring,),
        tag
    )
    check_status(code, "registerregion")
end

function startregion(tag::AbstractString)
    code = ccall(
        (:nvmon_markerStartRegion, liblikwid),
        Cint,
        (Cstring,),
        tag
    )
    check_status(code, "startregion")
end

function stopregion(tag::AbstractString)
    code = ccall(
        (:nvmon_markerStopRegion, liblikwid),
        Cint,
        (Cstring,),
        tag
    )
    check_status(code, "stopregion")
end

function close()
    ccall((:nvmon_markerClose, liblikwid), Cvoid, ())
    return nothing
end

end # module NvmonMarker

mutable struct MeasurementContext
    start_event
    stop_event
    kernel_seconds::Vector{Float64}
    kernel_launches::Vector{Int}
    total_flops::Float64
end

function MeasurementContext()
    return MeasurementContext(
        CUDA.CuEvent(),
        CUDA.CuEvent(),
        zeros(Float64, length(CG_KERNEL_NAMES)),
        zeros(Int, length(CG_KERNEL_NAMES)),
        0.0,
    )
end

function launch_initialize!(x, b, r, z, p, n)
    blocks = cld(n, THREADS)
    CUDA.@cuda threads=THREADS blocks=blocks initialize_kernel!(x, b, r, z, p, n)
    return nothing
end

function launch_stencil_ap!(p, ap, n)
    blocks = cld(n, THREADS)
    CUDA.@cuda threads=THREADS blocks=blocks stencil_ap_kernel!(p, ap, n)
    return nothing
end

function launch_update_x_r_z!(x, r, z, p, ap, alpha, n)
    blocks = cld(n, THREADS)
    CUDA.@cuda threads=THREADS blocks=blocks update_x_r_z_kernel!(
        x, r, z, p, ap, alpha, n
    )
    return nothing
end

function launch_update_p!(p, z, beta, n)
    blocks = cld(n, THREADS)
    CUDA.@cuda threads=THREADS blocks=blocks update_p_kernel!(p, z, beta, n)
    return nothing
end

function launch_dot_partial!(a, b, partial, n)
    output_count = cld(n, 8)
    blocks = cld(output_count, THREADS)
    CUDA.@cuda threads=THREADS blocks=blocks dot_partial_kernel!(a, b, partial, n)
    return nothing
end

function launch_reduce_partial!(input, output, n)
    output_count = cld(n, 8)
    blocks = cld(output_count, THREADS)
    CUDA.@cuda threads=THREADS blocks=blocks reduce_partial_kernel!(input, output, n)
    return nothing
end

function launch_measured!(f, measurement, kernel, flops)
    if measurement === nothing
        f()
        return nothing
    end

    tag = CG_KERNEL_NAMES[kernel]
    CUDA.record(measurement.start_event)

    nvmon = USE_LIKWID && NVMON_ACTIVE[]
    nvmon && NvmonMarker.startregion(tag)

    completed = false
    try
        f()
        CUDA.record(measurement.stop_event)
        CUDA.synchronize(measurement.stop_event)
        completed = true
    finally
        if nvmon
            if !completed
                try
                    CUDA.synchronize()
                catch
                    # Preserve the original kernel failure while closing the region.
                end
            end
            NvmonMarker.stopregion(tag)
        end
    end

    measurement.kernel_seconds[kernel] += Float64(
        CUDA.elapsed(measurement.start_event, measurement.stop_event)
    )
    measurement.kernel_launches[kernel] += 1
    measurement.total_flops += flops
    return nothing
end

function dot_product!(a, b, scratch_a, scratch_b, n, measurement)
    launch_measured!(
        () -> launch_dot_partial!(a, b, scratch_a, n),
        measurement,
        KERNEL_DOT_PARTIAL,
        2.0 * Float64(n),
    )

    remaining = cld(n, 8)
    input = scratch_a
    output = scratch_b

    while remaining > 1
        reduction_input_count = remaining
        launch_measured!(
            () -> launch_reduce_partial!(input, output, reduction_input_count),
            measurement,
            KERNEL_REDUCE_PARTIAL,
            Float64(reduction_input_count),
        )

        remaining = cld(remaining, 8)
        input, output = output, input
    end

    return CUDA.@allowscalar input[1]
end

function warmup_once()
    n = 17
    scratch_count = cld(n, 8)
    arrays = Any[]

    try
        x = CuArray{Float64}(undef, n); push!(arrays, x)
        b = CuArray{Float64}(undef, n); push!(arrays, b)
        r = CuArray{Float64}(undef, n); push!(arrays, r)
        z = CuArray{Float64}(undef, n); push!(arrays, z)
        p = CuArray{Float64}(undef, n); push!(arrays, p)
        ap = CuArray{Float64}(undef, n); push!(arrays, ap)
        scratch_a = CuArray{Float64}(undef, scratch_count); push!(arrays, scratch_a)
        scratch_b = CuArray{Float64}(undef, scratch_count); push!(arrays, scratch_b)

        launch_initialize!(x, b, r, z, p, n)
        launch_stencil_ap!(p, ap, n)
        dot_product!(p, ap, scratch_a, scratch_b, n, nothing)
        launch_update_x_r_z!(x, r, z, p, ap, 0.0, n)
        launch_update_p!(p, z, 0.0, n)
        CUDA.synchronize()
    finally
        for array in arrays
            CUDA.unsafe_free!(array)
        end
    end

    GC.gc()
    return nothing
end

function checked_allocation_bytes(n, scratch_count)
    vector_bytes = Base.checked_mul(n, sizeof(Float64))
    scratch_bytes = Base.checked_mul(scratch_count, sizeof(Float64))
    return Base.checked_add(
        Base.checked_mul(6, vector_bytes),
        Base.checked_mul(2, scratch_bytes),
    )
end

function main(args = ARGS)
    if length(args) > 2
        println(stderr, "Usage: julia cg.jl [N] [max_iterations]")
        return 1
    end

    n = length(args) >= 1 ? tryparse(Int, args[1]) : 1_000_000
    max_iterations = length(args) >= 2 ? tryparse(Int, args[2]) : 10

    if n === nothing || n < 3
        println(stderr, "Error: N must be an integer greater than or equal to 3")
        return 1
    end

    if max_iterations === nothing || max_iterations <= 0
        println(stderr, "Error: max_iterations must be a positive integer")
        return 1
    end

    grid_size = cld(n, THREADS)
    if grid_size > typemax(UInt32)
        println(stderr, "Error: grid is too large")
        return 1
    end

    scratch_count = cld(n, 8)
    required_bytes = try
        checked_allocation_bytes(n, scratch_count)
    catch err
        err isa OverflowError || rethrow()
        println(stderr, "Error: allocation size overflow")
        return 1
    end

    CUDA.functional() || error("CUDA is not available")
    warmup_once()

    free_bytes = CUDA.free_memory()
    if required_bytes > free_bytes
        @printf(
            stderr,
            "Error: insufficient GPU memory (required %.3f GB, free %.3f GB)\n",
            Float64(required_bytes) / 1.0e9,
            Float64(free_bytes) / 1.0e9,
        )
        return 1
    end

    d_x = nothing
    d_b = nothing
    d_r = nothing
    d_z = nothing
    d_p = nothing
    d_ap = nothing
    d_scratch_a = nothing
    d_scratch_b = nothing
    marker_initialized = false

    try
        d_x = CuArray{Float64}(undef, n)
        d_b = CuArray{Float64}(undef, n)
        d_r = CuArray{Float64}(undef, n)
        d_z = CuArray{Float64}(undef, n)
        d_p = CuArray{Float64}(undef, n)
        d_ap = CuArray{Float64}(undef, n)
        d_scratch_a = CuArray{Float64}(undef, scratch_count)
        d_scratch_b = CuArray{Float64}(undef, scratch_count)

        launch_initialize!(d_x, d_b, d_r, d_z, d_p, n)

        rho = dot_product!(
            d_r, d_z, d_scratch_a, d_scratch_b, n, nothing
        )
        initial_rho = rho

        # Match the CUDA warm-up on the live CG state.
        launch_stencil_ap!(d_p, d_ap, n)
        dot_product!(d_p, d_ap, d_scratch_a, d_scratch_b, n, nothing)
        CUDA.synchronize()

        measurement = MeasurementContext()

        # Warm up event recording on the same events used by measured kernels.
        CUDA.record(measurement.start_event)
        CUDA.record(measurement.stop_event)
        CUDA.synchronize(measurement.stop_event)
        CUDA.elapsed(measurement.start_event, measurement.stop_event)

        if USE_LIKWID
            NvmonMarker.init()
            marker_initialized = true
            try
                for name in CG_KERNEL_NAMES
                    NvmonMarker.registerregion(name)
                end
            catch
                NvmonMarker.close()
                marker_initialized = false
                rethrow()
            end
            NVMON_ACTIVE[] = true
        end

        completed_iterations = 0

        for iteration in 0:(max_iterations - 1)
            launch_measured!(
                () -> launch_stencil_ap!(d_p, d_ap, n),
                measurement,
                KERNEL_STENCIL_AP,
                3.0 * Float64(n) - 2.0,
            )

            p_ap = dot_product!(
                d_p, d_ap, d_scratch_a, d_scratch_b, n, measurement
            )
            if !(p_ap > 0.0) || !isfinite(p_ap)
                println(stderr, "CG breakdown at iter $(iteration): pAp=$(p_ap)")
                break
            end
            alpha = rho / p_ap

            launch_measured!(
                () -> launch_update_x_r_z!(
                    d_x, d_r, d_z, d_p, d_ap, alpha, n
                ),
                measurement,
                KERNEL_UPDATE_X_R_Z,
                5.0 * Float64(n),
            )

            next_rho = dot_product!(
                d_r, d_z, d_scratch_a, d_scratch_b, n, measurement
            )
            completed_iterations = iteration + 1

            if !isfinite(next_rho)
                println(stderr, "Non-finite residual at iter $(iteration)")
                break
            end

            if next_rho <= 1.0e-28 * initial_rho
                rho = next_rho
                break
            end

            beta = next_rho / rho
            launch_measured!(
                () -> launch_update_p!(d_p, d_z, beta, n),
                measurement,
                KERNEL_UPDATE_P,
                2.0 * Float64(n),
            )
            rho = next_rho
        end

        if USE_LIKWID
            NVMON_ACTIVE[] = false
            NvmonMarker.close()
            marker_initialized = false
        end

        total_kernel_sec = sum(measurement.kernel_seconds)
        avg_iteration_ms = completed_iterations > 0 ?
            total_kernel_sec * 1000.0 / Float64(completed_iterations) : 0.0
        gflops = total_kernel_sec > 0.0 ?
            measurement.total_flops / total_kernel_sec / 1.0e9 : 0.0
        tflops = total_kernel_sec > 0.0 ?
            measurement.total_flops / total_kernel_sec / 1.0e12 : 0.0

        println("problem size, # of iterations, kernel time [s]")
        @printf("%d,%d,%.9f\n", n, completed_iterations, total_kernel_sec)
        println(
            "problem size, iterations, total time [s], " *
            "avg iteration kernel time [ms], GFLOP/s, TFLOP/s"
        )
        @printf(
            "%d,%d,%.9f,%.9f,%.9f,%.9f\n",
            n,
            completed_iterations,
            total_kernel_sec,
            avg_iteration_ms,
            gflops,
            tflops,
        )
        println(
            "kernel, # of launches, kernel time [s], " *
            "avg launch time [ms]"
        )
        for kernel in eachindex(CG_KERNEL_NAMES)
            launches = measurement.kernel_launches[kernel]
            kernel_sec = measurement.kernel_seconds[kernel]
            avg_launch_ms = launches > 0 ?
                kernel_sec * 1000.0 / Float64(launches) : 0.0
            @printf(
                "%s,%d,%.9f,%.9f\n",
                CG_KERNEL_NAMES[kernel],
                launches,
                kernel_sec,
                avg_launch_ms,
            )
        end

        @printf(stderr, "relative_residual=%.6e\n", sqrt(rho / initial_rho))
    finally
        NVMON_ACTIVE[] = false
        if marker_initialized
            try
                CUDA.synchronize()
                NvmonMarker.close()
            catch err
                println(stderr, "Warning: failed to close LIKWID: ", err)
            end
        end

        for array in (
            d_x,
            d_b,
            d_r,
            d_z,
            d_p,
            d_ap,
            d_scratch_a,
            d_scratch_b,
        )
            array === nothing || CUDA.unsafe_free!(array)
        end
    end

    return 0
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(main())
end
