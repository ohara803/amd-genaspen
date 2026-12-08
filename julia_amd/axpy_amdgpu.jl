using AMDGPU
using Printf

# Semantically identical to the unchanged GH1 CUDA.jl kernel.  This file is a
# separate MI300A measurement port; it is not used as GenASPEN model input.
function axpy_kernel!(x, y, alpha, n)
    i = (workgroupIdx().x - 1) * workgroupDim().x + workitemIdx().x
    if i <= n
        y[i] = alpha * x[i] + y[i]
    end
    return nothing
end

function launch_axpy!(x, y, alpha, n)
    groupsize = 256
    gridsize = cld(n, groupsize)
    @roc groupsize=groupsize gridsize=gridsize axpy_kernel!(x, y, alpha, n)
    return nothing
end

function touch(path)
    open(path, "w") do io
        println(io, time_ns())
    end
end

function main(args=ARGS)
    length(args) == 5 || error(
        "usage: axpy_amdgpu.jl N min_measure_seconds start_marker stop_marker output_csv"
    )
    n = parse(Int, args[1])
    min_seconds = parse(Float64, args[2])
    start_marker, stop_marker, output_csv = args[3:5]
    n > 0 || error("N must be positive")
    min_seconds > 0 || error("min_measure_seconds must be positive")
    AMDGPU.functional() || error("AMDGPU is not functional")

    x = AMDGPU.ones(Float64, n)
    y = AMDGPU.fill(0.5, n)
    launch_axpy!(x, y, 2.5, n)
    AMDGPU.synchronize()

    probe_start = time_ns()
    launch_axpy!(x, y, 2.5, n)
    AMDGPU.synchronize()
    probe_seconds = max((time_ns() - probe_start) / 1.0e9, 1.0e-6)
    iterations = clamp(ceil(Int, min_seconds / probe_seconds), 3, 200_000)

    touch(start_marker)
    total_ns = 0
    for _ in 1:iterations
        started = time_ns()
        launch_axpy!(x, y, 2.5, n)
        AMDGPU.synchronize()
        total_ns += time_ns() - started
    end
    touch(stop_marker)

    total_seconds = total_ns / 1.0e9
    avg_ms = total_seconds / iterations * 1000.0
    gflops = 2.0 * n * iterations / total_seconds / 1.0e9
    open(output_csv, "w") do io
        println(io, "kernel,n,iterations,total_kernel_time_s,avg_kernel_time_ms,gflop_per_s")
        @printf(io, "axpy,%d,%d,%.9f,%.9f,%.9f\n",
                n, iterations, total_seconds, avg_ms, gflops)
    end
    @printf("axpy,%d,%d,%.9f,%.9f,%.9f\n",
            n, iterations, total_seconds, avg_ms, gflops)
    AMDGPU.unsafe_free!(x)
    AMDGPU.unsafe_free!(y)
    return 0
end

exit(main())
