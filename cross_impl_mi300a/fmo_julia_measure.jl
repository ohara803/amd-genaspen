include(joinpath(ARGS[1], "nonbatch_workload.jl"))

using AMDGPU
using Printf
using Statistics

function monotonic_seconds()
    value = Ref{NTuple{2,Clong}}((0, 0))
    ccall(:clock_gettime, Cint, (Cint, Ref{NTuple{2,Clong}}), 1, value) == 0 ||
        error("clock_gettime failed")
    return Float64(value[][1]) + 1e-9 * Float64(value[][2])
end

function main()
    length(ARGS) == 7 || error(
        "usage: fmo_julia_measure.jl PORT SEED N PHASE MIN_SECONDS RUNTIME INTERVAL")
    port, seed = ARGS[1], ARGS[2]
    n, phase, min_seconds = parse(Int, ARGS[3]), ARGS[4], parse(Float64, ARGS[5])
    runtime_path, interval_path = ARGS[6], ARGS[7]
    AMDGPU.functional() || error("AMDGPU is not functional")
    h, direct, ifc, _ = nonbatch_host_input(seed, n)
    state = nonbatch_device_state(h, direct, ifc)
    kernels = collect(NONBATCH_KERNELS)
    open(runtime_path, "w") do runtime
        open(interval_path, "w") do intervals
            println(runtime, "implementation,family,kernel,phase,n,effective_n,iterations,runtime_ms")
            println(intervals, "kernel,iteration,start_monotonic_s,end_monotonic_s,mode")
            for kernel in kernels
                saved = prepare_nonbatch_replay!(state, kernel)
                samples = Float64[]
                for _ in 1:7
                    restore_nonbatch!(state, kernel, saved)
                    started = time_ns()
                    launch_nonbatch!(state, kernel)
                    AMDGPU.synchronize()
                    push!(samples, (time_ns() - started) / 1e6)
                end
                runtime_ms = median(samples)
                runtime_ms > 0 && isfinite(runtime_ms) || error("invalid runtime")
                repetitions = clamp(ceil(Int, min_seconds * 1000 / runtime_ms), 3, 200_000)
                begin_s = monotonic_seconds()
                total_repetitions = 0
                end_s = begin_s
                # A synchronized single launch includes host overhead that a
                # queued batch amortizes. Extend whole batches based on the
                # observed interval so the power sampler always has coverage.
                while end_s - begin_s < min_seconds
                    for _ in 1:repetitions
                        launch_nonbatch!(state, kernel)
                    end
                    AMDGPU.synchronize()
                    total_repetitions += repetitions
                    end_s = monotonic_seconds()
                end
                @printf(intervals, "%s,1,%.12f,%.12f,repeat\n",
                        String(kernel), begin_s, end_s)
                @printf(runtime, "julia,fmo,%s,%s,%d,%d,%d,%.12f\n",
                        String(kernel), phase, n, n, total_repetitions, runtime_ms)
                flush(runtime); flush(intervals)
                @printf("MEASURED,julia,fmo,%s,%d,%.12f,%d\n",
                        String(kernel), n, runtime_ms, total_repetitions)
            end
        end
    end
end

main()
