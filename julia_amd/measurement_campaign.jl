include(joinpath(@__DIR__, "microkernels_amdgpu.jl"))

using Statistics

function read_plan(path)
    rows = NamedTuple[]
    lines = readlines(path)
    isempty(lines) && error("empty measurement plan")
    strip(lines[1]) == "kernel,phase,n,min_seconds" ||
        error("invalid plan header: $(lines[1])")
    for (offset, line) in enumerate(lines[2:end])
        line_no = offset + 1
        isempty(strip(line)) && continue
        fields = split(strip(line), ',')
        length(fields) == 4 || error("invalid plan row $line_no")
        push!(rows, (kernel=fields[1], phase=fields[2],
                    n=parse(Int, fields[3]), min_seconds=parse(Float64, fields[4])))
    end
    isempty(rows) && error("measurement plan has no rows")
    return rows
end

function mean_power(path)
    lines = readlines(path)
    length(lines) >= 12 || error("insufficient power samples in $path")
    values = Float64[]
    for line in lines[2:end]
        fields = split(strip(line), ',')
        length(fields) == 2 || continue
        push!(values, parse(Float64, fields[2]))
    end
    length(values) >= 10 || error("insufficient valid power samples in $path")
    trim = max(1, length(values) ÷ 10)
    selected = length(values) > 2 * trim ? values[trim+1:end-trim] : values
    return mean(selected), length(values)
end

function measure_row(row, sampler, raw_dir)
    stem = "$(row.kernel)_$(row.phase)_n$(row.n)"
    start_marker = joinpath(raw_dir, "$stem.start")
    stop_marker = joinpath(raw_dir, "$stem.stop")
    power_csv = joinpath(raw_dir, "$(stem)_power.csv")
    rm(start_marker; force=true)
    rm(stop_marker; force=true)

    arrays, launch = allocate_case(row.kernel, row.n)
    launch()
    AMDGPU.synchronize()
    probe_iterations = 8
    probe_start = time_ns()
    for _ in 1:probe_iterations
        launch()
    end
    AMDGPU.synchronize()
    probe_seconds = max(
        (time_ns() - probe_start) / 1e9 / probe_iterations, 1e-7)
    # SpMM has a much longer per-launch runtime at large n.  Requiring 100
    # launches can turn a two-second measurement into many minutes; the
    # adaptive duration loop already guarantees the requested elapsed time.
    minimum_iterations = row.kernel == "spmm" ? 3 : 100
    batch_iterations = clamp(
        ceil(Int, row.min_seconds / probe_seconds), minimum_iterations, 1_000_000)

    sampler_process = Base.run(`$sampler $start_marker $stop_marker $power_csv`; wait=false)
    touch(start_marker)
    started = time_ns()
    iterations = 0
    total_seconds = 0.0
    while total_seconds < row.min_seconds
        for _ in 1:batch_iterations
            launch()
        end
        AMDGPU.synchronize()
        iterations += batch_iterations
        total_seconds = (time_ns() - started) / 1e9
        remaining = row.min_seconds - total_seconds
        if remaining > 0
            observed = max(total_seconds / iterations, 1e-7)
            batch_iterations = clamp(
                ceil(Int, remaining / observed), minimum_iterations, 1_000_000)
        end
    end
    touch(stop_marker)
    wait(sampler_process)
    success(sampler_process) || error("power sampler failed for $stem")

    power, samples = mean_power(power_csv)
    avg_ms = total_seconds / iterations * 1000
    energy = avg_ms / 1000 * power
    @printf("MEASUREMENT,%s,%s,%d,%d,%.9f,%.9f,%.12f,%d\n",
            row.kernel, row.phase, row.n, iterations, avg_ms, power, energy, samples)
    for array in arrays
        AMDGPU.unsafe_free!(array)
    end
    GC.gc(true)
    return (kernel=row.kernel, phase=row.phase, n=row.n, iterations=iterations,
            actual_runtime_ms=avg_ms, actual_power_W=power,
            actual_energy_J=energy, power_samples=samples)
end

function campaign_main(args=ARGS)
    length(args) == 4 || error(
        "usage: measurement_campaign.jl PLAN SAMPLER RAW_DIR OUTPUT_CSV")
    plan_path, sampler, raw_dir, output_csv = args
    AMDGPU.functional() || error("AMDGPU is not functional")
    isfile(sampler) || error("power sampler not found: $sampler")
    mkpath(raw_dir)
    rows = read_plan(plan_path)
    open(output_csv, "w") do io
        println(io, "kernel,phase,n,iterations,actual_runtime_ms,actual_power_W,actual_energy_J,power_samples")
        for row in rows
            measured = measure_row(row, sampler, raw_dir)
            @printf(io, "%s,%s,%d,%d,%.9f,%.9f,%.12f,%d\n",
                    measured.kernel, measured.phase, measured.n,
                    measured.iterations, measured.actual_runtime_ms,
                    measured.actual_power_W, measured.actual_energy_J,
                    measured.power_samples)
            flush(io)
        end
    end
    println("JULIA_MEASUREMENT_CAMPAIGN_SUCCESS rows=$(length(rows))")
    return 0
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(campaign_main())
end
