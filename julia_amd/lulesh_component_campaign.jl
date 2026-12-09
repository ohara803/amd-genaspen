using Statistics
using Printf

function read_lulesh_plan(path)
    lines = readlines(path)
    isempty(lines) && error("empty LULESH plan")
    strip(lines[1]) == "kernel,phase,n,min_seconds" || error("invalid plan header")
    return map(lines[2:end]) do line
        f = split(strip(line), ',')
        length(f) == 4 || error("invalid plan row: $line")
        (kernel=f[1], phase=f[2], n=parse(Int, f[3]), min_seconds=parse(Float64, f[4]))
    end
end

function lulesh_mean_power(path)
    values = Float64[]
    for line in readlines(path)[2:end]
        f = split(strip(line), ',')
        length(f) == 2 && push!(values, parse(Float64, f[2]))
    end
    length(values) >= 10 || error("insufficient power samples in $path")
    trim = max(1, length(values) ÷ 10)
    selected = length(values) > 2 * trim ? values[trim+1:end-trim] : values
    return mean(selected), length(values)
end

function lulesh_touch(path)
    open(path, "w") do io
        println(io, time_ns())
    end
end

function component_launchers(d, backend, ne, nn, nbc, dt, wg)
    return [
        "lulesh_fill_sig" => (() -> fill_sig!(backend,wg)(
            d.sigxx,d.sigyy,d.sigzz,d.p,d.q; ndrange=ne)),
        "lulesh_integrateStress" => (() -> integrateStress!(backend,wg)(
            d.fxe,d.fye,d.fze,d.x,d.y,d.z,d.nl,d.sigxx,d.sigyy,d.sigzz,d.determ;
            ndrange=ne)),
        "lulesh_acc_final_force" => (() -> acc_final_force!(backend,wg)(
            d.fxe,d.fye,d.fze,d.fx,d.fy,d.fz,d.starts,d.corners; ndrange=nn)),
        "lulesh_hgc" => (() -> hgc!(backend,wg)(
            d.dvdx,d.dvdy,d.dvdz,d.x8,d.y8,d.z8,d.determ,
            d.x,d.y,d.z,d.nl,d.volo,d.v; ndrange=ne)),
        "lulesh_fb" => (() -> fb!(backend,wg)(
            d.fxe,d.fye,d.fze,d.dvdx,d.dvdy,d.dvdz,d.x8,d.y8,d.z8,d.determ,
            d.xd,d.yd,d.zd,d.ss,d.elemMass,d.nl,3.0; ndrange=ne)),
        "lulesh_collect_final_force" => (() -> collect_final_force!(backend,wg)(
            d.fxe,d.fye,d.fze,d.fx,d.fy,d.fz,d.starts,d.corners; ndrange=nn)),
        "lulesh_accelerationForNode" => (() -> accelerationForNode!(backend,wg)(
            d.fx,d.fy,d.fz,d.nodalMass,d.xdd,d.ydd,d.zdd; ndrange=nn)),
        "lulesh_applyAccelerationBoundaryConditionsForNodes" => (() ->
            applyAccelerationBoundaryConditionsForNodes!(backend,wg)(
                d.symmX,d.symmY,d.symmZ,d.xdd,d.ydd,d.zdd; ndrange=nbc)),
        "lulesh_calcVelocityForNodes" => (() -> calcVelocityForNodes!(backend,wg)(
            d.xd,d.yd,d.zd,d.xdd,d.ydd,d.zdd,dt,1.0e-7; ndrange=nn)),
        "lulesh_calcPositionForNodes" => (() -> calcPositionForNodes!(backend,wg)(
            d.x,d.y,d.z,d.xd,d.yd,d.zd,dt; ndrange=nn)),
        "lulesh_calcKinematicsForElems" => (() -> calcKinematicsForElems!(backend,wg)(
            d.xd,d.yd,d.zd,d.x,d.y,d.z,d.nl,d.volo,d.v,d.delv,d.arealg,
            d.dxx,d.dyy,d.dzz,d.vnew,dt; ndrange=ne)),
        "lulesh_calcStrainRates" => (() -> calcStrainRates!(backend,wg)(
            d.dxx,d.dyy,d.dzz,d.vnew,d.vdov; ndrange=ne)),
        "lulesh_calcMonotonicQGradientsForElems" => (() ->
            calcMonotonicQGradientsForElems!(backend,wg)(
                d.xd,d.yd,d.zd,d.x,d.y,d.z,d.nl,d.volo,
                d.delv_eta,d.delx_eta,d.delv_zeta,d.delx_zeta,
                d.delv_xi,d.delx_xi,d.vnew; ndrange=ne)),
    ]
end

function prepare_lulesh(size)
    h, dt, regions = initialize_domain(size, 1, 1, 1)
    d = map(select_backend("hip"), h)
    backend = KernelAbstractions.get_backend(d.e)
    KernelAbstractions.synchronize(backend)
    opts = (s=size, i=1, r=1, b=1, c=1, wg=256)
    one_step_15!(d, backend, size^3, (size+1)^3, (size+1)^2, dt, 256;
                 verify=false, mirror_cuda_sync=false)
    KernelAbstractions.synchronize(backend)
    return d, backend, dt
end

function run_lulesh_campaign_loaded(args)
    length(args) == 5 || error(
        "usage: lulesh_component_campaign.jl MAIN_SPLIT PLAN SAMPLER RAW_DIR OUTPUT_CSV")
    main_split, plan_path, sampler, raw_dir, output_csv = args
    load_backend!("hip")
    AMDGPU.functional() || error("AMDGPU is not functional")
    rows = read_lulesh_plan(plan_path)
    mkpath(raw_dir)
    current_n = 0
    d = backend = dt = nothing
    launchers = Pair{String,Any}[]
    open(output_csv, "w") do out
        println(out, "kernel,phase,n,iterations,actual_runtime_ms,actual_power_W,actual_energy_J,power_samples")
        for row in rows
            if row.n != current_n
                d = backend = dt = nothing
                GC.gc(true)
                d, backend, dt = prepare_lulesh(row.n)
                launchers = component_launchers(d, backend, row.n^3, (row.n+1)^3,
                                                (row.n+1)^2, dt, 256)
                current_n = row.n
            end
            index = findfirst(p -> first(p) == row.kernel, launchers)
            index === nothing && error("unknown LULESH component $(row.kernel)")
            for prior in 1:index-1
                last(launchers[prior])()
            end
            if index == 13
                KernelAbstractions.synchronize(backend)
                Array(d.vdov)
            end
            KernelAbstractions.synchronize(backend)
            launch = last(launchers[index])
            launch(); KernelAbstractions.synchronize(backend)
            probe = Inf
            for _ in 1:3
                probe_started = time_ns()
                launch(); KernelAbstractions.synchronize(backend)
                probe = min(probe, (time_ns() - probe_started) / 1e9)
            end
            probe = max(probe, 1e-6)
            iterations = clamp(ceil(Int, row.min_seconds / probe), 3, 1_000_000)

            stem = "$(row.kernel)_$(row.phase)_n$(row.n)"
            start_marker = joinpath(raw_dir, "$stem.start")
            stop_marker = joinpath(raw_dir, "$stem.stop")
            power_csv = joinpath(raw_dir, "$(stem)_power.csv")
            rm(start_marker; force=true); rm(stop_marker; force=true)
            proc = Base.run(`$sampler $start_marker $stop_marker $power_csv`; wait=false)
            lulesh_touch(start_marker)
            started = time_ns()
            for _ in 1:iterations
                launch()
            end
            KernelAbstractions.synchronize(backend)
            total_seconds = (time_ns() - started) / 1e9
            lulesh_touch(stop_marker)
            wait(proc); success(proc) || error("power sampler failed for $stem")
            power, samples = lulesh_mean_power(power_csv)
            avg_ms = total_seconds / iterations * 1000
            energy = avg_ms / 1000 * power
            @printf(out, "%s,%s,%d,%d,%.9f,%.9f,%.12f,%d\n",
                    row.kernel,row.phase,row.n,iterations,avg_ms,power,energy,samples)
            flush(out)
            @printf("LULESH_MEASUREMENT,%s,%s,%d,%d,%.9f,%.9f\n",
                    row.kernel,row.phase,row.n,iterations,avg_ms,power)
        end
    end
    println("JULIA_LULESH_COMPONENT_CAMPAIGN_SUCCESS rows=$(length(rows))")
    return 0
end

function run_lulesh_campaign(args=ARGS)
    length(args) == 5 || error(
        "usage: lulesh_component_campaign.jl MAIN_SPLIT PLAN SAMPLER RAW_DIR OUTPUT_CSV")
    include(args[1])
    return Base.invokelatest(run_lulesh_campaign_loaded, args)
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(run_lulesh_campaign())
end
