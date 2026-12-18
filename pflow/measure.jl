# Adapted from the GH1 PFlow driver. Match HIP device-scope atomicAdd.
include(joinpath(@__DIR__, "..", "julia_amd", "measurement_campaign.jl"))
const ROWS = 742793
const HIP = AMDGPU.HIP
const UA = AMDGPU.UnsafeAtomics

function pflow_atomic!(row, col, vals, vec, res, nnz, ::Val{width}) where {width}
    i = linear_index()
    if i <= nnz
        @inbounds for j in 1:width
            tmp = vals[i] * vec[(Int(col[i])-1)*width+j]
            target = (Int(row[i])-1)*width+j
            UA.modify!(pointer(res,target), +, tmp, UA.monotonic, UA.device)
        end
    end
    return
end

function read_prefix(::Type{T}, path, n) where {T}
    open(path) do file
        read!(file, Vector{T}(undef, n))
    end
end

function measure(input, kernel, n, seconds, marker, ::Val{width}) where {width}
    row = read_prefix(Int32, joinpath(input, "row.i32"), n)
    col = read_prefix(Int32, joinpath(input, "col.i32"), n)
    vals = read_prefix(Float64, joinpath(input, "vals.f64"), n)
    expected = zeros(ROWS)
    magnitude = zeros(ROWS)
    for i in eachindex(row)
        expected[row[i]] += vals[i]
        magnitude[row[i]] += abs(vals[i])
    end
    drow, dcol, dvals = ROCArray(row), ROCArray(col), ROCArray(vals)
    x, y = AMDGPU.ones(Float64, ROWS*width), AMDGPU.zeros(Float64, ROWS*width)
    stream = AMDGPU.stream()
    launch() = @roc stream=stream groupsize=256 gridsize=cld(n, 256) pflow_atomic!(drow, dcol, dvals, x, y, n, Val(width))
    AMDGPU.synchronize()
    fill!(y, 0.0)
    AMDGPU.synchronize()
    launch()
    AMDGPU.synchronize()
    function validate(t, r)
        delta = abs(t-expected[r])/max(1, magnitude[r])
        if !isfinite(t) || delta > 1e-11
            error("kernel=$kernel n=$n row=$r got=$t expected=$(expected[r]) magnitude=$(magnitude[r]) normalized_error=$delta")
        end
        return delta
    end
    function validate_output(stage)
        if width == 1
            check = Array(y)
            println(stage," validated SpMV n=$n max_normalized_error=", maximum(r -> validate(check[r],r), 1:ROWS))
        else
            for r in 1:11790:ROWS
                offset = (r-1)*width
                observation = Array(view(y, (offset+1):(offset+width)))
                foreach(t -> validate(t,r), observation)
            end
            println(stage," validated SpMM sampled rows n=$n")
        end
    end
    validate_output("pre")

    start = Ref{HIP.hipEvent_t}()
    stop = Ref{HIP.hipEvent_t}()
    elapsed = Ref{Cfloat}()
    HIP.hipEventCreate(start)
    HIP.hipEventCreate(stop)
    try
        # Trigger event and fill! compilation before opening the measurement interval.
        fill!(y, 0.0)
        AMDGPU.synchronize()
        HIP.hipEventRecord(start[], stream)
        launch()
        HIP.hipEventRecord(stop[], stream)
        HIP.hipEventSynchronize(stop[])
        HIP.hipEventElapsedTime(elapsed, start[], stop[])
        total_ms = 0.0
        iterations = 0
        touch(marker * ".start")
        wall_start = time_ns()
        while iterations < 5 || (time_ns()-wall_start)/1e9 < seconds
            fill!(y, 0.0)
            AMDGPU.synchronize()
            HIP.hipEventRecord(start[], stream)
            launch()
            HIP.hipEventRecord(stop[], stream)
            HIP.hipEventSynchronize(stop[])
            HIP.hipEventElapsedTime(elapsed, start[], stop[])
            total_ms += elapsed[]
            iterations += 1
        end
        touch(marker * ".stop")
        validate_output("post")
        @assert total_ms > 0
        return iterations, total_ms/iterations
    finally
        touch(marker * ".stop")
        HIP.hipEventDestroy(start[])
        HIP.hipEventDestroy(stop[])
        for arr in (drow,dcol,dvals,x,y)
            AMDGPU.unsafe_free!(arr)
        end
    end
end

function campaign(input, hip, sampler, out)
    @assert AMDGPU.functional()
    println(AMDGPU.devices())
    println("Julia device scope monotonic Float64 addition")
    shared = (1000000, 2000000, 4000000, 7500000, 8000000, 16000000, 20000000, 32000000, 37138461)
    extra = (65536, 131072, 262144, 524288, 1048576, 6000000, 12000000)
    open(joinpath(out, "measurements.csv"), "w") do io
        println(io,"method,kernel,phase,n,iterations,actual_runtime_ms,actual_power_W,actual_energy_J,power_samples")
        for kernel in ("spmv","spmm"), n in (shared...,extra...)
            phase = n in (7500000,20000000,37138461) ? "target" : n in shared ? "train" : "extra"
            for method in ("hip","julia")
                prefix = joinpath(out,"$(method)_$(kernel)_$n")
                csv = prefix*".power.csv"
                println("BEGIN ",prefix)
                flush(stdout)
                proc = run(pipeline(`$sampler $(prefix*".start") $(prefix*".stop") $csv`, stderr=stderr); wait=false)
                try
                    if method == "hip"
                        raw = read(`$hip $input $kernel $n 4 $prefix`, String)
                        fields = split(strip(raw), ',')
                        it,ms = parse(Int,fields[1]), parse(Float64,fields[2])
                    else
                        it,ms = measure(input,kernel,n,4.0,prefix,Val(kernel=="spmv" ? 1 : 1024))
                    end
                    wait(proc)
                    @assert success(proc) && it >= 5 && isfinite(ms) && ms>0
                    power,samples = mean_power(csv)
                    @assert isfinite(power) && power>0
                    record = join((method,kernel,phase,n,it,ms,power,power*ms/1000,samples),",")
                    println(io,record)
                    flush(io)
                    println(record)
                finally
                    process_running(proc) && kill(proc)
                end
                GC.gc(true)
            end
        end
    end
end

campaign(ARGS...)
