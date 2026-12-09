#!/usr/bin/env julia
include("nonbatch_workload.jl")

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 2 || error("usage: run_nonbatch_pipeline.jl H2_DIRECT_EVENT_DIR N")
    CUDA.functional() || error("CUDA unavailable")
    h, dw, iw, bound = nonbatch_host_input(abspath(ARGS[1]), parse(Int, ARGS[2]))
    required = nonbatch_memory_bytes(h, dw, iw)
    free = parse(Int, strip(read(`nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits`, String))) * 2^20
    required + 2^30 <= free || error("insufficient memory with a 1 GiB reserve")
    s = nonbatch_device_state(h, dw, iw)
    result = nonbatch_pipeline!(s)
    @printf("Non-batched synthetic low-only input: N=%d direct=%d IFC=%d T_bound=%.8f\n",
            h.nao, s.nd, s.ni, bound)
    @printf("||G||_2=%.12e ||VP||_2=%.12e\n", norm(result.G), norm(result.VP))
end
