#!/bin/bash
set -euo pipefail

#PBSWRAP MODULE rocm/7.2.0

REPO_URL="https://github.com/ohara803/amd-genaspen.git"
JULIA_STAGE_NAME="julia_stage_20261209"

cd "$PBSWRAP_WORK"
julia_stage="$PBSWRAP_DATA/$JULIA_STAGE_NAME"
julia_bin="$julia_stage/julia-1.12.7/bin/julia"
original_root="$julia_stage/gh1_original"
summary="$PBSWRAP_WORK/summary"
result="$PBSWRAP_WORK/julia_phase2_smoke"
mkdir -p "$summary" "$result/logs" "$result/output"
exec > >(tee "$summary/run.log") 2>&1

status=FAILED
cleanup() {
    set +e
    printf '%s\n' "$status" > "$summary/JOB_STATUS.txt"
    cp "$summary/run.log" "$result/logs/job.log" 2>/dev/null
    tar -C "$PBSWRAP_WORK" -czf "$summary/julia_phase2_smoke.tar.gz" \
        "$(basename "$result")"
}
trap cleanup EXIT

test -x "$julia_bin"
test -f "$original_root/julia_kernel_only/lulesh_julia/lulesh_julia_15kernels/main_split.jl"
git clone --depth 1 --branch main --single-branch "$REPO_URL" repo
git -C repo rev-parse HEAD | tee "$result/output/repo_commit.txt"

export ROCM_PATH="$(hipconfig --rocmpath)"
export JULIA_DEPOT_PATH="$PBSWRAP_WORK/julia_depot"
mkdir -p "$PBSWRAP_WORK/julia_project"
cp repo/julia_amd/Project.toml repo/julia_amd/LocalPreferences.toml \
    "$PBSWRAP_WORK/julia_project/"
"$julia_bin" --project="$PBSWRAP_WORK/julia_project" -e \
    'using Pkg; Pkg.instantiate(); Pkg.precompile()' \
    2>&1 | tee "$result/logs/instantiate.log"

"$julia_bin" --project="$PBSWRAP_WORK/julia_project" -e '
using AMDGPU
println("AMDGPU_VERSIONINFO_BEGIN")
AMDGPU.versioninfo()
println("AMDGPU_EVENT_SYMBOLS=", sort!(String.(filter(x -> occursin("event", lowercase(String(x))) || occursin("elapsed", lowercase(String(x))), names(AMDGPU; all=true)))))
println("AMDGPU_VERSIONINFO_END")
' 2>&1 | tee "$result/output/amdgpu_inventory.txt"

run_smoke() {
    local kernel="$1" n="$2"
    "$julia_bin" --project="$PBSWRAP_WORK/julia_project" \
        repo/julia_amd/microkernels_amdgpu.jl "$kernel" "$n" 0.02 \
        "$PBSWRAP_WORK/${kernel}.start" "$PBSWRAP_WORK/${kernel}.stop" \
        "$result/output/${kernel}.csv" \
        2>&1 | tee "$result/logs/${kernel}.log"
    test -s "$result/output/${kernel}.csv"
}

run_smoke copy 1048576
run_smoke gelu 1048576
run_smoke gemv 1024
run_smoke syr 1024
run_smoke gemm 128
run_smoke stencil_2d 512
run_smoke stencil_3d 32
run_smoke spmv 100000
run_smoke spmm 1000

"$julia_bin" --project="$PBSWRAP_WORK/julia_project" \
    "$original_root/julia_kernel_only/lulesh_julia/lulesh_julia_15kernels/main_split.jl" \
    --backend hip -s 16 -i 1 -q --no-cuda-sync-mirror \
    2>&1 | tee "$result/logs/lulesh.log"

sha256sum "$original_root/julia_kernel_only/lulesh_julia/lulesh_julia_15kernels/main_split.jl" \
    > "$result/output/original_lulesh_sha256.txt"
status=SUCCESS
echo JULIA_PHASE2_SMOKE_SUCCESS
