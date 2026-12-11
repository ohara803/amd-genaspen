#!/bin/bash
set -euo pipefail

#PBSWRAP MODULE rocm/7.2.0

REPO_URL="https://github.com/ohara803/amd-genaspen.git"
JULIA_STAGE_NAME="julia_stage_20261209"
SMOKE_JOB="53571.pbs"
cd "$PBSWRAP_WORK"
julia_stage="$PBSWRAP_DATA/$JULIA_STAGE_NAME"
julia_bin="$julia_stage/julia-1.12.7/bin/julia"
smoke_root="$PBSWRAP_DATA/runs/$SMOKE_JOB/work"
job_number="${PBS_JOBID%%.*}"
result="$PBSWRAP_WORK/power_rise_julia_${job_number}"
summary="$PBSWRAP_WORK/summary"
mkdir -p "$result"/{input_snapshot,logs,measurement/raw,timings} "$summary"
exec > >(tee "$summary/run_${job_number}.log") 2>&1

status=FAILED
cleanup() {
    set +e
    printf '%s\n' "$status" > "$result/JOB_STATUS.txt"
    cp "$summary/run_${job_number}.log" "$result/logs/job.log" 2>/dev/null
    tar -C "$PBSWRAP_WORK" -czf "$summary/power_rise_julia_${job_number}.tar.gz" \
        "$(basename "$result")"
    cp "$result/JOB_STATUS.txt" "$summary/"
    [[ -f "$result/measurement/measurements.csv" ]] && \
        cp "$result/measurement/measurements.csv" "$summary/julia_measurements.csv"
}
trap cleanup EXIT

test -x "$julia_bin"
test -d "$smoke_root/julia_depot"
git clone --depth 1 --branch main --single-branch "$REPO_URL" repo
git -C repo rev-parse HEAD | tee "$result/input_snapshot/repo_commit.txt"
cp repo/power_rise_sweep/README.md "$result/input_snapshot/"

export ROCM_PATH="$(hipconfig --rocmpath)"
export JULIA_DEPOT_PATH="$PBSWRAP_WORK/julia_depot:$smoke_root/julia_depot"
mkdir -p "$PBSWRAP_WORK/julia_project" "$PBSWRAP_WORK/julia_depot"
cp repo/julia_amd/Project.toml repo/julia_amd/LocalPreferences.toml \
    "$PBSWRAP_WORK/julia_project/"
cp "$smoke_root/julia_project/Manifest.toml" "$PBSWRAP_WORK/julia_project/"
hipcc -std=c++17 -O2 -pthread repo/julia_amd/amdsmi_power_sampler.cpp \
    -I"$ROCM_PATH/include" -L"$ROCM_PATH/lib" \
    -Wl,-rpath,"$ROCM_PATH/lib" -lamd_smi \
    -o "$PBSWRAP_WORK/amdsmi_power_sampler"

plan="$result/input_snapshot/measurement_plan.csv"
echo 'kernel,phase,n,min_seconds' > "$plan"
add_sizes() {
    local kernel="$1"
    shift
    local index=0 phase
    for n in "$@"; do
        phase=train
        (( index % 2 == 1 )) && phase=target
        echo "$kernel,$phase,$n,2.0" >> "$plan"
        index=$((index + 1))
    done
}
for kernel in axpy copy dot softmax gelu relu; do
    add_sizes "$kernel" 262144 524288 1048576 2097152 4194304 8388608 16777216
done
add_sizes stencil_1d 262144 524288 1048576 2097152 4194304 8388608 16777216 33554432 67108864
for kernel in stencil_2d laplace; do
    add_sizes "$kernel" 256 384 512 768 1024 1536 2048 3072 4096
done
add_sizes stencil_3d 32 48 64 80 96 128 160 192 256 300
for kernel in spmv spmm; do
    add_sizes "$kernel" 16384 32768 65536 131072 262144 524288 1048576
done

cp repo/julia_amd/microkernels_amdgpu.jl repo/julia_amd/measurement_campaign.jl \
    "$result/input_snapshot/"
sha256sum "$result/input_snapshot/"* > "$result/input_snapshot/SHA256SUMS"
set +e
"$julia_bin" --project="$PBSWRAP_WORK/julia_project" \
    repo/julia_amd/measurement_campaign.jl "$plan" \
    "$PBSWRAP_WORK/amdsmi_power_sampler" "$result/measurement/raw" \
    "$result/measurement/measurements.csv" \
    2>&1 | tee "$result/logs/measurement.log"
measurement_rc="${PIPESTATUS[0]}"
set -e
if [[ "$measurement_rc" != 0 ]]; then
    echo "ERROR: Julia measurement campaign failed rc=$measurement_rc" >&2
    exit "$measurement_rc"
fi

expected=93
actual="$(($(wc -l < "$result/measurement/measurements.csv") - 1))"
if [[ "$actual" != "$expected" ]]; then
    echo "ERROR: measurement row mismatch expected=$expected actual=$actual" >&2
    exit 1
fi
status=SUCCESS
echo "POWER_RISE_JULIA_SUCCESS rows=$actual"
