#!/bin/bash
set -euo pipefail

#PBSWRAP MODULE rocm/7.2.0

REPO_URL="https://github.com/ohara803/amd-genaspen.git"
JULIA_STAGE_NAME="julia_stage_20261209"
SMOKE_JOB="53571.pbs"
cd "$PBSWRAP_WORK"
job_number="${PBS_JOBID%%.*}"
result="$PBSWRAP_WORK/power_range_continuous_${job_number}"
summary="$PBSWRAP_WORK/summary"
mkdir -p "$result"/{input_snapshot,logs,hip/raw,julia/raw,timings} "$summary"
exec > >(tee "$summary/run_${job_number}.log") 2>&1

status=FAILED
cleanup() {
    set +e
    printf '%s\n' "$status" > "$result/JOB_STATUS.txt"
    cp "$summary/run_${job_number}.log" "$result/logs/job.log" 2>/dev/null
    tar -C "$PBSWRAP_WORK" -czf \
        "$summary/power_range_continuous_${job_number}.tar.gz" \
        "$(basename "$result")"
    cp "$result/JOB_STATUS.txt" "$summary/"
    [[ -f "$result/hip/measurements.csv" ]] && \
        cp "$result/hip/measurements.csv" "$summary/hip_measurements.csv"
    [[ -f "$result/julia/measurements.csv" ]] && \
        cp "$result/julia/measurements.csv" "$summary/julia_measurements.csv"
}
trap cleanup EXIT

measure_driver="$PBSWRAP_DATA/measurement/mi300a_measure.py"
julia_bin="$PBSWRAP_DATA/$JULIA_STAGE_NAME/julia-1.12.7/bin/julia"
smoke_root="$PBSWRAP_DATA/runs/$SMOKE_JOB/work"
test -f "$measure_driver"
test -x "$julia_bin"
test -d "$smoke_root/julia_depot"

git clone --depth 1 --branch main --single-branch "$REPO_URL" repo
repo_commit="$(git -C repo rev-parse HEAD)"
printf '%s\n' "$repo_commit" | tee "$result/input_snapshot/repo_commit.txt"
export ROCM_PATH="$(hipconfig --rocmpath)"

bin_dir="$PBSWRAP_WORK/bin"
mkdir -p "$bin_dir"
for kernel in spmv spmm stencil_2d laplace; do
    hipcc -std=c++17 -O3 -pthread -x hip "repo/hip_kernels/$kernel.hip" \
        -I"$ROCM_PATH/include" -L"$ROCM_PATH/lib" \
        -Wl,-rpath,"$ROCM_PATH/lib" -lamd_smi -o "$bin_dir/$kernel"
done

spmv_plan="$result/input_snapshot/hip_spmv_plan.txt"
printf '%s\n' \
    'train 65536 400000' 'train 131072 320000' 'target 262144 220000' \
    'train 524288 190000' 'train 1048576 140000' 'train 2000000 100000' \
    'train 4000000 60000' 'target 6000000 45000' 'train 8000000 35000' \
    'target 12000000 25000' 'train 16000000 20000' > "$spmv_plan"
spmm_plan="$result/input_snapshot/hip_spmm_plan.txt"
printf '%s\n' \
    'train 65536 900' 'train 131072 450' 'target 262144 225' \
    'train 524288 110' 'train 1048576 55' 'train 2000000 30' \
    'train 4000000 15' 'target 6000000 10' 'train 8000000 8' \
    'target 12000000 5' 'train 16000000 4' > "$spmm_plan"
stencil_2d_plan="$result/input_snapshot/hip_stencil_2d_plan.txt"
laplace_plan="$result/input_snapshot/hip_laplace_plan.txt"
printf '%s\n' 'target 20480 300' > "$stencil_2d_plan"
printf '%s\n' 'target 20480 350' > "$laplace_plan"

hip_log="$result/hip/measurement.log"
: > "$hip_log"
for kernel in spmv spmm stencil_2d laplace; do
    plan_var="${kernel}_plan"
    plan="${!plan_var}"
    mkdir -p "$result/hip/raw/$kernel"
    BASELINE_SETTLE_SEC=2 python3 -B -u "$measure_driver" \
        "$bin_dir/$kernel" "$result/hip/raw/$kernel" < "$plan" \
        2>&1 | tee -a "$hip_log"
done
python3 repo/power_rise_sweep/parse_hip_measurement_log.py \
    "$hip_log" "$result/hip/measurements.csv"
hip_rows="$(($(wc -l < "$result/hip/measurements.csv") - 1))"
if [[ "$hip_rows" != 24 ]]; then
    echo "ERROR: HIP row mismatch expected=24 actual=$hip_rows" >&2
    exit 1
fi

export JULIA_DEPOT_PATH="$PBSWRAP_WORK/julia_depot:$smoke_root/julia_depot"
mkdir -p "$PBSWRAP_WORK/julia_project" "$PBSWRAP_WORK/julia_depot"
cp repo/julia_amd/Project.toml repo/julia_amd/LocalPreferences.toml \
    "$PBSWRAP_WORK/julia_project/"
cp "$smoke_root/julia_project/Manifest.toml" "$PBSWRAP_WORK/julia_project/"
hipcc -std=c++17 -O2 -pthread repo/julia_amd/amdsmi_power_sampler.cpp \
    -I"$ROCM_PATH/include" -L"$ROCM_PATH/lib" \
    -Wl,-rpath,"$ROCM_PATH/lib" -lamd_smi \
    -o "$PBSWRAP_WORK/amdsmi_power_sampler"

julia_plan="$result/input_snapshot/julia_measurement_plan.csv"
printf '%s\n' 'kernel,phase,n,min_seconds' > "$julia_plan"
for kernel in spmv spmm; do
    printf '%s\n' \
        "$kernel,train,65536,2.0" "$kernel,train,131072,2.0" \
        "$kernel,target,262144,2.0" "$kernel,train,524288,2.0" \
        "$kernel,train,1048576,2.0" "$kernel,train,2000000,2.0" \
        "$kernel,train,4000000,2.0" "$kernel,target,6000000,2.0" \
        "$kernel,train,8000000,2.0" "$kernel,target,12000000,2.0" \
        "$kernel,train,16000000,2.0" >> "$julia_plan"
done
printf '%s\n' 'stencil_2d,target,20480,2.0' 'laplace,target,20480,2.0' \
    >> "$julia_plan"
# Existing Julia axpy data have only ten usable sizes in the requested range.
# This additional point makes an independent 8-train/3-target split possible.
printf '%s\n' 'axpy,train,536870912,2.0' >> "$julia_plan"

set +e
"$julia_bin" --project="$PBSWRAP_WORK/julia_project" \
    repo/julia_amd/measurement_campaign.jl "$julia_plan" \
    "$PBSWRAP_WORK/amdsmi_power_sampler" "$result/julia/raw" \
    "$result/julia/measurements.csv" \
    2>&1 | tee "$result/julia/measurement.log"
julia_rc="${PIPESTATUS[0]}"
set -e
if [[ "$julia_rc" != 0 ]]; then
    echo "ERROR: Julia measurement failed rc=$julia_rc" >&2
    exit "$julia_rc"
fi
julia_rows="$(($(wc -l < "$result/julia/measurements.csv") - 1))"
if [[ "$julia_rows" != 25 ]]; then
    echo "ERROR: Julia row mismatch expected=25 actual=$julia_rows" >&2
    exit 1
fi

status=SUCCESS
echo "POWER_RANGE_CONTINUOUS_SUCCESS hip=$hip_rows julia=$julia_rows"
