#!/bin/bash
set -euo pipefail

#PBSWRAP MODULE rocm/7.2.0

REPO_URL="https://github.com/ohara803/amd-genaspen.git"
JULIA_STAGE_NAME="julia_stage_20261209"
SMOKE_JOB="53571.pbs"

cd "$PBSWRAP_WORK"
julia_stage="$PBSWRAP_DATA/$JULIA_STAGE_NAME"
julia_bin="$julia_stage/julia-1.12.7/bin/julia"
original_root="$julia_stage/gh1_original"
main_split="$original_root/julia_kernel_only/lulesh_julia/lulesh_julia_15kernels/main_split.jl"
smoke_root="$PBSWRAP_DATA/runs/$SMOKE_JOB/work"
job_number="${PBS_JOBID%%.*}"
result="$PBSWRAP_WORK/julia_phase2_lulesh_measure_${job_number}"
summary="$PBSWRAP_WORK/summary"
mkdir -p "$result"/{input_snapshot,logs,measurement/raw,timings} "$summary"
exec > >(tee "$summary/run.log") 2>&1

status=FAILED
cleanup() {
    set +e
    printf '%s\n' "$status" > "$summary/JOB_STATUS.txt"
    cp "$summary/run.log" "$result/logs/job.log" 2>/dev/null
    tar -C "$PBSWRAP_WORK" -czf \
        "$summary/julia_phase2_lulesh_measure_${job_number}.tar.gz" \
        "$(basename "$result")"
}
trap cleanup EXIT

test -x "$julia_bin"
test -f "$main_split"
test -d "$smoke_root/julia_depot"
git clone --depth 1 --branch main --single-branch "$REPO_URL" repo
git -C repo rev-parse HEAD | tee "$result/input_snapshot/repo_commit.txt"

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

components=(
  lulesh_fill_sig lulesh_integrateStress lulesh_acc_final_force lulesh_hgc
  lulesh_fb lulesh_collect_final_force lulesh_accelerationForNode
  lulesh_applyAccelerationBoundaryConditionsForNodes lulesh_calcVelocityForNodes
  lulesh_calcPositionForNodes lulesh_calcKinematicsForElems lulesh_calcStrainRates
  lulesh_calcMonotonicQGradientsForElems
)
plan="$result/input_snapshot/measurement_plan.csv"
echo "kernel,phase,n,min_seconds" > "$plan"
for n in 96 112 128 144 160 176 192; do
    case "$n" in 96|128|160|192) phase=train ;; *) phase=target ;; esac
    for kernel in "${components[@]}"; do
        echo "$kernel,$phase,$n,2.0" >> "$plan"
    done
done

cp repo/julia_amd/lulesh_component_campaign.jl \
   repo/julia_amd/lulesh_campaign_entry.jl "$result/input_snapshot/"
cp "$main_split" "$result/input_snapshot/main_split.gh1.original.jl"
sha256sum "$main_split" \
    "$original_root/julia_kernel_only/lulesh_julia/lulesh_julia_15kernels/driver_15kernels.jl" \
    "$original_root/julia_kernel_only/lulesh_julia/lulesh_julia_15kernels/kernels/"*.jl \
    "$result/input_snapshot/lulesh_component_campaign.jl" "$plan" \
    > "$result/input_snapshot/SHA256SUMS"

started="$(date +%s)"
set +e
"$julia_bin" --project="$PBSWRAP_WORK/julia_project" \
    repo/julia_amd/lulesh_campaign_entry.jl "$main_split" "$plan" \
    "$PBSWRAP_WORK/amdsmi_power_sampler" "$result/measurement/raw" \
    "$result/measurement/measurements.csv" \
    2>&1 | tee "$result/logs/measurement.log"
measurement_rc="${PIPESTATUS[0]}"
set -e
if [[ "$measurement_rc" -ne 0 ]]; then
    echo "LULESH measurement campaign failed rc=$measurement_rc" >&2
    exit "$measurement_rc"
fi
ended="$(date +%s)"
printf '{"stage":"measure_lulesh","elapsed_seconds":%d}\n' \
    "$((ended-started))" > "$result/timings/stages.jsonl"

if [[ ! -s "$result/measurement/measurements.csv" ]]; then
    echo "LULESH measurement CSV missing" >&2
    exit 1
fi
expected_rows="$(($(wc -l < "$plan") - 1))"
actual_rows="$(($(wc -l < "$result/measurement/measurements.csv") - 1))"
if [[ "$actual_rows" -ne "$expected_rows" ]]; then
    echo "LULESH measurement row mismatch expected=$expected_rows actual=$actual_rows" >&2
    exit 1
fi
status=SUCCESS
echo "JULIA_PHASE2_LULESH_MEASUREMENT_SUCCESS rows=$actual_rows"
