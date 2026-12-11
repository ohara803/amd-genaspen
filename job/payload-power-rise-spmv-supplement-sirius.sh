#!/bin/bash
set -euo pipefail

#PBSWRAP MODULE rocm/7.2.0

REPO_URL="https://github.com/ohara803/amd-genaspen.git"
cd "$PBSWRAP_WORK"
job_number="${PBS_JOBID%%.*}"
result="$PBSWRAP_WORK/power_rise_spmv_supplement_${job_number}"
summary="$PBSWRAP_WORK/summary"
mkdir -p "$result"/{input_snapshot,logs,measurement/raw,timings} "$summary"
exec > >(tee "$summary/run_${job_number}.log") 2>&1

status=FAILED
cleanup() {
    set +e
    printf '%s\n' "$status" > "$result/JOB_STATUS.txt"
    cp "$summary/run_${job_number}.log" "$result/logs/job.log" 2>/dev/null
    tar -C "$PBSWRAP_WORK" -czf \
        "$summary/power_rise_spmv_supplement_${job_number}.tar.gz" \
        "$(basename "$result")"
    cp "$result/JOB_STATUS.txt" "$summary/"
    [[ -f "$result/measurement/measurements.csv" ]] && \
        cp "$result/measurement/measurements.csv" \
        "$summary/spmv_supplement_measurements.csv"
}
trap cleanup EXIT

measure_driver="$PBSWRAP_DATA/measurement/mi300a_measure.py"
test -f "$measure_driver"
git clone --depth 1 --branch main --single-branch "$REPO_URL" repo
git -C repo rev-parse HEAD | tee "$result/input_snapshot/repo_commit.txt"
export ROCM_PATH="$(hipconfig --rocmpath)"
hipcc -std=c++17 -O3 -pthread -x hip repo/hip_kernels/spmv.hip \
    -I"$ROCM_PATH/include" -L"$ROCM_PATH/lib" \
    -Wl,-rpath,"$ROCM_PATH/lib" -lamd_smi -o "$PBSWRAP_WORK/spmv"

plan="$result/input_snapshot/measurement_plan.txt"
printf '%s\n' \
    'train 262144 220000' \
    'target 524288 190000' \
    'train 1048576 140000' > "$plan"

log="$result/measurement/measurement.log"
BASELINE_SETTLE_SEC=2 python3 -B -u "$measure_driver" \
    "$PBSWRAP_WORK/spmv" "$result/measurement/raw" < "$plan" \
    2>&1 | tee "$log"
python3 repo/power_rise_sweep/parse_hip_measurement_log.py \
    "$log" "$result/measurement/measurements.csv"
actual="$(($(wc -l < "$result/measurement/measurements.csv") - 1))"
if [[ "$actual" != 3 ]]; then
    echo "ERROR: measurement row mismatch expected=3 actual=$actual" >&2
    exit 1
fi
status=SUCCESS
echo "POWER_RISE_SPMV_SUPPLEMENT_SUCCESS rows=$actual"
