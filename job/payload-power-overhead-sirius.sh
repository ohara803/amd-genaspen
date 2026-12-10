#!/bin/bash
set -euo pipefail

#PBSWRAP MODULE rocm/7.2.0

REPO_URL="https://github.com/ohara803/amd-genaspen.git"
cd "$PBSWRAP_WORK"
summary_dir="$PBSWRAP_WORK/summary"
job_number="${PBS_JOBID%%.*}"
[[ "$job_number" =~ ^[0-9]+$ ]] || { echo "invalid PBS_JOBID" >&2; exit 1; }
mkdir -p "$summary_dir"
exec > >(tee "$summary_dir/run_${job_number}.log") 2>&1

git clone --depth 1 --branch main --single-branch "$REPO_URL" repo
cd repo
git rev-parse HEAD | tee "$summary_dir/commit.txt"
export ROCM_PATH="$(hipconfig --rocmpath)"

hipcc -std=c++17 -O3 -pthread -x hip power_measurement_overhead.hip \
    -I"$ROCM_PATH/include" -L"$ROCM_PATH/lib" \
    -Wl,-rpath,"$ROCM_PATH/lib" -lamd_smi -o power_measurement_overhead

./power_measurement_overhead
python3 analyze_power_overhead.py | tee overhead_analysis.txt

cp overhead_power.csv overhead_calls.csv overhead_analysis.txt "$summary_dir/"
echo POWER_OVERHEAD_JOB_SUCCESS
