#!/bin/bash
set -euo pipefail

#PBSWRAP MODULE rocm/7.2.0

REPO_URL="https://github.com/ohara803/amd-genaspen.git"
STAGE_NAME="pbswrap_stage_type0_20261125"
BASELINE_JOB=53982

cd "$PBSWRAP_WORK"
stage_root="$PBSWRAP_SRC/$STAGE_NAME"
genaspen_source="$stage_root/genaspen"
uv_bin="$stage_root/bin/uv"
python_dist="$stage_root/python"
job_number="${PBS_JOBID%%.*}"
result="$PBSWRAP_WORK/julia_general6_calibration_${job_number}"
genaspen_work="$PBSWRAP_WORK/genaspen_work"
summary="$PBSWRAP_WORK/summary"
mkdir -p "$result"/{input_snapshot,logs,timings} "$summary"
exec > >(tee "$summary/run.log") 2>&1

status=FAILED
cleanup() {
    set +e
    printf '%s\n' "$status" > "$summary/JOB_STATUS.txt"
    cp "$summary/run.log" "$result/logs/job.log" 2>/dev/null
    tar -C "$PBSWRAP_WORK" -czf \
        "$summary/julia_general6_calibration_${job_number}.tar.gz" \
        "$(basename "$result")"
}
trap cleanup EXIT

baseline_archive="$PBSWRAP_DATA/runs/${BASELINE_JOB}.pbs/work/summary/julia_general6_final_${BASELINE_JOB}.tar.gz"
[[ -s "$baseline_archive" ]] || {
    echo "missing baseline archive: $baseline_archive" >&2
    exit 1
}
mkdir -p baseline
tar -xzf "$baseline_archive" -C baseline
baseline="$PBSWRAP_WORK/baseline/julia_general6_final_${BASELINE_JOB}"
for required in \
    "$baseline/input_snapshot/combined_measurements.csv" \
    "$baseline/input_snapshot/amd_mi300a.fixed_calibration.aspen" \
    "$baseline/evaluation/mape_summary.csv" \
    "$baseline/models/julia"; do
    [[ -e "$required" ]] || { echo "missing baseline input: $required" >&2; exit 1; }
done

git clone --depth 1 --branch main --single-branch "$REPO_URL" repo
repo_root="$PBSWRAP_WORK/repo"
git -C "$repo_root" rev-parse HEAD | tee "$result/input_snapshot/repo_commit.txt"
cp "$baseline/input_snapshot/combined_measurements.csv" "$result/input_snapshot/"
cp "$baseline/input_snapshot/amd_mi300a.fixed_calibration.aspen" \
    "$result/input_snapshot/amd_mi300a.before_calibration.aspen"
cp "$baseline/evaluation/mape_summary.csv" \
    "$result/input_snapshot/baseline_mape_summary.csv"
cp -a "$baseline/models" "$result/"
printf '%s\n' \
    'Coefficient-only calibration. Application models are cached from job 53982 and reused without regeneration. Only phase=train rows are fitted; phase=target rows remain held out.' \
    > "$result/input_snapshot/calibration_policy.txt"

mkdir -p "$genaspen_work/kernels"
for item in aspen src llm_assistants examples cache paper; do
    cp -a "$genaspen_source/$item" "$genaspen_work/"
done
cp "$genaspen_source/config.py" "$genaspen_source/pyproject.toml" \
    "$genaspen_source/uv.lock" "$genaspen_work/"
cp "$genaspen_source/kernels/kernel_pairs.yaml" \
    "$genaspen_source/kernels/run_kernel_size_energy_julia.py" \
    "$genaspen_work/kernels/"
mkdir -p "$genaspen_work/.venv/bin"
ln -s "$python_dist/bin/python3.13" "$genaspen_work/.venv/bin/python"
ln -s python "$genaspen_work/.venv/bin/python3"
ln -s python "$genaspen_work/.venv/bin/python3.13"
ln -s "$genaspen_source/.venv/lib" "$genaspen_work/.venv/lib"
cp "$genaspen_source/.venv/pyvenv.cfg" "$genaspen_work/.venv/pyvenv.cfg"
sed -i "s#^home =.*#home = $python_dist/bin#" "$genaspen_work/.venv/pyvenv.cfg"

cp -a "$result/models/julia" "$genaspen_work/julia_aspen"
sed -i "s#/home/k43012/20260630_genaspen/0_julia/julia_aspen#$genaspen_work/julia_aspen#g" \
    "$genaspen_work/kernels/run_kernel_size_energy_julia.py"
cp "$result/input_snapshot/amd_mi300a.before_calibration.aspen" \
    "$genaspen_work/aspen/models/machine/sockets/amd_mi300a.aspen"

patch -p1 -d "$genaspen_work" < "$repo_root/type1_5/runtime_type3_multiplier.patch"
"$genaspen_work/.venv/bin/python" \
    "$repo_root/type6_7/patch_prediction_sources.py" "$genaspen_work"
make -C "$genaspen_work/aspen/tools/prediction" \
    TOPDIR="$genaspen_work/aspen" -B \
    gpu_runtime_prediction gpu_power_prediction \
    > "$result/logs/build_prediction_tools.log" 2>&1

export PATH="$(dirname "$uv_bin"):$PATH"
export PYTHONPATH="$genaspen_work:$genaspen_work/src"
export PYTHONDONTWRITEBYTECODE=1 UV_PYTHON_DOWNLOADS=never

calibration_started="$(date +%s)"
"$genaspen_work/.venv/bin/python" \
    "$repo_root/julia_amd/calibrate_julia_general6_balanced.py" \
    --measurements "$result/input_snapshot/combined_measurements.csv" \
    --models "$result/models/julia" \
    --base-machine "$result/input_snapshot/amd_mi300a.before_calibration.aspen" \
    --output "$result" \
    2>&1 | tee "$result/logs/calibration.log"
printf 'stage,elapsed_seconds,prompt_tokens,completion_tokens\ncoefficient_calibration,%d,0,0\n' \
    "$(( $(date +%s) - calibration_started ))" \
    > "$result/timings/job_stages.csv"

prediction_started="$(date +%s)"
"$genaspen_work/.venv/bin/python" \
    "$repo_root/julia_amd/evaluate_julia_general6.py" \
    --genaspen "$genaspen_work" \
    --models "$result/models/julia" \
    --measurements "$result/input_snapshot/combined_measurements.csv" \
    --machine "$result/machine_model/amd_mi300a.general6_balanced.aspen" \
    --output "$result/calibrated" \
    --uv "$uv_bin" \
    --baseline-summary "$result/input_snapshot/baseline_mape_summary.csv" \
    2>&1 | tee "$result/logs/native_reuse_predictions.log"
printf 'cached_model_reuse_predictions,%d,0,0\n' \
    "$(( $(date +%s) - prediction_started ))" \
    >> "$result/timings/job_stages.csv"

for required in \
    "$result/machine_model/amd_mi300a.general6_balanced.aspen" \
    "$result/calibration/coefficient_comparison.csv" \
    "$result/calibrated/evaluation/mape_summary.csv" \
    "$result/calibrated/evaluation/balance_summary.csv" \
    "$result/calibrated/evaluation/baseline_vs_calibrated.csv" \
    "$result/calibrated/static_audit/per_model.csv"; do
    [[ -s "$required" ]] || { echo "missing output: $required" >&2; exit 1; }
done

find "$result" -type f ! -name SHA256SUMS.txt -exec sha256sum {} + \
    > "$result/SHA256SUMS.txt"
status=SUCCESS
echo JULIA_GENERAL6_CALIBRATION_SUCCESS
