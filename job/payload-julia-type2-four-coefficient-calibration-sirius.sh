#!/bin/bash
set -euo pipefail

#PBSWRAP MODULE rocm/7.2.0

REPO_URL="https://github.com/ohara803/amd-genaspen.git"
STAGE_NAME="pbswrap_stage_type0_20261125"
PRIOR_JOB=54051

cd "$PBSWRAP_WORK"
stage_root="$PBSWRAP_SRC/$STAGE_NAME"
genaspen_source="$stage_root/genaspen"
uv_bin="$stage_root/bin/uv"
python_dist="$stage_root/python"
job_number="${PBS_JOBID%%.*}"
result="$PBSWRAP_WORK/julia_type2_four_coefficient_${job_number}"
genaspen_work="$PBSWRAP_WORK/genaspen_work"
input_stage="$PBSWRAP_WORK/input_stage"
summary="$PBSWRAP_WORK/summary"
mkdir -p "$result"/{input_snapshot,logs,models/julia,timings} \
    "$genaspen_work/kernels" "$input_stage" "$summary"
exec > >(tee "$summary/run.log") 2>&1

status=FAILED
cleanup() {
    set +e
    printf '%s\n' "$status" > "$summary/JOB_STATUS.txt"
    printf '%s\n' "$status" > "$result/JOB_STATUS.txt"
    cp "$summary/run.log" "$result/logs/job.log" 2>/dev/null
    tar -C "$PBSWRAP_WORK" -czf \
        "$summary/julia_type2_four_coefficient_${job_number}.tar.gz" \
        "$(basename "$result")"
}
trap cleanup EXIT

echo "=== Julia Type2 shared four-coefficient calibration ==="
echo "PBS_JOBID=$PBS_JOBID"
prior_archive="$PBSWRAP_DATA/runs/${PRIOR_JOB}.pbs/work/summary/julia_remaining_final_${PRIOR_JOB}.tar.gz"
prior_status="$PBSWRAP_DATA/runs/${PRIOR_JOB}.pbs/work/summary/JOB_STATUS.txt"
[[ -s "$prior_archive" && -s "$prior_status" ]] || {
    echo "missing prior successful job artifacts" >&2
    exit 1
}
[[ "$(tr -d '\r\n' < "$prior_status")" == SUCCESS ]] || {
    echo "prior job was not successful" >&2
    exit 1
}

git clone --depth 1 --branch main --single-branch "$REPO_URL" repo
repo_root="$PBSWRAP_WORK/repo"
repo_commit="$(git -C "$repo_root" rev-parse HEAD)"
printf '%s\n' "$repo_commit" | tee "$result/input_snapshot/repo_commit.txt"
printf '%s\n' "${PRIOR_JOB}.pbs" > "$result/input_snapshot/reused_measurement_and_models_job.txt"

tar -xzf "$prior_archive" -C "$input_stage"
prior="$input_stage/julia_remaining_final_${PRIOR_JOB}"
for required in \
    "$prior/input_snapshot/combined_measurements.csv" \
    "$prior/input_snapshot/amd_mi300a.base.aspen" \
    "$prior/machine_model/amd_mi300a.aspen" \
    "$prior/models/julia/gemm_kernel.aspen" \
    "$prior/models/julia/symm_kernel.aspen" \
    "$prior/models/julia/trmm_kernel.aspen"; do
    [[ -s "$required" ]] || { echo "missing prior input: $required" >&2; exit 1; }
done
cp -a "$prior/models/julia/." "$result/models/julia/"
cp "$prior/input_snapshot/combined_measurements.csv" \
    "$result/input_snapshot/combined_measurements.csv"
cp "$prior/input_snapshot/amd_mi300a.base.aspen" \
    "$result/input_snapshot/amd_mi300a.base.aspen"
cp "$prior/machine_model/amd_mi300a.aspen" \
    "$result/input_snapshot/amd_mi300a.original_four_term_baseline.aspen"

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
sed -i "s#^home =.*#home = $python_dist/bin#" \
    "$genaspen_work/.venv/pyvenv.cfg"

cp -a "$result/models/julia" "$genaspen_work/julia_aspen"
sed -i \
    "s#/home/k43012/20260630_genaspen/0_julia/julia_aspen#$genaspen_work/julia_aspen#g" \
    "$genaspen_work/kernels/run_kernel_size_energy_julia.py"

patch -p1 -d "$genaspen_work" \
    < "$repo_root/type1_5/runtime_type3_multiplier.patch"
"$genaspen_work/.venv/bin/python" \
    "$repo_root/type6_7/patch_prediction_sources.py" "$genaspen_work"
cp "$genaspen_work/aspen/tools/prediction/gpu_runtime_prediction.cpp" \
    "$result/input_snapshot/gpu_runtime_prediction.cpp"
cp "$genaspen_work/aspen/tools/prediction/gpu_power_prediction.cpp" \
    "$result/input_snapshot/gpu_power_prediction.cpp"
make -C "$genaspen_work/aspen/tools/prediction" \
    TOPDIR="$genaspen_work/aspen" -B \
    gpu_runtime_prediction gpu_power_prediction \
    > "$result/logs/build_prediction_tools.log" 2>&1

export PATH="$(dirname "$uv_bin"):$PATH"
export PYTHONPATH="$genaspen_work:$genaspen_work/src"
export PYTHONDONTWRITEBYTECODE=1 UV_PYTHON_DOWNLOADS=never
started="$(date +%s)"
"$genaspen_work/.venv/bin/python" \
    "$repo_root/julia_amd/calibrate_and_evaluate_phase2.py" \
    --repo "$repo_root" --genaspen "$genaspen_work" \
    --base-machine "$result/input_snapshot/amd_mi300a.base.aspen" \
    --baseline-machine "$result/input_snapshot/amd_mi300a.original_four_term_baseline.aspen" \
    --julia-models "$genaspen_work/julia_aspen" --julia-only \
    --measurement "$result/input_snapshot/combined_measurements.csv" \
    --gh1-static-summary "$repo_root/julia_amd/gh1_static_audit_summary_20261209.csv" \
    --output "$result" --uv "$uv_bin" \
    2>&1 | tee "$result/logs/calibration_and_evaluation.log"
printf 'stage,elapsed_seconds,prompt_tokens,completion_tokens\ncalibration_and_reuse_predictions,%d,0,0\n' \
    "$(( $(date +%s) - started ))" > "$result/timings/final_stage.csv"

for required in \
    "$result/calibration/type1_5_runtime.json" \
    "$result/evaluation/mape_summary.csv" \
    "$result/evaluation/per_size.csv" \
    "$result/evaluation/baseline_vs_calibrated.csv" \
    "$result/machine_model/amd_mi300a.aspen" \
    "$result/static_audit/per_model.csv"; do
    [[ -s "$required" ]] || { echo "missing output: $required" >&2; exit 1; }
done
if grep -q '"mm_xtri"' "$result/calibration/type1_5_runtime.json"; then
    echo "unexpected fifth Type2 coefficient" >&2
    exit 1
fi
if grep -q 'property mm_xtri' "$result/machine_model/amd_mi300a.aspen"; then
    echo "unexpected mm_xtri machine property" >&2
    exit 1
fi
grep -q 'extra_stream_access + triangular_access' \
    "$result/input_snapshot/gpu_runtime_prediction.cpp"
(
    cd "$result"
    find . -type f ! -name SHA256SUMS.txt -exec sha256sum {} + \
        > SHA256SUMS.txt
)

status=SUCCESS
echo JULIA_TYPE2_FOUR_COEFFICIENT_CALIBRATION_SUCCESS
