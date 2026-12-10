#!/bin/bash
set -euo pipefail

#PBSWRAP MODULE rocm/7.2.0

REPO_URL="https://github.com/ohara803/amd-genaspen.git"
STAGE_NAME="pbswrap_stage_type0_20261125"
SIX_MODEL_JOB=53982
SIX_CALIBRATION_JOB=53990
: "${REMAINING_MODEL_JOBS:?set REMAINING_MODEL_JOBS to colon-separated successful job IDs}"
PARTIAL_MODEL_JOBS="${PARTIAL_MODEL_JOBS:-}"

cd "$PBSWRAP_WORK"
stage_root="$PBSWRAP_SRC/$STAGE_NAME"
genaspen_source="$stage_root/genaspen"
uv_bin="$stage_root/bin/uv"
python_dist="$stage_root/python"
job_number="${PBS_JOBID%%.*}"
result="$PBSWRAP_WORK/julia_remaining_final_${job_number}"
genaspen_work="$PBSWRAP_WORK/genaspen_work"
model_stage="$PBSWRAP_WORK/model_stage"
summary="$PBSWRAP_WORK/summary"
mkdir -p "$result"/{input_snapshot,generation,logs,models/julia,timings} \
    "$genaspen_work/kernels" "$model_stage" "$summary"
exec > >(tee "$summary/run.log") 2>&1

status=FAILED
cleanup() {
    set +e
    printf '%s\n' "$status" > "$summary/JOB_STATUS.txt"
    cp "$summary/run.log" "$result/logs/job.log" 2>/dev/null
    tar -C "$PBSWRAP_WORK" -czf \
        "$summary/julia_remaining_final_${job_number}.tar.gz" \
        "$(basename "$result")"
}
trap cleanup EXIT

check_success() {
    local id="$1"
    local path="$PBSWRAP_DATA/runs/${id}.pbs/work/summary/JOB_STATUS.txt"
    [[ -s "$path" ]] || { echo "missing JOB_STATUS for $id" >&2; exit 1; }
    [[ "$(tr -d '\r\n' < "$path")" == SUCCESS ]] || {
        echo "upstream job $id was not successful" >&2
        exit 1
    }
}

check_success "$SIX_MODEL_JOB"
check_success "$SIX_CALIBRATION_JOB"
IFS=':' read -r -a model_jobs <<< "$REMAINING_MODEL_JOBS"
[[ "${#model_jobs[@]}" -ge 1 ]] || { echo "empty model job list" >&2; exit 1; }
IFS=':' read -r -a partial_model_jobs <<< "$PARTIAL_MODEL_JOBS"
for id in "${model_jobs[@]}"; do
    partial=0
    for candidate in "${partial_model_jobs[@]}"; do
        [[ -n "$candidate" && "$candidate" == "$id" ]] && partial=1
    done
    [[ "$partial" == 1 ]] && continue
    check_success "$id"
done

git clone --depth 1 --branch main --single-branch "$REPO_URL" repo
repo_root="$PBSWRAP_WORK/repo"
git -C "$repo_root" rev-parse HEAD | tee "$result/input_snapshot/repo_commit.txt"

six_archive="$PBSWRAP_DATA/runs/${SIX_MODEL_JOB}.pbs/work/summary/julia_general6_final_${SIX_MODEL_JOB}.tar.gz"
calibration_archive="$PBSWRAP_DATA/runs/${SIX_CALIBRATION_JOB}.pbs/work/summary/julia_general6_calibration_${SIX_CALIBRATION_JOB}.tar.gz"
[[ -s "$six_archive" && -s "$calibration_archive" ]] || {
    echo "missing six-kernel input archives" >&2
    exit 1
}
tar -xzf "$six_archive" -C "$model_stage"
tar -xzf "$calibration_archive" -C "$model_stage"
six_root="$model_stage/julia_general6_final_${SIX_MODEL_JOB}"
calibration_root="$model_stage/julia_general6_calibration_${SIX_CALIBRATION_JOB}"
cp -a "$six_root/models/julia/." "$result/models/julia/"
cp "$six_root/input_snapshot/combined_measurements.csv" "$result/input_snapshot/"
cp "$calibration_root/machine_model/amd_mi300a.general6_balanced.aspen" \
    "$result/input_snapshot/amd_mi300a.before_remaining_calibration.aspen"

printf 'job_id\tgroup\tjob_status\tmodel_files\tkernels\n' \
    > "$result/input_snapshot/model_jobs.tsv"
for id in "${model_jobs[@]}"; do
    archives=("$PBSWRAP_DATA/runs/${id}.pbs/work/summary/"julia_mi300a_v2_models_*_${id}.tar.gz)
    [[ "${#archives[@]}" -eq 1 && -s "${archives[0]}" ]] || {
        echo "expected one model archive for $id, found ${archives[*]}" >&2
        exit 1
    }
    directory="$(basename "${archives[0]}" .tar.gz)"
    tar -xzf "${archives[0]}" -C "$model_stage"
    source="$model_stage/$directory"
    group="${directory%_${id}}"
    group="${group#julia_mi300a_v2_models_}"
    job_status="$(tr -d '\r\n' < \
        "$PBSWRAP_DATA/runs/${id}.pbs/work/summary/JOB_STATUS.txt")"
    model_files="$(find "$source/models/julia" -maxdepth 1 -type f \
        -name '*.aspen' | wc -l)"
    kernels="$(paste -sd: "$source/input_snapshot/kernels.txt")"
    printf '%s\t%s\t%s\t%s\t%s\n' \
        "$id" "$group" "$job_status" "$model_files" "$kernels" \
        >> "$result/input_snapshot/model_jobs.tsv"
    cp -a "$source/models/julia/." "$result/models/julia/"
    mkdir -p "$result/generation/${id}_${group}"
    cp -a "$source/input_snapshot" "$source/logs" "$source/timings" \
        "$result/generation/${id}_${group}/"
done

expected_models=31
actual_models="$(find "$result/models/julia" -maxdepth 1 -type f -name '*.aspen' | wc -l)"
[[ "$actual_models" -eq "$expected_models" ]] || {
    echo "model count mismatch: $actual_models/$expected_models" >&2
    find "$result/models/julia" -maxdepth 1 -type f -name '*.aspen' -printf '%f\n' | sort
    exit 1
}

# Normalize only ASPEN surface syntax after all model archives have been
# overlaid.  Julia permits punctuation such as a trailing `!` in function
# names, while ASPEN identifiers do not.  The sanitizer records every change
# and does not alter execution counts, FLOPs, or memory operations.
find "$result/models/julia" -maxdepth 1 -type f -name '*.aspen' -exec \
    "$python_dist/bin/python3.13" \
    "$repo_root/julia_amd/sanitize_aspen_model.py" \
    --audit "$result/input_snapshot/model_sanitization.jsonl" {} +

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
cp "$genaspen_work/aspen/models/machine/sockets/amd_mi300a.aspen" \
    "$result/input_snapshot/amd_mi300a.base.aspen"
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
started="$(date +%s)"
"$genaspen_work/.venv/bin/python" \
    "$repo_root/julia_amd/calibrate_and_evaluate_phase2.py" \
    --repo "$repo_root" --genaspen "$genaspen_work" \
    --base-machine "$result/input_snapshot/amd_mi300a.base.aspen" \
    --baseline-machine "$result/input_snapshot/amd_mi300a.before_remaining_calibration.aspen" \
    --julia-models "$genaspen_work/julia_aspen" --julia-only \
    --measurement "$result/input_snapshot/combined_measurements.csv" \
    --gh1-static-summary "$repo_root/julia_amd/gh1_static_audit_summary_20261209.csv" \
    --output "$result" --uv "$uv_bin" \
    2>&1 | tee "$result/logs/calibration_and_evaluation.log"
printf 'stage,elapsed_seconds,prompt_tokens,completion_tokens\ncalibration_and_reuse_predictions,%d,0,0\n' \
    "$(( $(date +%s) - started ))" > "$result/timings/final_stage.csv"

"$genaspen_work/.venv/bin/python" \
    "$repo_root/julia_amd/summarize_ollama_generation.py" \
    --generation-root "$result/generation" --output-root "$result"

for required in \
    "$result/evaluation/mape_summary.csv" \
    "$result/evaluation/balance_summary.csv" \
    "$result/evaluation/baseline_vs_calibrated.csv" \
    "$result/static_audit/per_model.csv" \
    "$result/generation_token_time_summary.json" \
    "$result/machine_model/amd_mi300a.aspen"; do
    [[ -s "$required" ]] || { echo "missing output: $required" >&2; exit 1; }
done
find "$result" -type f ! -name SHA256SUMS.txt -exec sha256sum {} + \
    > "$result/SHA256SUMS.txt"
status=SUCCESS
echo JULIA_REMAINING_FINAL_SUCCESS
