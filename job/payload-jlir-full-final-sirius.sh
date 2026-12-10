#!/bin/bash
set -euo pipefail

#PBSWRAP MODULE rocm/7.2.0

REPO_URL="https://github.com/ohara803/amd-genaspen.git"
STAGE_NAME="pbswrap_stage_type0_20261125"
BASELINE_JOB=54102
PILOT_JOB=54104
: "${JLIR_MODEL_JOBS:?set colon-separated JLIR model job IDs}"

cd "$PBSWRAP_WORK"
stage_root="$PBSWRAP_SRC/$STAGE_NAME"
genaspen_source="$stage_root/genaspen"
uv_bin="$stage_root/bin/uv"
python_dist="$stage_root/python"
job_number="${PBS_JOBID%%.*}"
result="$PBSWRAP_WORK/jlir_full_final_${job_number}"
genaspen_work="$PBSWRAP_WORK/genaspen_work"
input_stage="$PBSWRAP_WORK/input_stage"
summary="$PBSWRAP_WORK/summary"
mkdir -p "$result"/{evaluation,generation,input_snapshot,logs,machine_model,models/jlir_llm,predictions/raw,timings} \
    "$genaspen_work/kernels" "$input_stage" "$summary"
exec > >(tee "$summary/run.log") 2>&1

status=FAILED
cleanup() {
    set +e
    printf '%s\n' "$status" > "$summary/JOB_STATUS.txt"
    cp "$summary/run.log" "$result/logs/job.log" 2>/dev/null
    tar -C "$PBSWRAP_WORK" -czf \
        "$summary/jlir_full_final_${job_number}.tar.gz" \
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

check_success "$BASELINE_JOB"
check_success "$PILOT_JOB"
IFS=':' read -r -a model_jobs <<< "$JLIR_MODEL_JOBS"
[[ "${#model_jobs[@]}" -eq 7 ]] || {
    echo "expected seven model jobs, got ${#model_jobs[@]}" >&2
    exit 1
}
for id in "${model_jobs[@]}"; do check_success "$id"; done

git clone --depth 1 --branch main --single-branch "$REPO_URL" repo
repo_root="$PBSWRAP_WORK/repo"
git -C "$repo_root" rev-parse HEAD | tee "$result/input_snapshot/repo_commit.txt"

baseline_archive="$PBSWRAP_DATA/runs/${BASELINE_JOB}.pbs/work/summary/julia_type2_four_coefficient_${BASELINE_JOB}.tar.gz"
pilot_archive="$PBSWRAP_DATA/runs/${PILOT_JOB}.pbs/work/summary/jlir_pilot_three_${PILOT_JOB}.tar.gz"
[[ -s "$baseline_archive" && -s "$pilot_archive" ]] || {
    echo "missing baseline or pilot archive" >&2
    exit 1
}
tar -xzf "$baseline_archive" -C "$input_stage"
tar -xzf "$pilot_archive" -C "$input_stage"
baseline="$input_stage/julia_type2_four_coefficient_${BASELINE_JOB}"
pilot="$input_stage/jlir_pilot_three_${PILOT_JOB}"
cp "$baseline/input_snapshot/combined_measurements.csv" "$result/input_snapshot/"
cp "$baseline/machine_model/amd_mi300a.aspen" "$result/machine_model/"
cp -a "$pilot/models/jlir_llm/." "$result/models/jlir_llm/"
mkdir -p "$result/generation/${PILOT_JOB}_pilot"
cp -a "$pilot/generation/session/logs" "$pilot/generation/session/timings" \
    "$result/generation/${PILOT_JOB}_pilot/"

printf 'job_id\tgroup\tmodels\n' > "$result/input_snapshot/model_jobs.tsv"
for id in "${model_jobs[@]}"; do
    archives=("$PBSWRAP_DATA/runs/${id}.pbs/work/summary/"jlir_remaining_models_*_${id}.tar.gz)
    [[ "${#archives[@]}" -eq 1 && -s "${archives[0]}" ]] || {
        echo "expected one model archive for $id: ${archives[*]}" >&2
        exit 1
    }
    directory="$(basename "${archives[0]}" .tar.gz)"
    tar -xzf "${archives[0]}" -C "$input_stage"
    source="$input_stage/$directory"
    group="${directory%_${id}}"
    group="${group#jlir_remaining_models_}"
    count="$(find "$source/models/jlir_llm" -maxdepth 1 -type f -name '*.aspen' | wc -l)"
    printf '%s\t%s\t%s\n' "$id" "$group" "$count" \
        >> "$result/input_snapshot/model_jobs.tsv"
    cp -a "$source/models/jlir_llm/." "$result/models/jlir_llm/"
    mkdir -p "$result/generation/${id}_${group}"
    cp -a "$source/generation/session/logs" \
          "$source/generation/session/timings" \
          "$result/generation/${id}_${group}/"
    mkdir -p "$result/input_snapshot/model_jobs/${id}_${group}"
    cp -a "$source/input_snapshot/." \
          "$result/input_snapshot/model_jobs/${id}_${group}/"
done

model_count="$(find "$result/models/jlir_llm" -maxdepth 1 -type f -name '*.aspen' | wc -l)"
[[ "$model_count" -eq 31 ]] || {
    echo "combined model count mismatch: $model_count/31" >&2
    find "$result/models/jlir_llm" -maxdepth 1 -type f -name '*.aspen' -print
    exit 1
}

find "$result/models/jlir_llm" -maxdepth 1 -type f -name '*.aspen' -exec \
    "$python_dist/bin/python3.13" "$repo_root/julia_amd/sanitize_aspen_model.py" \
    --audit "$result/input_snapshot/model_sanitization.jsonl" {} +

for item in aspen src llm_assistants examples cache paper; do
    cp -a "$genaspen_source/$item" "$genaspen_work/"
done
cp "$genaspen_source/config.py" "$genaspen_source/pyproject.toml" \
    "$genaspen_source/uv.lock" "$genaspen_work/"
cp "$genaspen_source/kernels/kernel_pairs.yaml" \
    "$genaspen_source/kernels/run_kernel_size_energy_jlir.py" \
    "$genaspen_work/kernels/"
mkdir -p "$genaspen_work/.venv/bin"
ln -s "$python_dist/bin/python3.13" "$genaspen_work/.venv/bin/python"
ln -s python "$genaspen_work/.venv/bin/python3"
ln -s python "$genaspen_work/.venv/bin/python3.13"
ln -s "$genaspen_source/.venv/lib" "$genaspen_work/.venv/lib"
cp "$genaspen_source/.venv/pyvenv.cfg" "$genaspen_work/.venv/pyvenv.cfg"
sed -i "s#^home =.*#home = $python_dist/bin#" "$genaspen_work/.venv/pyvenv.cfg"
python_bin="$genaspen_work/.venv/bin/python"

cp -a "$result/models/jlir_llm" "$genaspen_work/jlir_aspen"
sed -i "s#/home/k43012/20260630_genaspen/0_julia/jlir_aspen#$genaspen_work/jlir_aspen#g" \
    "$genaspen_work/kernels/run_kernel_size_energy_jlir.py"
cp "$result/machine_model/amd_mi300a.aspen" \
   "$genaspen_work/aspen/models/machine/sockets/amd_mi300a.aspen"
patch -p1 -d "$genaspen_work" < "$repo_root/type1_5/runtime_type3_multiplier.patch"
"$python_bin" "$repo_root/type6_7/patch_prediction_sources.py" "$genaspen_work"
make -C "$genaspen_work/aspen/tools/prediction" \
    TOPDIR="$genaspen_work/aspen" -B \
    gpu_runtime_prediction gpu_power_prediction \
    > "$result/logs/build_prediction_tools.log" 2>&1

"$python_bin" - "$repo_root" "$genaspen_work/jlir_aspen" <<'PY'
import importlib.util, pathlib, sys
repo, models = map(pathlib.Path, sys.argv[1:])
spec = importlib.util.spec_from_file_location(
    "phase2", repo / "julia_amd/calibrate_and_evaluate_phase2.py")
phase = importlib.util.module_from_spec(spec); spec.loader.exec_module(phase)
t67 = phase.load_module("jlir_full_t67", repo / "type6_7/calibrate_type6_7.py")
for kernel in ("axpy", "copy", "dot", "softmax", "gelu", "relu"):
    path = phase.resolve_model(models, kernel)
    path.write_text(
        phase.force_runtime_model_type(path.read_text(encoding="utf-8"), 0),
        encoding="utf-8",
    )
for kernel in (*t67.SPARSE, *(f"lulesh_{name}" for name in t67.LULESH)):
    path = phase.resolve_model(models, kernel)
    internal = kernel.removeprefix("lulesh_")
    path.write_text(
        t67.tag_model(path.read_text(encoding="utf-8"), internal),
        encoding="utf-8",
    )
PY
cp -a "$genaspen_work/jlir_aspen/." "$result/models/jlir_llm/"

export PATH="$(dirname "$uv_bin"):$PATH"
export PYTHONPATH="$genaspen_work:$genaspen_work/src"
export PYTHONDONTWRITEBYTECODE=1 UV_PYTHON_DOWNLOADS=never
"$python_bin" "$repo_root/julia_amd/run_and_evaluate_jlir_full.py" \
    --genaspen "$genaspen_work" --uv "$uv_bin" \
    --measurement "$result/input_snapshot/combined_measurements.csv" \
    --output "$result" 2>&1 | tee "$result/logs/prediction_and_evaluation.log"

"$python_bin" "$repo_root/julia_amd/summarize_ollama_generation.py" \
    --generation-root "$result/generation" --output-root "$result"
for required in "$result/evaluation/mape_summary_main.csv" \
                "$result/evaluation/mape_summary_lulesh_components.csv" \
                "$result/evaluation/per_size.csv" \
                "$result/timings/prediction_time_by_kernel.csv" \
                "$result/generation_token_time_by_kernel.csv" \
                "$result/generation_token_time_summary.json"; do
    [[ -s "$required" ]] || { echo "missing output: $required" >&2; exit 1; }
done
cat "$result/evaluation/mape_summary_main.csv"
cat "$result/evaluation/mape_summary_lulesh_components.csv"
cat "$result/generation_token_time_summary.json"
find "$result" -type f ! -name SHA256SUMS.txt -exec sha256sum {} + \
    > "$result/SHA256SUMS.txt"
status=SUCCESS
echo JLIR_FULL_FINAL_SUCCESS
