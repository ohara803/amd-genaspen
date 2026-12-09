#!/bin/bash
set -euo pipefail

#PBSWRAP MODULE rocm/7.2.0

REPO_URL="https://github.com/ohara803/amd-genaspen.git"
STAGE_NAME="pbswrap_stage_type0_20261125"
SOURCE_JOB=53647
MEASUREMENT_JOB=53512

cd "$PBSWRAP_WORK"
stage_root="$PBSWRAP_SRC/$STAGE_NAME"
genaspen_source="$stage_root/genaspen"
ollama_source="$stage_root/ollama-v0321"
ollama_models="$stage_root/ollama-models"
uv_bin="$stage_root/bin/uv"
python_dist="$stage_root/python"
source_archive="$PBSWRAP_DATA/runs/${SOURCE_JOB}.pbs/work/summary/spmm_lulesh_corrected_${SOURCE_JOB}.tar.gz"
measurement_archive="$PBSWRAP_DATA/runs/${MEASUREMENT_JOB}.pbs/work/summary/type6_7_calibration_${MEASUREMENT_JOB}.tar.gz"

job_number="${PBS_JOBID%%.*}"
result="$PBSWRAP_WORK/spmm_lulesh_repaired_${job_number}"
summary="$PBSWRAP_WORK/summary"
genaspen_work="$PBSWRAP_WORK/genaspen_work"
mkdir -p "$result"/{input_snapshot/prompts,logs/generation,timings,generation} "$summary"
run_log="$summary/run_${job_number}.log"
exec > >(tee "$run_log") 2>&1

status=FAILED
ollama_pid=""
cleanup() {
    set +e
    if [[ -n "$ollama_pid" ]]; then kill "$ollama_pid" 2>/dev/null; wait "$ollama_pid" 2>/dev/null; fi
    cp "$run_log" "$result/logs/job_${job_number}.log" 2>/dev/null
    printf '%s\n' "$status" > "$result/JOB_STATUS.txt"
    tar -C "$PBSWRAP_WORK" -czf "$summary/spmm_lulesh_repaired_${job_number}.tar.gz" "$(basename "$result")"
    cp "$result/JOB_STATUS.txt" "$summary/"
    for file in EXECUTION_LOG.md model_validation.csv summary.json; do
        [[ -f "$result/$file" ]] && cp "$result/$file" "$summary/"
    done
    if [[ -f "$result/calibrated/evaluation/mape_summary.csv" ]]; then
        cp "$result/calibrated/evaluation/mape_summary.csv" "$summary/"
        cp "$result/calibrated/evaluation/end_to_end_comparison.csv" "$summary/"
    fi
}
trap cleanup EXIT

for required in "$genaspen_source" "$ollama_source/bin/ollama" "$ollama_models" "$uv_bin" "$python_dist/bin/python3.13" "$source_archive" "$measurement_archive"; do
    [[ -e "$required" ]] || { echo "missing input: $required" >&2; exit 1; }
done

git clone --depth 1 --branch main --single-branch "$REPO_URL" repo
repo_root="$PBSWRAP_WORK/repo"
repo_commit="$(git -C "$repo_root" rev-parse HEAD)"
printf '%s\n' "$repo_commit" > "$result/input_snapshot/repo_commit.txt"

source_stage="$PBSWRAP_WORK/source_stage"
measurement_stage="$PBSWRAP_WORK/measurement_stage"
mkdir -p "$source_stage" "$measurement_stage"
tar -xzf "$source_archive" -C "$source_stage"
tar -xzf "$measurement_archive" -C "$measurement_stage"
prior="$source_stage/spmm_lulesh_corrected_${SOURCE_JOB}"
measurements="$measurement_stage/type6_7_calibration_${MEASUREMENT_JOB}"
cp -a "$prior/input_snapshot/generation_inputs" "$result/input_snapshot/"
cp -a "$prior/input_snapshot/reference_models" "$result/input_snapshot/"
cp "$prior/input_snapshot/inputs_spmm_lulesh_corrected.json" "$result/input_snapshot/"
cp "$repo_root/type6_7/spmm_lulesh_instruction_addendum.md" "$result/input_snapshot/"
cp "$repo_root/type6_7/spmm_lulesh_application_context.json" "$result/input_snapshot/"

mkdir -p "$genaspen_work"
for item in aspen src llm_assistants examples cache paper; do cp -a "$genaspen_source/$item" "$genaspen_work/"; done
cp "$genaspen_source/config.py" "$genaspen_source/pyproject.toml" "$genaspen_source/uv.lock" "$genaspen_work/"
mkdir -p "$genaspen_work/.venv/bin" "$genaspen_work/result_agentic_workflow/generation_debug" "$genaspen_work/examples/application_context"
ln -s "$python_dist/bin/python3.13" "$genaspen_work/.venv/bin/python"
ln -s python "$genaspen_work/.venv/bin/python3"
ln -s python "$genaspen_work/.venv/bin/python3.13"
ln -s "$genaspen_source/.venv/lib" "$genaspen_work/.venv/lib"
cp "$genaspen_source/.venv/pyvenv.cfg" "$genaspen_work/.venv/pyvenv.cfg"
sed -i "s#^home =.*#home = $python_dist/bin#" "$genaspen_work/.venv/pyvenv.cfg"
python_bin="$genaspen_work/.venv/bin/python"

prompt_dir="$(cd "$genaspen_work" && "$python_bin" -c 'from config import PROMPTS_DIR; print(PROMPTS_DIR)')"
for prompt in json_ir_kernel_rules_lulesh.md aspen_rules_lulesh.md; do
    cp "$prompt_dir/$prompt" "$result/input_snapshot/prompts/${prompt%.md}.original.md"
    cp "$prompt_dir/$prompt" "$result/input_snapshot/prompts/${prompt%.md}.corrected.md"
    printf '\n\n' >> "$result/input_snapshot/prompts/${prompt%.md}.corrected.md"
    cat "$repo_root/type6_7/spmm_lulesh_instruction_addendum.md" >> "$result/input_snapshot/prompts/${prompt%.md}.corrected.md"
    cp "$result/input_snapshot/prompts/${prompt%.md}.corrected.md" "$prompt_dir/$prompt"
done
cp "$repo_root/type6_7/spmm_lulesh_application_context.json" "$genaspen_work/examples/application_context/spmm_lulesh_repair.json"

"$python_bin" - "$result/input_snapshot/generation_inputs" "$genaspen_work/examples/inputs_spmm_lulesh_repair.json" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1]); output = pathlib.Path(sys.argv[2])
config = {
    "spmm": {"kernel_file": str(root/"spmm.hip"), "device": "amd_mi300a", "metrics": ["flops", "loads", "stores"], "n": 16000000},
    "lulesh_integrateStress": {"kernel_file": str(root/"lulesh_integrateStress.hip"), "device": "amd_mi300a", "metrics": ["flops", "loads", "stores"], "n": 192}
}
output.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
PY
cp "$genaspen_work/examples/inputs_spmm_lulesh_repair.json" "$result/input_snapshot/"

"$python_bin" "$repo_root/type0/instrument_genaspen.py" "$genaspen_work/src/agenticGenASPEN/agenticGenASPEN_cot.py"
export PATH="$stage_root/bin:$ollama_source/bin:$PATH"
export PYTHONPATH="$genaspen_work:$genaspen_work/src"
export PYTHONDONTWRITEBYTECODE=1 UV_PYTHON_DOWNLOADS=never
export OLLAMA_MODELS="$ollama_models" OLLAMA_HOST=127.0.0.1:11435
export OLLAMA_IGPU_ENABLE=1 OLLAMA_CONTEXT_LENGTH=32768 OLLAMA_KEEP_ALIVE=-1
export OLLAMA_NUM_PARALLEL=2 OLLAMA_MAX_LOADED_MODELS=1
export NO_PROXY=localhost,127.0.0.1,::1 no_proxy=localhost,127.0.0.1,::1
unset LLAMA_ARG_LOAD_MODE || true

ollama serve > "$result/logs/ollama.log" 2>&1 &
ollama_pid=$!
ready=0
for _ in $(seq 1 90); do
    if curl --noproxy '*' -fsS http://127.0.0.1:11435/api/version > "$result/input_snapshot/ollama_version.json" 2>/dev/null; then ready=1; break; fi
    kill -0 "$ollama_pid" 2>/dev/null || exit 1
    sleep 2
done
[[ "$ready" == 1 ]] || { echo "Ollama startup timeout" >&2; exit 1; }

run_one() {
    local kernel="$1"
    "$python_bin" "$repo_root/type0/run_logged_command.py" \
        --stage "genaspen_${kernel}" --timing-jsonl "$result/timings/generation_commands.jsonl" \
        --stdout "$result/logs/generation/${kernel}.stdout.txt" --stderr "$result/logs/generation/${kernel}.stderr.txt" \
        --cwd "$genaspen_work" -- "$uv_bin" run --no-sync src/agenticGenASPEN/agenticGenASPEN_cot.py \
        --ollama --kernel "$kernel" --config examples/inputs_spmm_lulesh_repair.json
}
run_one spmm & pid0=$!
run_one lulesh_integrateStress & pid1=$!
wait "$pid0"; wait "$pid1"
kill "$ollama_pid" 2>/dev/null || true
wait "$ollama_pid" 2>/dev/null || true
ollama_pid=""

combined="$result/generation/generation_debug"
mkdir -p "$combined"
all_components=(
    acc_final_force accelerationForNode applyAccelerationBoundaryConditionsForNodes
    applyMaterialPropertiesForElems calcKinematicsForElems calcMonotonicQForElems
    calcMonotonicQGradientsForElems calcPositionForNodes calcStrainRates
    calcVelocityForNodes collect_final_force fb fill_sig hgc
)
for component in "${all_components[@]}"; do cp -a "$prior/generation/generation_debug/$component" "$combined/"; done
cp -a "$genaspen_work/result_agentic_workflow/generation_debug/spmm" "$combined/"
cp -a "$genaspen_work/result_agentic_workflow/generation_debug/integrateStress" "$combined/"

if ! "$python_bin" "$repo_root/type6_7/analyze_hip_regeneration.py" \
    --config "$prior/input_snapshot/inputs_spmm_lulesh_corrected.json" \
    --debug-root "$combined" --reference-dir "$result/input_snapshot/reference_models" \
    --genaspen-root "$genaspen_work" --output-dir "$result" --repo-commit "$repo_commit"; then
    echo "static model validation failed" >&2
    exit 1
fi

app_source="$PBSWRAP_WORK/repaired_app_source"
mkdir -p "$app_source/spmv" "$app_source/spmm" "$app_source/lulesh"
cp "$measurements/input_snapshot/app_models/spmv.original.aspen" "$app_source/spmv/app.aspen"
cp "$(find "$combined/spmm" -name application_model.aspen -type f -print -quit)" "$app_source/spmm/app.aspen"
measured_lulesh=(
    fill_sig integrateStress acc_final_force hgc fb collect_final_force
    accelerationForNode applyAccelerationBoundaryConditionsForNodes
    calcVelocityForNodes calcPositionForNodes calcKinematicsForElems
    calcStrainRates calcMonotonicQGradientsForElems
)
for component in "${measured_lulesh[@]}"; do
    cp "$(find "$combined/$component" -name application_model.aspen -type f -print -quit)" "$app_source/lulesh/${component}.aspen"
done

"$python_bin" "$repo_root/type6_7/patch_prediction_sources.py" "$genaspen_work"
make -C "$genaspen_work/aspen/tools/prediction" TOPDIR="$genaspen_work/aspen" -B gpu_runtime_prediction gpu_power_prediction
if ! "$python_bin" "$repo_root/type6_7/calibrate_type6_7.py" \
    --sparse-log "$measurements/measurement/sparse_measurements.log" \
    --lulesh-log "$measurements/measurement/lulesh_measurements.log" \
    --base-machine "$repo_root/type6_7/base_machine/amd_mi300a_sirius_type1_5_balanced.aspen" \
    --app-source "$app_source" --genaspen-root "$genaspen_work" \
    --output-dir "$result/calibrated" --repo-commit "$repo_commit"; then
    echo "calibration or held-out prediction failed" >&2
    exit 1
fi

find "$result/input_snapshot" -type f -exec sha256sum {} + > "$result/input_snapshot/SHA256SUMS"
status=SUCCESS
echo "SPMM_LULESH_REPAIRED_SUCCESS models=16 regenerated=2"
