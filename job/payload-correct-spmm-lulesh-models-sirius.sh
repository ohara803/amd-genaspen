#!/bin/bash
set -euo pipefail

#PBSWRAP MODULE rocm/7.2.0

REPO_URL="https://github.com/ohara803/amd-genaspen.git"
STAGE_NAME="pbswrap_stage_type0_20261125"
TYPE67_REFERENCE_NAME="type6_7_app_models_20261209"
MEASUREMENT_JOB=53512

cd "$PBSWRAP_WORK"
stage_root="$PBSWRAP_SRC/$STAGE_NAME"
genaspen_source="$stage_root/genaspen"
ollama_source="$stage_root/ollama-v0321"
ollama_models="$stage_root/ollama-models"
uv_bin="$stage_root/bin/uv"
python_dist="$stage_root/python"
type67_reference="$PBSWRAP_DATA/$TYPE67_REFERENCE_NAME/kernels"
measurement_archive="$PBSWRAP_DATA/runs/${MEASUREMENT_JOB}.pbs/work/summary/type6_7_calibration_${MEASUREMENT_JOB}.tar.gz"

job_number="${PBS_JOBID%%.*}"
result="$PBSWRAP_WORK/spmm_lulesh_corrected_${job_number}"
summary="$PBSWRAP_WORK/summary"
genaspen_work="$PBSWRAP_WORK/genaspen_work"
mkdir -p "$result"/{input_snapshot/reference_models,input_snapshot/generation_inputs,input_snapshot/prompts,logs/generation,timings,generation} "$summary"
run_log="$summary/run_${job_number}.log"
exec > >(tee "$run_log") 2>&1

status=FAILED
ollama_pid=""
cleanup() {
    set +e
    if [[ -n "$ollama_pid" ]]; then
        kill "$ollama_pid" 2>/dev/null
        wait "$ollama_pid" 2>/dev/null
    fi
    if [[ -d "$genaspen_work/result_agentic_workflow/generation_debug" ]]; then
        cp -a "$genaspen_work/result_agentic_workflow/generation_debug" "$result/generation/"
    fi
    cp "$run_log" "$result/logs/job_${job_number}.log" 2>/dev/null
    printf '%s\n' "$status" > "$result/JOB_STATUS.txt"
    tar -C "$PBSWRAP_WORK" -czf "$summary/spmm_lulesh_corrected_${job_number}.tar.gz" "$(basename "$result")"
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

for required in "$genaspen_source" "$ollama_source/bin/ollama" "$ollama_models" "$uv_bin" "$python_dist/bin/python3.13" "$type67_reference" "$measurement_archive"; do
    [[ -e "$required" ]] || { echo "missing input: $required" >&2; exit 1; }
done

git clone --depth 1 --branch main --single-branch "$REPO_URL" repo
repo_root="$PBSWRAP_WORK/repo"
repo_commit="$(git -C "$repo_root" rev-parse HEAD)"
printf '%s\n' "$repo_commit" > "$result/input_snapshot/repo_commit.txt"

lulesh=(
    fill_sig integrateStress acc_final_force hgc fb collect_final_force
    accelerationForNode applyAccelerationBoundaryConditionsForNodes
    calcVelocityForNodes calcPositionForNodes calcKinematicsForElems
    calcStrainRates calcMonotonicQGradientsForElems calcMonotonicQForElems
    applyMaterialPropertiesForElems
)
kernels=(spmm)
for component in "${lulesh[@]}"; do kernels+=("lulesh_${component}"); done
printf '%s\n' "${kernels[@]}" > "$result/input_snapshot/kernels.txt"

cp "$repo_root/hip_kernels_only/spmm_kernel.hip" "$result/input_snapshot/generation_inputs/spmm.hip"
cp "$type67_reference/spmm/app.aspen" "$result/input_snapshot/reference_models/spmm.aspen"
for component in "${lulesh[@]}"; do
    expanded="$result/input_snapshot/generation_inputs/lulesh_${component}.hip"
    cp "$repo_root/hip_kernels_only/lulesh/lulesh_types.hip" "$expanded"
    sed '/^#include "lulesh_types.hip"$/d' "$repo_root/hip_kernels_only/lulesh/${component}.hip" >> "$expanded"
    cp "$type67_reference/lulesh/${component}.aspen" "$result/input_snapshot/reference_models/lulesh_${component}.aspen"
done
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
cp "$repo_root/type6_7/spmm_lulesh_application_context.json" "$genaspen_work/examples/application_context/spmm_lulesh_corrected.json"

"$python_bin" - "$result/input_snapshot/generation_inputs" "$genaspen_work/examples/inputs_spmm_lulesh_corrected.json" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1]); output = pathlib.Path(sys.argv[2])
config = {}
for path in sorted(root.glob("*.hip")):
    key = path.stem
    config[key] = {
        "kernel_file": str(path), "device": "amd_mi300a",
        "metrics": ["flops", "loads", "stores"],
        "n": 192 if key.startswith("lulesh_") else 16000000,
    }
output.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
PY
cp "$genaspen_work/examples/inputs_spmm_lulesh_corrected.json" "$result/input_snapshot/"

"$python_bin" "$repo_root/type0/instrument_genaspen.py" "$genaspen_work/src/agenticGenASPEN/agenticGenASPEN_cot.py"
cp "$genaspen_work/src/agenticGenASPEN/agenticGenASPEN_cot.py" "$result/input_snapshot/agenticGenASPEN_cot.instrumented.py"

export PATH="$stage_root/bin:$ollama_source/bin:$PATH"
export PYTHONPATH="$genaspen_work:$genaspen_work/src"
export PYTHONDONTWRITEBYTECODE=1 UV_PYTHON_DOWNLOADS=never
export OLLAMA_MODELS="$ollama_models" OLLAMA_HOST=127.0.0.1:11435
export OLLAMA_IGPU_ENABLE=1 OLLAMA_CONTEXT_LENGTH=32768 OLLAMA_KEEP_ALIVE=-1
export OLLAMA_NUM_PARALLEL=3 OLLAMA_MAX_LOADED_MODELS=1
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

run_worker() {
    local worker="$1"; shift
    for kernel in "$@"; do
        "$python_bin" "$repo_root/type0/run_logged_command.py" \
            --stage "genaspen_${kernel}" \
            --timing-jsonl "$result/timings/worker_${worker}.jsonl" \
            --stdout "$result/logs/generation/${kernel}.stdout.txt" \
            --stderr "$result/logs/generation/${kernel}.stderr.txt" \
            --cwd "$genaspen_work" -- \
            "$uv_bin" run --no-sync src/agenticGenASPEN/agenticGenASPEN_cot.py \
            --ollama --kernel "$kernel" --config examples/inputs_spmm_lulesh_corrected.json
    done
}
worker0=(); worker1=(); worker2=()
for index in "${!kernels[@]}"; do
    case $((index % 3)) in 0) worker0+=("${kernels[$index]}");; 1) worker1+=("${kernels[$index]}");; 2) worker2+=("${kernels[$index]}");; esac
done
run_worker 0 "${worker0[@]}" & pid0=$!
run_worker 1 "${worker1[@]}" & pid1=$!
run_worker 2 "${worker2[@]}" & pid2=$!
wait "$pid0"; wait "$pid1"; wait "$pid2"
cat "$result/timings/worker_"*.jsonl > "$result/timings/generation_commands.jsonl"
kill "$ollama_pid" 2>/dev/null || true
wait "$ollama_pid" 2>/dev/null || true
ollama_pid=""

"$python_bin" "$repo_root/type6_7/analyze_hip_regeneration.py" \
    --config "$genaspen_work/examples/inputs_spmm_lulesh_corrected.json" \
    --debug-root "$genaspen_work/result_agentic_workflow/generation_debug" \
    --reference-dir "$result/input_snapshot/reference_models" \
    --genaspen-root "$genaspen_work" --output-dir "$result" --repo-commit "$repo_commit"

measurement_stage="$PBSWRAP_WORK/measurement_stage"
mkdir -p "$measurement_stage"
tar -xzf "$measurement_archive" -C "$measurement_stage"
prior="$measurement_stage/type6_7_calibration_${MEASUREMENT_JOB}"
app_source="$PBSWRAP_WORK/corrected_app_source"
mkdir -p "$app_source/spmv" "$app_source/spmm" "$app_source/lulesh"
cp "$prior/input_snapshot/app_models/spmv.original.aspen" "$app_source/spmv/app.aspen"
cp "$(find "$genaspen_work/result_agentic_workflow/generation_debug/spmm" -name application_model.aspen -type f -print -quit)" "$app_source/spmm/app.aspen"
measured_lulesh=(
    fill_sig integrateStress acc_final_force hgc fb collect_final_force
    accelerationForNode applyAccelerationBoundaryConditionsForNodes
    calcVelocityForNodes calcPositionForNodes calcKinematicsForElems
    calcStrainRates calcMonotonicQGradientsForElems
)
for component in "${measured_lulesh[@]}"; do
    cp "$(find "$genaspen_work/result_agentic_workflow/generation_debug/$component" -name application_model.aspen -type f -print -quit)" "$app_source/lulesh/${component}.aspen"
done

"$python_bin" "$repo_root/type6_7/patch_prediction_sources.py" "$genaspen_work"
make -C "$genaspen_work/aspen/tools/prediction" TOPDIR="$genaspen_work/aspen" -B gpu_runtime_prediction gpu_power_prediction
"$python_bin" "$repo_root/type6_7/calibrate_type6_7.py" \
    --sparse-log "$prior/measurement/sparse_measurements.log" \
    --lulesh-log "$prior/measurement/lulesh_measurements.log" \
    --base-machine "$repo_root/type6_7/base_machine/amd_mi300a_sirius_type1_5_balanced.aspen" \
    --app-source "$app_source" --genaspen-root "$genaspen_work" \
    --output-dir "$result/calibrated" --repo-commit "$repo_commit"

find "$result/input_snapshot" -type f -exec sha256sum {} + > "$result/input_snapshot/SHA256SUMS"
status=SUCCESS
echo "SPMM_LULESH_CORRECTED_SUCCESS kernels=16"
