#!/bin/bash
set -euo pipefail

#PBSWRAP MODULE rocm/7.2.0

REPO_URL="https://github.com/ohara803/amd-genaspen.git"
STAGE_NAME="pbswrap_stage_type0_20261125"
TYPE67_REFERENCE_NAME="type6_7_app_models_20261209"

cd "$PBSWRAP_WORK"
stage_root="$PBSWRAP_SRC/$STAGE_NAME"
genaspen_source="$stage_root/genaspen"
ollama_source="$stage_root/ollama-v0321"
ollama_models="$stage_root/ollama-models"
uv_bin="$stage_root/bin/uv"
python_dist="$stage_root/python"
type67_reference="$PBSWRAP_DATA/$TYPE67_REFERENCE_NAME/kernels"
job_number="${PBS_JOBID%%.*}"
result="$PBSWRAP_WORK/type0_lulesh_regeneration_${job_number}"
summary="$PBSWRAP_WORK/summary"
genaspen_work="$PBSWRAP_WORK/genaspen_work"
mkdir -p "$result"/{input_snapshot/generation_inputs,input_snapshot/reference_models,input_snapshot/prompts,logs/generation,timings} "$summary"
run_log="$summary/run_${job_number}.log"
exec > >(tee "$run_log") 2>&1

status=FAILED
ollama_pid=""
cleanup() {
    set +e
    if [[ -n "$ollama_pid" ]]; then kill "$ollama_pid" 2>/dev/null; wait "$ollama_pid" 2>/dev/null; fi
    if [[ -d "$genaspen_work/result_agentic_workflow/generation_debug" ]]; then
        mkdir -p "$result/generation"
        cp -a "$genaspen_work/result_agentic_workflow/generation_debug" "$result/generation/"
    fi
    cp "$run_log" "$result/logs/job_${job_number}.log" 2>/dev/null
    printf '%s\n' "$status" > "$result/JOB_STATUS.txt"
    tar -C "$PBSWRAP_WORK" -czf "$summary/type0_lulesh_regeneration_${job_number}.tar.gz" "$(basename "$result")"
    cp "$result/JOB_STATUS.txt" "$summary/"
    for file in EXECUTION_LOG.md model_validation.csv summary.json; do
        [[ -f "$result/$file" ]] && cp "$result/$file" "$summary/"
    done
}
trap cleanup EXIT

for required in "$genaspen_source" "$ollama_source/bin/ollama" "$ollama_models" \
                "$uv_bin" "$python_dist/bin/python3.13" "$type67_reference"; do
    [[ -e "$required" ]] || { echo "missing input: $required" >&2; exit 1; }
done

git clone --depth 1 --branch main --single-branch "$REPO_URL" repo
repo_root="$PBSWRAP_WORK/repo"
repo_commit="$(git -C "$repo_root" rev-parse HEAD)"
printf '%s\n' "$repo_commit" | tee "$result/input_snapshot/repo_commit.txt"

type0=(axpy copy dot softmax gelu relu)
lulesh=(
    fill_sig integrateStress acc_final_force hgc fb collect_final_force
    accelerationForNode applyAccelerationBoundaryConditionsForNodes
    calcVelocityForNodes calcPositionForNodes calcKinematicsForElems
    calcStrainRates calcMonotonicQGradientsForElems
)

for kernel in "${type0[@]}"; do
    cp "$repo_root/hip_kernels_only/${kernel}_kernel.hip" \
       "$result/input_snapshot/generation_inputs/${kernel}.hip"
    cp "$repo_root/type0/cached_apps/${kernel}.aspen" \
       "$result/input_snapshot/reference_models/${kernel}.aspen"
done
for component in "${lulesh[@]}"; do
    expanded="$result/input_snapshot/generation_inputs/lulesh_${component}.hip"
    cp "$repo_root/hip_kernels_only/lulesh/lulesh_types.hip" "$expanded"
    sed '/^#include "lulesh_types.hip"$/d' \
        "$repo_root/hip_kernels_only/lulesh/${component}.hip" >> "$expanded"
    cp "$type67_reference/lulesh/${component}.aspen" \
       "$result/input_snapshot/reference_models/lulesh_${component}.aspen"
done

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

"$python_bin" - "$result/input_snapshot/generation_inputs" "$genaspen_work/examples/targets_type0.json" "$genaspen_work/examples/targets_lulesh.json" <<'PY'
import json, pathlib, sys
root=pathlib.Path(sys.argv[1])
type0={}
for name in ('axpy','copy','dot','softmax','gelu','relu'):
    type0[name]={'kernel_file':str(root/f'{name}.hip'),'device':'amd_mi300a','metrics':['flops','loads','stores'],'n':1073741824}
lulesh={}
for path in sorted(root.glob('lulesh_*.hip')):
    lulesh[path.stem]={'kernel_file':str(path),'device':'amd_mi300a','metrics':['flops','loads','stores'],'n':192}
pathlib.Path(sys.argv[2]).write_text(json.dumps(type0,indent=2)+'\n')
pathlib.Path(sys.argv[3]).write_text(json.dumps(lulesh,indent=2)+'\n')
PY
"$python_bin" - "$genaspen_work/examples/targets_type0.json" "$genaspen_work/examples/targets_lulesh.json" "$genaspen_work/examples/targets_all.json" <<'PY'
import json,pathlib,sys
value={}
for name in sys.argv[1:3]: value.update(json.load(open(name)))
pathlib.Path(sys.argv[3]).write_text(json.dumps(value,indent=2)+'\n')
PY
cp "$genaspen_work/examples/targets_"*.json "$result/input_snapshot/"

"$python_bin" "$repo_root/type0/instrument_genaspen.py" "$genaspen_work/src/agenticGenASPEN/agenticGenASPEN_cot.py"
export PATH="$stage_root/bin:$ollama_source/bin:$PATH"
export PYTHONPATH="$genaspen_work:$genaspen_work/src"
export PYTHONDONTWRITEBYTECODE=1 UV_PYTHON_DOWNLOADS=never
export OLLAMA_MODELS="$ollama_models" OLLAMA_HOST=127.0.0.1:11435
export OLLAMA_IGPU_ENABLE=1 OLLAMA_CONTEXT_LENGTH=32768 OLLAMA_KEEP_ALIVE=-1
export OLLAMA_NUM_PARALLEL=3 OLLAMA_MAX_LOADED_MODELS=1
export NO_PROXY=localhost,127.0.0.1,::1 no_proxy=localhost,127.0.0.1,::1
unset LLAMA_ARG_LOAD_MODE || true

ollama serve > "$result/logs/ollama.log" 2>&1 & ollama_pid=$!
ready=0
for _ in $(seq 1 90); do
    if curl --noproxy '*' -fsS http://127.0.0.1:11435/api/version > "$result/input_snapshot/ollama_version.json" 2>/dev/null; then ready=1; break; fi
    kill -0 "$ollama_pid" 2>/dev/null || exit 1
    sleep 2
done
[[ "$ready" == 1 ]] || { echo "Ollama startup timeout" >&2; exit 1; }

run_group() {
    local config="$1" prefix="$2"; shift 2
    local kernels=("$@") workers=3 pids=()
    for worker in 0 1 2; do
        (
          for index in "${!kernels[@]}"; do
            [[ $((index % workers)) == "$worker" ]] || continue
            kernel="${kernels[$index]}"
            "$python_bin" "$repo_root/type0/run_logged_command.py" \
              --stage "genaspen_${kernel}" --timing-jsonl "$result/timings/${prefix}_${worker}.jsonl" \
              --stdout "$result/logs/generation/${kernel}.stdout.txt" \
              --stderr "$result/logs/generation/${kernel}.stderr.txt" \
              --cwd "$genaspen_work" -- "$uv_bin" run --no-sync \
              src/agenticGenASPEN/agenticGenASPEN_cot.py --ollama --kernel "$kernel" --config "$config"
          done
        ) & pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid"; done
}

echo "=== Generate six Type0 models with the unmodified general prompt ==="
run_group examples/targets_type0.json type0 "${type0[@]}"

prompt_dir="$(cd "$genaspen_work" && "$python_bin" -c 'from config import PROMPTS_DIR; print(PROMPTS_DIR)')"
for prompt in json_ir_kernel_rules_lulesh.md aspen_rules_lulesh.md; do
    cp "$prompt_dir/$prompt" "$result/input_snapshot/prompts/${prompt%.md}.original.md"
    printf '\n\n' >> "$prompt_dir/$prompt"
    cat "$repo_root/type6_7/spmm_lulesh_instruction_addendum.md" >> "$prompt_dir/$prompt"
    cp "$prompt_dir/$prompt" "$result/input_snapshot/prompts/${prompt%.md}.used.md"
done
cp "$repo_root/type6_7/spmm_lulesh_application_context.json" "$genaspen_work/examples/application_context/targets_lulesh.json"
lulesh_keys=()
for component in "${lulesh[@]}"; do lulesh_keys+=("lulesh_${component}"); done
echo "=== Generate thirteen LULESH models with the corrected LULESH prompt ==="
run_group examples/targets_lulesh.json lulesh "${lulesh_keys[@]}"

kill "$ollama_pid" 2>/dev/null || true; wait "$ollama_pid" 2>/dev/null || true; ollama_pid=""
cat "$result/timings/"*.jsonl > "$result/timings/generation_commands.jsonl"

"$python_bin" "$repo_root/type6_7/analyze_hip_regeneration.py" \
    --config "$genaspen_work/examples/targets_all.json" \
    --debug-root "$genaspen_work/result_agentic_workflow/generation_debug" \
    --reference-dir "$result/input_snapshot/reference_models" \
    --genaspen-root "$genaspen_work" --output-dir "$result" --repo-commit "$repo_commit"

find "$result/input_snapshot" -type f -exec sha256sum {} + > "$result/input_snapshot/SHA256SUMS"
status=SUCCESS
echo "TYPE0_LULESH_REGENERATION_SUCCESS kernels=19"
