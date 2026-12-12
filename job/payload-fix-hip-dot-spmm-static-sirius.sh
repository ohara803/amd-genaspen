#!/bin/bash
set -euo pipefail

#PBSWRAP MODULE rocm/7.2.0

REPO_URL="https://github.com/ohara803/amd-genaspen.git"
STAGE_NAME="pbswrap_stage_type0_20261125"

cd "$PBSWRAP_WORK"
stage_root="$PBSWRAP_SRC/$STAGE_NAME"
genaspen_source="$stage_root/genaspen"
ollama_source="$stage_root/ollama-v0321"
ollama_models="$stage_root/ollama-models"
uv_bin="$stage_root/bin/uv"
python_dist="$stage_root/python"
job_number="${PBS_JOBID%%.*}"
result="$PBSWRAP_WORK/hip_dot_spmm_static_fix_${job_number}"
summary="$PBSWRAP_WORK/summary"
genaspen_work="$PBSWRAP_WORK/genaspen_work"
session="$result/generation/session"
mkdir -p "$result"/{input_snapshot,models,evaluation} \
    "$session"/{logs,timings} "$summary"
exec > >(tee "$summary/run.log") 2>&1

status=FAILED
ollama_pid=""
cleanup() {
    set +e
    [[ -n "$ollama_pid" ]] && kill "$ollama_pid" 2>/dev/null
    [[ -n "$ollama_pid" ]] && wait "$ollama_pid" 2>/dev/null
    printf '%s\n' "$status" > "$summary/JOB_STATUS.txt"
    cp "$summary/run.log" "$session/logs/job.log" 2>/dev/null
    tar -C "$PBSWRAP_WORK" -czf \
        "$summary/hip_dot_spmm_static_fix_${job_number}.tar.gz" \
        "$(basename "$result")"
}
trap cleanup EXIT

for required in "$genaspen_source" "$ollama_source/bin/ollama" \
    "$ollama_models" "$uv_bin" "$python_dist/bin/python3.13"; do
    [[ -e "$required" ]] || { echo "missing input: $required" >&2; exit 1; }
done

git clone --depth 1 --branch main --single-branch "$REPO_URL" repo
repo_root="$PBSWRAP_WORK/repo"
repo_commit="$(git -C "$repo_root" rev-parse HEAD)"
printf '%s\n' "$repo_commit" | tee "$result/input_snapshot/repo_commit.txt"
cp "$repo_root/hip_kernels_only/dot_kernel.hip" \
    "$result/input_snapshot/dot_kernel.hip"
cp "$repo_root/hip_kernels_only/spmm_kernel.hip" \
    "$result/input_snapshot/spmm_kernel.hip"
cp "$repo_root/type6_7/spmm_lulesh_application_context.json" \
    "$result/input_snapshot/spmm_application_context.json"
cp "$repo_root/type6_7/spmm_lulesh_instruction_addendum.md" \
    "$result/input_snapshot/spmm_instruction_addendum.md"

mkdir -p "$genaspen_work"
for item in aspen src llm_assistants examples cache paper; do
    cp -a "$genaspen_source/$item" "$genaspen_work/"
done
cp "$genaspen_source/config.py" "$genaspen_source/pyproject.toml" \
    "$genaspen_source/uv.lock" "$genaspen_work/"
mkdir -p "$genaspen_work/.venv/bin" \
    "$genaspen_work/result_agentic_workflow/generation_debug" \
    "$genaspen_work/examples/application_context"
ln -s "$python_dist/bin/python3.13" "$genaspen_work/.venv/bin/python"
ln -s python "$genaspen_work/.venv/bin/python3"
ln -s python "$genaspen_work/.venv/bin/python3.13"
ln -s "$genaspen_source/.venv/lib" "$genaspen_work/.venv/lib"
cp "$genaspen_source/.venv/pyvenv.cfg" "$genaspen_work/.venv/pyvenv.cfg"
sed -i "s#^home =.*#home = $python_dist/bin#" \
    "$genaspen_work/.venv/pyvenv.cfg"
python_bin="$genaspen_work/.venv/bin/python"

"$python_bin" - "$result/input_snapshot" "$genaspen_work/examples" <<'PY'
import json, pathlib, sys
source, output = map(pathlib.Path, sys.argv[1:3])
configs = {
    "inputs_dot_corrected.json": {
        "dot": {
            "kernel_file": str(source / "dot_kernel.hip"),
            "device": "amd_mi300a",
            "metrics": ["flops", "loads", "stores"],
            "n": 1073741824,
        }
    },
    "inputs_spmm_corrected.json": {
        "spmm": {
            "kernel_file": str(source / "spmm_kernel.hip"),
            "device": "amd_mi300a",
            "metrics": ["flops", "loads", "stores"],
            "n": 16000000,
        }
    },
}
for name, value in configs.items():
    (output / name).write_text(json.dumps(value, indent=2) + "\n")
PY
cp "$genaspen_work/examples/inputs_"*"_corrected.json" \
    "$result/input_snapshot/"

"$python_bin" "$repo_root/type0/instrument_genaspen.py" \
    "$genaspen_work/src/agenticGenASPEN/agenticGenASPEN_cot.py"

export PATH="$stage_root/bin:$ollama_source/bin:$PATH"
export PYTHONPATH="$genaspen_work:$genaspen_work/src"
export PYTHONDONTWRITEBYTECODE=1 UV_PYTHON_DOWNLOADS=never
export OLLAMA_MODELS="$ollama_models" OLLAMA_HOST=127.0.0.1:11435
export OLLAMA_IGPU_ENABLE=1 OLLAMA_CONTEXT_LENGTH=32768 OLLAMA_KEEP_ALIVE=-1
export OLLAMA_LOAD_TIMEOUT=15m OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1
export NO_PROXY=localhost,127.0.0.1,::1 no_proxy=localhost,127.0.0.1,::1
unset LLAMA_ARG_LOAD_MODE || true

ollama serve > "$session/logs/ollama.log" 2>&1 & ollama_pid=$!
ready=0
for _ in $(seq 1 90); do
    if curl --noproxy '*' -fsS http://127.0.0.1:11435/api/version \
        > "$result/input_snapshot/ollama_version.json" 2>/dev/null; then
        ready=1; break
    fi
    kill -0 "$ollama_pid" 2>/dev/null || exit 1
    sleep 2
done
[[ "$ready" == 1 ]] || { echo "Ollama startup timeout" >&2; exit 1; }

run_generation() {
    local kernel="$1" config="$2"
    "$python_bin" "$repo_root/type0/run_logged_command.py" \
        --stage "generate_${kernel}" \
        --timing-jsonl "$session/timings/commands.jsonl" \
        --stdout "$session/logs/generate_${kernel}.stdout.txt" \
        --stderr "$session/logs/generate_${kernel}.stderr.txt" \
        --cwd "$genaspen_work" -- \
        "$uv_bin" run --no-sync \
        src/agenticGenASPEN/agenticGenASPEN_cot.py \
        --ollama --kernel "$kernel" --config "$config"
}

# dot uses the standard general prompt.  The source now preserves the original
# CUDA multiply-plus-add expression, so no kernel-specific prompt is needed.
run_generation dot examples/inputs_dot_corrected.json

# SpMM needs only source metadata that the HIP/JLIR text does not encode:
# nnz meaning, the fixed dense width, integer index width, and atomic RMW.
prompt_dir="$(cd "$genaspen_work" && \
    "$python_bin" -c 'from config import PROMPTS_DIR; print(PROMPTS_DIR)')"
for prompt in json_ir_kernel_rules_lulesh.md aspen_rules_lulesh.md; do
    cp "$prompt_dir/$prompt" "$result/input_snapshot/${prompt%.md}.original.md"
    printf '\n\n' >> "$prompt_dir/$prompt"
    cat "$repo_root/type6_7/spmm_lulesh_instruction_addendum.md" >> "$prompt_dir/$prompt"
    cp "$prompt_dir/$prompt" "$result/input_snapshot/${prompt%.md}.used.md"
done
cp "$repo_root/type6_7/spmm_lulesh_application_context.json" \
    "$genaspen_work/examples/application_context/spmm_corrected.json"
run_generation spmm examples/inputs_spmm_corrected.json

kill "$ollama_pid" 2>/dev/null || true
wait "$ollama_pid" 2>/dev/null || true
ollama_pid=""

for kernel in dot spmm; do
    generated="$(find \
        "$genaspen_work/result_agentic_workflow/generation_debug/$kernel" \
        -name application_model.aspen -type f -print -quit)"
    [[ -n "$generated" ]] || { echo "missing generated $kernel model" >&2; exit 1; }
    cp "$generated" "$result/models/$kernel.aspen"
done

if ! "$python_bin" "$repo_root/type6_7/verify_hip_dot_spmm_static.py" \
    --genaspen-root "$genaspen_work" --model-dir "$result/models" \
    --output "$result/evaluation/static_per_model.csv"; then
    echo "HIP dot/SpMM static verification failed" >&2
    exit 1
fi
[[ -s "$result/evaluation/static_per_model.csv" ]] || {
    echo "missing HIP dot/SpMM static verification CSV" >&2
    exit 1
}
cat "$result/evaluation/static_per_model.csv"

find "$result" -type f -exec sha256sum {} + > "$result/SHA256SUMS.txt"
status=SUCCESS
echo "HIP_DOT_SPMM_STATIC_FIX_SUCCESS models=2"
