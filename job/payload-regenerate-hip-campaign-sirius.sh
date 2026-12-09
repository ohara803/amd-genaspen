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
if [[ ! "$job_number" =~ ^[0-9]+$ ]]; then
    echo "ERROR: invalid PBS_JOBID: $PBS_JOBID" >&2
    exit 1
fi

result="$PBSWRAP_WORK/hip_model_regeneration_${job_number}"
summary="$PBSWRAP_WORK/summary"
genaspen_work="$PBSWRAP_WORK/genaspen_work"
mkdir -p "$result"/{input_snapshot/reference_models,input_snapshot/generation_inputs,logs/generation,timings} "$summary"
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
        mkdir -p "$result/generation"
        cp -a "$genaspen_work/result_agentic_workflow/generation_debug" "$result/generation/"
    fi
    cp "$run_log" "$result/logs/job_${job_number}.log" 2>/dev/null
    printf '%s\n' "$status" > "$result/JOB_STATUS.txt"
    tar -C "$PBSWRAP_WORK" -czf "$summary/hip_model_regeneration_${job_number}.tar.gz" \
        "$(basename "$result")"
    cp "$result/JOB_STATUS.txt" "$summary/"
    for file in EXECUTION_LOG.md model_validation.csv summary.json; do
        [[ -f "$result/$file" ]] && cp "$result/$file" "$summary/"
    done
}
trap cleanup EXIT

for required in "$genaspen_source" "$genaspen_source/.venv/lib" \
                "$ollama_source/bin/ollama" "$ollama_models" "$uv_bin" \
                "$python_dist/bin/python3.13" "$type67_reference"; do
    if [[ ! -e "$required" ]]; then
        echo "ERROR: required PBSWRAP input missing: $required" >&2
        exit 1
    fi
done

echo "=== Clone authoritative repository ==="
git clone --depth 1 --branch main --single-branch "$REPO_URL" repo
repo_root="$PBSWRAP_WORK/repo"
repo_commit="$(git -C "$repo_root" rev-parse HEAD)"
printf '%s\n' "$repo_commit" | tee "$result/input_snapshot/repo_commit.txt"

regular=(gemv syr trmv gemm symm trmm stencil_1d stencil_2d stencil_3d laplace)
sparse=(spmv spmm)
lulesh=(
    fill_sig integrateStress acc_final_force hgc fb collect_final_force
    accelerationForNode applyAccelerationBoundaryConditionsForNodes
    calcVelocityForNodes calcPositionForNodes calcKinematicsForElems
    calcStrainRates calcMonotonicQGradientsForElems calcMonotonicQForElems
    applyMaterialPropertiesForElems
)
kernels=("${regular[@]}" "${sparse[@]}")
for component in "${lulesh[@]}"; do kernels+=("lulesh_${component}"); done
printf '%s\n' "${kernels[@]}" > "$result/input_snapshot/kernels.txt"

echo "=== Snapshot exact HIP inputs and cached CUDA-derived models ==="
for kernel in "${regular[@]}"; do
    source="$repo_root/hip_kernels_only/${kernel}_kernel.hip"
    reference="$genaspen_source/kernels/$kernel/app.aspen"
    test -f "$source"
    test -f "$reference"
    cp "$source" "$result/input_snapshot/generation_inputs/${kernel}.hip"
    cp "$reference" "$result/input_snapshot/reference_models/${kernel}.aspen"
done
for kernel in "${sparse[@]}"; do
    source="$repo_root/hip_kernels_only/${kernel}_kernel.hip"
    reference="$type67_reference/$kernel/app.aspen"
    test -f "$source"
    test -f "$reference"
    cp "$source" "$result/input_snapshot/generation_inputs/${kernel}.hip"
    cp "$reference" "$result/input_snapshot/reference_models/${kernel}.aspen"
done
for component in "${lulesh[@]}"; do
    source="$repo_root/hip_kernels_only/lulesh/${component}.hip"
    reference="$type67_reference/lulesh/${component}.aspen"
    test -f "$source"
    test -f "$reference"
    expanded="$result/input_snapshot/generation_inputs/lulesh_${component}.hip"
    cp "$repo_root/hip_kernels_only/lulesh/lulesh_types.hip" "$expanded"
    sed '/^#include "lulesh_types.hip"$/d' "$source" >> "$expanded"
    cp "$reference" "$result/input_snapshot/reference_models/lulesh_${component}.aspen"
done
hipcc --version > "$result/input_snapshot/hipcc_version.txt" 2>&1
uname -a > "$result/input_snapshot/uname.txt"

echo "=== Create isolated GenASPEN working copy ==="
mkdir -p "$genaspen_work"
for item in aspen src llm_assistants examples cache paper; do
    cp -a "$genaspen_source/$item" "$genaspen_work/"
done
cp "$genaspen_source/config.py" "$genaspen_source/pyproject.toml" \
   "$genaspen_source/uv.lock" "$genaspen_work/"
mkdir -p "$genaspen_work/.venv/bin" "$genaspen_work/result_agentic_workflow/generation_debug"
ln -s "$python_dist/bin/python3.13" "$genaspen_work/.venv/bin/python"
ln -s python "$genaspen_work/.venv/bin/python3"
ln -s python "$genaspen_work/.venv/bin/python3.13"
ln -s "$genaspen_source/.venv/lib" "$genaspen_work/.venv/lib"
cp "$genaspen_source/.venv/pyvenv.cfg" "$genaspen_work/.venv/pyvenv.cfg"
sed -i "s#^home =.*#home = $python_dist/bin#" "$genaspen_work/.venv/pyvenv.cfg"
python_bin="$genaspen_work/.venv/bin/python"

"$python_bin" - "$result/input_snapshot/generation_inputs" \
    "$genaspen_work/examples/hip_campaign.json" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
output = pathlib.Path(sys.argv[2])
sizes = {
    "gemv": 14336, "syr": 14336, "trmv": 14336,
    "gemm": 3072, "symm": 3072, "trmm": 3072,
    "stencil_1d": 1518500250, "stencil_2d": 24576,
    "stencil_3d": 700, "laplace": 24576,
    "spmv": 16000000, "spmm": 16000000,
}
config = {}
for path in sorted(root.glob("*.hip")):
    key = path.stem
    n = 192 if key.startswith("lulesh_") else sizes[key]
    config[key] = {
        "kernel_file": str(path), "device": "amd_mi300a",
        "metrics": ["flops", "loads", "stores"], "n": n,
    }
output.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
PY
cp "$genaspen_work/examples/hip_campaign.json" "$result/input_snapshot/"

"$python_bin" "$repo_root/type0/instrument_genaspen.py" \
    "$genaspen_work/src/agenticGenASPEN/agenticGenASPEN_cot.py"
cp "$genaspen_work/src/agenticGenASPEN/agenticGenASPEN_cot.py" \
    "$result/input_snapshot/agenticGenASPEN_cot.instrumented.py"

export PATH="$stage_root/bin:$ollama_source/bin:$PATH"
export PYTHONPATH="$genaspen_work:$genaspen_work/src"
export PYTHONDONTWRITEBYTECODE=1 UV_PYTHON_DOWNLOADS=never
export OLLAMA_MODELS="$ollama_models" OLLAMA_HOST=127.0.0.1:11435
export OLLAMA_IGPU_ENABLE=1 OLLAMA_CONTEXT_LENGTH=4096 OLLAMA_KEEP_ALIVE=-1
export OLLAMA_NUM_PARALLEL=3 OLLAMA_MAX_LOADED_MODELS=1
export NO_PROXY=localhost,127.0.0.1,::1 no_proxy=localhost,127.0.0.1,::1
unset LLAMA_ARG_LOAD_MODE || true

echo "=== Start Ollama ==="
ollama serve > "$result/logs/ollama.log" 2>&1 &
ollama_pid=$!
ready=0
for _ in $(seq 1 90); do
    if curl --noproxy '*' -fsS http://127.0.0.1:11435/api/version \
        > "$result/input_snapshot/ollama_version.json" 2>/dev/null; then
        ready=1
        break
    fi
    kill -0 "$ollama_pid" 2>/dev/null || exit 1
    sleep 2
done
[[ "$ready" == 1 ]] || { echo "ERROR: Ollama startup timeout" >&2; exit 1; }

run_worker() {
    local worker="$1"
    shift
    for kernel in "$@"; do
        echo "[GENERATE worker=$worker] $kernel"
        if ! "$python_bin" "$repo_root/type0/run_logged_command.py" \
            --stage "genaspen_${kernel}" \
            --timing-jsonl "$result/timings/worker_${worker}.jsonl" \
            --stdout "$result/logs/generation/${kernel}.stdout.txt" \
            --stderr "$result/logs/generation/${kernel}.stderr.txt" \
            --cwd "$genaspen_work" -- \
            "$uv_bin" run --no-sync src/agenticGenASPEN/agenticGenASPEN_cot.py \
            --ollama --kernel "$kernel" --config examples/hip_campaign.json; then
            echo "$kernel" >> "$result/logs/generation/worker_${worker}_failures.txt"
        fi
    done
}

worker0=(); worker1=(); worker2=()
for index in "${!kernels[@]}"; do
    case $((index % 3)) in
        0) worker0+=("${kernels[$index]}") ;;
        1) worker1+=("${kernels[$index]}") ;;
        2) worker2+=("${kernels[$index]}") ;;
    esac
done

echo "=== Generate 27 HIP application models with three workers ==="
run_worker 0 "${worker0[@]}" & pid0=$!
run_worker 1 "${worker1[@]}" & pid1=$!
run_worker 2 "${worker2[@]}" & pid2=$!
set +e
wait "$pid0"; status0=$?
wait "$pid1"; status1=$?
wait "$pid2"; status2=$?
set -e
cat "$result/timings/worker_"*.jsonl > "$result/timings/generation_commands.jsonl"
kill "$ollama_pid" 2>/dev/null || true
wait "$ollama_pid" 2>/dev/null || true
ollama_pid=""

echo "=== Parse generated Aspen and compare cached models ==="
set +e
"$python_bin" "$repo_root/type6_7/analyze_hip_regeneration.py" \
    --config "$genaspen_work/examples/hip_campaign.json" \
    --debug-root "$genaspen_work/result_agentic_workflow/generation_debug" \
    --reference-dir "$result/input_snapshot/reference_models" \
    --genaspen-root "$genaspen_work" \
    --output-dir "$result" \
    --repo-commit "$repo_commit"
analysis_status=$?
set -e

find "$result/input_snapshot" -type f -exec sha256sum {} + \
    > "$result/input_snapshot/SHA256SUMS"
find "$result" -type f -exec sha256sum {} + > "$result/SHA256SUMS.txt"
if [[ "$status0" == 0 && "$status1" == 0 && "$status2" == 0 && "$analysis_status" == 0 ]]; then
    status=SUCCESS
    echo "HIP_MODEL_REGENERATION_SUCCESS kernels=27"
else
    status=PARTIAL
    echo "HIP_MODEL_REGENERATION_PARTIAL workers=$status0,$status1,$status2 analysis=$analysis_status" >&2
    exit 1
fi
