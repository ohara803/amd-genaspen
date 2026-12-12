#!/bin/bash
set -euo pipefail

#PBSWRAP MODULE rocm/7.2.0

REPO_URL="https://github.com/ohara803/amd-genaspen.git"
STAGE_NAME="pbswrap_stage_type0_20261125"
JULIA_STAGE_NAME="julia_stage_20261209"
: "${MODEL_GROUP:?set MODEL_GROUP}"

cd "$PBSWRAP_WORK"
stage_root="$PBSWRAP_SRC/$STAGE_NAME"
genaspen_source="$stage_root/genaspen"
ollama_source="$stage_root/ollama-v0321"
ollama_models="$stage_root/ollama-models"
uv_bin="$stage_root/bin/uv"
python_dist="$stage_root/python"
original_root="$PBSWRAP_DATA/$JULIA_STAGE_NAME/gh1_original"
job_number="${PBS_JOBID%%.*}"
ollama_port="$((14000 + job_number % 1000))"
result="$PBSWRAP_WORK/jlir_remaining_models_${MODEL_GROUP}_${job_number}"
genaspen_work="$PBSWRAP_WORK/genaspen_work"
summary="$PBSWRAP_WORK/summary"
session="$result/generation/session"
mkdir -p "$result"/{input_snapshot,models/jlir_llm,generation_debug} \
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
        "$summary/jlir_remaining_models_${MODEL_GROUP}_${job_number}.tar.gz" \
        "$(basename "$result")"
}
trap cleanup EXIT

case "$MODEL_GROUP" in
regular) kernels=(copy dot softmax gelu relu); lulesh=0 ;;
blas) kernels=(syr trmv symm trmm); lulesh=0 ;;
stencil) kernels=(stencil_1d stencil_2d stencil_3d laplace); lulesh=0 ;;
sparse) kernels=(spmv spmm); lulesh=0 ;;
lulesh1) kernels=(fill_sig integrateStress acc_final_force hgc fb); lulesh=1 ;;
lulesh2) kernels=(collect_final_force accelerationForNode applyAccelerationBoundaryConditionsForNodes calcVelocityForNodes); lulesh=1 ;;
lulesh3) kernels=(calcPositionForNodes calcKinematicsForElems calcStrainRates calcMonotonicQGradientsForElems); lulesh=1 ;;
*) echo "unknown MODEL_GROUP=$MODEL_GROUP" >&2; exit 2 ;;
esac
printf '%s\n' "${kernels[@]}" > "$result/input_snapshot/kernels.txt"
printf '%s\n' "$lulesh" > "$result/input_snapshot/lulesh_group.txt"

for required in "$genaspen_source" "$ollama_source/bin/ollama" \
    "$ollama_models" "$uv_bin" "$python_dist/bin/python3.13" \
    "$original_root/JLIR" "$original_root/julia_kernel_only"; do
    [[ -e "$required" ]] || { echo "missing input: $required" >&2; exit 1; }
done

git clone --depth 1 --branch main --single-branch "$REPO_URL" repo
repo_root="$PBSWRAP_WORK/repo"
git -C "$repo_root" rev-parse HEAD | tee "$result/input_snapshot/repo_commit.txt"

mkdir -p "$genaspen_work"
for item in aspen src llm_assistants examples cache paper kernels; do
    cp -a "$genaspen_source/$item" "$genaspen_work/"
done
cp "$genaspen_source/config.py" "$genaspen_source/pyproject.toml" \
    "$genaspen_source/uv.lock" "$genaspen_work/"
mkdir -p "$genaspen_work/.venv/bin"
ln -s "$python_dist/bin/python3.13" "$genaspen_work/.venv/bin/python"
ln -s python "$genaspen_work/.venv/bin/python3"
ln -s python "$genaspen_work/.venv/bin/python3.13"
ln -s "$genaspen_source/.venv/lib" "$genaspen_work/.venv/lib"
cp "$genaspen_source/.venv/pyvenv.cfg" "$genaspen_work/.venv/pyvenv.cfg"
sed -i "s#^home =.*#home = $python_dist/bin#" "$genaspen_work/.venv/pyvenv.cfg"
python_bin="$genaspen_work/.venv/bin/python"

mkdir -p "$genaspen_work/jlir_aspen" \
    "$result/input_snapshot/instructions"/{original,mi300a_v2,diff} \
    "$result/input_snapshot/drivers"/{original,prepared}
instruction_root="$repo_root/julia_amd/instructions/mi300a_v2"
for prompt in aspen_rules.md aspen_rules_lulesh.md \
              julia_memory_access_rules.md julia_memory_access_rules_lulesh.md; do
    [[ -s "$instruction_root/$prompt" ]] || {
        echo "missing instruction: $prompt" >&2
        exit 1
    }
    cp "$genaspen_work/src/prompts/$prompt" \
       "$result/input_snapshot/instructions/original/$prompt"
    cp "$instruction_root/$prompt" \
       "$result/input_snapshot/instructions/mi300a_v2/$prompt"
    diff -u "$genaspen_work/src/prompts/$prompt" "$instruction_root/$prompt" \
       > "$result/input_snapshot/instructions/diff/$prompt.diff" || true
    cp "$instruction_root/$prompt" "$genaspen_work/src/prompts/$prompt"
done
"$python_bin" - "$instruction_root" <<'PY'
import pathlib, re, sys
root = pathlib.Path(sys.argv[1])
identities = "axpy|copy|dot|gemv|syr|trmv|gemm|symm|trmm|softmax|gelu|relu|laplace|spmv|spmm"
violations = []
for name in ("julia_memory_access_rules.md", "julia_memory_access_rules_lulesh.md"):
    text = (root / name).read_text(encoding="utf-8")
    if re.search(rf'"kernel_name"\s*:\s*"(?:{identities})"', text, re.I):
        violations.append(f"{name}:target identity")
    if "1024" in text or re.search(r"Expected FLOPs?\s*:", text, re.I):
        violations.append(f"{name}:fixed target answer")
if violations:
    raise SystemExit("non-general memory prompt: " + ", ".join(violations))
PY
printf '%s\n' \
    'JLIR deterministically supplies counts; the first LLM prompt classifies only memory access/data shape, and the second serializes supplied JSON IR to ASPEN.' \
    > "$result/input_snapshot/conversion_policy.txt"

ordinary_driver="$genaspen_work/src/agenticGenASPEN/agenticGenASPEN_cot_jlir+llm.py"
lulesh_driver="$genaspen_work/src/agenticGenASPEN/agenticGenASPEN_cot_jlir+llm_lulesh_time_tokens.py"
cp "$ordinary_driver" "$result/input_snapshot/drivers/original/"
cp "$lulesh_driver" "$result/input_snapshot/drivers/original/"
sed -i "s#/home/k43012/20260630_genaspen/0_julia/jlir_aspen#$genaspen_work/jlir_aspen#g" \
    "$ordinary_driver" "$lulesh_driver"
sed -i "s#http://localhost:11434#http://127.0.0.1:$ollama_port#g" \
    "$ordinary_driver" "$lulesh_driver"
"$python_bin" "$repo_root/type0/instrument_genaspen.py" \
    --response-durations-only "$ordinary_driver"
"$python_bin" "$repo_root/type0/instrument_genaspen.py" \
    --response-durations-only "$lulesh_driver"
cp "$ordinary_driver" "$result/input_snapshot/drivers/prepared/"
cp "$lulesh_driver" "$result/input_snapshot/drivers/prepared/"

config_name="inputs_jlir_remaining.json"
if [[ "$MODEL_GROUP" == sparse ]]; then
    config_name="inputs_sparse_jlir.json"
    cp "$repo_root/type6_7/sparse_application_context.json" \
       "$genaspen_work/examples/application_context/sparse.json"
    cp "$repo_root/type6_7/sparse_application_context.json" \
       "$result/input_snapshot/sparse_application_context.json"
fi

"$python_bin" - "$original_root" "$genaspen_work/examples" "$lulesh" \
    "$config_name" "${kernels[@]}" <<'PY'
import json, pathlib, sys
root, output = map(pathlib.Path, sys.argv[1:3])
lulesh = bool(int(sys.argv[3])); config_name = sys.argv[4]; kernels = sys.argv[5:]
sizes = {
    "copy": 2147483648, "dot": 2147483648, "softmax": 2147483648,
    "gelu": 2147483648, "relu": 2147483648,
    "syr": 14336, "trmv": 14336, "symm": 3072, "trmm": 3072,
    "stencil_1d": 2147483648, "stencil_2d": 24576,
    "stencil_3d": 700, "laplace": 24576,
    "spmv": 16000000, "spmm": 16000000,
}
launch = {
    "fill_sig": "n*n*n", "integrateStress": "n*n*n",
    "acc_final_force": "(n+1)*(n+1)*(n+1)", "hgc": "n*n*n",
    "fb": "n*n*n", "collect_final_force": "(n+1)*(n+1)*(n+1)",
    "accelerationForNode": "(n+1)*(n+1)*(n+1)",
    "applyAccelerationBoundaryConditionsForNodes": "(n+1)*(n+1)",
    "calcVelocityForNodes": "(n+1)*(n+1)*(n+1)",
    "calcPositionForNodes": "(n+1)*(n+1)*(n+1)",
    "calcKinematicsForElems": "n*n*n", "calcStrainRates": "n*n*n",
    "calcMonotonicQGradientsForElems": "n*n*n",
}
config = {}
for kernel in kernels:
    if lulesh:
        jlir = root / "JLIR/lulesh_jlir" / f"{kernel}.jlir"
        julia = root / "julia_kernel_only/lulesh_julia" / f"{kernel}.jl"
        n = 192
    else:
        jlir = root / "JLIR" / f"{kernel}_kernel.jlir"
        julia = root / "julia_kernel_only" / f"{kernel}_kernel.jl"
        n = sizes[kernel]
    if not jlir.is_file() or not julia.is_file():
        raise SystemExit(f"missing canonical input for {kernel}: {jlir}, {julia}")
    item = {
        "kernel_file": str(jlir), "julia_file": str(julia),
        "device": "amd_mi300a",
        "metrics": ["flops", "loads", "stores", "runtime"], "n": n,
    }
    if lulesh:
        item["execution_count"] = launch[kernel]
    config[kernel] = item
(output / config_name).write_text(
    json.dumps(config, indent=2) + "\n", encoding="utf-8")
PY
cp "$genaspen_work/examples/$config_name" "$result/input_snapshot/"
cp "$genaspen_work/examples/application_context/lulesh.json" \
   "$result/input_snapshot/lulesh_application_context.json"

export PATH="$stage_root/bin:$ollama_source/bin:$PATH"
export PYTHONPATH="$genaspen_work:$genaspen_work/src"
export PYTHONDONTWRITEBYTECODE=1 UV_PYTHON_DOWNLOADS=never
export OLLAMA_MODELS="$ollama_models" OLLAMA_HOST="127.0.0.1:$ollama_port"
export OLLAMA_IGPU_ENABLE=1 OLLAMA_CONTEXT_LENGTH=32768 OLLAMA_KEEP_ALIVE=-1
export OLLAMA_LOAD_TIMEOUT=15m
export NO_PROXY=localhost,127.0.0.1,::1 no_proxy=localhost,127.0.0.1,::1
export GENASPEN_JLIR_DIR="$original_root/JLIR"

ollama serve > "$session/logs/ollama.log" 2>&1 & ollama_pid=$!
ready=0
for _ in $(seq 1 90); do
    if curl --noproxy '*' -fsS "http://$OLLAMA_HOST/api/version" \
        > "$result/input_snapshot/ollama_version.json" 2>/dev/null; then
        ready=1; break
    fi
    kill -0 "$ollama_pid" 2>/dev/null || exit 1
    sleep 2
done
[[ "$ready" == 1 ]] || { echo "Ollama startup timeout" >&2; exit 1; }

warmup_started="$(date +%s)"
curl --noproxy '*' --max-time 900 -fsS "http://$OLLAMA_HOST/api/generate" \
    -d '{"model":"gpt-oss:120b","prompt":"Reply only OK.","stream":false,"keep_alive":-1,"options":{"num_predict":1}}' \
    > "$result/input_snapshot/ollama_warmup.json"
printf '%s\n' "$(( $(date +%s) - warmup_started ))" \
    > "$result/input_snapshot/ollama_warmup_seconds.txt"
cp "$session/logs/ollama.log" "$result/input_snapshot/ollama_warmup.log"
: > "$session/logs/ollama.log"

for kernel in "${kernels[@]}"; do
    external="$kernel"
    driver='src/agenticGenASPEN/agenticGenASPEN_cot_jlir+llm.py'
    extra=()
    if [[ "$lulesh" == 1 ]]; then
        external="lulesh_${kernel}"
        driver='src/agenticGenASPEN/agenticGenASPEN_cot_jlir+llm_lulesh_time_tokens.py'
        extra=(--application-context examples/application_context/lulesh.json)
    fi
    "$python_bin" "$repo_root/type0/run_logged_command.py" \
        --stage "generate_jlir_llm_${external}" \
        --timing-jsonl "$session/timings/commands.jsonl" \
        --stdout "$session/logs/generate_${external}.stdout.txt" \
        --stderr "$session/logs/generate_${external}.stderr.txt" \
        --cwd "$genaspen_work" -- \
        "$uv_bin" run --no-sync "$driver" --ollama --kernel "$kernel" \
        --config "examples/$config_name" "${extra[@]}"
done

kill "$ollama_pid" 2>/dev/null || true
wait "$ollama_pid" 2>/dev/null || true
ollama_pid=""
find "$genaspen_work/jlir_aspen" -maxdepth 1 -type f -name '*.aspen' \
    -exec cp {} "$result/models/jlir_llm/" \;
expected="${#kernels[@]}"
actual="$(find "$result/models/jlir_llm" -maxdepth 1 -type f -name '*.aspen' | wc -l)"
[[ "$actual" -eq "$expected" ]] || {
    echo "model count mismatch: $actual/$expected" >&2
    exit 1
}
if [[ "$MODEL_GROUP" == sparse ]]; then
    raw="$result/evaluation/raw"
    mkdir -p "$raw"
    sed -i \
        "s#/home/k43012/20260630_genaspen/0_julia/jlir_aspen#$genaspen_work/jlir_aspen#g" \
        "$genaspen_work/kernels/run_kernel_size_energy_jlir.py"
    for kernel in spmv spmm; do
        for n in 2000000 6000000 12000000; do
            (
                cd "$genaspen_work"
                "$uv_bin" run --no-sync kernels/run_kernel_size_energy_jlir.py \
                    --aspen --reuse -f -l -s --kernel "$kernel" -n "$n" \
                    -mach amd_mi300a
            ) > "$raw/${kernel}_n${n}.stdout.txt" \
              2> "$raw/${kernel}_n${n}.stderr.txt"
        done
    done
    if ! "$python_bin" "$repo_root/julia_amd/verify_sparse_model_generation.py" \
        --raw-dir "$raw" \
        --output "$result/evaluation/model_generation_per_size.csv"; then
        echo "sparse model-generation verification failed" >&2
        exit 1
    fi
    [[ -s "$result/evaluation/model_generation_per_size.csv" ]] || {
        echo "missing sparse model-generation verification CSV" >&2
        exit 1
    }
    cat "$result/evaluation/model_generation_per_size.csv"
fi
for debug in jlir_result_agentic_workflow jlir_llm_lulesh_result_agentic_workflow; do
    [[ -d "$genaspen_work/$debug" ]] && cp -a "$genaspen_work/$debug" \
        "$result/generation_debug/"
done
"$python_bin" "$repo_root/julia_amd/summarize_ollama_generation.py" \
    --generation-root "$result/generation" --output-root "$result"
for required in "$result/generation_token_time_by_kernel.csv" \
                "$result/generation_token_time_summary.json"; do
    [[ -s "$required" ]] || { echo "missing output: $required" >&2; exit 1; }
done
find "$result" -type f ! -name SHA256SUMS.txt -exec sha256sum {} + \
    > "$result/SHA256SUMS.txt"
status=SUCCESS
echo "JLIR_REMAINING_MODELS_SUCCESS group=$MODEL_GROUP models=$actual"
