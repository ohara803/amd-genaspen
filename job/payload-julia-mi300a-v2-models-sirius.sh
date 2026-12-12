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
ollama_port="$((12000 + job_number % 1000))"
result="$PBSWRAP_WORK/julia_mi300a_v2_models_${MODEL_GROUP}_${job_number}"
genaspen_work="$PBSWRAP_WORK/genaspen_work"
summary="$PBSWRAP_WORK/summary"
mkdir -p "$result"/{input_snapshot,logs,timings,models/julia,models/jlir_llm} "$summary"
exec > >(tee "$summary/run.log") 2>&1

status=FAILED
ollama_pid=""
cleanup() {
    set +e
    [[ -n "$ollama_pid" ]] && kill "$ollama_pid" 2>/dev/null
    [[ -n "$ollama_pid" ]] && wait "$ollama_pid" 2>/dev/null
    printf '%s\n' "$status" > "$summary/JOB_STATUS.txt"
    cp "$summary/run.log" "$result/logs/job.log" 2>/dev/null
    tar -C "$PBSWRAP_WORK" -czf \
        "$summary/julia_mi300a_v2_models_${MODEL_GROUP}_${job_number}.tar.gz" \
        "$(basename "$result")"
}
trap cleanup EXIT

for required in "$genaspen_source" "$ollama_source/bin/ollama" \
    "$ollama_models" "$uv_bin" "$python_dist/bin/python3.13" \
    "$original_root/julia_kernel_only"; do
    [[ -e "$required" ]] || { echo "missing input: $required" >&2; exit 1; }
done

if [[ -n "${MODEL_KERNELS:-}" ]]; then
kernel_list="${MODEL_KERNELS//:/,}"
IFS=',' read -r -a kernels <<< "$kernel_list"
else
case "$MODEL_GROUP" in
v2g) kernels=(gelu spmv spmm) ;;
v2l1) kernels=(lulesh_fill_sig lulesh_integrateStress lulesh_hgc) ;;
v2l2) kernels=(lulesh_applyAccelerationBoundaryConditionsForNodes lulesh_calcVelocityForNodes lulesh_calcPositionForNodes) ;;
v2l3) kernels=(lulesh_calcKinematicsForElems lulesh_fb lulesh_calcMonotonicQGradientsForElems) ;;
*) echo "unknown MODEL_GROUP=$MODEL_GROUP" >&2; exit 2 ;;
esac
fi
printf '%s\n' "${kernels[@]}" | tee "$result/input_snapshot/kernels.txt"

model_methods=",${MODEL_METHODS:-julia,jlir_llm},"
run_julia=0
run_jlir=0
[[ "$model_methods" == *,julia,* ]] && run_julia=1
[[ "$model_methods" == *,jlir_llm,* ]] && run_jlir=1
if [[ "$run_julia" == 0 && "$run_jlir" == 0 ]]; then
    echo "MODEL_METHODS must select julia and/or jlir_llm" >&2
    exit 2
fi
if [[ "$run_jlir" == 1 && ! -d "$original_root/JLIR" ]]; then
    echo "missing JLIR input: $original_root/JLIR" >&2
    exit 1
fi
printf '%s\n' "${MODEL_METHODS:-julia,jlir_llm}" \
    > "$result/input_snapshot/model_methods.txt"

git clone --depth 1 --branch main --single-branch "$REPO_URL" repo
repo_root="$PBSWRAP_WORK/repo"
git -C "$repo_root" rev-parse HEAD | tee "$result/input_snapshot/repo_commit.txt"

mkdir -p "$genaspen_work"
for item in aspen src llm_assistants examples cache paper; do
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

mkdir -p "$genaspen_work/julia_aspen" "$genaspen_work/jlir_aspen"
instruction_root="$repo_root/julia_amd/instructions/mi300a_v2"
mkdir -p "$result/input_snapshot/instructions"/{original,mi300a_v2,diff}
if ! "$python_bin" - "$instruction_root/application_context.json" <<'PY'
import json, pathlib, sys
path = pathlib.Path(sys.argv[1])
context = json.loads(path.read_text())
forbidden = {
    "kernel_execution_counts", "source_audit_totals_per_logical_item",
    "array_layouts",
}
present = forbidden.intersection(context)
if present:
    raise SystemExit(f"non-general application context keys: {sorted(present)}")
PY
then
    exit 1
fi

if ! "$python_bin" - "$instruction_root" <<'PY'
import pathlib, re, sys

root = pathlib.Path(sys.argv[1])
prompts = sorted(root.glob("*.md"))
target_identities = "axpy|copy|dot|gemv|syr|trmv|gemm|symm|trmm|softmax|gelu|relu|laplace|spmv|spmm"
identity_patterns = (
    rf'"kernel_name"\s*:\s*"(?:{target_identities})"',
    rf'\b(?:void|function|model)\s+(?:{target_identities})(?:_kernel)?!?\b',
)
violations = []
for path in prompts:
    text = path.read_text(encoding="utf-8")
    for pattern in identity_patterns:
        if re.search(pattern, text, flags=re.IGNORECASE):
            violations.append(f"{path.name}:target-specific-example")
    if "1024" in text:
        violations.append(f"{path.name}:fixed-loop-example")
    if re.search(r"Expected FLOPs?\s*:", text, flags=re.IGNORECASE):
        violations.append(f"{path.name}:reference-total")
if violations:
    raise SystemExit("non-general prompt content: " + ", ".join(violations))
PY
then
    exit 1
fi
printf '%s\n' \
    'general source-semantics instructions; no target identities, fixed target loops, or reference totals' \
    > "$result/input_snapshot/conversion_policy.txt"
for prompt in json_ir_kernel_rules_julia.md \
              json_ir_kernel_rules_julia_lulesh.md \
              aspen_rules.md aspen_rules_lulesh.md \
              julia_memory_access_rules.md \
              julia_memory_access_rules_lulesh.md; do
    [[ -s "$instruction_root/$prompt" ]] || {
        echo "missing duplicated instruction: $instruction_root/$prompt" >&2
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
cp "$instruction_root/application_context.json" "$result/input_snapshot/"
if ! grep -q "Source-derived checks for AMD/HIP targets" \
    "$genaspen_work/src/prompts/json_ir_kernel_rules_julia.md"; then
    echo "AMD/HIP source-derived instruction was not installed" >&2
    exit 1
fi
sed -i "s#/home/k43012/20260630_genaspen/0_julia/julia_aspen#$genaspen_work/julia_aspen#g" \
    "$genaspen_work/src/agenticGenASPEN/agenticGenASPEN_cot_julia.py"
sed -i "s#/home/k43012/20260630_genaspen/0_julia/jlir_aspen#$genaspen_work/jlir_aspen#g" \
    "$genaspen_work/src/agenticGenASPEN/agenticGenASPEN_cot_jlir+llm.py"
sed -i "s#http://localhost:11434#http://127.0.0.1:$ollama_port#g" \
    "$genaspen_work/src/agenticGenASPEN/agenticGenASPEN_cot_julia.py" \
    "$genaspen_work/src/agenticGenASPEN/agenticGenASPEN_cot_jlir+llm.py"
"$python_bin" "$repo_root/type0/instrument_genaspen.py" \
    --response-durations-only \
    "$genaspen_work/src/agenticGenASPEN/agenticGenASPEN_cot_julia.py" || exit 1
if [[ "$run_jlir" == 1 ]]; then
    "$python_bin" "$repo_root/type0/instrument_genaspen.py" \
        --response-durations-only \
        "$genaspen_work/src/agenticGenASPEN/agenticGenASPEN_cot_jlir+llm.py" || exit 1
fi
"$python_bin" "$repo_root/julia_amd/patch_general_symbol_normalization.py" \
    "$genaspen_work/src/agenticGenASPEN/agenticGenASPEN_cot_julia.py" || exit 1

"$python_bin" - "$original_root" "$genaspen_work/examples" \
    "$instruction_root/application_context.json" "$run_jlir" "${kernels[@]}" <<'PY'
import json, pathlib, shutil, sys
root = pathlib.Path(sys.argv[1])
out = pathlib.Path(sys.argv[2])
context_source = pathlib.Path(sys.argv[3])
run_jlir = bool(int(sys.argv[4]))
kernels = sys.argv[5:]
max_n = {
    "axpy": 759250125,
    "copy": 2147483648, "dot": 2147483648, "softmax": 2147483648,
    "gelu": 2147483648, "relu": 2147483648, "stencil_1d": 2147483648,
    "gemv": 14336, "syr": 14336, "trmv": 14336,
    "gemm": 3072, "symm": 3072, "trmm": 3072,
    "stencil_2d": 24576, "laplace": 24576, "stencil_3d": 700,
    "spmv": 16000000, "spmm": 16000000,
}
launch_extent = {
    "gelu": "n", "spmv": "n", "spmm": "n",
    "lulesh_fill_sig": "n*n*n",
    "lulesh_integrateStress": "n*n*n",
    "lulesh_acc_final_force": "(n+1)*(n+1)*(n+1)",
    "lulesh_hgc": "n*n*n",
    "lulesh_fb": "n*n*n",
    "lulesh_collect_final_force": "(n+1)*(n+1)*(n+1)",
    "lulesh_accelerationForNode": "(n+1)*(n+1)*(n+1)",
    "lulesh_applyAccelerationBoundaryConditionsForNodes": "(n+1)*(n+1)",
    "lulesh_calcVelocityForNodes": "(n+1)*(n+1)*(n+1)",
    "lulesh_calcPositionForNodes": "(n+1)*(n+1)*(n+1)",
    "lulesh_calcKinematicsForElems": "n*n*n",
    "lulesh_calcStrainRates": "n*n*n",
    "lulesh_calcMonotonicQGradientsForElems": "n*n*n",
}
generic_julia, generic_jlir = {}, {}
sparse_julia, sparse_jlir = {}, {}
context_julia, context_jlir = {}, {}
for key in kernels:
    if key.startswith("lulesh_"):
        component = key.removeprefix("lulesh_")
        julia_file = root / "julia_kernel_only" / "lulesh_julia" / f"{component}.jl"
        jlir_file = root / "JLIR" / "lulesh_jlir" / f"{component}.jlir"
        n = 192
    else:
        julia_file = root / "julia_kernel_only" / f"{key}_kernel.jl"
        jlir_file = root / "JLIR" / f"{key}_kernel.jlir"
        n = max_n[key]
    if not julia_file.is_file():
        raise SystemExit(f"missing Julia input for {key}: {julia_file}")
    if run_jlir and not jlir_file.is_file():
        raise SystemExit(f"missing JLIR input for {key}: {jlir_file}")
    common = {
        "device": "amd_mi300a",
        "metrics": ["flops", "loads", "stores", "runtime"],
        "n": n,
    }
    if key.startswith("lulesh_"):
        common["execution_count"] = launch_extent[key]
    direct = {"kernel_file": str(julia_file), **common}
    lowered = {"kernel_file": str(jlir_file), "julia_file": str(julia_file), **common}
    if key in {"spmv", "spmm"}:
        sparse_julia[key] = direct
        if run_jlir:
            sparse_jlir[key] = lowered
    elif not key.startswith("lulesh_"):
        generic_julia[key] = direct
        if run_jlir:
            generic_jlir[key] = lowered
    else:
        context_julia[key] = direct
        if run_jlir:
            context_jlir[key] = lowered

(out / "mi300a_v2_generic_julia.json").write_text(
    json.dumps(generic_julia, indent=2) + "\n")
(out / "mi300a_v2_generic_jlir.json").write_text(
    json.dumps(generic_jlir, indent=2) + "\n")
(out / "inputs_sparse_julia.json").write_text(
    json.dumps(sparse_julia, indent=2) + "\n")
(out / "inputs_sparse_jlir.json").write_text(
    json.dumps(sparse_jlir, indent=2) + "\n")
(out / "inputs_lulesh_julia.json").write_text(
    json.dumps(context_julia, indent=2) + "\n")
(out / "inputs_lulesh_jlir.json").write_text(
    json.dumps(context_jlir, indent=2) + "\n")
context_dir = out / "application_context"
context_dir.mkdir(parents=True, exist_ok=True)
shutil.copy2(context_source, context_dir / "mi300a_v2_context.json")
PY
cp "$genaspen_work/examples/"*mi300a_v2*.json "$result/input_snapshot/"
cp "$genaspen_work/examples/"inputs_lulesh*.json "$result/input_snapshot/"
cp "$genaspen_work/examples/"inputs_sparse*.json "$result/input_snapshot/"
cp "$repo_root/type6_7/sparse_application_context.json" \
    "$genaspen_work/examples/application_context/sparse.json"
cp "$repo_root/type6_7/sparse_application_context.json" \
    "$result/input_snapshot/sparse_application_context.json"
cp -a "$genaspen_work/examples/application_context" "$result/input_snapshot/"

export PATH="$stage_root/bin:$ollama_source/bin:$PATH"
export PYTHONPATH="$genaspen_work:$genaspen_work/src"
export PYTHONDONTWRITEBYTECODE=1 UV_PYTHON_DOWNLOADS=never
export OLLAMA_MODELS="$ollama_models" OLLAMA_HOST="127.0.0.1:$ollama_port"
export OLLAMA_IGPU_ENABLE=1 OLLAMA_CONTEXT_LENGTH=32768 OLLAMA_KEEP_ALIVE=-1
export NO_PROXY=localhost,127.0.0.1,::1 no_proxy=localhost,127.0.0.1,::1
export GENASPEN_JLIR_DIR="$original_root/JLIR"

ollama serve > "$result/logs/ollama.log" 2>&1 & ollama_pid=$!
ready=0
for _ in $(seq 1 90); do
    if curl --noproxy '*' -fsS "http://$OLLAMA_HOST/api/version" \
        > "$result/input_snapshot/ollama_version.json" 2>/dev/null; then ready=1; break; fi
    kill -0 "$ollama_pid" 2>/dev/null || exit 1
    sleep 2
done
[[ "$ready" == 1 ]] || { echo "Ollama startup timeout" >&2; exit 1; }

for kernel in "${kernels[@]}"; do
    if [[ "$kernel" == spmv || "$kernel" == spmm ]]; then
        julia_config=examples/inputs_sparse_julia.json
        jlir_config=examples/inputs_sparse_jlir.json
    elif [[ "$kernel" != lulesh_* ]]; then
        julia_config=examples/mi300a_v2_generic_julia.json
        jlir_config=examples/mi300a_v2_generic_jlir.json
    else
        julia_config=examples/inputs_lulesh_julia.json
        jlir_config=examples/inputs_lulesh_jlir.json
    fi
    if [[ "$run_julia" == 1 ]]; then
        "$python_bin" "$repo_root/type0/run_logged_command.py" \
            --stage "generate_julia_${kernel}" \
            --timing-jsonl "$result/timings/commands.jsonl" \
            --stdout "$result/logs/generate_julia_${kernel}.stdout.txt" \
            --stderr "$result/logs/generate_julia_${kernel}.stderr.txt" \
            --cwd "$genaspen_work" -- \
            "$uv_bin" run --no-sync src/agenticGenASPEN/agenticGenASPEN_cot_julia.py \
            --ollama --kernel "$kernel" --config "$julia_config"
    fi
    if [[ "$run_jlir" == 1 ]]; then
        "$python_bin" "$repo_root/type0/run_logged_command.py" \
            --stage "generate_jlir_llm_${kernel}" \
            --timing-jsonl "$result/timings/commands.jsonl" \
            --stdout "$result/logs/generate_jlir_llm_${kernel}.stdout.txt" \
            --stderr "$result/logs/generate_jlir_llm_${kernel}.stderr.txt" \
            --cwd "$genaspen_work" -- \
            "$uv_bin" run --no-sync 'src/agenticGenASPEN/agenticGenASPEN_cot_jlir+llm.py' \
            --ollama --kernel "$kernel" --config "$jlir_config"
    fi
done

kill "$ollama_pid" 2>/dev/null || true
wait "$ollama_pid" 2>/dev/null || true
ollama_pid=""
find "$genaspen_work/julia_aspen" -maxdepth 1 -type f -name '*.aspen' \
    -exec cp {} "$result/models/julia/" \;
find "$genaspen_work/jlir_aspen" -maxdepth 1 -type f -name '*.aspen' \
    -exec cp {} "$result/models/jlir_llm/" \;
julia_count="$(find "$result/models/julia" -type f -name '*.aspen' | wc -l)"
jlir_count="$(find "$result/models/jlir_llm" -type f -name '*.aspen' | wc -l)"
expected="${#kernels[@]}"
expected_julia=$((expected * run_julia))
expected_jlir=$((expected * run_jlir))
if [[ "$julia_count" -ne "$expected_julia" || "$jlir_count" -ne "$expected_jlir" ]]; then
    echo "model generation count mismatch julia=$julia_count/$expected_julia jlir=$jlir_count/$expected_jlir" >&2
    exit 1
fi
find "$result" -type f -exec sha256sum {} + > "$result/SHA256SUMS.txt"
status=SUCCESS
echo "JULIA_MI300A_V2_MODELS_SUCCESS group=$MODEL_GROUP julia=$julia_count jlir=$jlir_count"
