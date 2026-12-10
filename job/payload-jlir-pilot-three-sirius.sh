#!/bin/bash
set -euo pipefail

#PBSWRAP MODULE rocm/7.2.0

REPO_URL="https://github.com/ohara803/amd-genaspen.git"
STAGE_NAME="pbswrap_stage_type0_20261125"
JULIA_STAGE_NAME="julia_stage_20261209"
BASELINE_JOB=54102

cd "$PBSWRAP_WORK"
stage_root="$PBSWRAP_SRC/$STAGE_NAME"
genaspen_source="$stage_root/genaspen"
ollama_source="$stage_root/ollama-v0321"
ollama_models="$stage_root/ollama-models"
uv_bin="$stage_root/bin/uv"
python_dist="$stage_root/python"
original_root="$PBSWRAP_DATA/$JULIA_STAGE_NAME/gh1_original"
job_number="${PBS_JOBID%%.*}"
ollama_port="$((13000 + job_number % 1000))"
result="$PBSWRAP_WORK/jlir_pilot_three_${job_number}"
genaspen_work="$PBSWRAP_WORK/genaspen_work"
baseline_stage="$PBSWRAP_WORK/baseline"
summary="$PBSWRAP_WORK/summary"
generation_session="$result/generation/session"
mkdir -p "$result"/{evaluation,input_snapshot,logs,models/julia,models/jlir_llm,predictions/julia,predictions/jlir_llm} \
    "$generation_session"/{logs,timings} "$baseline_stage" "$summary"
exec > >(tee "$summary/run.log") 2>&1

status=FAILED
ollama_pid=""
cleanup() {
    set +e
    if [[ -n "$ollama_pid" ]]; then
        kill "$ollama_pid" 2>/dev/null
        wait "$ollama_pid" 2>/dev/null
    fi
    printf '%s\n' "$status" > "$summary/JOB_STATUS.txt"
    cp "$summary/run.log" "$result/logs/job.log" 2>/dev/null
    tar -C "$PBSWRAP_WORK" -czf \
        "$summary/jlir_pilot_three_${job_number}.tar.gz" \
        "$(basename "$result")"
}
trap cleanup EXIT

baseline_status="$PBSWRAP_DATA/runs/${BASELINE_JOB}.pbs/work/summary/JOB_STATUS.txt"
baseline_archive="$PBSWRAP_DATA/runs/${BASELINE_JOB}.pbs/work/summary/julia_type2_four_coefficient_${BASELINE_JOB}.tar.gz"
for required in "$genaspen_source" "$ollama_source/bin/ollama" \
    "$ollama_models" "$uv_bin" "$python_dist/bin/python3.13" \
    "$original_root/JLIR" "$original_root/julia_kernel_only" \
    "$baseline_status" "$baseline_archive" \
    "$genaspen_source/src/agenticGenASPEN/agenticGenASPEN_cot_jlir+llm.py" \
    "$genaspen_source/src/agenticGenASPEN/agenticGenASPEN_cot_jlir+llm_lulesh_time_tokens.py"; do
    [[ -e "$required" ]] || { echo "missing input: $required" >&2; exit 1; }
done
[[ "$(tr -d '\r\n' < "$baseline_status")" == SUCCESS ]] || {
    echo "baseline job $BASELINE_JOB was not successful" >&2
    exit 1
}

git clone --depth 1 --branch main --single-branch "$REPO_URL" repo
repo_root="$PBSWRAP_WORK/repo"
git -C "$repo_root" rev-parse HEAD | tee "$result/input_snapshot/repo_commit.txt"

tar -xzf "$baseline_archive" -C "$baseline_stage"
baseline="$baseline_stage/julia_type2_four_coefficient_${BASELINE_JOB}"
for required in "$baseline/input_snapshot/combined_measurements.csv" \
                "$baseline/machine_model/amd_mi300a.aspen"; do
    [[ -s "$required" ]] || { echo "missing baseline file: $required" >&2; exit 1; }
done
cp "$baseline/input_snapshot/combined_measurements.csv" "$result/input_snapshot/"
cp "$baseline/machine_model/amd_mi300a.aspen" \
   "$result/input_snapshot/amd_mi300a.fixed_calibration.aspen"
printf '%s\n' \
    'Both paths use the same already-calibrated job-54102 MI300A machine model; no method-specific refit is performed.' \
    > "$result/input_snapshot/calibration_policy.txt"

kernels=(axpy gemv gemm)
printf '%s\n' "${kernels[@]}" > "$result/input_snapshot/kernels.txt"
mkdir -p "$result/input_snapshot"/{JLIR,julia_kernel_only,drivers,prepared_drivers,instructions/original,instructions/mi300a_v2,instructions/diff}

declare -A expected_jlir_sha=(
    [axpy]=f2a47a1ba19039dd5261707b2466d7ce88f0ef3083af694ec03f1c2882fbe3f1
    [gemv]=5a8a22877a9c53c685be1911c9d613aa0efd24ab5340dc9427eefabc3be2cb82
    [gemm]=d8bb1767c47972aae54b462327f91ed834d37fd013509f6cf9d426b8444187d5
)
printf 'kernel\tsha256\tsource\n' > "$result/input_snapshot/jlir_provenance.tsv"
for kernel in "${kernels[@]}"; do
    jlir="$original_root/JLIR/${kernel}_kernel.jlir"
    julia="$original_root/julia_kernel_only/${kernel}_kernel.jl"
    [[ -s "$jlir" && -s "$julia" ]] || {
        echo "missing canonical input for $kernel" >&2
        exit 1
    }
    actual_sha="$(sha256sum "$jlir" | awk '{print $1}')"
    [[ "$actual_sha" == "${expected_jlir_sha[$kernel]}" ]] || {
        echo "canonical JLIR hash mismatch for $kernel: $actual_sha" >&2
        exit 1
    }
    cp "$jlir" "$result/input_snapshot/JLIR/"
    cp "$julia" "$result/input_snapshot/julia_kernel_only/"
    printf '%s\t%s\t%s\n' "$kernel" "$actual_sha" \
        "$original_root/JLIR/${kernel}_kernel.jlir" \
        >> "$result/input_snapshot/jlir_provenance.tsv"
done
printf '%s\n' \
    'Canonical JLIR files were copied unchanged from the GH1-origin staged input; they were not regenerated on Sirius.' \
    > "$result/input_snapshot/jlir_policy.txt"

mkdir -p "$genaspen_work/kernels"
for item in aspen src llm_assistants examples cache paper; do
    cp -a "$genaspen_source/$item" "$genaspen_work/"
done
cp "$genaspen_source/config.py" "$genaspen_source/pyproject.toml" \
    "$genaspen_source/uv.lock" "$genaspen_work/"
cp "$genaspen_source/kernels/kernel_pairs.yaml" \
    "$genaspen_source/kernels/run_kernel_size_energy_julia.py" \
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

instruction_root="$repo_root/julia_amd/instructions/mi300a_v2"
"$python_bin" - "$instruction_root/application_context.json" "$instruction_root" <<'PY'
import json, pathlib, re, sys
context_path, root = map(pathlib.Path, sys.argv[1:])
context = json.loads(context_path.read_text())
forbidden_keys = {
    "kernel_execution_counts", "source_audit_totals_per_logical_item",
    "array_layouts",
}
present = forbidden_keys.intersection(context)
if present:
    raise SystemExit(f"non-general application context keys: {sorted(present)}")
identities = "axpy|copy|dot|gemv|syr|trmv|gemm|symm|trmm|softmax|gelu|relu|laplace|spmv|spmm"
violations = []
for path in sorted(root.glob("*.md")):
    text = path.read_text(encoding="utf-8")
    if re.search(rf'"kernel_name"\s*:\s*"(?:{identities})"', text, re.I):
        violations.append(f"{path.name}:target-identity")
    if re.search(rf'\b(?:void|function|model)\s+(?:{identities})(?:_kernel)?!?\b', text, re.I):
        violations.append(f"{path.name}:target-example")
    if "1024" in text:
        violations.append(f"{path.name}:fixed-loop-example")
    if re.search(r"Expected FLOPs?\s*:", text, re.I):
        violations.append(f"{path.name}:reference-total")
if violations:
    raise SystemExit("non-general prompt content: " + ", ".join(violations))
PY
for prompt in json_ir_kernel_rules_julia.md \
              json_ir_kernel_rules_julia_lulesh.md \
              aspen_rules.md aspen_rules_lulesh.md \
              julia_memory_access_rules.md \
              julia_memory_access_rules_lulesh.md; do
    [[ -s "$instruction_root/$prompt" ]] || {
        echo "missing MI300A instruction: $prompt" >&2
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
printf '%s\n' \
    'JLIR contributes deterministic execution/FLOP/load/store structure. The LLM instruction is limited to general source-derived memory-access classification; it contains no target answers.' \
    > "$result/input_snapshot/conversion_policy.txt"

ordinary_driver="$genaspen_work/src/agenticGenASPEN/agenticGenASPEN_cot_jlir+llm.py"
lulesh_driver="$genaspen_work/src/agenticGenASPEN/agenticGenASPEN_cot_jlir+llm_lulesh_time_tokens.py"
cp "$ordinary_driver" "$result/input_snapshot/drivers/"
cp "$lulesh_driver" "$result/input_snapshot/drivers/"
sed -i "s#/home/k43012/20260630_genaspen/0_julia/jlir_aspen#$genaspen_work/jlir_aspen#g" \
    "$ordinary_driver" "$lulesh_driver"
sed -i "s#http://localhost:11434#http://127.0.0.1:$ollama_port#g" \
    "$ordinary_driver" "$lulesh_driver"
"$python_bin" "$repo_root/type0/instrument_genaspen.py" \
    --response-durations-only "$ordinary_driver"
"$python_bin" "$repo_root/type0/instrument_genaspen.py" \
    --response-durations-only "$lulesh_driver"
cp "$ordinary_driver" "$result/input_snapshot/prepared_drivers/"
cp "$lulesh_driver" "$result/input_snapshot/prepared_drivers/"

"$python_bin" - "$original_root" "$genaspen_work/examples" \
    "$instruction_root/application_context.json" <<'PY'
import json, pathlib, shutil, sys
root, output, context = map(pathlib.Path, sys.argv[1:])
sizes = {"axpy": 759250125, "gemv": 14336, "gemm": 3072}
config = {}
for kernel, n in sizes.items():
    config[kernel] = {
        "kernel_file": str(root / "JLIR" / f"{kernel}_kernel.jlir"),
        "julia_file": str(root / "julia_kernel_only" / f"{kernel}_kernel.jl"),
        "device": "amd_mi300a",
        "metrics": ["flops", "loads", "stores", "runtime"],
        "n": n,
    }
(output / "inputs_jlir_pilot_three.json").write_text(
    json.dumps(config, indent=2) + "\n")
context_dir = output / "application_context"
context_dir.mkdir(parents=True, exist_ok=True)
shutil.copy2(context, context_dir / "mi300a_v2_context.json")
PY
cp "$genaspen_work/examples/inputs_jlir_pilot_three.json" \
   "$result/input_snapshot/"

mkdir -p "$genaspen_work/julia_aspen" "$genaspen_work/jlir_aspen"
for kernel in "${kernels[@]}"; do
    cp "$baseline/models/julia/${kernel}_kernel.aspen" \
       "$genaspen_work/julia_aspen/"
done
cp -a "$genaspen_work/julia_aspen/." "$result/models/julia/"
cp "$result/input_snapshot/amd_mi300a.fixed_calibration.aspen" \
   "$genaspen_work/aspen/models/machine/sockets/amd_mi300a.aspen"

sed -i "s#/home/k43012/20260630_genaspen/0_julia/julia_aspen#$genaspen_work/julia_aspen#g" \
    "$genaspen_work/kernels/run_kernel_size_energy_julia.py"
sed -i "s#/home/k43012/20260630_genaspen/0_julia/jlir_aspen#$genaspen_work/jlir_aspen#g" \
    "$genaspen_work/kernels/run_kernel_size_energy_jlir.py"
patch -p1 -d "$genaspen_work" < "$repo_root/type1_5/runtime_type3_multiplier.patch"
"$python_bin" "$repo_root/type6_7/patch_prediction_sources.py" "$genaspen_work"
make -C "$genaspen_work/aspen/tools/prediction" \
    TOPDIR="$genaspen_work/aspen" -B \
    gpu_runtime_prediction gpu_power_prediction \
    > "$result/logs/build_prediction_tools.log" 2>&1

export PATH="$stage_root/bin:$ollama_source/bin:$PATH"
export PYTHONPATH="$genaspen_work:$genaspen_work/src"
export PYTHONDONTWRITEBYTECODE=1 UV_PYTHON_DOWNLOADS=never
export OLLAMA_MODELS="$ollama_models" OLLAMA_HOST="127.0.0.1:$ollama_port"
export OLLAMA_IGPU_ENABLE=1 OLLAMA_CONTEXT_LENGTH=32768 OLLAMA_KEEP_ALIVE=-1
export NO_PROXY=localhost,127.0.0.1,::1 no_proxy=localhost,127.0.0.1,::1
export GENASPEN_JLIR_DIR="$original_root/JLIR"

ollama serve > "$generation_session/logs/ollama.log" 2>&1 & ollama_pid=$!
ready=0
for _ in $(seq 1 90); do
    if curl --noproxy '*' -fsS "http://$OLLAMA_HOST/api/version" \
        > "$result/input_snapshot/ollama_version.json" 2>/dev/null; then
        ready=1
        break
    fi
    kill -0 "$ollama_pid" 2>/dev/null || exit 1
    sleep 2
done
[[ "$ready" == 1 ]] || { echo "Ollama startup timeout" >&2; exit 1; }

for kernel in "${kernels[@]}"; do
    "$python_bin" "$repo_root/type0/run_logged_command.py" \
        --stage "generate_jlir_llm_${kernel}" \
        --timing-jsonl "$generation_session/timings/commands.jsonl" \
        --stdout "$generation_session/logs/generate_jlir_llm_${kernel}.stdout.txt" \
        --stderr "$generation_session/logs/generate_jlir_llm_${kernel}.stderr.txt" \
        --cwd "$genaspen_work" -- \
        "$uv_bin" run --no-sync \
        'src/agenticGenASPEN/agenticGenASPEN_cot_jlir+llm.py' \
        --ollama --kernel "$kernel" --config examples/inputs_jlir_pilot_three.json
done

kill "$ollama_pid" 2>/dev/null || true
wait "$ollama_pid" 2>/dev/null || true
ollama_pid=""
find "$genaspen_work/jlir_aspen" -maxdepth 1 -type f -name '*.aspen' \
    -exec cp {} "$result/models/jlir_llm/" \;
[[ "$(find "$result/models/jlir_llm" -maxdepth 1 -type f -name '*.aspen' | wc -l)" -eq 3 ]] || {
    echo "JLIR+LLM model count mismatch" >&2
    exit 1
}
if [[ -d "$genaspen_work/jlir_result_agentic_workflow" ]]; then
    cp -a "$genaspen_work/jlir_result_agentic_workflow" \
       "$result/generation_debug"
fi

# The fixed calibrated machine expects Type0 applications to carry the one
# general runtime route annotation. Apply the same route to both axpy models;
# GEMV and GEMM retain annotation-free Type1 and Type2 classification.
"$python_bin" - "$repo_root" "$genaspen_work/julia_aspen/axpy_kernel.aspen" \
    "$result/models/julia/axpy_kernel.aspen" \
    "$genaspen_work/jlir_aspen/axpy.aspen" \
    "$result/models/jlir_llm/axpy.aspen" <<'PY'
import importlib.util, pathlib, sys
repo = pathlib.Path(sys.argv[1])
spec = importlib.util.spec_from_file_location(
    "phase2", repo / "julia_amd/calibrate_and_evaluate_phase2.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
for name in sys.argv[2:]:
    path = pathlib.Path(name)
    path.write_text(
        module.force_runtime_model_type(path.read_text(encoding="utf-8"), 0),
        encoding="utf-8",
    )
PY

find "$result/models/julia" "$result/models/jlir_llm" \
    -maxdepth 1 -type f -name '*.aspen' -exec \
    "$python_bin" "$repo_root/julia_amd/sanitize_aspen_model.py" \
    --audit "$result/input_snapshot/model_sanitization.jsonl" {} +
cp -a "$result/models/julia/." "$genaspen_work/julia_aspen/"
cp -a "$result/models/jlir_llm/." "$genaspen_work/jlir_aspen/"

declare -A sizes=(
    [axpy]="23726566 94906266 379625062 759250125"
    [gemv]="6144 10240 12288"
    [gemm]="768 1536 3072"
)
for method in julia jlir_llm; do
    script="kernels/run_kernel_size_energy_julia.py"
    [[ "$method" == jlir_llm ]] && script="kernels/run_kernel_size_energy_jlir.py"
    for kernel in "${kernels[@]}"; do
        for n in ${sizes[$kernel]}; do
            "$python_bin" "$repo_root/type0/run_logged_command.py" \
                --stage "predict_${method}_${kernel}_${n}" \
                --timing-jsonl "$result/prediction_commands.jsonl" \
                --stdout "$result/predictions/$method/${kernel}_n${n}.stdout.txt" \
                --stderr "$result/predictions/$method/${kernel}_n${n}.stderr.txt" \
                --cwd "$genaspen_work" -- \
                "$uv_bin" run --no-sync "$script" --aspen --reuse \
                -f -l -s -r -p --kernel "$kernel" -n "$n" -mach amd_mi300a
            grep -q '^energy_J ' \
                "$result/predictions/$method/${kernel}_n${n}.stdout.txt"
        done
    done
done

"$python_bin" "$repo_root/julia_amd/evaluate_jlir_pilot.py" \
    --measurement "$result/input_snapshot/combined_measurements.csv" \
    --prediction-root "$result/predictions" \
    --julia-models "$result/models/julia" \
    --jlir-models "$result/models/jlir_llm" \
    --output "$result/evaluation"
"$python_bin" "$repo_root/julia_amd/summarize_ollama_generation.py" \
    --generation-root "$result/generation" --output-root "$result"

for required in "$result/evaluation/per_size.csv" \
                "$result/evaluation/mape_summary.csv" \
                "$result/evaluation/model_comparison.csv" \
                "$result/generation_token_time_by_kernel.csv" \
                "$result/generation_token_time_summary.json"; do
    [[ -s "$required" ]] || { echo "missing output: $required" >&2; exit 1; }
done
cat "$result/evaluation/mape_summary.csv"
cat "$result/evaluation/model_comparison.csv"
find "$result" -type f ! -name SHA256SUMS.txt -exec sha256sum {} + \
    > "$result/SHA256SUMS.txt"
status=SUCCESS
echo JLIR_PILOT_THREE_SUCCESS
