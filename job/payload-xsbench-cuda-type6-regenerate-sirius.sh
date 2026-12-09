#!/bin/bash
set -euo pipefail

#PBSWRAP MODULE rocm/7.2.0

REPO_URL="https://github.com/ohara803/amd-genaspen.git"
STAGE_NAME="pbswrap_stage_type0_20261125"
TYPE6_JOB="53512.pbs"
DEDICATED4_JOB="53700.pbs"

cd "$PBSWRAP_WORK"
stage_root="$PBSWRAP_SRC/$STAGE_NAME"
genaspen_source="$stage_root/genaspen"
ollama_source="$stage_root/ollama-v0321"
ollama_models="$stage_root/ollama-models"
uv_bin="$stage_root/bin/uv"
python_dist="$stage_root/python"
type6_archive="$PBSWRAP_DATA/runs/$TYPE6_JOB/work/summary/type6_7_calibration_53512.tar.gz"
dedicated4_archive="$PBSWRAP_DATA/runs/$DEDICATED4_JOB/work/summary/dedicated4_retry_53700.tar.gz"
job_number="${PBS_JOBID%%.*}"
result="$PBSWRAP_WORK/xsbench_cuda_type6_regenerated_${job_number}"
summary="$PBSWRAP_WORK/summary"
mkdir -p "$result"/{compile,evaluation,generation/debug,generation/models,input_snapshot/instructions,logs,timings} "$summary"
exec > >(tee "$summary/run.log") 2>&1

status=FAILED
ollama_pid=""
job_started="$(date +%s)"
cleanup() {
    set +e
    [[ -n "$ollama_pid" ]] && kill "$ollama_pid" 2>/dev/null
    [[ -n "$ollama_pid" ]] && wait "$ollama_pid" 2>/dev/null
    printf '%s\n' "$status" > "$summary/JOB_STATUS.txt"
    cp "$summary/run.log" "$result/logs/job.log" 2>/dev/null
    tar -C "$PBSWRAP_WORK" -czf "$summary/xsbench_cuda_type6_regenerated_${job_number}.tar.gz" \
        "$(basename "$result")"
}
trap cleanup EXIT

for required in "$genaspen_source" "$ollama_source/bin/ollama" "$ollama_models" \
    "$uv_bin" "$python_dist/bin/python3.13" "$type6_archive" "$dedicated4_archive"; do
    [[ -e "$required" ]] || { echo "missing staged input: $required" >&2; exit 1; }
done

git clone --depth 1 --branch main --single-branch "$REPO_URL" repo
repo_root="$PBSWRAP_WORK/repo"
repo_commit="$(git -C "$repo_root" rev-parse HEAD)"
printf '%s\n' "$repo_commit" | tee "$result/input_snapshot/repo_commit.txt"

mkdir -p "$PBSWRAP_WORK/reused"
tar -C "$PBSWRAP_WORK/reused" -xzf "$type6_archive"
tar -C "$PBSWRAP_WORK/reused" -xzf "$dedicated4_archive"
type6_result="$PBSWRAP_WORK/reused/type6_7_calibration_53512"
dedicated4_result="$PBSWRAP_WORK/reused/dedicated4_retry_53700"
sparse_summary="$type6_result/input_snapshot/measurement_summary.csv"
base_machine="$type6_result/machine_model/amd_mi300a_sirius_type6_type7_balanced.aspen"
extra_measurements="$dedicated4_result/measurement/xsbench_extra_train.csv"
base_measurements="$repo_root/cross_impl_mi300a/reuse/measurements_53615.csv"
instruction="$repo_root/cross_impl_mi300a/general_record_access_instruction_amd_v3.md"
reference="$repo_root/cross_impl_mi300a/gh1_reference"
for required in "$sparse_summary" "$base_machine" "$extra_measurements" \
    "$base_measurements" "$instruction" \
    "$reference/xscg/generation_sources/xsbench_kernel.cu"; do
    [[ -f "$required" ]] || { echo "missing reused input: $required" >&2; exit 1; }
done
cp "$instruction" "$base_measurements" "$extra_measurements" "$sparse_summary" \
    "$base_machine" "$result/input_snapshot/"

export ROCM_PATH="$(hipconfig --rocmpath)"

echo '=== Audit general-only instruction ==='
"$python_dist/bin/python3.13" - "$instruction" <<'PY'
import pathlib, sys
path = pathlib.Path(sys.argv[1])
text = path.read_text().lower()
for forbidden in (
    "xsbench", "nuclide", "55.383", "index_grid", "unionized_energy",
    "num_nucs", "concentrations", "materials", "verification",
):
    if forbidden in text:
        raise SystemExit(f"workload-specific answer found in general instruction: {forbidden}")
print("GENERAL_INSTRUCTION_AUDIT_OK")
PY

echo '=== Create isolated generator workspace and duplicate prompts ==='
stage_started="$(date +%s)"
genaspen_work="$PBSWRAP_WORK/genaspen_work"
mkdir -p "$genaspen_work/kernels"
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

"$python_bin" - "$genaspen_work" "$instruction" "$result/input_snapshot/instructions" <<'PY'
import difflib, pathlib, sys
root, addendum, snapshot = map(pathlib.Path, sys.argv[1:])
prompt_names = (
    "json_ir_kernel_rules_lulesh.md",
    "json_ir_kernel_rules_julia.md",
    "json_ir_kernel_rules_julia_lulesh.md",
    "aspen_rules.md",
    "aspen_rules_lulesh.md",
)
mapping = {}
for name in prompt_names:
    matches = list(root.rglob(name))
    if len(matches) != 1:
        raise SystemExit(f"expected one {name}, found {matches}")
    source = matches[0]
    target_name = source.stem + "_general_record_access_amd_v3.md"
    target = source.with_name(target_name)
    old = source.read_text()
    new = old.rstrip() + "\n\n" + addendum.read_text()
    target.write_text(new)
    (snapshot / target_name).write_text(new)
    (snapshot / f"{source.stem}.diff").write_text("".join(difflib.unified_diff(
        old.splitlines(True), new.splitlines(True), fromfile=name, tofile=target_name,
    )))
    mapping[name] = target_name
script = root / "src/agenticGenASPEN/agenticGenASPEN_cot.py"
text = script.read_text()
for old, new in mapping.items():
    text = text.replace(f'"{old}"', f'"{new}"')
script.write_text(text)
if "_general_record_access_amd_v3.md" not in text:
    raise SystemExit("duplicated general instruction was not installed")
PY

"$python_bin" "$repo_root/type0/instrument_genaspen.py" \
    "$genaspen_work/src/agenticGenASPEN/agenticGenASPEN_cot.py"
"$python_bin" "$repo_root/cross_impl_mi300a/patch_flattened_generator.py" \
    "$genaspen_work/src/agenticGenASPEN/agenticGenASPEN_cot.py"
sed -i 's#http://127.0.0.1:11435#http://127.0.0.1:11434#g' \
    "$genaspen_work/src/agenticGenASPEN/agenticGenASPEN_cot.py"
"$python_bin" -m py_compile \
    "$genaspen_work/src/agenticGenASPEN/agenticGenASPEN_cot.py"
cp "$genaspen_work/src/agenticGenASPEN/agenticGenASPEN_cot.py" "$result/input_snapshot/"

echo '=== Prepare source and existing application context ==='
sources="$PBSWRAP_WORK/generation_sources"
mkdir -p "$sources" "$genaspen_work/examples/hip/application_context" \
    "$genaspen_work/result_agentic_workflow/generation_debug"
cp "$reference/xscg/generation_sources/xsbench_kernel.cu" "$sources/xsbench.cu"
"$ROCM_PATH/bin/hipify-perl" "$sources/xsbench.cu" > "$sources/xsbench.hip"
context="$reference/xscg/generation_cases/cuda_direct/xsbench_n1400000000/config/application_context/xsbench.json"
cp "$context" "$genaspen_work/examples/hip/application_context/xsbench.json"
"$python_bin" - "$sources/xsbench.hip" "$genaspen_work/examples/hip/inputs_xsbench_general_v3.json" <<'PY'
import json, pathlib, sys
source, output = map(pathlib.Path, sys.argv[1:])
value = {
    "xsbench": {
        "kernel_file": str(source),
        "n": 1600000000,
        "app_output_path": str(output.parents[2] / "amd_generated/hip_xsbench_general_v3.aspen"),
        "device": "amd_mi300a",
        "metrics": ["flops", "loads", "stores"],
        "prompt_profile": "lulesh",
        "use_shared_machine_model": True,
    }
}
output.write_text(json.dumps(value, indent=2) + "\n")
PY
sha256sum "$sources/xsbench.cu" "$sources/xsbench.hip" "$context" \
    > "$result/input_snapshot/generation_input_SHA256SUMS.txt"

echo '=== Patch only the job-local native predictor and build tools ==='
"$python_bin" "$repo_root/type6_7/patch_prediction_sources.py" "$genaspen_work"
make -C "$genaspen_work/aspen/tools/prediction" TOPDIR="$genaspen_work/aspen" -B \
    flop_prediction load_prediction store_prediction gpu_runtime_prediction \
    > "$result/compile/aspen_tools.log" 2>&1
printf '{"stage":"workspace","elapsed_seconds":%d}\n' \
    "$(( $(date +%s) - stage_started ))" >> "$result/timings/stages.jsonl"

export PATH="$stage_root/bin:$ollama_source/bin:$PATH"
export PYTHONPATH="$genaspen_work:$genaspen_work/src:$repo_root"
export PYTHONDONTWRITEBYTECODE=1 UV_PYTHON_DOWNLOADS=never
export OLLAMA_MODELS="$ollama_models" OLLAMA_HOST=127.0.0.1:11434 OLLAMA_IGPU_ENABLE=1
export OLLAMA_CONTEXT_LENGTH=16384 OLLAMA_KEEP_ALIVE=-1
export NO_PROXY=localhost,127.0.0.1,::1 no_proxy=localhost,127.0.0.1,::1

echo '=== Start local LLM and regenerate one CUDA-direct XSBench model ==='
ollama serve >> "$result/logs/ollama.log" 2>&1 & ollama_pid=$!
ready=0
for _ in $(seq 1 90); do
    if curl --noproxy '*' -fsS http://127.0.0.1:11434/api/version \
        > "$result/input_snapshot/ollama_version.json" 2>/dev/null; then
        ready=1; break
    fi
    kill -0 "$ollama_pid" 2>/dev/null || break
    sleep 2
done
[[ "$ready" == 1 ]] || { echo 'Ollama did not become ready' >&2; exit 1; }
curl --noproxy '*' -fsS --max-time 300 -H 'Content-Type: application/json' \
    -d '{"model":"gpt-oss:120b","prompt":"Return OK.","stream":false,"options":{"num_predict":1}}' \
    http://127.0.0.1:11434/api/generate > "$result/input_snapshot/ollama_warmup.json"

generation_stdout="$result/logs/generate_cuda_xsbench.stdout"
generation_stderr="$result/logs/generate_cuda_xsbench.stderr"
set +e
"$python_bin" "$repo_root/type0/run_logged_command.py" \
    --stage generate_cuda_xsbench --timing-jsonl "$result/timings/generation.jsonl" \
    --stdout "$generation_stdout" --stderr "$generation_stderr" --cwd "$genaspen_work" -- \
    "$uv_bin" run --no-sync src/agenticGenASPEN/agenticGenASPEN_cot.py \
    --ollama --kernel xsbench --config examples/hip/inputs_xsbench_general_v3.json
generation_status=$?
set -e
if [[ "$generation_status" -ne 0 ]]; then
    echo "model generation failed with status $generation_status" >&2
    exit "$generation_status"
fi
cp -a "$genaspen_work/result_agentic_workflow/generation_debug/." "$result/generation/debug/"
grep -q 'Loaded application context:' "$generation_stdout"

generated_app="$result/generation/models/cuda_direct_xsbench.aspen"
"$python_bin" - "$genaspen_work" "$generated_app" <<'PY'
import pathlib, shutil, sys
root, destination = map(pathlib.Path, sys.argv[1:])
found = list((root / "result_agentic_workflow/generation_debug").glob("**/application_model.aspen"))
if not found:
    raise SystemExit("generated Aspen model missing")
source = max(found, key=lambda path: path.stat().st_mtime_ns)
destination.parent.mkdir(parents=True, exist_ok=True)
shutil.copy2(source, destination)
print(source)
PY

validation_model="$result/generation/models/cuda_direct_xsbench_n134217728.aspen"
"$python_bin" - "$generated_app" "$validation_model" <<'PY'
import pathlib, re, sys
source, destination = map(pathlib.Path, sys.argv[1:])
text, count = re.subn(
    r"(?m)^(\s*param\s+n\s*=\s*)[^\n}]+",
    lambda match: match.group(1) + "134217728",
    source.read_text(), count=1,
)
if count != 1:
    raise SystemExit("generated model has no param n")
destination.write_text(text)
PY
for tool in flop_prediction load_prediction store_prediction; do
    if ! "$genaspen_work/aspen/tools/prediction/$tool" "$validation_model" \
        > "$result/logs/validate_${tool}.log" 2>&1; then
        echo "generated model failed $tool parser validation" >&2
        exit 1
    fi
done

echo '=== Calibrate Type-6 with separate XSBench application model and evaluate ==='
stage_started="$(date +%s)"
set +e
"$python_bin" "$repo_root/cross_impl_mi300a/calibrate_xsbench_type6.py" \
    --generated-app "$generated_app" \
    --base-measurements "$base_measurements" \
    --extra-xsbench-measurements "$extra_measurements" \
    --sparse-summary "$sparse_summary" \
    --base-machine "$base_machine" \
    --genaspen "$genaspen_work" \
    --output "$result/evaluation" 2>&1 | tee "$result/logs/calibrate_xsbench_type6.log"
calibration_status=${PIPESTATUS[0]}
set -e
if [[ "$calibration_status" -ne 0 ]]; then
    echo "calibration/evaluation failed with status $calibration_status" >&2
    exit "$calibration_status"
fi
printf '{"stage":"calibration_and_prediction","elapsed_seconds":%d}\n' \
    "$(( $(date +%s) - stage_started ))" >> "$result/timings/stages.jsonl"

"$python_bin" - "$result" "$repo_commit" "$PBS_JOBID" "$job_started" <<'PY'
import csv, json, pathlib, sys, time
root, commit, job_id, started = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4])
metadata = []
for path in root.glob("generation/debug/**/*metadata.json"):
    try:
        metadata.append(json.loads(path.read_text()))
    except (json.JSONDecodeError, OSError):
        pass
tokens = {
    "prompt_tokens": sum(int(item.get("prompt_eval_count") or 0) for item in metadata),
    "completion_tokens": sum(int(item.get("eval_count") or 0) for item in metadata),
    "llm_elapsed_seconds": sum(float(item.get("elapsed_seconds") or 0) for item in metadata),
}
commands = [json.loads(line) for line in (root / "timings/generation.jsonl").read_text().splitlines() if line.strip()]
tokens["generation_command_elapsed_seconds"] = sum(float(item["elapsed_seconds"]) for item in commands)
(root / "generation_token_time_summary.json").write_text(json.dumps(tokens, indent=2) + "\n")

summary = next(csv.DictReader((root / "evaluation/mape_summary.csv").open()))
static = list(csv.DictReader((root / "evaluation/static_generation_mape.csv").open()))
runtime = list(csv.DictReader((root / "evaluation/calibration/type6_runtime_mape.csv").open()))
lines = [
    "# CUDA-direct XSBench Type-6 regeneration log", "",
    f"- PBS job: {job_id}", f"- Repository commit: {commit}", "- Status: SUCCESS",
    f"- Total elapsed seconds: {int(time.time()) - started}",
    "- Aspen application model semantic edits after generation: 0",
    "- Runtime route: native Type-6, following the gh1 classification",
    "- Runtime calibration kernels: separate SpMV, SpMM, and XSBench application models",
    "- Power: XSBench-only dedicated four-rate model", "",
    "## Held-out XSBench result", "",
    "| points | Runtime MAPE | Power MAPE | Energy MAPE |",
    "|---:|---:|---:|---:|",
    f"| {summary['points']} | {float(summary['runtime_MAPE_percent']):.6f}% | "
    f"{float(summary['power_MAPE_percent']):.6f}% | {float(summary['energy_MAPE_percent']):.6f}% |",
    "", "## Type-6 validation by application model", "",
    "| kernel | phase | points | Runtime MAPE |", "|---|---|---:|---:|",
]
for row in runtime:
    lines.append(
        f"| {row['kernel']} | {row['phase']} | {row['points']} | "
        f"{float(row['runtime_MAPE_percent']):.6f}% |"
    )
lines += ["", "## Generated-model static accuracy", "",
          "| metric | points | MAPE |", "|---|---:|---:|"]
for row in static:
    lines.append(f"| {row['metric']} | {row['points']} | {float(row['MAPE_percent']):.6f}% |")
lines += ["", "## LLM accounting", "",
          f"- Prompt tokens: {tokens['prompt_tokens']}",
          f"- Completion tokens: {tokens['completion_tokens']}",
          f"- Recorded LLM elapsed seconds: {tokens['llm_elapsed_seconds']:.6f}",
          f"- Generation command elapsed seconds: {tokens['generation_command_elapsed_seconds']:.6f}"]
(root / "EXECUTION_LOG.md").write_text("\n".join(lines) + "\n")
PY

cp "$repo_root/cross_impl_mi300a/calibrate_xsbench_type6.py" \
    "$repo_root/cross_impl_mi300a/general_record_access_instruction_amd_v3.md" \
    "$repo_root/cross_impl_mi300a/patch_flattened_generator.py" \
    "$repo_root/job/payload-xsbench-cuda-type6-regenerate-sirius.sh" \
    "$result/input_snapshot/"
( test -s "$result/EXECUTION_LOG.md" && test -s "$result/evaluation/mape_summary.csv" \
    && test -s "$result/evaluation/routing_audit.csv" ) || {
    echo 'required final result files are missing' >&2
    exit 1
}
( cd "$result" && find . -type f ! -name SHA256SUMS.txt -print0 | sort -z | \
    xargs -0 sha256sum > SHA256SUMS.txt )
status=SUCCESS
echo XSBENCH_CUDA_TYPE6_REGENERATION_SUCCESS
