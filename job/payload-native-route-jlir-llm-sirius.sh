#!/bin/bash
set -euo pipefail

#PBSWRAP MODULE rocm/7.2.0

REPO_URL="https://github.com/ohara803/amd-genaspen.git"
STAGE_NAME="pbswrap_stage_type0_20261125"
DEDICATED_JOB="53700.pbs"
JULIA_BASE_JOB="54102.pbs"
HIP_BASE_JOB="53759.pbs"
: "${JLIR_FAMILY:?set JLIR_FAMILY=xscg or fmo}"
case "$JLIR_FAMILY" in xscg|fmo) ;; *) exit 2 ;; esac

cd "$PBSWRAP_WORK"
stage_root="$PBSWRAP_SRC/$STAGE_NAME"
private_inputs="${GH1_PRIVATE_INPUTS:-$PBSWRAP_SRC/private_gh1_native_route}"
genaspen_source="$stage_root/genaspen"
ollama_source="$stage_root/ollama-v0321"
ollama_models="$stage_root/ollama-models"
uv_bin="$stage_root/bin/uv"
python_dist="$stage_root/python"
job_number="${PBS_JOBID%%.*}"
ollama_port="$((15000 + job_number % 1000))"
name="native_route_jlir_llm_${JLIR_FAMILY}_${job_number}"
result="$PBSWRAP_WORK/$name"
summary="$PBSWRAP_WORK/summary"
mkdir -p "$result"/{compile,evaluation,generation/{debug,models},generation_sessions/session/{logs,timings},input_snapshot/{instructions/{original,used,diff},drivers},logs,timings} "$summary"
exec > >(tee "$summary/run.log") 2>&1
session="$result/generation_sessions/session"

status=FAILED
ollama_pid=""
job_started="$(date +%s)"
cleanup() {
    set +e
    [[ -n "$ollama_pid" ]] && kill "$ollama_pid" 2>/dev/null
    [[ -n "$ollama_pid" ]] && wait "$ollama_pid" 2>/dev/null
    printf '%s\n' "$status" > "$summary/JOB_STATUS.txt"
    cp "$summary/run.log" "$result/logs/job.log" 2>/dev/null
    tar -C "$PBSWRAP_WORK" -czf "$summary/${name}.tar.gz" "$name"
}
trap cleanup EXIT

dedicated_archive="$PBSWRAP_DATA/runs/$DEDICATED_JOB/work/summary/dedicated4_retry_53700.tar.gz"
julia_base_archive="$PBSWRAP_DATA/runs/$JULIA_BASE_JOB/work/summary/julia_type2_four_coefficient_54102.tar.gz"
hip_base_archive="$PBSWRAP_DATA/runs/$HIP_BASE_JOB/work/summary/xsbench_cuda_type6_regenerated_53759.tar.gz"
for required in "$genaspen_source" "$ollama_source/bin/ollama" \
    "$ollama_models" "$uv_bin" "$python_dist/bin/python3.13" \
    "$dedicated_archive" "$julia_base_archive" "$hip_base_archive"; do
    [[ -e "$required" ]] || { echo "missing staged input: $required" >&2; exit 1; }
done

echo '=== Clone exact submitted source ==='
git clone --depth 1 --branch main --single-branch "$REPO_URL" repo
repo_root="$PBSWRAP_WORK/repo"
repo_commit="$(git -C "$repo_root" rev-parse HEAD)"
printf '%s\n' "$repo_commit" | tee "$result/input_snapshot/repo_commit.txt"

echo '=== Verify private captured GH1 inputs without publishing them ==='
private_manifest="$repo_root/cross_impl_mi300a/gh1_private_inputs.sha256"
(
    cd "$private_inputs"
    sha256sum -c "$private_manifest"
) | tee "$result/input_snapshot/private_gh1_inputs_verification.txt"
cp "$private_manifest" "$result/input_snapshot/"

echo '=== Extract frozen Julia MI300A calibration ==='
mkdir -p reused
tar -C reused -xzf "$dedicated_archive"
tar -C reused -xzf "$julia_base_archive"
tar -C reused -xzf "$hip_base_archive"
dedicated="$PBSWRAP_WORK/reused/dedicated4_retry_53700"
julia_base="$PBSWRAP_WORK/reused/julia_type2_four_coefficient_54102/machine_model/amd_mi300a.aspen"
hip_base="$PBSWRAP_WORK/reused/xsbench_cuda_type6_regenerated_53759/evaluation/machine_model/amd_mi300a_sirius_type6_xsbench_balanced.aspen"
calibration="$dedicated/evaluation/calibration.json"
measurements="$repo_root/cross_impl_mi300a/reuse/measurements_53615.csv"
for required in "$calibration" "$measurements" "$julia_base" "$hip_base"; do
    [[ -s "$required" ]] || { echo "missing calibration input: $required" >&2; exit 1; }
done
cp "$calibration" "$measurements" "$julia_base" "$hip_base" \
   "$result/input_snapshot/"

echo '=== Create isolated GenASPEN workspace ==='
genaspen_work="$PBSWRAP_WORK/genaspen_work"
mkdir -p "$genaspen_work"
for item in aspen src llm_assistants examples cache paper; do
    cp -a "$genaspen_source/$item" "$genaspen_work/"
done
cp "$genaspen_source/config.py" "$genaspen_source/pyproject.toml" \
    "$genaspen_source/uv.lock" "$genaspen_work/"
mkdir -p "$genaspen_work/.venv/bin" "$genaspen_work/jlir_aspen"
ln -s "$python_dist/bin/python3.13" "$genaspen_work/.venv/bin/python"
ln -s python "$genaspen_work/.venv/bin/python3"
ln -s python "$genaspen_work/.venv/bin/python3.13"
ln -s "$genaspen_source/.venv/lib" "$genaspen_work/.venv/lib"
cp "$genaspen_source/.venv/pyvenv.cfg" "$genaspen_work/.venv/pyvenv.cfg"
sed -i "s#^home =.*#home = $python_dist/bin#" "$genaspen_work/.venv/pyvenv.cfg"
python_bin="$genaspen_work/.venv/bin/python"

echo '=== Install the exact short GH1 JLIR instruction and general AMD ASPEN rules ==='
short_rules="$repo_root/cross_impl_mi300a/instructions/gh1_jlir_memory_classification.md"
gh1_rules="$repo_root/cross_impl_mi300a/gh1_reference/xscg/generation_cases/jlir_llm/cg_update_p_n270000000/generator_workspace/jlir_result_agentic_workflow/generation_debug/cg_update_p/20261208_015347_115912/memory_classification_rules.md"
metadata_addendum="$repo_root/cross_impl_mi300a/instructions/gh1_route_aspen_metadata_addendum.md"
cmp -s "$short_rules" "$gh1_rules" || {
    echo 'short JLIR instruction differs from the captured GH1 instruction' >&2
    exit 1
}
cp "$genaspen_work/src/prompts/julia_memory_access_rules.md" \
   "$result/input_snapshot/instructions/original/"
cp "$short_rules" "$genaspen_work/src/prompts/julia_memory_access_rules.md"
cp "$short_rules" "$result/input_snapshot/instructions/used/"
sha256sum "$short_rules" "$gh1_rules" \
    > "$result/input_snapshot/instructions/short_rule_sha256.txt"

instruction_root="$repo_root/julia_amd/instructions/mi300a_v2"
"$python_bin" - "$genaspen_work" "$instruction_root" "$metadata_addendum" \
    "$result/input_snapshot/instructions" <<'PY'
import difflib, pathlib, sys
root, instruction_root, addendum, snapshot = map(pathlib.Path, sys.argv[1:])
addition = addendum.read_text(encoding="utf-8")
audit = addition.lower()
for forbidden in (
    "xsbench", "openfmo", "gmat", "ifc", "cg_", "nuclide",
    "expected flops", "expected loads", "expected stores",
):
    if forbidden in audit:
        raise SystemExit(f"workload-specific answer in metadata addendum: {forbidden}")
for name in ("aspen_rules.md", "aspen_rules_lulesh.md"):
    destination = root / "src/prompts" / name
    base = instruction_root / name
    original = destination.read_text(encoding="utf-8")
    used = base.read_text(encoding="utf-8").rstrip() + "\n\n" + addition.strip() + "\n"
    destination.write_text(used, encoding="utf-8")
    (snapshot / "original" / name).write_text(original, encoding="utf-8")
    (snapshot / "used" / name).write_text(used, encoding="utf-8")
    diff = difflib.unified_diff(
        original.splitlines(True), used.splitlines(True),
        fromfile=name, tofile=f"{name}.used",
    )
    (snapshot / "diff" / f"{name}.diff").write_text("".join(diff), encoding="utf-8")
print("GENERAL_JLIR_INSTRUCTION_AUDIT_OK")
PY
cp "$metadata_addendum" "$result/input_snapshot/instructions/used/"

echo '=== Patch only the disposable JLIR driver and native predictors ==='
driver="$genaspen_work/src/agenticGenASPEN/agenticGenASPEN_cot_jlir+llm.py"
case "$JLIR_FAMILY" in
    xscg) captured_driver="$private_inputs/drivers/xscg_agenticGenASPEN_cot_jlir.py" ;;
    fmo) captured_driver="$private_inputs/drivers/fmo_agenticGenASPEN_cot_jlir_llm.py" ;;
esac
[[ -s "$captured_driver" ]] || { echo "missing captured GH1 driver: $captured_driver" >&2; exit 1; }
cp "$captured_driver" "$driver"
cp "$driver" "$result/input_snapshot/drivers/original.py"
sha256sum "$captured_driver" > "$result/input_snapshot/drivers/captured_sha256.txt"
"$python_bin" "$repo_root/cross_impl_mi300a/patch_gh1_native_driver_runtime.py" "$driver"
sed -i "s#/home/k43012/20260630_genaspen/0_julia/jlir_aspen#$genaspen_work/jlir_aspen#g" "$driver"
sed -i "s#http://127.0.0.1:11435#http://127.0.0.1:$ollama_port#g; s#http://localhost:11434#http://127.0.0.1:$ollama_port#g" "$driver"
"$python_bin" "$repo_root/type0/instrument_genaspen.py" --response-durations-only "$driver"
"$python_bin" -m py_compile "$driver"
cp "$driver" "$result/input_snapshot/drivers/prepared.py"

"$python_bin" "$repo_root/type6_7/patch_prediction_sources.py" "$genaspen_work"
"$python_bin" "$repo_root/cross_impl_mi300a/patch_native_dedicated_routes.py" \
    "$genaspen_work" --family "$JLIR_FAMILY"
cp "$genaspen_work/aspen/tools/prediction/gpu_runtime_prediction.cpp" \
   "$genaspen_work/aspen/tools/prediction/gpu_power_prediction.cpp" \
   "$result/input_snapshot/"
make -C "$genaspen_work/aspen/tools/prediction" TOPDIR="$genaspen_work/aspen" -B \
    flop_prediction load_prediction store_prediction gpu_runtime_prediction \
    gpu_power_prediction > "$result/compile/aspen_tools.log" 2>&1

echo '=== Stage byte-identical GH1 JLIR and original Julia sources ==='
prepared="$PBSWRAP_WORK/prepared_jlir"
"$python_bin" "$repo_root/cross_impl_mi300a/prepare_native_route_jlir.py" \
    --family "$JLIR_FAMILY" \
    --reference "$repo_root/cross_impl_mi300a/gh1_reference" \
    --fmo-contexts "$private_inputs/application_context/gh1_c1_n67" \
    --fmo-prepared-jlir "$private_inputs/fmo/jlir_prepared_n67" \
    --expected-routes "$repo_root/cross_impl_mi300a/expected_native_routes.json" \
    --output "$prepared"
cp -a "$prepared" "$result/input_snapshot/prepared_jlir"

echo '=== Create one context-bound config per case ==='
mkdir -p "$genaspen_work/examples/application_context"
"$python_bin" - "$prepared/cases.json" "$genaspen_work/examples" <<'PY'
import json, pathlib, shutil, sys
manifest, examples = map(pathlib.Path, sys.argv[1:])
for case in json.loads(manifest.read_text(encoding="utf-8")):
    key = case["key"]
    shutil.copy2(case["context"], examples / "application_context" / f"{key}.json")
    config = {key: {
        "kernel_file": case["jlir"], "jlir_file": case["jlir"],
        "julia_file": case["julia"], "entry_function": case["entry_function"],
        "n": case["model_n"], "device": "amd_mi300a",
        "metrics": ["flops", "loads", "stores"],
    }}
    for field in ("execution_count", "logical_threads"):
        if case.get(field) is not None:
            config[key][field] = case[field]
    (examples / f"inputs_{key}_jlir.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8")
PY
cp -a "$genaspen_work/examples/application_context" "$result/input_snapshot/"
cp "$genaspen_work/examples/"inputs_*_jlir.json "$result/input_snapshot/"

export PATH="$stage_root/bin:$ollama_source/bin:$PATH"
export PYTHONPATH="$repo_root/cross_impl_mi300a:$genaspen_work:$genaspen_work/src"
export PYTHONDONTWRITEBYTECODE=1 UV_PYTHON_DOWNLOADS=never
export OLLAMA_MODELS="$ollama_models" OLLAMA_HOST="127.0.0.1:$ollama_port"
export OLLAMA_IGPU_ENABLE=1 OLLAMA_CONTEXT_LENGTH=32768 OLLAMA_KEEP_ALIVE=-1
export OLLAMA_LOAD_TIMEOUT=15m
export NO_PROXY=localhost,127.0.0.1,::1 no_proxy=localhost,127.0.0.1,::1
export GENASPEN_JLIR_DIR="$prepared/jlir"

echo '=== Start local LLM and regenerate JLIR+LLM models on AMD ==='
ollama serve > "$session/logs/ollama.log" 2>&1 & ollama_pid=$!
ready=0
for _ in $(seq 1 90); do
    if curl --noproxy '*' -fsS "http://$OLLAMA_HOST/api/version" \
        > "$result/input_snapshot/ollama_version.json" 2>/dev/null; then ready=1; break; fi
    kill -0 "$ollama_pid" 2>/dev/null || break
    sleep 2
done
[[ "$ready" == 1 ]] || { echo "Ollama startup timeout" >&2; exit 1; }

warmup_started="$(date +%s)"
set +e
curl --noproxy '*' --max-time 600 -fsS "http://$OLLAMA_HOST/api/generate" \
    -d '{"model":"gpt-oss:120b","prompt":"Reply only OK.","stream":false,"keep_alive":-1,"options":{"num_predict":1}}' \
    > "$result/input_snapshot/ollama_warmup.json" \
    2> "$result/input_snapshot/ollama_warmup.stderr.txt"
warmup_rc=$?
set -e
printf '%s\n' "$(( $(date +%s) - warmup_started ))" \
    > "$result/input_snapshot/ollama_warmup_seconds.txt"
printf '%s\n' "$warmup_rc" > "$result/input_snapshot/ollama_warmup_returncode.txt"
cp "$session/logs/ollama.log" "$result/input_snapshot/ollama_warmup.log"
: > "$session/logs/ollama.log"

"$python_bin" - "$prepared/cases.json" <<'PY' > "$PBSWRAP_WORK/case_keys.txt"
import json, pathlib, sys
for item in json.loads(pathlib.Path(sys.argv[1]).read_text()): print(item["key"])
PY
generation_failures=0
while IFS= read -r key; do
    echo "--- generate JLIR+LLM $JLIR_FAMILY $key ---"
    rm -rf "$genaspen_work/jlir_result_agentic_workflow/generation_debug"/* 2>/dev/null || true
    rm -f "$genaspen_work/jlir_aspen"/*.aspen
    stdout="$result/logs/generate_${key}.stdout.txt"
    stderr="$result/logs/generate_${key}.stderr.txt"
    set +e
    "$python_bin" "$repo_root/type0/run_logged_command.py" \
        --stage "generate_jlir_llm_${key}" \
        --timing-jsonl "$session/timings/commands.jsonl" \
        --stdout "$stdout" --stderr "$stderr" --cwd "$genaspen_work" -- \
        "$uv_bin" run --no-sync \
        'src/agenticGenASPEN/agenticGenASPEN_cot_jlir+llm.py' \
        --ollama --kernel "$key" --config "examples/inputs_${key}_jlir.json" </dev/null
    rc=$?
    set -e
    if [[ "$rc" -ne 0 ]]; then
        echo "$key,generator_returncode_$rc" >> "$result/generation/failures.csv"
        generation_failures=$((generation_failures + 1))
        continue
    fi
    source_model="$genaspen_work/jlir_aspen/${key}.aspen"
    destination="$result/generation/models/${key}.aspen"
    if [[ ! -s "$source_model" ]]; then
        echo "$key,model_output_missing" >> "$result/generation/failures.csv"
        generation_failures=$((generation_failures + 1))
        continue
    fi
    cp "$source_model" "$destination"
    valid=1
    for tool in flop_prediction load_prediction store_prediction; do
        if ! "$genaspen_work/aspen/tools/prediction/$tool" "$destination" \
            > "$result/logs/validate_${key}_${tool}.txt" 2>&1; then valid=0; fi
    done
    if [[ "$valid" -ne 1 ]]; then
        echo "$key,parser_or_static_prediction_failed" >> "$result/generation/failures.csv"
        mv "$destination" "$destination.invalid"
        generation_failures=$((generation_failures + 1))
        continue
    fi
    debug_destination="$result/generation/debug/$key"
    mkdir -p "$debug_destination"
    cp -a "$genaspen_work/jlir_result_agentic_workflow/generation_debug/." \
       "$debug_destination/" 2>/dev/null || true
done < "$PBSWRAP_WORK/case_keys.txt"

kill "$ollama_pid" 2>/dev/null || true
wait "$ollama_pid" 2>/dev/null || true
ollama_pid=""

echo '=== Run native predictors through the GH1 Type routes ==='
set +e
"$python_bin" "$repo_root/cross_impl_mi300a/evaluate_native_route_models.py" \
    --implementation julia --family "$JLIR_FAMILY" \
    --cases "$prepared/cases.json" --models "$result/generation/models" \
    --expected-routes "$repo_root/cross_impl_mi300a/expected_native_routes.json" \
    --measurements "$measurements" --calibration "$calibration" \
    --base-machine "$julia_base" --sparse-runtime-machine "$hip_base" \
    --genaspen "$genaspen_work" \
    --output "$result/evaluation" 2>&1 | tee "$result/logs/evaluate_native_routes.log"
evaluation_rc=${PIPESTATUS[0]}
set -e

"$python_bin" "$repo_root/julia_amd/summarize_ollama_generation.py" \
    --generation-root "$result/generation_sessions" --output-root "$result"
generated_count="$(find "$result/generation/models" -type f -name '*.aspen' | wc -l)"
expected_count="$(wc -l < "$PBSWRAP_WORK/case_keys.txt")"
"$python_bin" - "$result" "$repo_commit" "$PBS_JOBID" "$JLIR_FAMILY" \
    "$generated_count" "$expected_count" "$generation_failures" \
    "$evaluation_rc" "$job_started" <<'PY'
import pathlib, sys, time
(root, commit, job, family, generated, expected, failures,
 evaluation_rc, started) = sys.argv[1:]
root = pathlib.Path(root)
lines = [
    "# Native-route AMD JLIR+LLM execution log", "",
    f"- PBS job: `{job}`", f"- Git commit: `{commit}`",
    f"- Panel: `jlir_llm:{family}`",
    f"- Generated models: `{generated}/{expected}`",
    f"- Generation failures: `{failures}`",
    f"- Evaluation return code: `{evaluation_rc}`",
    f"- Elapsed seconds: `{int(time.time()) - int(started)}`", "",
    "The JLIR files are byte-identical copies of the captured GH1 inputs.",
    "The short memory-classification instruction is byte-identical to the captured GH1 instruction.",
    "No GH1 Aspen application model was reused and no generated Aspen model was directly edited.",
]
(root / "EXECUTION_LOG.md").write_text("\n".join(lines) + "\n")
PY
find "$result" -type f -exec sha256sum {} + > "$result/SHA256SUMS.txt"

if [[ "$JLIR_FAMILY" == xscg ]]; then
    [[ "$generated_count" -eq "$expected_count" && "$generation_failures" -eq 0 && "$evaluation_rc" -eq 0 ]] || exit 1
else
    [[ "$evaluation_rc" -eq 0 ]] || exit "$evaluation_rc"
fi
status=SUCCESS
echo "NATIVE_ROUTE_JLIR_LLM_SUCCESS family=$JLIR_FAMILY generated=$generated_count/$expected_count failures=$generation_failures"
