#!/bin/bash
set -euo pipefail

#PBSWRAP MODULE rocm/7.2.0

REPO_URL="https://github.com/ohara803/amd-genaspen.git"
STAGE_NAME="pbswrap_stage_type0_20261125"
DEDICATED_JOB="53700.pbs"
HIP_BASE_JOB="53759.pbs"
JULIA_BASE_JOB="54102.pbs"
: "${GEN_LANGUAGE:?set GEN_LANGUAGE=hip or julia}"
: "${GEN_FAMILY:?set GEN_FAMILY=xscg or fmo}"
: "${GEN_KEYS:=}"
: "${GEN_REUSE_JOB:=}"
: "${GEN_EVALUATE_ONLY:=0}"
case "$GEN_LANGUAGE:$GEN_FAMILY" in
    hip:xscg|hip:fmo|julia:xscg|julia:fmo) ;;
    *) echo "invalid generation panel: $GEN_LANGUAGE:$GEN_FAMILY" >&2; exit 2 ;;
esac
[[ "$GEN_EVALUATE_ONLY" == 0 || "$GEN_EVALUATE_ONLY" == 1 ]] || {
    echo "GEN_EVALUATE_ONLY must be 0 or 1" >&2; exit 2;
}
if [[ "$GEN_EVALUATE_ONLY" == 1 && -z "$GEN_REUSE_JOB" ]]; then
    echo "GEN_EVALUATE_ONLY=1 requires GEN_REUSE_JOB" >&2
    exit 2
fi

cd "$PBSWRAP_WORK"
stage_root="$PBSWRAP_SRC/$STAGE_NAME"
genaspen_source="$stage_root/genaspen"
ollama_source="$stage_root/ollama-v0321"
ollama_models="$stage_root/ollama-models"
uv_bin="$stage_root/bin/uv"
python_dist="$stage_root/python"
job_number="${PBS_JOBID%%.*}"
ollama_port="$((13000 + job_number % 1000))"
name="native_route_${GEN_LANGUAGE}_${GEN_FAMILY}_${job_number}"
result="$PBSWRAP_WORK/$name"
summary="$PBSWRAP_WORK/summary"
mkdir -p "$result"/{compile,evaluation,generation/{debug,models},input_snapshot/{instructions/original,instructions/used,instructions/diff},logs,timings} "$summary"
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
    tar -C "$PBSWRAP_WORK" -czf "$summary/${name}.tar.gz" "$name"
}
trap cleanup EXIT

dedicated_archive="$PBSWRAP_DATA/runs/$DEDICATED_JOB/work/summary/dedicated4_retry_53700.tar.gz"
hip_base_archive="$PBSWRAP_DATA/runs/$HIP_BASE_JOB/work/summary/xsbench_cuda_type6_regenerated_53759.tar.gz"
julia_base_archive="$PBSWRAP_DATA/runs/$JULIA_BASE_JOB/work/summary/julia_type2_four_coefficient_54102.tar.gz"
for required in "$genaspen_source" "$ollama_source/bin/ollama" "$ollama_models" \
    "$uv_bin" "$python_dist/bin/python3.13" "$dedicated_archive" \
    "$hip_base_archive" "$julia_base_archive"; do
    [[ -e "$required" ]] || { echo "missing staged input: $required" >&2; exit 1; }
done

echo '=== Clone the exact submitted source ==='
git clone --depth 1 --branch main --single-branch "$REPO_URL" repo
repo_root="$PBSWRAP_WORK/repo"
repo_commit="$(git -C "$repo_root" rev-parse HEAD)"
printf '%s\n' "$repo_commit" | tee "$result/input_snapshot/repo_commit.txt"

echo '=== Extract frozen MI300A calibration inputs ==='
mkdir -p reused
tar -C reused -xzf "$dedicated_archive"
tar -C reused -xzf "$hip_base_archive"
tar -C reused -xzf "$julia_base_archive"
dedicated="$PBSWRAP_WORK/reused/dedicated4_retry_53700"
hip_base="$PBSWRAP_WORK/reused/xsbench_cuda_type6_regenerated_53759/evaluation/machine_model/amd_mi300a_sirius_type6_xsbench_balanced.aspen"
julia_base="$PBSWRAP_WORK/reused/julia_type2_four_coefficient_54102/machine_model/amd_mi300a.aspen"
calibration="$dedicated/evaluation/calibration.json"
measurements="$repo_root/cross_impl_mi300a/reuse/measurements_53615.csv"
if [[ "$GEN_LANGUAGE" == hip ]]; then base_machine="$hip_base"; else base_machine="$julia_base"; fi
for required in "$calibration" "$measurements" "$base_machine"; do
    [[ -s "$required" ]] || { echo "missing calibration input: $required" >&2; exit 1; }
done
cp "$calibration" "$measurements" "$base_machine" "$result/input_snapshot/"

echo '=== Create isolated GenASPEN workspace ==='
genaspen_work="$PBSWRAP_WORK/genaspen_work"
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

echo '=== Install minimal, general instruction addenda ==='
source_addendum="$repo_root/cross_impl_mi300a/instructions/gh1_route_source_semantics_addendum.md"
metadata_addendum="$repo_root/cross_impl_mi300a/instructions/gh1_route_aspen_metadata_addendum.md"
"$python_bin" - "$genaspen_work" "$source_addendum" "$metadata_addendum" \
    "$result/input_snapshot/instructions" <<'PY'
import difflib, pathlib, re, sys
root, source_addendum, metadata_addendum, snapshot = map(pathlib.Path, sys.argv[1:])
source_text = source_addendum.read_text(encoding="utf-8")
metadata_text = metadata_addendum.read_text(encoding="utf-8")
audit = (source_text + "\n" + metadata_text).lower()
for forbidden in (
    "xsbench", "openfmo", "gmat", "ifc", "cg_", "nuclide",
    "expected flops", "expected loads", "expected stores",
):
    if forbidden in audit:
        raise SystemExit(f"workload-specific answer in addendum: {forbidden}")
prompt_names = (
    "json_ir_kernel_rules.md", "json_ir_kernel_rules_lulesh.md",
    "json_ir_kernel_rules_julia.md", "json_ir_kernel_rules_julia_lulesh.md",
    "aspen_rules.md", "aspen_rules_lulesh.md",
)
mapping = {}
for name in prompt_names:
    path = root / "src/prompts" / name
    if not path.is_file():
        raise SystemExit(f"base prompt missing: {path}")
    original = path.read_text(encoding="utf-8")
    addition = source_text
    if name.startswith("aspen_rules"):
        addition += "\n\n" + metadata_text
    used_name = path.stem + "_gh1_route_amd.md"
    used = path.with_name(used_name)
    updated = original.rstrip() + "\n\n" + addition.strip() + "\n"
    used.write_text(updated, encoding="utf-8")
    (snapshot / "original" / name).write_text(original, encoding="utf-8")
    (snapshot / "used" / used_name).write_text(updated, encoding="utf-8")
    diff = difflib.unified_diff(
        original.splitlines(True), updated.splitlines(True),
        fromfile=name, tofile=used_name,
    )
    (snapshot / "diff" / f"{name}.diff").write_text("".join(diff), encoding="utf-8")
    mapping[name] = used_name
for script_name in ("agenticGenASPEN_cot.py", "agenticGenASPEN_cot_julia.py"):
    script = root / "src/agenticGenASPEN" / script_name
    text = script.read_text(encoding="utf-8")
    replacements = 0
    for old, new in mapping.items():
        count = text.count(f'"{old}"')
        if count:
            text = text.replace(f'"{old}"', f'"{new}"')
            replacements += count
    if replacements == 0:
        raise SystemExit(f"prompt references not found in {script}")
    script.write_text(text, encoding="utf-8")
print("GENERAL_INSTRUCTION_AUDIT_OK")
PY
cp "$source_addendum" "$metadata_addendum" "$result/input_snapshot/instructions/"

echo '=== Instrument generation and patch only job-local predictors ==='
hip_generator="$genaspen_work/src/agenticGenASPEN/agenticGenASPEN_cot.py"
julia_generator="$genaspen_work/src/agenticGenASPEN/agenticGenASPEN_cot_julia.py"
"$python_bin" "$repo_root/cross_impl_mi300a/patch_prompt_profile_selection.py" \
    "$genaspen_work"
"$python_bin" "$repo_root/type0/instrument_genaspen.py" "$hip_generator"
"$python_bin" "$repo_root/type0/instrument_genaspen.py" --response-durations-only "$julia_generator"
"$python_bin" "$repo_root/cross_impl_mi300a/patch_flattened_generator.py" "$hip_generator"
"$python_bin" "$repo_root/julia_amd/patch_general_symbol_normalization.py" "$julia_generator"
"$python_bin" "$repo_root/cross_impl_mi300a/patch_flattened_generator.py" "$julia_generator"
"$python_bin" "$repo_root/cross_impl_mi300a/patch_julia_aspen_retry.py" "$hip_generator"
"$python_bin" "$repo_root/cross_impl_mi300a/patch_julia_aspen_retry.py" "$julia_generator"
sed -i "s#/home/k43012/20260630_genaspen/0_julia/julia_aspen#$genaspen_work/julia_aspen#g" "$julia_generator"
sed -i "s#http://127.0.0.1:11435#http://127.0.0.1:$ollama_port#g; s#http://localhost:11434#http://127.0.0.1:$ollama_port#g" \
    "$hip_generator" "$julia_generator"
"$python_bin" -m py_compile "$hip_generator" "$julia_generator"
cp "$hip_generator" "$julia_generator" "$result/input_snapshot/"

"$python_bin" "$repo_root/type6_7/patch_prediction_sources.py" "$genaspen_work"
"$python_bin" "$repo_root/cross_impl_mi300a/patch_native_dedicated_routes.py" \
    "$genaspen_work" --family "$GEN_FAMILY"
cp "$genaspen_work/aspen/tools/prediction/gpu_runtime_prediction.cpp" \
   "$genaspen_work/aspen/tools/prediction/gpu_power_prediction.cpp" \
   "$result/input_snapshot/"
make -C "$genaspen_work/aspen/tools/prediction" TOPDIR="$genaspen_work/aspen" -B \
    flop_prediction load_prediction store_prediction gpu_runtime_prediction \
    gpu_power_prediction > "$result/compile/aspen_tools.log" 2>&1

echo '=== Prepare AMD HIP/Julia source bundles from GH1 sources ==='
prepared="$PBSWRAP_WORK/prepared"
export PYTHONPATH="$repo_root/cross_impl_mi300a:$genaspen_work:$genaspen_work/src"
export PYTHONDONTWRITEBYTECODE=1 UV_PYTHON_DOWNLOADS=never
"$python_bin" "$repo_root/cross_impl_mi300a/prepare_native_route_sources.py" \
    --language "$GEN_LANGUAGE" --family "$GEN_FAMILY" \
    --reference "$repo_root/cross_impl_mi300a/gh1_reference" \
    --fmo-contexts "$repo_root/cross_impl_mi300a/application_context/gh1_c1_n58" \
    --output "$prepared"
if [[ "$GEN_LANGUAGE" == hip ]]; then
    export ROCM_PATH="$(hipconfig --rocmpath)"
    "$python_bin" - "$prepared/cases.json" "$ROCM_PATH/bin/hipify-perl" <<'PY'
import json, pathlib, subprocess, sys
manifest, hipify = pathlib.Path(sys.argv[1]), sys.argv[2]
cases = json.loads(manifest.read_text())
for case in cases:
    source = pathlib.Path(case["source"])
    target = source.with_suffix(".hip")
    completed = subprocess.run([hipify, str(source)], capture_output=True, text=True, check=True)
    target.write_text(completed.stdout, encoding="utf-8")
    case["source"] = str(target)
manifest.write_text(json.dumps(cases, indent=2) + "\n")
PY
fi
cp -a "$prepared" "$result/input_snapshot/prepared_sources"

if [[ -n "$GEN_REUSE_JOB" ]]; then
    reuse_archive="$PBSWRAP_DATA/runs/${GEN_REUSE_JOB}.pbs/work/summary/native_route_${GEN_LANGUAGE}_${GEN_FAMILY}_${GEN_REUSE_JOB}.tar.gz"
    [[ -s "$reuse_archive" ]] || { echo "missing reuse archive: $reuse_archive" >&2; exit 1; }
    mkdir -p "$PBSWRAP_WORK/reuse_generation"
    tar -C "$PBSWRAP_WORK/reuse_generation" -xzf "$reuse_archive"
    reuse_root="$PBSWRAP_WORK/reuse_generation/native_route_${GEN_LANGUAGE}_${GEN_FAMILY}_${GEN_REUSE_JOB}"
    cp -a "$reuse_root/generation/models/." "$result/generation/models/"
    printf '%s\n' \
        "Reused only Sirius AMD-generated application models from PBS job ${GEN_REUSE_JOB}; no GH1 Aspen model was used." \
        > "$result/input_snapshot/reuse_generation_policy.txt"
fi

echo '=== Create one context-bound config per case ==='
mkdir -p "$genaspen_work/examples/application_context" \
    "$genaspen_work/examples/hip/application_context" \
    "$genaspen_work/julia_aspen" \
    "$genaspen_work/result_agentic_workflow/generation_debug"
"$python_bin" - "$prepared/cases.json" "$genaspen_work/examples" \
    "$GEN_LANGUAGE" <<'PY'
import json, pathlib, shutil, sys
manifest, examples, language = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]
for case in json.loads(manifest.read_text()):
    key = case["key"]
    context = pathlib.Path(case["context"])
    for target in (
        examples / "application_context" / f"{key}.json",
        examples / "hip/application_context" / f"{key}.json",
    ):
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(context, target)
    config = {
        key: {
            "kernel_file": case["source"], "n": case["model_n"],
            "device": "amd_mi300a", "metrics": ["flops", "loads", "stores"],
            "prompt_profile": case["prompt_profile"],
            "use_shared_machine_model": True,
        }
    }
    path = examples / f"inputs_{key}_{language}.json"
    path.write_text(json.dumps(config, indent=2) + "\n")
PY
cp -a "$genaspen_work/examples/application_context" "$result/input_snapshot/"
cp "$genaspen_work/examples/"inputs_*_"$GEN_LANGUAGE".json "$result/input_snapshot/"

export PATH="$stage_root/bin:$ollama_source/bin:$PATH"
export OLLAMA_MODELS="$ollama_models" OLLAMA_HOST="127.0.0.1:$ollama_port"
export OLLAMA_IGPU_ENABLE=1 OLLAMA_CONTEXT_LENGTH=32768 OLLAMA_KEEP_ALIVE=-1
export OLLAMA_LOAD_TIMEOUT=15m
export NO_PROXY=localhost,127.0.0.1,::1 no_proxy=localhost,127.0.0.1,::1

echo '=== Start local LLM and regenerate models on AMD ==='
ollama serve > "$result/logs/ollama.log" 2>&1 & ollama_pid=$!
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

if [[ "$GEN_EVALUATE_ONLY" == 1 ]]; then
    : > "$PBSWRAP_WORK/case_keys.txt"
else
    "$python_bin" - "$prepared/cases.json" "$GEN_KEYS" <<'PY' > "$PBSWRAP_WORK/case_keys.txt"
import json, pathlib, re, sys
cases = json.loads(pathlib.Path(sys.argv[1]).read_text())
available = [item["key"] for item in cases]
requested = [value for value in re.split(r"[:,]", sys.argv[2]) if value]
unknown = sorted(set(requested) - set(available))
if unknown:
    raise SystemExit(f"unknown GEN_KEYS: {unknown}")
for key in requested or available:
    print(key)
PY
fi
cp "$PBSWRAP_WORK/case_keys.txt" "$result/input_snapshot/regenerated_keys.txt"
generation_failures=0
while IFS= read -r key; do
    echo "--- generate $GEN_LANGUAGE $GEN_FAMILY $key ---"
    rm -rf "$genaspen_work/result_agentic_workflow/generation_debug"/* \
           "$genaspen_work/julia_aspen/generation_debug"/*
    rm -f "$genaspen_work/julia_aspen"/*.aspen
    rm -f /work/CSPP/ohara_803/20261120_amd_genaspen/aspen_models/*.aspen
    stdout="$result/logs/generate_${key}.stdout.txt"
    stderr="$result/logs/generate_${key}.stderr.txt"
    if [[ "$GEN_LANGUAGE" == hip ]]; then
        generator="src/agenticGenASPEN/agenticGenASPEN_cot.py"
    else
        generator="src/agenticGenASPEN/agenticGenASPEN_cot_julia.py"
    fi
    set +e
    "$python_bin" "$repo_root/type0/run_logged_command.py" \
        --stage "generate_${GEN_LANGUAGE}_${key}" \
        --timing-jsonl "$result/timings/generation.jsonl" \
        --stdout "$stdout" --stderr "$stderr" --cwd "$genaspen_work" -- \
        "$uv_bin" run --no-sync "$generator" --ollama --kernel "$key" \
        --config "examples/inputs_${key}_${GEN_LANGUAGE}.json" </dev/null
    rc=$?
    set -e
    if [[ "$rc" -ne 0 ]]; then
        echo "$key,generator_returncode_$rc" >> "$result/generation/failures.csv"
        generation_failures=$((generation_failures + 1))
        continue
    fi
    destination="$result/generation/models/${key}.aspen"
    set +e
    "$python_bin" - "$genaspen_work" "$GEN_LANGUAGE" "$destination" <<'PY'
import pathlib, shutil, sys
root, language, destination = pathlib.Path(sys.argv[1]), sys.argv[2], pathlib.Path(sys.argv[3])
if language == "hip":
    candidates = list(pathlib.Path(
        "/work/CSPP/ohara_803/20261120_amd_genaspen/aspen_models"
    ).glob("*.aspen"))
    if not candidates:
        candidates = list((root / "result_agentic_workflow/generation_debug").glob("**/application_model.aspen"))
else:
    candidates = [p for p in (root / "julia_aspen").glob("*.aspen") if "generation_debug" not in str(p)]
    if not candidates:
        candidates = list((root / "julia_aspen/generation_debug").glob("*.aspen"))
if not candidates:
    raise SystemExit("generated Aspen model missing")
source = max(candidates, key=lambda p: p.stat().st_mtime_ns)
destination.parent.mkdir(parents=True, exist_ok=True)
shutil.copy2(source, destination)
print(source)
PY
    copy_rc=$?
    set -e
    if [[ "$copy_rc" -ne 0 ]]; then
        echo "$key,model_output_missing" >> "$result/generation/failures.csv"
        generation_failures=$((generation_failures + 1))
        continue
    fi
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
    cp -a "$genaspen_work/result_agentic_workflow/generation_debug/." "$debug_destination/" 2>/dev/null || true
    cp -a "$genaspen_work/julia_aspen/generation_debug/." "$debug_destination/" 2>/dev/null || true
done < "$PBSWRAP_WORK/case_keys.txt"

kill "$ollama_pid" 2>/dev/null || true
wait "$ollama_pid" 2>/dev/null || true
ollama_pid=""

echo '=== Run native runtime and power predictors through GH1 Type routes ==='
set +e
"$python_bin" "$repo_root/cross_impl_mi300a/evaluate_native_route_models.py" \
    --implementation "$GEN_LANGUAGE" --family "$GEN_FAMILY" \
    --cases "$prepared/cases.json" --models "$result/generation/models" \
    --expected-routes "$repo_root/cross_impl_mi300a/expected_native_routes.json" \
    --measurements "$measurements" --calibration "$calibration" \
    --base-machine "$base_machine" --sparse-runtime-machine "$hip_base" \
    --genaspen "$genaspen_work" \
    --output "$result/evaluation" 2>&1 | tee "$result/logs/evaluate_native_routes.log"
evaluation_rc=${PIPESTATUS[0]}
set -e

generated_count="$(find "$result/generation/models" -type f -name '*.aspen' | wc -l)"
expected_count="$("$python_bin" -c 'import json,sys; print(len(json.load(open(sys.argv[1]))))' "$prepared/cases.json")"
"$python_bin" - "$result" "$repo_commit" "$PBS_JOBID" "$GEN_LANGUAGE" \
    "$GEN_FAMILY" "$generated_count" "$expected_count" "$generation_failures" \
    "$evaluation_rc" "$job_started" <<'PY'
import pathlib, sys, time
(root, commit, job, language, family, generated, expected, failures,
 evaluation_rc, started) = sys.argv[1:]
root = pathlib.Path(root)
lines = [
    "# Native-route AMD regeneration execution log", "",
    f"- PBS job: `{job}`", f"- Git commit: `{commit}`",
    f"- Panel: `{language}:{family}`",
    f"- Generated models: `{generated}/{expected}`",
    f"- Generation failures: `{failures}`", f"- Evaluation return code: `{evaluation_rc}`",
    f"- Elapsed seconds: `{int(time.time()) - int(started)}`", "",
    "The application models were regenerated from HIP/Julia source on Sirius.",
    "No saved GH1 Aspen application model was used and no generated Aspen model was directly edited.",
]
(root / "EXECUTION_LOG.md").write_text("\n".join(lines) + "\n")
PY
find "$result" -type f -exec sha256sum {} + > "$result/SHA256SUMS.txt"

if [[ "$GEN_FAMILY" == xscg ]]; then
    [[ "$generated_count" -eq "$expected_count" && "$generation_failures" -eq 0 && "$evaluation_rc" -eq 0 ]] || exit 1
else
    # FMO generation failure is an admissible experimental result; any generated
    # model must still pass the native-route audit.
    [[ "$evaluation_rc" -eq 0 ]] || exit "$evaluation_rc"
fi
status=SUCCESS
echo "NATIVE_ROUTE_PANEL_SUCCESS language=$GEN_LANGUAGE family=$GEN_FAMILY generated=$generated_count/$expected_count failures=$generation_failures"
