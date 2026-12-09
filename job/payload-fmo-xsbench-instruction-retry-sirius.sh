#!/bin/bash
set -euo pipefail

#PBSWRAP MODULE rocm/7.2.0

REPO_URL="https://github.com/ohara803/amd-genaspen.git"
STAGE_NAME="pbswrap_stage_type0_20261125"
JULIA_STAGE_NAME="julia_stage_20261209"

cd "$PBSWRAP_WORK"
stage_root="$PBSWRAP_SRC/$STAGE_NAME"
genaspen_source="$stage_root/genaspen"
ollama_source="$stage_root/ollama-v0321"
ollama_models="$stage_root/ollama-models"
uv_bin="$stage_root/bin/uv"
python_dist="$stage_root/python"
julia_stage="$PBSWRAP_DATA/$JULIA_STAGE_NAME"
julia_bin="$julia_stage/julia-1.12.7/bin/julia"
smoke_root="$PBSWRAP_DATA/runs/53571.pbs/work"
job_number="${PBS_JOBID%%.*}"
result="$PBSWRAP_WORK/fmo_xsbench_instruction_retry_${job_number}"
summary="$PBSWRAP_WORK/summary"
mkdir -p "$result"/{input_snapshot/instructions,logs,timings,generation/models,evaluation,measurement} "$summary"
exec > >(tee "$summary/run.log") 2>&1

status=FAILED
ollama_pid=""
ollama_warmed=0
job_started="$(date +%s)"
cleanup() {
    set +e
    [[ -n "$ollama_pid" ]] && kill "$ollama_pid" 2>/dev/null
    [[ -n "$ollama_pid" ]] && wait "$ollama_pid" 2>/dev/null
    printf '%s\n' "$status" > "$summary/JOB_STATUS.txt"
    cp "$summary/run.log" "$result/logs/job.log" 2>/dev/null
    tar -C "$PBSWRAP_WORK" -czf "$summary/fmo_xsbench_instruction_retry_${job_number}.tar.gz" \
        "$(basename "$result")"
}
trap cleanup EXIT

for required in "$genaspen_source" "$ollama_source/bin/ollama" "$ollama_models" \
    "$uv_bin" "$python_dist/bin/python3.13" "$julia_bin" \
    "$smoke_root/julia_project/Manifest.toml"; do
    [[ -e "$required" ]] || { echo "missing staged input: $required" >&2; exit 1; }
done

git clone --depth 1 --branch main --single-branch "$REPO_URL" repo
repo_root="$PBSWRAP_WORK/repo"
repo_commit="$(git -C "$repo_root" rev-parse HEAD)"
printf '%s\n' "$repo_commit" | tee "$result/input_snapshot/repo_commit.txt"
reference="$repo_root/cross_impl_mi300a/gh1_reference"
instruction_addendum="$repo_root/cross_impl_mi300a/fmo_xsbench_instruction_amd_v2.md"
fmo_context="$repo_root/cross_impl_mi300a/application_context/fmo_direct.json"
measurements="$result/measurement/measurements.csv"
cp "$repo_root/cross_impl_mi300a/reuse/measurements_53615.csv" "$measurements"
printf '%s  %s\n' \
    'a6aaf1881e368a78890860f9e435890cedc0198e89c9f2c443f13fae60f0f80a' \
    "$measurements" | sha256sum -c -
cp "$instruction_addendum" "$fmo_context" "$result/input_snapshot/"

export ROCM_PATH="$(hipconfig --rocmpath)"
export JULIA_DEPOT_PATH="$PBSWRAP_WORK/julia_depot:$smoke_root/julia_depot"
mkdir -p "$PBSWRAP_WORK/julia_project" "$PBSWRAP_WORK/julia_depot"
cp "$repo_root/julia_amd/Project.toml" "$repo_root/julia_amd/LocalPreferences.toml" \
    "$PBSWRAP_WORK/julia_project/"
cp "$smoke_root/julia_project/Manifest.toml" "$PBSWRAP_WORK/julia_project/"

echo '=== Create helper-complete HIP and Julia analysis sources ==='
stage_started="$(date +%s)"
ports="$PBSWRAP_WORK/ports"
sources="$PBSWRAP_WORK/generation_sources"
"$python_dist/bin/python3.13" "$repo_root/cross_impl_mi300a/prepare_julia_ports.py" \
    --reference "$reference" --output "$ports/julia"
mkdir -p "$sources"
"$python_dist/bin/python3.13" - "$reference" "$ports" "$sources" <<'PY'
import pathlib, sys
reference, ports, out = map(pathlib.Path, sys.argv[1:])
cuda = reference / "fmo/cuda_snapshot"
fmo_cuda = (cuda / "static_mixed.cuh").read_text() + "\n" + (
    cuda / "gpu_twoint_direct_ssss_static_mixed.cu").read_text()
(out / "fmo_direct.cu").write_text(fmo_cuda)
(out / "xsbench.cu").write_text(
    (reference / "xscg/generation_sources/xsbench_kernel.cu").read_text()
)
fmo_julia = (ports / "julia/fmo/common_mixed.jl").read_text() + "\n" + (
    ports / "julia/fmo/gpu_twoint_direct_ssss_static_mixed_kernel.jl").read_text()
(out / "fmo_direct.jl").write_text(fmo_julia)
(out / "xsbench.jl").write_text(
    (ports / "julia/xscg/kernel_only/xsbench_kernel.jl").read_text()
)
PY
"$ROCM_PATH/bin/hipify-perl" "$sources/fmo_direct.cu" > "$sources/fmo_direct.hip"
"$ROCM_PATH/bin/hipify-perl" "$sources/xsbench.cu" > "$sources/xsbench.hip"
find "$sources" -type f -exec sha256sum {} + > "$result/input_snapshot/generation_source_SHA256SUMS.txt"
printf '{"stage":"source_bundle","elapsed_seconds":%d}\n' "$(( $(date +%s)-stage_started ))" \
    >> "$result/timings/stages.jsonl"

echo '=== Create isolated GenASPEN workspace and minimally extended prompts ==='
stage_started="$(date +%s)"
genaspen_work="$PBSWRAP_WORK/genaspen_work"
mkdir -p "$genaspen_work/kernels"
for item in aspen src llm_assistants examples cache paper; do
    cp -a "$genaspen_source/$item" "$genaspen_work/"
done
cp "$genaspen_source/config.py" "$genaspen_source/pyproject.toml" "$genaspen_source/uv.lock" "$genaspen_work/"
mkdir -p "$genaspen_work/.venv/bin"
ln -s "$python_dist/bin/python3.13" "$genaspen_work/.venv/bin/python"
ln -s python "$genaspen_work/.venv/bin/python3"
ln -s python "$genaspen_work/.venv/bin/python3.13"
ln -s "$genaspen_source/.venv/lib" "$genaspen_work/.venv/lib"
cp "$genaspen_source/.venv/pyvenv.cfg" "$genaspen_work/.venv/pyvenv.cfg"
sed -i "s#^home =.*#home = $python_dist/bin#" "$genaspen_work/.venv/pyvenv.cfg"
python_bin="$genaspen_work/.venv/bin/python"

"$python_bin" - "$genaspen_work" "$instruction_addendum" "$result/input_snapshot/instructions" <<'PY'
import difflib, pathlib, sys
root, addendum, snapshot = map(pathlib.Path, sys.argv[1:])
snapshot.mkdir(parents=True, exist_ok=True)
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
    target_name = source.stem + "_fmo_xsbench_amd_v2.md"
    target = source.with_name(target_name)
    old = source.read_text()
    new = old.rstrip() + "\n\n" + addendum.read_text()
    target.write_text(new)
    (snapshot / target_name).write_text(new)
    diff = "".join(difflib.unified_diff(
        old.splitlines(True), new.splitlines(True),
        fromfile=name, tofile=target_name,
    ))
    (snapshot / f"{source.stem}.diff").write_text(diff)
    mapping[name] = target_name

for script_name in ("agenticGenASPEN_cot.py", "agenticGenASPEN_cot_julia.py"):
    script = root / "src/agenticGenASPEN" / script_name
    text = script.read_text()
    for old, new in mapping.items():
        text = text.replace(f'"{old}"', f'"{new}"')
    script.write_text(text)
    if "_fmo_xsbench_amd_v2.md" not in text:
        raise SystemExit(f"instruction patch not applied to {script}")
PY

mkdir -p "$genaspen_work/julia_aspen" "$genaspen_work/result_agentic_workflow/generation_debug"
sed -i "s#/home/k43012/20260630_genaspen/0_julia/julia_aspen#$genaspen_work/julia_aspen#g" \
    "$genaspen_work/src/agenticGenASPEN/agenticGenASPEN_cot_julia.py"
"$python_bin" "$repo_root/type0/instrument_genaspen.py" \
    "$genaspen_work/src/agenticGenASPEN/agenticGenASPEN_cot.py"
"$python_bin" "$repo_root/type0/instrument_genaspen.py" --response-durations-only \
    "$genaspen_work/src/agenticGenASPEN/agenticGenASPEN_cot_julia.py"
sed -i 's#http://127.0.0.1:11435#http://127.0.0.1:11434#g' \
    "$genaspen_work/src/agenticGenASPEN/agenticGenASPEN_cot.py"
"$python_bin" -m py_compile \
    "$genaspen_work/src/agenticGenASPEN/agenticGenASPEN_cot.py" \
    "$genaspen_work/src/agenticGenASPEN/agenticGenASPEN_cot_julia.py"
cp "$genaspen_work/src/agenticGenASPEN"/agenticGenASPEN_cot*.py "$result/input_snapshot/"

make -C "$genaspen_work/aspen/tools/prediction" TOPDIR="$genaspen_work/aspen" -B \
    flop_prediction load_prediction store_prediction > "$result/logs/aspen_tools_build.log" 2>&1

"$python_bin" - "$sources" "$reference" "$fmo_context" "$genaspen_work/examples" <<'PY'
import json, pathlib, shutil, sys
sources, reference, fmo_context, examples = map(pathlib.Path, sys.argv[1:])
xs_context = reference / "xscg/generation_cases/cuda_direct/xsbench_n1400000000/config/application_context/xsbench.json"
common = {"device":"amd_mi300a", "metrics":["flops","loads","stores","runtime"],
          "prompt_profile":"lulesh", "use_shared_machine_model":True}
fmo_n = 1464616
cases = {
    "hip": {
        "inputs_fmo_direct.json": {"direct": {"kernel_file":str(sources/"fmo_direct.hip"), "n":fmo_n,
            "app_output_path":str(examples.parent/"amd_generated/hip_fmo_direct.aspen"), **common}},
        "inputs_xsbench.json": {"xsbench": {"kernel_file":str(sources/"xsbench.hip"), "n":134217728,
            "app_output_path":str(examples.parent/"amd_generated/hip_xsbench.aspen"), **common}},
    },
    "julia": {
        "inputs_fmo_direct.json": {"direct": {"kernel_file":str(sources/"fmo_direct.jl"), "n":fmo_n,
            "app_output_path":str(examples.parent/"amd_generated/julia_fmo_direct.aspen"), **common}},
        "inputs_xsbench.json": {"xsbench": {"kernel_file":str(sources/"xsbench.jl"), "n":134217728,
            "app_output_path":str(examples.parent/"amd_generated/julia_xsbench.aspen"), **common}},
    },
}
for language, configs in cases.items():
    base = examples / language
    context = base / "application_context"
    context.mkdir(parents=True, exist_ok=True)
    shutil.copy2(fmo_context, context / "fmo_direct.json")
    shutil.copy2(xs_context, context / "xsbench.json")
    for name, value in configs.items():
        (base / name).write_text(json.dumps(value, indent=2) + "\n")
PY
cp -a "$genaspen_work/examples/hip" "$genaspen_work/examples/julia" "$result/input_snapshot/"
printf '{"stage":"workspace_and_instruction","elapsed_seconds":%d}\n' "$(( $(date +%s)-stage_started ))" \
    >> "$result/timings/stages.jsonl"

export PATH="$stage_root/bin:$ollama_source/bin:$PATH"
export PYTHONPATH="$genaspen_work:$genaspen_work/src" PYTHONDONTWRITEBYTECODE=1 UV_PYTHON_DOWNLOADS=never
export OLLAMA_MODELS="$ollama_models" OLLAMA_HOST=127.0.0.1:11434 OLLAMA_IGPU_ENABLE=1
export OLLAMA_CONTEXT_LENGTH=16384 OLLAMA_KEEP_ALIVE=-1
export NO_PROXY=localhost,127.0.0.1,::1 no_proxy=localhost,127.0.0.1,::1

start_ollama() {
    if [[ -z "$ollama_pid" ]] || ! kill -0 "$ollama_pid" 2>/dev/null; then
        ollama serve >> "$result/logs/ollama.log" 2>&1 & ollama_pid=$!
        ollama_warmed=0
        local ready=0
        for _ in $(seq 1 90); do
            if curl --noproxy '*' -fsS http://127.0.0.1:11434/api/version \
                > "$result/input_snapshot/ollama_version.json" 2>/dev/null; then
                ready=1; break
            fi
            kill -0 "$ollama_pid" 2>/dev/null || break
            sleep 2
        done
        [[ "$ready" == 1 ]]
    fi
    if [[ "$ollama_warmed" -eq 0 ]]; then
        curl --noproxy '*' -fsS --max-time 300 \
            -H 'Content-Type: application/json' \
            -d '{"model":"gpt-oss:120b","prompt":"Return OK.","stream":false,"options":{"num_predict":1}}' \
            http://127.0.0.1:11434/api/generate \
            > "$result/input_snapshot/ollama_warmup.json"
        ollama_warmed=1
    fi
}

collect_generated() {
    local method="$1" destination="$2"
    "$python_bin" - "$genaspen_work" "$method" "$destination" <<'PY'
import pathlib, shutil, sys
root, method, destination = pathlib.Path(sys.argv[1]), sys.argv[2], pathlib.Path(sys.argv[3])
if method == "cuda_direct":
    found = list((root / "result_agentic_workflow/generation_debug").glob("**/application_model.aspen"))
else:
    found = list((root / "julia_aspen").glob("*.aspen"))
if not found:
    raise SystemExit("generated model missing")
source = max(found, key=lambda path: path.stat().st_mtime_ns)
destination.parent.mkdir(parents=True, exist_ok=True)
shutil.copy2(source, destination)
print(source)
PY
}

echo '=== Generate four corrected representative models ==='
stage_started="$(date +%s)"
generation_status="$result/generation/status.csv"
printf 'method,kernel,context_loaded,instruction_loaded,command_returncode,model_copied,model_parser_valid\n' \
    > "$generation_status"
for method in cuda_direct julia_direct; do
    for key in direct xsbench; do
        start_ollama
        if [[ "$method" == cuda_direct ]]; then
            script=agenticGenASPEN_cot.py
            language=hip
        else
            script=agenticGenASPEN_cot_julia.py
            language=julia
        fi
        if [[ "$key" == direct ]]; then
            config="examples/$language/inputs_fmo_direct.json"
            destination="$result/generation/models/$method/fmo_direct.aspen"
        else
            config="examples/$language/inputs_xsbench.json"
            destination="$result/generation/models/$method/xscg_XSBENCH_lookup.aspen"
        fi
        stdout="$result/logs/generate_${method}_${key}.stdout"
        stderr="$result/logs/generate_${method}_${key}.stderr"
        set +e
        "$python_bin" "$repo_root/type0/run_logged_command.py" \
            --stage "generate_${method}_${key}" --timing-jsonl "$result/timings/generation.jsonl" \
            --stdout "$stdout" --stderr "$stderr" --cwd "$genaspen_work" -- \
            "$uv_bin" run --no-sync "src/agenticGenASPEN/$script" --ollama --kernel "$key" --config "$config"
        command_status=$?
        collect_generated "$method" "$destination" > "$result/logs/collect_${method}_${key}.log" 2>&1
        copy_status=$?
        set -e
        context_loaded=0
        grep -q 'Loaded application context:' "$stdout" && context_loaded=1
        instruction_loaded=0
        grep -q '_fmo_xsbench_amd_v2.md' "$result/input_snapshot/$script" && instruction_loaded=1
        parser_valid=0
        if [[ "$copy_status" -eq 0 ]]; then
            validation_log="$result/logs/validate_${method}_${key}.log"
            validation_model="$result/generation/validation/${method}_${key}.aspen"
            if [[ "$key" == direct ]]; then validation_n=1464616; else validation_n=134217728; fi
            "$python_bin" - "$destination" "$validation_model" "$validation_n" <<'PY'
import pathlib, sys
source, destination, n = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]
destination.parent.mkdir(parents=True, exist_ok=True)
destination.write_text(source.read_text().replace("$SIZE", n))
PY
            set +e
            valid_status=0
            "$genaspen_work/aspen/tools/prediction/flop_prediction" "$validation_model" > "$validation_log" 2>&1
            [[ "$?" -eq 0 ]] || valid_status=1
            "$genaspen_work/aspen/tools/prediction/load_prediction" "$validation_model" >> "$validation_log" 2>&1
            [[ "$?" -eq 0 ]] || valid_status=1
            "$genaspen_work/aspen/tools/prediction/store_prediction" "$validation_model" >> "$validation_log" 2>&1
            [[ "$?" -eq 0 ]] || valid_status=1
            set -e
            [[ "$valid_status" -eq 0 ]] && parser_valid=1
        fi
        printf '%s,%s,%d,%d,%d,%d,%d\n' "$method" "$key" "$context_loaded" \
            "$instruction_loaded" "$command_status" "$(( copy_status == 0 ))" "$parser_valid" \
            >> "$generation_status"
    done
done
printf '{"stage":"model_generation","elapsed_seconds":%d}\n' "$(( $(date +%s)-stage_started ))" \
    >> "$result/timings/stages.jsonl"

mkdir -p "$result/generation/debug"
cp -a "$genaspen_work/result_agentic_workflow/generation_debug" \
    "$result/generation/debug/result_agentic_workflow" 2>/dev/null || true
cp -a "$genaspen_work/julia_aspen" "$result/generation/debug/julia_aspen" 2>/dev/null || true

echo '=== Recalibrate and evaluate corrected AMD models ==='
stage_started="$(date +%s)"
"$python_bin" "$repo_root/cross_impl_mi300a/calibrate_compare.py" \
    --measurements "$measurements" --reference "$reference" \
    --amd-models "$result/generation/models" --genaspen "$genaspen_work" \
    --output "$result/evaluation" 2>&1 | tee "$result/logs/calibrate_compare.log"

"$python_bin" - "$result" <<'PY'
import csv, json, pathlib, statistics, sys
root = pathlib.Path(sys.argv[1])
status = list(csv.DictReader((root / "generation/status.csv").open()))
performance = [r for r in csv.DictReader((root / "evaluation/performance_per_size.csv").open())
               if r["model_source"] == "amd"]
static = [r for r in csv.DictReader((root / "evaluation/static_generation_per_size.csv").open())
          if r["model_source"] == "amd"]

def write_csv(path, rows):
    if not rows: return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)

perf_groups = {}
for row in performance:
    key = (row["method"], row["family"], row["kernel"])
    perf_groups.setdefault(key, []).append(row)
perf_summary = []
for key, rows in sorted(perf_groups.items()):
    item = dict(zip(("method", "family", "kernel"), key)); item["points"] = len(rows)
    for metric in ("runtime", "power", "energy"):
        item[f"{metric}_MAPE_percent"] = statistics.mean(
            abs(float(r[f"predicted_{metric}"]) / float(r[f"actual_{metric}"]) - 1) * 100
            for r in rows)
    perf_summary.append(item)

static_groups = {}
for row in static:
    if row["metric"] not in ("flops", "mop_bytes"): continue
    key = (row["method"], row["family"], row["kernel"], row["metric"])
    static_groups.setdefault(key, []).append(float(row["APE_percent"]))
static_summary = []
for key, values in sorted(static_groups.items()):
    item = dict(zip(("method", "family", "kernel", "metric"), key))
    item.update(points=len(values), MAPE_percent=statistics.mean(values))
    static_summary.append(item)

write_csv(root / "evaluation/amd_performance_mape.csv", perf_summary)
write_csv(root / "evaluation/amd_static_mape.csv", static_summary)
audit = {
    "generation_attempts": len(status),
    "context_loaded": sum(int(r["context_loaded"]) for r in status),
    "instruction_loaded": sum(int(r["instruction_loaded"]) for r in status),
    "parser_valid": sum(int(r["model_parser_valid"]) for r in status),
    "amd_performance_rows": len(performance),
    "amd_static_rows": len(static),
    "static_max_selected_MAPE_percent": max((r["MAPE_percent"] for r in static_summary), default=None),
}
(root / "AUDIT.json").write_text(json.dumps(audit, indent=2) + "\n")
print(json.dumps(audit, indent=2))
if len(status) != 4 or audit["context_loaded"] != 4 or audit["instruction_loaded"] != 4:
    raise SystemExit("context/instruction audit failed")
if audit["parser_valid"] != 4:
    raise SystemExit("not all generated models are parser-valid")
if len(performance) != 12 or len(static) != 48:
    raise SystemExit("incomplete AMD evaluation")
if audit["static_max_selected_MAPE_percent"] > 5.0:
    raise SystemExit("FLOP/MOP MAPE exceeds 5 percent")
PY
printf '{"stage":"calibration_and_evaluation","elapsed_seconds":%d}\n' "$(( $(date +%s)-stage_started ))" \
    >> "$result/timings/stages.jsonl"

"$python_bin" - "$result" "$repo_commit" "$PBS_JOBID" "$job_started" <<'PY'
import csv, json, pathlib, sys, time
root, commit, job_id, started = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4])
status = list(csv.DictReader((root / "generation/status.csv").open()))
audit = json.loads((root / "AUDIT.json").read_text())
lines = [
    "# FMO / XSBench minimal-instruction retry", "",
    f"- PBS job: {job_id}", f"- Repository commit: {commit}",
    "- Status: SUCCESS", f"- Total elapsed seconds: {int(time.time()) - started}",
    "- XSBench application context: loaded for HIP and Julia",
    "- FMO application context: newly added and loaded for HIP and Julia",
    f"- Parser-valid generated models: {audit['parser_valid']}/4", "",
    "## Instruction change", "",
    "- The original prompt files were preserved.",
    "- New prompt copies append only fmo_xsbench_instruction_amd_v2.md.",
    "- The addendum requires helper expansion, empty JSON calls, no Aspen call syntax,",
    "  global-memory-only counting, and two XSBench NuclideGridPoint record loads per micro evaluation.",
]
(root / "EXECUTION_LOG.md").write_text("\n".join(lines) + "\n")
PY

find "$result" -type f -exec sha256sum {} + > "$result/SHA256SUMS.txt"
status=SUCCESS
echo FMO_XSBENCH_INSTRUCTION_RETRY_SUCCESS
