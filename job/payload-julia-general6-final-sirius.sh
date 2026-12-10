#!/bin/bash
set -euo pipefail

#PBSWRAP MODULE rocm/7.2.0

REPO_URL="https://github.com/ohara803/amd-genaspen.git"
STAGE_NAME="pbswrap_stage_type0_20261125"
: "${GENERAL6_MODEL_JOBS:?set GENERAL6_MODEL_JOBS to comma- or colon-separated model job IDs}"

cd "$PBSWRAP_WORK"
stage_root="$PBSWRAP_SRC/$STAGE_NAME"
genaspen_source="$stage_root/genaspen"
uv_bin="$stage_root/bin/uv"
python_dist="$stage_root/python"
job_number="${PBS_JOBID%%.*}"
result="$PBSWRAP_WORK/julia_general6_final_${job_number}"
genaspen_work="$PBSWRAP_WORK/genaspen_work"
summary="$PBSWRAP_WORK/summary"
mkdir -p "$result"/{input_snapshot,generation,logs,models/julia,timings} "$summary"
exec > >(tee "$summary/run.log") 2>&1

status=FAILED
cleanup() {
    set +e
    printf '%s\n' "$status" > "$summary/JOB_STATUS.txt"
    cp "$summary/run.log" "$result/logs/job.log" 2>/dev/null
    tar -C "$PBSWRAP_WORK" -czf \
        "$summary/julia_general6_final_${job_number}.tar.gz" \
        "$(basename "$result")"
}
trap cleanup EXIT

check_success() {
    local id="$1"
    local path="$PBSWRAP_DATA/runs/${id}.pbs/work/summary/JOB_STATUS.txt"
    [[ -s "$path" ]] || { echo "missing JOB_STATUS for $id" >&2; exit 1; }
    [[ "$(tr -d '\r\n' < "$path")" == SUCCESS ]] || {
        echo "upstream job $id was not successful" >&2
        exit 1
    }
}

baseline_job=53682
check_success "$baseline_job"
model_job_list="${GENERAL6_MODEL_JOBS//:/,}"
IFS=',' read -r -a model_jobs <<< "$model_job_list"
[[ "${#model_jobs[@]}" -ge 1 ]] || { echo "no model jobs supplied" >&2; exit 1; }
for id in "${model_jobs[@]}"; do
    check_success "$id"
done

git clone --depth 1 --branch main --single-branch "$REPO_URL" repo
repo_root="$PBSWRAP_WORK/repo"
git -C "$repo_root" rev-parse HEAD | tee "$result/input_snapshot/repo_commit.txt"

baseline_stage="$PBSWRAP_WORK/baseline"
model_stage="$PBSWRAP_WORK/model_inputs"
mkdir -p "$baseline_stage" "$model_stage"
baseline_archive="$PBSWRAP_DATA/runs/${baseline_job}.pbs/work/summary/julia_phase2_final_${baseline_job}.tar.gz"
[[ -s "$baseline_archive" ]] || { echo "missing baseline archive" >&2; exit 1; }
tar -xzf "$baseline_archive" -C "$baseline_stage"
baseline="$baseline_stage/julia_phase2_final_${baseline_job}"
for required in "$baseline/input_snapshot/combined_measurements.csv" \
                "$baseline/machine_model/amd_mi300a.aspen"; do
    [[ -s "$required" ]] || { echo "missing baseline input: $required" >&2; exit 1; }
done
cp "$baseline/input_snapshot/combined_measurements.csv" "$result/input_snapshot/"
cp "$baseline/machine_model/amd_mi300a.aspen" \
    "$result/input_snapshot/amd_mi300a.fixed_calibration.aspen"
printf '%s\n' \
    'Reused the completed 53682 MI300A calibration; this job evaluates only newly generated Julia-direct models.' \
    > "$result/input_snapshot/calibration_policy.txt"

printf 'job_id\tresult_directory\n' > "$result/input_snapshot/model_jobs.tsv"
for id in "${model_jobs[@]}"; do
    archives=("$PBSWRAP_DATA/runs/${id}.pbs/work/summary/"julia_mi300a_v2_models_*_${id}.tar.gz)
    [[ "${#archives[@]}" -eq 1 && -s "${archives[0]}" ]] || {
        echo "expected one model archive for $id, found ${archives[*]}" >&2
        exit 1
    }
    tar -xzf "${archives[0]}" -C "$model_stage"
    directory="$(basename "${archives[0]}" .tar.gz)"
    printf '%s\t%s\n' "$id" "$directory" >> "$result/input_snapshot/model_jobs.tsv"
    mkdir -p "$result/generation/$id"
    cp -a "$model_stage/$directory/logs" "$result/generation/$id/"
    cp -a "$model_stage/$directory/timings" "$result/generation/$id/"
    cp -a "$model_stage/$directory/input_snapshot" "$result/generation/$id/"
done

"$python_dist/bin/python3.13" - "$model_stage" "$result/models/julia" \
    "$result/input_snapshot/model_provenance.csv" <<'PY'
import csv, pathlib, shutil, sys

stage, destination, manifest = map(pathlib.Path, sys.argv[1:])
wanted = {"axpy", "copy", "dot", "gemv", "syr", "trmv"}
records = []
for source in sorted(stage.glob("julia_mi300a_v2_models_*")):
    kernels = (source / "input_snapshot/kernels.txt").read_text().split()
    methods = (source / "input_snapshot/model_methods.txt").read_text().strip()
    if methods != "julia":
        raise SystemExit(f"non-Julia method was requested in {source}: {methods}")
    for kernel in kernels:
        if kernel not in wanted:
            raise SystemExit(f"unexpected kernel in {source}: {kernel}")
        candidates = (
            source / "models/julia" / f"{kernel}_kernel.aspen",
            source / "models/julia" / f"{kernel}.aspen",
        )
        found = [path for path in candidates if path.is_file()]
        if len(found) != 1:
            raise SystemExit(f"expected one Julia model for {kernel}, found {found}")
        target = destination / f"{kernel}_kernel.aspen"
        if target.exists():
            raise SystemExit(f"duplicate generated model for {kernel}")
        shutil.copy2(found[0], target)
        commit = (source / "input_snapshot/repo_commit.txt").read_text().strip()
        records.append((kernel, source.name, found[0].name, commit))
if {record[0] for record in records} != wanted or len(records) != len(wanted):
    raise SystemExit(f"incomplete six-kernel coverage: {records}")
with manifest.open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(("kernel", "source_result", "source_model", "repo_commit"))
    writer.writerows(sorted(records))
PY

mkdir -p "$genaspen_work/kernels"
for item in aspen src llm_assistants examples cache paper; do
    cp -a "$genaspen_source/$item" "$genaspen_work/"
done
cp "$genaspen_source/config.py" "$genaspen_source/pyproject.toml" \
    "$genaspen_source/uv.lock" "$genaspen_work/"
cp "$genaspen_source/kernels/kernel_pairs.yaml" \
    "$genaspen_source/kernels/run_kernel_size_energy_julia.py" \
    "$genaspen_work/kernels/"
mkdir -p "$genaspen_work/.venv/bin"
ln -s "$python_dist/bin/python3.13" "$genaspen_work/.venv/bin/python"
ln -s python "$genaspen_work/.venv/bin/python3"
ln -s python "$genaspen_work/.venv/bin/python3.13"
ln -s "$genaspen_source/.venv/lib" "$genaspen_work/.venv/lib"
cp "$genaspen_source/.venv/pyvenv.cfg" "$genaspen_work/.venv/pyvenv.cfg"
sed -i "s#^home =.*#home = $python_dist/bin#" "$genaspen_work/.venv/pyvenv.cfg"

cp -a "$result/models/julia" "$genaspen_work/julia_aspen"
sed -i "s#/home/k43012/20260630_genaspen/0_julia/julia_aspen#$genaspen_work/julia_aspen#g" \
    "$genaspen_work/kernels/run_kernel_size_energy_julia.py"
cp "$result/input_snapshot/amd_mi300a.fixed_calibration.aspen" \
    "$genaspen_work/aspen/models/machine/sockets/amd_mi300a.aspen"

patch -p1 -d "$genaspen_work" < "$repo_root/type1_5/runtime_type3_multiplier.patch"
"$genaspen_work/.venv/bin/python" \
    "$repo_root/type6_7/patch_prediction_sources.py" "$genaspen_work"
make -C "$genaspen_work/aspen/tools/prediction" \
    TOPDIR="$genaspen_work/aspen" -B \
    gpu_runtime_prediction gpu_power_prediction \
    > "$result/logs/build_prediction_tools.log" 2>&1

export PATH="$(dirname "$uv_bin"):$PATH"
export PYTHONPATH="$genaspen_work:$genaspen_work/src"
export PYTHONDONTWRITEBYTECODE=1 UV_PYTHON_DOWNLOADS=never
started="$(date +%s)"
"$genaspen_work/.venv/bin/python" \
    "$repo_root/julia_amd/evaluate_julia_general6.py" \
    --genaspen "$genaspen_work" \
    --models "$result/models/julia" \
    --measurements "$result/input_snapshot/combined_measurements.csv" \
    --machine "$result/input_snapshot/amd_mi300a.fixed_calibration.aspen" \
    --output "$result" --uv "$uv_bin" \
    2>&1 | tee "$result/logs/evaluation.log"
printf '{"stage":"julia_only_evaluation","elapsed_seconds":%d}\n' \
    "$(( $(date +%s) - started ))" > "$result/timings/final_stage.jsonl"

"$genaspen_work/.venv/bin/python" - "$result/generation" \
    "$result/generation_token_time_summary.json" <<'PY'
import json, pathlib, re, sys
root, output = map(pathlib.Path, sys.argv[1:])
commands = []
for path in root.rglob("commands.jsonl"):
    for line in path.read_text().splitlines():
        if line.strip():
            commands.append(json.loads(line))
metadata = []
for path in root.rglob("*_metadata.json"):
    try:
        metadata.append(json.loads(path.read_text()))
    except Exception:
        pass
summary = {
    "method": "julia",
    "command_records": len(commands),
    "command_elapsed_seconds": sum(float(row.get("elapsed_seconds", 0)) for row in commands),
    "metadata_records": len(metadata),
    "prompt_tokens": sum(int(row.get("prompt_eval_count") or row.get("prompt_tokens") or 0) for row in metadata),
    "completion_tokens": sum(int(row.get("eval_count") or row.get("completion_tokens") or 0) for row in metadata),
    "metadata_elapsed_seconds": sum(float(row.get("elapsed_seconds") or 0) for row in metadata),
}
output.write_text(json.dumps(summary, indent=2) + "\n")
PY
"$genaspen_work/.venv/bin/python" \
    "$repo_root/julia_amd/summarize_ollama_generation.py" \
    --generation-root "$result/generation" --output-root "$result"

for required in "$result/evaluation/mape_summary.csv" \
                "$result/static_audit/per_model.csv" \
                "$result/generation_token_time_summary.json" \
                "$result/generation_token_time_by_kernel.csv"; do
    [[ -s "$required" ]] || { echo "missing output: $required" >&2; exit 1; }
done
find "$result" -type f ! -name SHA256SUMS.txt -exec sha256sum {} + \
    > "$result/SHA256SUMS.txt"
status=SUCCESS
echo JULIA_GENERAL6_FINAL_SUCCESS
