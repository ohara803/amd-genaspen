#!/bin/bash
set -euo pipefail

#PBSWRAP MODULE rocm/7.2.0

REPO_URL="https://github.com/ohara803/amd-genaspen.git"
STAGE_NAME="pbswrap_stage_type0_20261125"
: "${V2_MODEL_JOBS:?set V2_MODEL_JOBS to colon- or comma-separated model job IDs}"

cd "$PBSWRAP_WORK"
stage_root="$PBSWRAP_SRC/$STAGE_NAME"
genaspen_source="$stage_root/genaspen"
uv_bin="$stage_root/bin/uv"
python_dist="$stage_root/python"
job_number="${PBS_JOBID%%.*}"
result="$PBSWRAP_WORK/julia_mi300a_v2_final_${job_number}"
genaspen_work="$PBSWRAP_WORK/genaspen_work"
summary="$PBSWRAP_WORK/summary"
mkdir -p "$result"/{input_snapshot,generation,logs,models/julia,models/jlir_llm,timings} "$summary"
exec > >(tee "$summary/run.log") 2>&1

status=FAILED
cleanup() {
    set +e
    printf '%s\n' "$status" > "$summary/JOB_STATUS.txt"
    cp "$summary/run.log" "$result/logs/job.log" 2>/dev/null
    tar -C "$PBSWRAP_WORK" -czf "$summary/julia_mi300a_v2_final_${job_number}.tar.gz" \
        "$(basename "$result")"
}
trap cleanup EXIT

check_success() {
    local id="$1" path="$PBSWRAP_DATA/runs/${1}.pbs/work/summary/JOB_STATUS.txt"
    [[ -f "$path" ]] || { echo "missing JOB_STATUS for $id" >&2; exit 1; }
    [[ "$(tr -d '\r\n' < "$path")" == SUCCESS ]] || {
        echo "upstream job $id was not successful" >&2; exit 1;
    }
}
baseline_job=53682
check_success "$baseline_job"
v2_model_job_list="${V2_MODEL_JOBS//:/,}"
IFS=',' read -r -a v2_model_jobs <<< "$v2_model_job_list"
[[ "${#v2_model_jobs[@]}" -ge 4 ]] || {
    echo "expected at least four v2 model jobs, got: $V2_MODEL_JOBS" >&2
    exit 1
}
printf 'job_id\tjob_status\n' > "$result/input_snapshot/v2_upstream_status.tsv"
for id in "${v2_model_jobs[@]}"; do
    status_path="$PBSWRAP_DATA/runs/${id}.pbs/work/summary/JOB_STATUS.txt"
    [[ -f "$status_path" ]] || {
        echo "missing JOB_STATUS for model job $id" >&2
        exit 1
    }
    upstream_status="$(tr -d '\r\n' < "$status_path")"
    printf '%s\t%s\n' "$id" "$upstream_status" \
        >> "$result/input_snapshot/v2_upstream_status.tsv"
done

git clone --depth 1 --branch main --single-branch "$REPO_URL" repo
repo_root="$PBSWRAP_WORK/repo"
git -C "$repo_root" rev-parse HEAD | tee "$result/input_snapshot/repo_commit.txt"

baseline_stage="$PBSWRAP_WORK/baseline"
model_stage="$PBSWRAP_WORK/v2_model_inputs"
mkdir -p "$baseline_stage" "$model_stage"
baseline_archive="$PBSWRAP_DATA/runs/${baseline_job}.pbs/work/summary/julia_phase2_final_${baseline_job}.tar.gz"
[[ -s "$baseline_archive" ]] || { echo "missing baseline archive: $baseline_archive" >&2; exit 1; }
tar -xzf "$baseline_archive" -C "$baseline_stage"
baseline="$baseline_stage/julia_phase2_final_${baseline_job}"
for required in "$baseline/input_snapshot/combined_measurements.csv" \
                "$baseline/input_snapshot/amd_mi300a.base.aspen" \
                "$baseline/evaluation/mape_summary.csv" \
                "$baseline/static_audit/per_model.csv"; do
    [[ -s "$required" ]] || { echo "missing baseline input: $required" >&2; exit 1; }
done
cp "$baseline/input_snapshot/combined_measurements.csv" "$result/input_snapshot/"
cp "$baseline/input_snapshot/amd_mi300a.base.aspen" "$result/input_snapshot/"
cp "$baseline/evaluation/mape_summary.csv" "$result/input_snapshot/baseline_mape_summary.csv"
cp "$baseline/static_audit/per_model.csv" "$result/input_snapshot/baseline_static_per_model.csv"
cp -a "$baseline/models/julia/." "$result/models/julia/"
cp -a "$baseline/models/jlir_llm/." "$result/models/jlir_llm/"
measurement_args=(--measurement "$result/input_snapshot/combined_measurements.csv")

for id in "${v2_model_jobs[@]}"; do
    archives=("$PBSWRAP_DATA/runs/${id}.pbs/work/summary/"/julia_mi300a_v2_models_*_${id}.tar.gz)
    [[ "${#archives[@]}" -eq 1 && -s "${archives[0]}" ]] || {
        echo "expected one model archive for $id, found ${archives[*]}" >&2
        exit 1
    }
    archive="${archives[0]}"
    tar -xzf "$archive" -C "$model_stage"
    base="$(basename "$archive" .tar.gz)"
    source="$model_stage/$base"
    "$python_dist/bin/python3.13" - "$source" "$result" "$id" <<'PY'
import pathlib, shutil, sys
source, result = map(pathlib.Path, sys.argv[1:3])
job_id = sys.argv[3]
kernels = (source / "input_snapshot/kernels.txt").read_text().split()
records = []
for method in ("julia", "jlir_llm"):
    source_root = source / "models" / method
    target_root = result / "models" / method
    for kernel in kernels:
        bare = kernel.removeprefix("lulesh_")
        names = tuple(dict.fromkeys((
            f"{bare}.aspen", f"{kernel}.aspen",
            f"{bare}_kernel.aspen", f"{kernel}_kernel.aspen",
        )))
        found = [source_root / name for name in names if (source_root / name).is_file()]
        if len(found) > 1:
            raise SystemExit(f"{method} {kernel}: ambiguous v2 models: {found}")
        if not found:
            continue
        for name in names:
            path = target_root / name
            if path.is_file():
                path.unlink()
        if method == "julia" and not kernel.startswith("lulesh_"):
            destination = target_root / f"{kernel}_kernel.aspen"
        else:
            destination = target_root / f"{bare}.aspen"
        shutil.copy2(found[0], destination)
        records.append((method, kernel, job_id, found[0].name))
with (result / "input_snapshot/v2_overlay_models.tsv").open("a") as stream:
    for record in records:
        stream.write("\t".join(record) + "\n")
PY
    cp "$source/timings/commands.jsonl" "$result/generation/${id}_commands.jsonl"
    cp -a "$source/logs" "$result/generation/${id}_logs"
    cp -a "$source/input_snapshot/instructions" "$result/generation/${id}_instructions"
done

sanitization_audit="$result/input_snapshot/model_sanitization.jsonl"
find "$result/models/julia" "$result/models/jlir_llm" \
    -type f -name '*.aspen' -exec \
    "$python_dist/bin/python3.13" \
    "$repo_root/julia_amd/sanitize_aspen_model.py" \
    --audit "$sanitization_audit" {} +

"$python_dist/bin/python3.13" - "$result/input_snapshot/v2_overlay_models.tsv" \
    "$result/input_snapshot/model_provenance.csv" <<'PY'
import collections, csv, pathlib, sys
manifest, output = map(pathlib.Path, sys.argv[1:])
kernels = {
    "gelu", "spmv", "spmm", "lulesh_fill_sig", "lulesh_integrateStress",
    "lulesh_hgc", "lulesh_applyAccelerationBoundaryConditionsForNodes",
    "lulesh_calcVelocityForNodes", "lulesh_calcPositionForNodes",
    "lulesh_calcKinematicsForElems", "lulesh_fb",
    "lulesh_calcMonotonicQGradientsForElems",
}
expected = {(method, kernel) for method in ("julia", "jlir_llm") for kernel in kernels}
rows = []
for line in manifest.read_text().splitlines():
    if line.strip():
        method, kernel, job_id, filename = line.split("\t")
        rows.append((method, kernel, job_id, filename))
counts = collections.Counter((method, kernel) for method, kernel, _, _ in rows)
duplicates = sorted(key for key, count in counts.items() if count != 1)
missing = sorted(expected - set(counts))
extra = sorted(set(counts) - expected)
if missing or extra or duplicates:
    raise SystemExit(
        f"invalid v2 overlay coverage missing={missing} extra={extra} duplicates={duplicates}"
    )
by_kernel = {kernel: {} for kernel in kernels}
for method, kernel, job_id, filename in rows:
    by_kernel[kernel][method] = f"job={job_id};file={filename}"
with output.open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["kernel", "julia_model", "jlir_llm_model", "source_jobs"])
    for kernel in sorted(kernels):
        julia = by_kernel[kernel]["julia"]
        jlir = by_kernel[kernel]["jlir_llm"]
        jobs = ",".join(sorted({julia.split(";", 1)[0], jlir.split(";", 1)[0]}))
        writer.writerow([kernel, julia, jlir, jobs])
PY

julia_count="$(find "$result/models/julia" -type f -name '*.aspen' | wc -l)"
jlir_count="$(find "$result/models/jlir_llm" -type f -name '*.aspen' | wc -l)"
if [[ "$julia_count" -ne 31 || "$jlir_count" -ne 31 ]]; then
    echo "model count mismatch julia=$julia_count jlir=$jlir_count" >&2
    exit 1
fi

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

cp -a "$result/models/julia" "$genaspen_work/julia_aspen"
cp -a "$result/models/jlir_llm" "$genaspen_work/jlir_aspen"
sed -i "s#/home/k43012/20260630_genaspen/0_julia/julia_aspen#$genaspen_work/julia_aspen#g" \
    "$genaspen_work/kernels/run_kernel_size_energy_julia.py"
sed -i "s#/home/k43012/20260630_genaspen/0_julia/jlir_aspen#$genaspen_work/jlir_aspen#g" \
    "$genaspen_work/kernels/run_kernel_size_energy_jlir.py"

cp "$genaspen_work/aspen/models/machine/sockets/amd_mi300a.aspen" \
    "$result/input_snapshot/amd_mi300a.base.aspen"
patch -p1 -d "$genaspen_work" < "$repo_root/type1_5/runtime_type3_multiplier.patch"
"$genaspen_work/.venv/bin/python" \
    "$repo_root/type6_7/patch_prediction_sources.py" "$genaspen_work"
make -C "$genaspen_work/aspen/tools/prediction" \
    TOPDIR="$genaspen_work/aspen" -B gpu_runtime_prediction gpu_power_prediction

export PATH="$(dirname "$uv_bin"):$PATH"
export PYTHONPATH="$genaspen_work:$genaspen_work/src"
export PYTHONDONTWRITEBYTECODE=1 UV_PYTHON_DOWNLOADS=never
started="$(date +%s)"
set +e
"$genaspen_work/.venv/bin/python" \
    "$repo_root/julia_amd/calibrate_and_evaluate_phase2.py" \
    --repo "$repo_root" --genaspen "$genaspen_work" \
    --base-machine "$result/input_snapshot/amd_mi300a.base.aspen" \
    --julia-models "$genaspen_work/julia_aspen" \
    --jlir-models "$genaspen_work/jlir_aspen" \
    --gh1-static-summary "$repo_root/julia_amd/gh1_static_audit_summary_20261209.csv" \
    "${measurement_args[@]}" --output "$result" --uv "$uv_bin" \
    2>&1 | tee "$result/logs/calibration_and_evaluation.log"
evaluation_rc="${PIPESTATUS[0]}"
set -e
if [[ "$evaluation_rc" -ne 0 ]]; then
    echo "calibration/evaluation failed rc=$evaluation_rc" >&2
    exit "$evaluation_rc"
fi
ended="$(date +%s)"
printf '{"stage":"calibration_and_evaluation","elapsed_seconds":%d}\n' \
    "$((ended-started))" > "$result/timings/final_stage.jsonl"
"$genaspen_work/.venv/bin/python" \
    "$repo_root/julia_amd/compare_mi300a_v2_results.py" \
    --baseline "$baseline" --result "$result"

"$genaspen_work/.venv/bin/python" - "$result/generation" "$result/generation_token_time_summary.json" <<'PY'
import json, pathlib, sys
root, output = map(pathlib.Path, sys.argv[1:])
commands=[]
for path in root.glob("*_commands.jsonl"):
    for line in path.read_text().splitlines():
        if line.strip(): commands.append(json.loads(line))
metadata=[]
for path in root.rglob("*_metadata.json"):
    try: metadata.append(json.loads(path.read_text()))
    except Exception: pass
summary={
  "command_records": len(commands),
  "command_elapsed_seconds": sum(float(x.get("elapsed_seconds",0)) for x in commands),
  "metadata_records": len(metadata),
  "prompt_tokens": sum(int(x.get("prompt_eval_count") or x.get("prompt_tokens") or 0) for x in metadata),
  "completion_tokens": sum(int(x.get("eval_count") or x.get("completion_tokens") or 0) for x in metadata),
  "metadata_elapsed_seconds": sum(float(x.get("elapsed_seconds") or 0) for x in metadata),
}
# The JLIR+LLM driver emits token accounting as benchmark text rather than
# metadata JSON.  Parse only per-command stdout files so duplicated job.log
# copies are not counted twice.
import re
benchmark = re.compile(
    r"\[Benchmark ([^]]+)\] ([^:]+): elapsed=([0-9.]+)s, "
    r"input_tokens=(\d+), output_tokens=(\d+), total_tokens=(\d+), "
    r"complete=(\w+), llm_calls=(\d+), success=(\w+)"
)
records = []
for path in root.glob("*_logs/generate_jlir_llm_*.stdout.txt"):
    for match in benchmark.finditer(path.read_text(errors="replace")):
        records.append({
            "elapsed_seconds": float(match.group(3)),
            "input_tokens": int(match.group(4)),
            "output_tokens": int(match.group(5)),
            "total_tokens": int(match.group(6)),
            "llm_calls": int(match.group(8)),
            "success": match.group(9) == "True",
        })
summary["benchmark_records"] = len(records)
summary["benchmark_elapsed_seconds"] = sum(x["elapsed_seconds"] for x in records)
summary["benchmark_input_tokens"] = sum(x["input_tokens"] for x in records)
summary["benchmark_output_tokens"] = sum(x["output_tokens"] for x in records)
summary["benchmark_total_tokens"] = sum(x["total_tokens"] for x in records)
summary["benchmark_llm_calls"] = sum(x["llm_calls"] for x in records)
summary["benchmark_failed_records"] = sum(not x["success"] for x in records)
output.write_text(json.dumps(summary,indent=2)+"\n")
PY

if [[ ! -s "$result/evaluation/mape_summary.csv" || \
      ! -s "$result/evaluation/target_mape_comparison.csv" || \
      ! -s "$result/evaluation/target_mape_summary.csv" || \
      ! -s "$result/static_audit/target_static_comparison.csv" || \
      ! -s "$result/static_audit/target_static_summary.csv" ]]; then
    echo "required evaluation output missing" >&2
    exit 1
fi
find "$result" -type f ! -name SHA256SUMS.txt \
    -exec sha256sum {} + > "$result/SHA256SUMS.txt"
status=SUCCESS
echo JULIA_MI300A_V2_FINAL_SUCCESS
