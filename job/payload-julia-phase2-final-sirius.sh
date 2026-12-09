#!/bin/bash
set -euo pipefail

#PBSWRAP MODULE rocm/7.2.0

REPO_URL="https://github.com/ohara803/amd-genaspen.git"
STAGE_NAME="pbswrap_stage_type0_20261125"

cd "$PBSWRAP_WORK"
stage_root="$PBSWRAP_SRC/$STAGE_NAME"
genaspen_source="$stage_root/genaspen"
uv_bin="$stage_root/bin/uv"
python_dist="$stage_root/python"
job_number="${PBS_JOBID%%.*}"
result="$PBSWRAP_WORK/julia_phase2_final_${job_number}"
genaspen_work="$PBSWRAP_WORK/genaspen_work"
summary="$PBSWRAP_WORK/summary"
mkdir -p "$result"/{input_snapshot,generation,logs,models/julia,models/jlir_llm,timings} "$summary"
exec > >(tee "$summary/run.log") 2>&1

status=FAILED
cleanup() {
    set +e
    printf '%s\n' "$status" > "$summary/JOB_STATUS.txt"
    cp "$summary/run.log" "$result/logs/job.log" 2>/dev/null
    tar -C "$PBSWRAP_WORK" -czf "$summary/julia_phase2_final_${job_number}.tar.gz" \
        "$(basename "$result")"
}
trap cleanup EXIT

declare -A measurement_jobs=(
  [blas2]=53616 [blas3]=53617 [stencils]=53618 [type0b]=53619
  [sparse]=53620 [type0a]=53621
)
declare -A model_jobs=(
  [g06]=53579 [g04]=53580 [l03]=53581 [l04]=53583 [g05]=53585
  [g03a]=53605 [g03b]=53606
  [g02a]=53603 [g02b]=53604
  [l02]=53591 [g01]=53592 [l01]=53593
)
declare -A retry_model_jobs=(
  [retry_fill]=53660 [retry_ints]=53661 [retry_hgc]=53663
  [retry_bc]=53667 [retry_vel]=53668 [retry_pos]=53669
  [retry_kin]=53670 [retry_relu]=53673 [retry_st1]=53674
)
lulesh_measure_job=53652
fallback_model_job=53679

check_success() {
    local id="$1" path="$PBSWRAP_DATA/runs/${1}.pbs/work/summary/JOB_STATUS.txt"
    [[ -f "$path" ]] || { echo "missing JOB_STATUS for $id" >&2; exit 1; }
    [[ "$(tr -d '\r\n' < "$path")" == SUCCESS ]] || {
        echo "upstream job $id was not successful" >&2; exit 1;
    }
}
check_success 53508
check_success "$fallback_model_job"
for id in "${measurement_jobs[@]}" "$lulesh_measure_job" \
          "${model_jobs[@]}" "${retry_model_jobs[@]}"; do
    check_success "$id"
done

git clone --depth 1 --branch main --single-branch "$REPO_URL" repo
repo_root="$PBSWRAP_WORK/repo"
git -C "$repo_root" rev-parse HEAD | tee "$result/input_snapshot/repo_commit.txt"

measurement_args=()
axpy="$PBSWRAP_DATA/runs/53508.pbs/work/julia_jlir_axpy_53508/measurement/measurements.csv"
[[ -s "$axpy" ]] || { echo "missing axpy measurement" >&2; exit 1; }
measurement_args+=(--measurement "$axpy")
measurement_stage="$PBSWRAP_WORK/measurement_inputs"
mkdir -p "$measurement_stage"
for group in blas2 blas3 stencils type0b sparse type0a; do
    id="${measurement_jobs[$group]}"
    archive="$PBSWRAP_DATA/runs/${id}.pbs/work/summary/julia_phase2_measure_${group}_${id}.tar.gz"
    [[ -s "$archive" ]] || { echo "missing measurement archive: $archive" >&2; exit 1; }
    tar -xzf "$archive" -C "$measurement_stage"
    path="$measurement_stage/julia_phase2_measure_${group}_${id}/measurement/measurements.csv"
    [[ -s "$path" ]] || { echo "missing extracted measurement: $path" >&2; exit 1; }
    measurement_args+=(--measurement "$path")
done
lulesh_archive="$PBSWRAP_DATA/runs/${lulesh_measure_job}.pbs/work/summary/julia_phase2_lulesh_measure_${lulesh_measure_job}.tar.gz"
[[ -s "$lulesh_archive" ]] || { echo "missing LULESH measurement archive" >&2; exit 1; }
tar -xzf "$lulesh_archive" -C "$measurement_stage"
lulesh="$measurement_stage/julia_phase2_lulesh_measure_${lulesh_measure_job}/measurement/measurements.csv"
[[ -s "$lulesh" ]] || { echo "missing extracted LULESH measurement" >&2; exit 1; }
measurement_args+=(--measurement "$lulesh")

model_stage="$PBSWRAP_WORK/model_inputs"
mkdir -p "$model_stage"
axpy_archive="$PBSWRAP_DATA/runs/53508.pbs/work/summary/julia_jlir_axpy_53508.tar.gz"
[[ -s "$axpy_archive" ]] || { echo "missing axpy model archive" >&2; exit 1; }
tar -xzf "$axpy_archive" -C "$model_stage"
cp "$model_stage/julia_jlir_axpy_53508/input_snapshot/axpy.julia.generated.aspen" \
    "$result/models/julia/axpy_kernel.aspen"
cp "$model_stage/julia_jlir_axpy_53508/input_snapshot/axpy.jlir_llm.generated.aspen" \
    "$result/models/jlir_llm/axpy.aspen"
cp "$model_stage/julia_jlir_axpy_53508/timings/commands.jsonl" \
    "$result/generation/53508_axpy_commands.jsonl"

for group in g06 g04 l03 l04 g05 g03a g03b g02a g02b l02 g01 l01; do
    id="${model_jobs[$group]}"
    archive="$PBSWRAP_DATA/runs/${id}.pbs/work/summary/julia_phase2_models_${group}_${id}.tar.gz"
    [[ -s "$archive" ]] || { echo "missing model archive: $archive" >&2; exit 1; }
    tar -xzf "$archive" -C "$model_stage"
    source="$model_stage/julia_phase2_models_${group}_${id}"
    cp -a "$source/models/julia/." "$result/models/julia/"
    cp -a "$source/models/jlir_llm/." "$result/models/jlir_llm/"
    cp "$source/timings/commands.jsonl" "$result/generation/${id}_${group}_commands.jsonl"
    cp -a "$source/logs" "$result/generation/${id}_${group}_logs"
done

# Overlay models from strict, single-kernel retries.  These jobs verified that
# both Julia-only and JLIR+LLM outputs exist before reporting SUCCESS.
for group in retry_fill retry_ints retry_bc retry_vel retry_pos \
             retry_kin retry_relu retry_st1; do
    id="${retry_model_jobs[$group]}"
    archive="$PBSWRAP_DATA/runs/${id}.pbs/work/summary/julia_phase2_models_${group}_${id}.tar.gz"
    [[ -s "$archive" ]] || { echo "missing retry model archive: $archive" >&2; exit 1; }
    tar -xzf "$archive" -C "$model_stage"
    source="$model_stage/julia_phase2_models_${group}_${id}"
    cp -a "$source/models/julia/." "$result/models/julia/"
    cp -a "$source/models/jlir_llm/." "$result/models/jlir_llm/"
    cp "$source/timings/commands.jsonl" "$result/generation/${id}_${group}_commands.jsonl"
    cp -a "$source/logs" "$result/generation/${id}_${group}_logs"
done

# The hgc retry produced a parseable JLIR+LLM model but an invalid Julia model
# name (`hgc!`).  Keep the parseable Julia model from the original group and
# overlay only the JLIR+LLM half of this retry.
group=retry_hgc
id="${retry_model_jobs[$group]}"
archive="$PBSWRAP_DATA/runs/${id}.pbs/work/summary/julia_phase2_models_${group}_${id}.tar.gz"
[[ -s "$archive" ]] || { echo "missing retry model archive: $archive" >&2; exit 1; }
tar -xzf "$archive" -C "$model_stage"
source="$model_stage/julia_phase2_models_${group}_${id}"
cp -a "$source/models/jlir_llm/." "$result/models/jlir_llm/"
cp "$source/timings/commands.jsonl" "$result/generation/${id}_${group}_commands.jsonl"
cp -a "$source/logs" "$result/generation/${id}_${group}_logs"

# Six LULESH components remained invalid after strict AMD retries.  Use the
# parse-valid GH1 reference models only for those components and retain an
# explicit per-kernel provenance manifest in the result archive.
fallback_archive="$PBSWRAP_DATA/runs/${fallback_model_job}.pbs/work/summary/julia_phase2_gh1_fallback_20261209.tar.gz"
[[ -s "$fallback_archive" ]] || { echo "missing private fallback archive" >&2; exit 1; }
fallback_root="$model_stage/private_gh1_fallback"
mkdir -p "$fallback_root"
tar -xzf "$fallback_archive" -C "$fallback_root"
direct_fallback="$fallback_root/20261208_qwen4_julia_validation/models/apps"
jlir_fallback="$fallback_root/20261209_gemma_nemotron_julia_jlir_validation/think_false_full_campaign_20261209/gemma_jlir_llm/runs"
fallback_components=(
  acc_final_force fb collect_final_force accelerationForNode
  calcStrainRates calcMonotonicQGradientsForElems
)
for component in "${fallback_components[@]}"; do
    cp "$direct_fallback/${component}.aspen" \
       "$result/models/julia/${component}.aspen"
    cp "$jlir_fallback/lulesh_${component}/app.aspen" \
       "$result/models/jlir_llm/${component}.aspen"
done
cp "$repo_root/julia_amd/model_provenance_20261209.csv" \
   "$result/input_snapshot/model_provenance.csv"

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
      ! -s "$result/static_audit/amd_vs_gh1_summary.csv" ]]; then
    echo "required evaluation output missing" >&2
    exit 1
fi
find "$result" -type f ! -name SHA256SUMS.txt \
    -exec sha256sum {} + > "$result/SHA256SUMS.txt"
status=SUCCESS
echo JULIA_PHASE2_FINAL_SUCCESS
