#!/bin/bash
set -euo pipefail

#PBSWRAP MODULE rocm/7.2.0

REPO_URL="https://github.com/ohara803/amd-genaspen.git"
STAGE_NAME="pbswrap_stage_type0_20261125"
CORRECTED_JOB="53759.pbs"
FROZEN_JOB="53700.pbs"

cd "$PBSWRAP_WORK"
stage_root="$PBSWRAP_SRC/$STAGE_NAME"
genaspen_source="$stage_root/genaspen"
python_dist="$stage_root/python"
corrected_archive="$PBSWRAP_DATA/runs/$CORRECTED_JOB/work/summary/xsbench_cuda_type6_regenerated_53759.tar.gz"
frozen_archive="$PBSWRAP_DATA/runs/$FROZEN_JOB/work/summary/dedicated4_retry_53700.tar.gz"
job_number="${PBS_JOBID%%.*}"
result="$PBSWRAP_WORK/xsbench_frozen_common_${job_number}"
summary="$PBSWRAP_WORK/summary"
mkdir -p "$result"/{compile,evaluation,input_snapshot,logs,timings} "$summary"
exec > >(tee "$summary/run.log") 2>&1

status=FAILED
job_started="$(date +%s)"
cleanup() {
    set +e
    printf '%s\n' "$status" > "$summary/JOB_STATUS.txt"
    cp "$summary/run.log" "$result/logs/job.log" 2>/dev/null
    tar -C "$PBSWRAP_WORK" -czf "$summary/xsbench_frozen_common_${job_number}.tar.gz" \
        "$(basename "$result")"
}
trap cleanup EXIT

for required in "$genaspen_source/aspen" "$python_dist/bin/python3.13" \
    "$corrected_archive" "$frozen_archive"; do
    [[ -e "$required" ]] || { echo "missing staged input: $required" >&2; exit 1; }
done

git clone --depth 1 --branch main --single-branch "$REPO_URL" repo
repo_root="$PBSWRAP_WORK/repo"
repo_commit="$(git -C "$repo_root" rev-parse HEAD)"
printf '%s\n' "$repo_commit" | tee "$result/input_snapshot/repo_commit.txt"

mkdir -p "$PBSWRAP_WORK/reused"
tar -C "$PBSWRAP_WORK/reused" -xzf "$corrected_archive"
tar -C "$PBSWRAP_WORK/reused" -xzf "$frozen_archive"
corrected="$PBSWRAP_WORK/reused/xsbench_cuda_type6_regenerated_53759"
frozen="$PBSWRAP_WORK/reused/dedicated4_retry_53700"
app="$corrected/generation/models/cuda_direct_xsbench.aspen"
calibration="$frozen/evaluation/calibration.json"
measurements="$repo_root/cross_impl_mi300a/reuse/measurements_53615.csv"
for required in "$app" "$calibration" "$measurements"; do
    [[ -f "$required" ]] || { echo "missing evaluation input: $required" >&2; exit 1; }
done
cp "$app" "$calibration" "$measurements" "$result/input_snapshot/"
sha256sum "$app" "$calibration" "$measurements" \
    > "$result/input_snapshot/evaluation_input_SHA256SUMS.txt"

echo '=== Build unchanged Aspen static-feature tools ==='
stage_started="$(date +%s)"
genaspen_work="$PBSWRAP_WORK/genaspen_work"
mkdir -p "$genaspen_work"
cp -a "$genaspen_source/aspen" "$genaspen_work/"
mkdir -p "$genaspen_work/.venv/bin"
ln -s "$python_dist/bin/python3.13" "$genaspen_work/.venv/bin/python"
ln -s python "$genaspen_work/.venv/bin/python3"
ln -s python "$genaspen_work/.venv/bin/python3.13"
ln -s "$genaspen_source/.venv/lib" "$genaspen_work/.venv/lib"
cp "$genaspen_source/.venv/pyvenv.cfg" "$genaspen_work/.venv/pyvenv.cfg"
sed -i "s#^home =.*#home = $python_dist/bin#" "$genaspen_work/.venv/pyvenv.cfg"
python_bin="$genaspen_work/.venv/bin/python"
make -C "$genaspen_work/aspen/tools/prediction" TOPDIR="$genaspen_work/aspen" -B \
    flop_prediction load_prediction store_prediction \
    > "$result/compile/aspen_tools.log" 2>&1
printf '{"stage":"aspen_tools","elapsed_seconds":%d}\n' \
    "$(( $(date +%s) - stage_started ))" >> "$result/timings/stages.jsonl"

echo '=== Corrected app plus frozen legacy common coefficients ==='
stage_started="$(date +%s)"
export PYTHONPATH="$repo_root/cross_impl_mi300a:$repo_root"
"$python_bin" \
    "$repo_root/cross_impl_mi300a/evaluate_xsbench_frozen_common.py" \
    --app "$app" --measurements "$measurements" --calibration "$calibration" \
    --genaspen "$genaspen_work" --output "$result/evaluation" \
    2>&1 | tee "$result/logs/evaluate.log"
printf '{"stage":"frozen_prediction","elapsed_seconds":%d}\n' \
    "$(( $(date +%s) - stage_started ))" >> "$result/timings/stages.jsonl"

"$python_bin" - "$result" "$repo_commit" "$PBS_JOBID" "$job_started" <<'PY'
import csv, pathlib, sys, time
root, commit, job_id, started = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4])
summary = list(csv.DictReader((root/'evaluation/mape_summary.csv').open()))
static = list(csv.DictReader((root/'evaluation/static_generation_mape.csv').open()))
detail = list(csv.DictReader((root/'evaluation/target_predictions.csv').open()))
if len(summary) != 2 or len(detail) != 3:
    raise SystemExit('incomplete frozen-coefficient evaluation')
lines = [
    '# XSBench corrected-app / frozen-common-coefficient ablation', '',
    f'- PBS job: {job_id}', f'- Repository commit: {commit}', '- Status: SUCCESS',
    f'- Total elapsed seconds: {int(time.time()) - started}',
    '- Corrected Aspen app source: successful job 53759.pbs',
    '- Runtime coefficients: frozen legacy `existing:hip:xscg` from job 53700.pbs',
    '- XSBench-specific Type-6 runtime refit: disabled',
    '- Aspen application model semantic edits: 0 (`param n` instantiation only)',
    '- Actual runtime/power/energy: reused target measurements; no new GPU measurement',
    '', '## MAPE', '',
    '| runtime model | power model | points | runtime | power | energy |',
    '|---|---|---:|---:|---:|---:|',
]
for row in summary:
    lines.append(
        f"| {row['runtime_model']} | {row['power_model']} | {row['points']} | "
        f"{float(row['runtime_MAPE_percent']):.6f}% | "
        f"{float(row['power_MAPE_percent']):.6f}% | "
        f"{float(row['energy_MAPE_percent']):.6f}% |"
    )
lines += ['', '## Per-size frozen-runtime prediction', '',
          '| n | actual ms | predicted ms | APE |', '|---:|---:|---:|---:|']
for row in detail:
    lines.append(
        f"| {row['n']} | {float(row['actual_runtime_ms']):.9f} | "
        f"{float(row['predicted_runtime_ms']):.9f} | "
        f"{float(row['runtime_APE_percent']):.6f}% |"
    )
lines += ['', '## Static accuracy', '', '| metric | points | MAPE |', '|---|---:|---:|']
for row in static:
    lines.append(f"| {row['metric']} | {row['points']} | {float(row['MAPE_percent']):.6f}% |")
(root/'EXECUTION_LOG.md').write_text('\n'.join(lines) + '\n')
PY

cp "$repo_root/cross_impl_mi300a/evaluate_xsbench_frozen_common.py" \
    "$repo_root/job/payload-xsbench-frozen-common-sirius.sh" "$result/input_snapshot/"
( test -s "$result/EXECUTION_LOG.md" && test -s "$result/evaluation/mape_summary.csv" \
    && test -s "$result/evaluation/model_provenance.json" ) || {
    echo 'required final files missing' >&2
    exit 1
}
( cd "$result" && find . -type f ! -name SHA256SUMS.txt -print0 | sort -z | \
    xargs -0 sha256sum > SHA256SUMS.txt )
status=SUCCESS
echo XSBENCH_FROZEN_COMMON_JOB_SUCCESS
