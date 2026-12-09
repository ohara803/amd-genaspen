#!/bin/bash
set -euo pipefail

#PBSWRAP MODULE rocm/7.2.0

REPO_URL="https://github.com/ohara803/amd-genaspen.git"
STAGE_NAME="pbswrap_stage_type0_20261125"
SOURCE_JOB="53696.pbs"

cd "$PBSWRAP_WORK"
stage_root="$PBSWRAP_SRC/$STAGE_NAME"
genaspen_source="$stage_root/genaspen"
python_dist="$stage_root/python"
source_measurements="$PBSWRAP_DATA/runs/$SOURCE_JOB/work/dedicated4_minimal_53696/measurement/xsbench_extra_train.csv"
job_number="${PBS_JOBID%%.*}"
result="$PBSWRAP_WORK/dedicated4_retry_${job_number}"
summary="$PBSWRAP_WORK/summary"
mkdir -p "$result"/{compile,input_snapshot,logs,measurement,evaluation,timings} "$summary"
exec > >(tee "$summary/run.log") 2>&1

status=FAILED
job_started="$(date +%s)"
cleanup() {
    set +e
    printf '%s\n' "$status" > "$summary/JOB_STATUS.txt"
    cp "$summary/run.log" "$result/logs/job.log" 2>/dev/null
    tar -C "$PBSWRAP_WORK" -czf "$summary/dedicated4_retry_${job_number}.tar.gz" \
        "$(basename "$result")"
}
trap cleanup EXIT

for required in "$genaspen_source/aspen" "$genaspen_source/.venv/lib" \
    "$genaspen_source/.venv/pyvenv.cfg" "$python_dist/bin/python3.13" \
    "$source_measurements"; do
    [[ -e "$required" ]] || { echo "missing staged input: $required" >&2; exit 1; }
done

git clone --depth 1 --branch main --single-branch "$REPO_URL" repo
repo_root="$PBSWRAP_WORK/repo"
repo_commit="$(git -C "$repo_root" rev-parse HEAD)"
printf '%s\n' "$repo_commit" | tee "$result/input_snapshot/repo_commit.txt"
base_measurements="$repo_root/cross_impl_mi300a/reuse/measurements_53615.csv"
reference="$repo_root/cross_impl_mi300a/gh1_reference"
test -f "$base_measurements"
test -d "$reference/fmo/models"
cp "$source_measurements" "$result/measurement/xsbench_extra_train.csv"
extra_measurements="$result/measurement/xsbench_extra_train.csv"
sha256sum "$base_measurements" "$extra_measurements" \
    > "$result/input_snapshot/measurement_SHA256SUMS.txt"

"$python_dist/bin/python3.13" - "$extra_measurements" <<'PY'
import csv, pathlib, sys
path = pathlib.Path(sys.argv[1])
rows = list(csv.DictReader(path.open()))
keys = {(r['implementation'], r['kernel'], r['phase'], r['n']) for r in rows}
expected_sizes = {1048576, 4194304, 16777216, 268435456, 536870912, 1073741824, 1600000000}
if len(rows) != 14 or len(keys) != 14:
    raise SystemExit(f'invalid reused coverage rows={len(rows)} keys={len(keys)}')
if {int(r['n']) for r in rows} != expected_sizes:
    raise SystemExit('reused XSBench sizes do not match the seven-size plan')
if min(int(r['power_samples']) for r in rows) < 8:
    raise SystemExit('insufficient power samples in reused XSBench measurements')
print('REUSED_MEASUREMENT_AUDIT_OK source_job=53696 rows=14')
PY
printf '{"stage":"measurement_reuse","elapsed_seconds":0,"source_job":53696,"rows":14}\n' \
    >> "$result/timings/stages.jsonl"

echo '=== Build Aspen tools and job-local Python environment ==='
stage_started="$(date +%s)"
genaspen_work="$PBSWRAP_WORK/genaspen_work"
mkdir -p "$genaspen_work/.venv/bin"
cp -a "$genaspen_source/aspen" "$genaspen_work/"
ln -s "$python_dist/bin/python3.13" "$genaspen_work/.venv/bin/python"
ln -s python "$genaspen_work/.venv/bin/python3"
ln -s python "$genaspen_work/.venv/bin/python3.13"
ln -s "$genaspen_source/.venv/lib" "$genaspen_work/.venv/lib"
cp "$genaspen_source/.venv/pyvenv.cfg" "$genaspen_work/.venv/pyvenv.cfg"
sed -i "s#^home =.*#home = $python_dist/bin#" "$genaspen_work/.venv/pyvenv.cfg"
python_bin="$genaspen_work/.venv/bin/python"
"$python_bin" - <<'PY'
import numpy
print('PYTHON_ENV_OK', numpy.__version__)
PY
make -C "$genaspen_work/aspen/tools/prediction" TOPDIR="$genaspen_work/aspen" -B \
    flop_prediction load_prediction store_prediction \
    > "$result/compile/aspen_tools.log" 2>&1
printf '{"stage":"environment_and_tools","elapsed_seconds":%d}\n' \
    "$(( $(date +%s) - stage_started ))" >> "$result/timings/stages.jsonl"

echo '=== Fit dedicated4 for FMO/XSBench; preserve existing CG coefficients ==='
stage_started="$(date +%s)"
"$python_bin" "$repo_root/cross_impl_mi300a/dedicated4_compare.py" \
    --base-measurements "$base_measurements" \
    --extra-xsbench-measurements "$extra_measurements" \
    --reference "$reference" --genaspen "$genaspen_work" \
    --output "$result/evaluation" 2>&1 | tee "$result/logs/dedicated4_compare.log"
printf '{"stage":"calibration_and_prediction","elapsed_seconds":%d}\n' \
    "$(( $(date +%s) - stage_started ))" >> "$result/timings/stages.jsonl"

"$python_bin" - "$result" <<'PY'
import csv, pathlib, sys
root = pathlib.Path(sys.argv[1])
performance = list(csv.DictReader((root/'evaluation/performance_per_size.csv').open()))
static = list(csv.DictReader((root/'evaluation/static_generation_per_size.csv').open()))
summary = list(csv.DictReader((root/'evaluation/performance_mape_selected.csv').open()))
groups = {(r['method'], r['group']) for r in summary}
if len(performance) != 100 or len(static) != 200:
    raise SystemExit(f'incomplete evaluation performance={len(performance)} static={len(static)}')
if len(groups) != 9 or {r['group'] for r in summary} != {'FMO', 'XSBench', 'CG'}:
    raise SystemExit(f'incomplete split summary groups={groups}')
print('FINAL_AUDIT_OK performance=100 static=200 split_groups=9')
PY

"$python_bin" - "$result" "$repo_commit" "$PBS_JOBID" "$job_started" <<'PY'
import csv, pathlib, sys, time
root, commit, job_id, started = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4])
selected = list(csv.DictReader((root/'evaluation/performance_mape_selected.csv').open()))
existing = list(csv.DictReader((root/'evaluation/performance_mape_existing_power.csv').open()))
static = list(csv.DictReader((root/'evaluation/static_generation_mape.csv').open()))
stages = [line.strip() for line in (root/'timings/stages.jsonl').read_text().splitlines() if line.strip()]
lines = [
    '# Sirius dedicated4 minimal-correction retry log', '',
    f'- PBS job: {job_id}', f'- Repository commit: {commit}', '- Status: SUCCESS',
    f'- Total elapsed seconds: {int(time.time()) - started}',
    '- LLM calls/tokens: 0/0 (saved GH1 models only)',
    '- Reused GPU measurements: 14 rows from failed post-measurement job 53696.pbs.',
    '- Runtime: existing coefficients for all groups.',
    '- Power: dedicated four-rate model for FMO and XSBench; existing model for CG.',
    '- CUDA-direct FMO correction: only ifc_clear uses execute[n] because n is already triangular.',
    '', '## Selected performance MAPE', '',
    '| method | group | points | runtime | power | energy |',
    '|---|---|---:|---:|---:|---:|',
]
for row in selected:
    lines.append(
        f"| {row['method']} | {row['group']} | {row['points']} | "
        f"{float(row['runtime_MAPE_percent']):.6f}% | {float(row['power_MAPE_percent']):.6f}% | "
        f"{float(row['energy_MAPE_percent']):.6f}% |"
    )
lines += ['', '## Existing-power ablation', '',
          '| method | group | points | runtime | power | energy |',
          '|---|---|---:|---:|---:|---:|']
for row in existing:
    lines.append(
        f"| {row['method']} | {row['group']} | {row['points']} | "
        f"{float(row['runtime_MAPE_percent']):.6f}% | {float(row['power_MAPE_percent']):.6f}% | "
        f"{float(row['energy_MAPE_percent']):.6f}% |"
    )
lines += ['', '## Static FLOP/MOP MAPE', '',
          '| method | group | metric | points | MAPE |',
          '|---|---|---|---:|---:|']
for row in static:
    lines.append(
        f"| {row['method']} | {row['group']} | {row['metric']} | {row['points']} | "
        f"{float(row['MAPE_percent']):.6f}% |"
    )
lines += ['', '## Stage records', ''] + [f'- `{value}`' for value in stages]
(root/'EXECUTION_LOG.md').write_text('\n'.join(lines) + '\n')
PY

cp "$repo_root/cross_impl_mi300a/dedicated4_compare.py" "$result/input_snapshot/"
cp "$repo_root/job/payload-cross-impl-dedicated4-retry-sirius.sh" "$result/input_snapshot/"
( cd "$result" && find . -type f ! -name SHA256SUMS.txt -print0 | sort -z | \
    xargs -0 sha256sum > SHA256SUMS.txt )
status=SUCCESS
echo DEDICATED4_RETRY_SUCCESS
