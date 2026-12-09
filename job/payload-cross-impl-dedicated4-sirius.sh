#!/bin/bash
set -euo pipefail

#PBSWRAP MODULE rocm/7.2.0

REPO_URL="https://github.com/ohara803/amd-genaspen.git"
STAGE_NAME="pbswrap_stage_type0_20261125"
JULIA_STAGE_NAME="julia_stage_20261209"

cd "$PBSWRAP_WORK"
stage_root="$PBSWRAP_SRC/$STAGE_NAME"
genaspen_source="$stage_root/genaspen"
python_dist="$stage_root/python"
julia_stage="$PBSWRAP_DATA/$JULIA_STAGE_NAME"
julia_bin="$julia_stage/julia-1.12.7/bin/julia"
smoke_root="$PBSWRAP_DATA/runs/53571.pbs/work"
job_number="${PBS_JOBID%%.*}"
result="$PBSWRAP_WORK/dedicated4_minimal_${job_number}"
summary="$PBSWRAP_WORK/summary"
mkdir -p "$result"/{compile,input_snapshot,logs,measurement/raw,evaluation,timings} "$summary"
exec > >(tee "$summary/run.log") 2>&1

status=FAILED
sampler_pid=""
job_started="$(date +%s)"
cleanup() {
    set +e
    [[ -n "$sampler_pid" ]] && kill "$sampler_pid" 2>/dev/null
    printf '%s\n' "$status" > "$summary/JOB_STATUS.txt"
    cp "$summary/run.log" "$result/logs/job.log" 2>/dev/null
    tar -C "$PBSWRAP_WORK" -czf "$summary/dedicated4_minimal_${job_number}.tar.gz" \
        "$(basename "$result")"
}
trap cleanup EXIT

for required in "$genaspen_source" "$python_dist/bin/python3.13" "$julia_bin" \
    "$smoke_root/julia_project/Manifest.toml"; do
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
sha256sum "$base_measurements" > "$result/input_snapshot/base_measurements.sha256"
hipcc --version > "$result/input_snapshot/hipcc_version.txt" 2>&1
"$julia_bin" --version > "$result/input_snapshot/julia_version.txt" 2>&1
uname -a > "$result/input_snapshot/uname.txt"

export ROCM_PATH="$(hipconfig --rocmpath)"
export JULIA_DEPOT_PATH="$PBSWRAP_WORK/julia_depot:$smoke_root/julia_depot"
mkdir -p "$PBSWRAP_WORK/julia_project" "$PBSWRAP_WORK/julia_depot"
cp "$repo_root/julia_amd/Project.toml" "$repo_root/julia_amd/LocalPreferences.toml" \
    "$PBSWRAP_WORK/julia_project/"
cp "$smoke_root/julia_project/Manifest.toml" "$PBSWRAP_WORK/julia_project/"

stage_started="$(date +%s)"
ports="$PBSWRAP_WORK/ports"
"$python_dist/bin/python3.13" "$repo_root/cross_impl_mi300a/prepare_julia_ports.py" \
    --reference "$reference" --output "$ports/julia"
mkdir -p "$ports/hip/xsbench"
cp -a "$reference/xscg/measurement_drivers/xsbench_measurement_src/." \
    "$ports/hip/xsbench/"
for source in "$ports/hip/xsbench"/*.{cu,h}; do
    [[ -f "$source" ]] || continue
    "$ROCM_PATH/bin/hipify-perl" "$source" > "$source.converted"
    mv "$source.converted" "$source"
done
find "$ports" -type f -exec sha256sum {} + > "$result/input_snapshot/ported_SHA256SUMS.txt"

bin="$PBSWRAP_WORK/bin"
mkdir -p "$bin"
hipcc -std=c++17 -O2 -pthread "$repo_root/cross_impl_mi300a/absolute_power_sampler.cpp" \
    -I"$ROCM_PATH/include" -L"$ROCM_PATH/lib" -Wl,-rpath,"$ROCM_PATH/lib" \
    -lamd_smi -o "$bin/absolute_power_sampler" \
    > "$result/compile/power_sampler.log" 2>&1
hipcc -std=c++17 -O3 -x hip \
    "$ports/hip/xsbench/Main.cu" "$ports/hip/xsbench/Simulation.cu" \
    "$ports/hip/xsbench/io.cu" "$ports/hip/xsbench/GridInit.cu" \
    "$ports/hip/xsbench/Materials.cu" "$ports/hip/xsbench/XSutils.cu" \
    -I"$ports/hip/xsbench" -lm -o "$bin/xsbench_hip_measure" \
    > "$result/compile/xsbench_hip.log" 2>&1
printf '{"stage":"port_and_compile","elapsed_seconds":%d}\n' \
    "$(( $(date +%s) - stage_started ))" >> "$result/timings/stages.jsonl"

extra_measurements="$result/measurement/xsbench_extra_train.csv"
run_sampled() {
    local stem="$1"; shift
    local stop="$result/measurement/raw/${stem}.stop"
    local power="$result/measurement/raw/${stem}.power.csv"
    local log="$result/logs/${stem}.log"
    rm -f "$stop" "$power"
    "$bin/absolute_power_sampler" "$stop" "$power" & sampler_pid=$!
    set +e
    "$@" > "$log" 2>&1
    local command_status=$?
    set -e
    touch "$stop"
    wait "$sampler_pid"; sampler_pid=""
    [[ "$command_status" -eq 0 ]] || { cat "$log"; return "$command_status"; }
}

merge_row() {
    "$python_dist/bin/python3.13" "$repo_root/cross_impl_mi300a/merge_power.py" \
        --runtime "$1" --interval "$2" --power "$3" --output "$extra_measurements"
}

echo '=== Measure the seven missing XSBench dedicated4 training sizes ==='
stage_started="$(date +%s)"
xsbench_train_sizes=(1048576 4194304 16777216 268435456 536870912 1073741824 1600000000)
for n in "${xsbench_train_sizes[@]}"; do
    for implementation in hip julia; do
        stem="xsbench_${implementation}_train_n${n}"
        runtime="$result/measurement/raw/${stem}.runtime.csv"
        interval="$result/measurement/raw/${stem}.interval.csv"
        if [[ "$implementation" == hip ]]; then
            iterations=$(( (300000000 + n - 1) / n ))
            (( iterations < 1 )) && iterations=1
            run_sampled "$stem" env POWER_MEASUREMENT_ONLY=1 \
                POWER_INTERVAL_CSV="$interval" \
                "$bin/xsbench_hip_measure" -m event -s large -l "$n" -r "$iterations"
            "$python_dist/bin/python3.13" "$repo_root/cross_impl_mi300a/xscg_log_to_runtime.py" \
                --log "$result/logs/${stem}.log" --phase train --output "$runtime"
        else
            run_sampled "$stem" "$julia_bin" --project="$PBSWRAP_WORK/julia_project" \
                "$repo_root/cross_impl_mi300a/xscg_julia_measure.jl" \
                "$ports/julia/xscg" xsbench lookup "$n" train 1.2 "$runtime" "$interval"
        fi
        merge_row "$runtime" "$interval" "$result/measurement/raw/${stem}.power.csv"
    done
done
printf '{"stage":"xsbench_extra_measurement","elapsed_seconds":%d}\n' \
    "$(( $(date +%s) - stage_started ))" >> "$result/timings/stages.jsonl"

"$python_dist/bin/python3.13" - "$extra_measurements" <<'PY'
import csv, pathlib, sys
path = pathlib.Path(sys.argv[1])
rows = list(csv.DictReader(path.open()))
keys = {(r['implementation'], r['kernel'], r['phase'], r['n']) for r in rows}
expected_sizes = {1048576, 4194304, 16777216, 268435456, 536870912, 1073741824, 1600000000}
if len(rows) != 14 or len(keys) != 14:
    raise SystemExit(f'invalid extra coverage rows={len(rows)} keys={len(keys)}')
if {int(r['n']) for r in rows} != expected_sizes:
    raise SystemExit('extra XSBench sizes do not match the seven-size plan')
if min(int(r['power_samples']) for r in rows) < 8:
    raise SystemExit('insufficient power samples in extra XSBench measurements')
print('EXTRA_MEASUREMENT_AUDIT_OK rows=14')
PY

echo '=== Build read-only Aspen feature tools ==='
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
make -C "$genaspen_work/aspen/tools/prediction" TOPDIR="$genaspen_work/aspen" -B \
    flop_prediction load_prediction store_prediction \
    > "$result/compile/aspen_tools.log" 2>&1
printf '{"stage":"aspen_tools","elapsed_seconds":%d}\n' \
    "$(( $(date +%s) - stage_started ))" >> "$result/timings/stages.jsonl"

echo '=== Fit dedicated4 for FMO/XSBench; preserve existing CG coefficients ==='
stage_started="$(date +%s)"
python_bin="$genaspen_work/.venv/bin/python"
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
static = list(csv.DictReader((root/'evaluation/static_generation_mape.csv').open()))
stages = [line.strip() for line in (root/'timings/stages.jsonl').read_text().splitlines() if line.strip()]
lines = [
    '# Sirius dedicated4 minimal-correction execution log', '',
    f'- PBS job: {job_id}', f'- Repository commit: {commit}', '- Status: SUCCESS',
    f'- Total elapsed seconds: {int(time.time()) - started}',
    '- LLM calls/tokens: 0/0 (saved GH1 models only)',
    '- Added XSBench train sizes: 1,048,576; 4,194,304; 16,777,216; 268,435,456; 536,870,912; 1,073,741,824; 1,600,000,000.',
    '- Existing XSBench train size retained: 67,108,864.',
    '- Runtime: existing coefficients for all groups.',
    '- Power: dedicated four-rate model for FMO and XSBench; existing model for CG.',
    '- CUDA-direct FMO correction: only ifc_clear uses execute[n] because n is already the triangular trip count.',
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
cp "$repo_root/job/payload-cross-impl-dedicated4-sirius.sh" "$result/input_snapshot/"
( cd "$result" && find . -type f ! -name SHA256SUMS.txt -print0 | sort -z | \
    xargs -0 sha256sum > SHA256SUMS.txt )
status=SUCCESS
echo DEDICATED4_MINIMAL_SUCCESS
