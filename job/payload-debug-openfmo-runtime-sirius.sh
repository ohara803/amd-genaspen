#!/bin/bash
set -euo pipefail

#PBSWRAP MODULE rocm/7.2.0

REPO_URL="https://github.com/ohara803/amd-genaspen.git"
STAGE_NAME="pbswrap_stage_type0_20261125"
SOURCE_JOB="54156.pbs"

cd "$PBSWRAP_WORK"
stage_root="$PBSWRAP_SRC/$STAGE_NAME"
genaspen_source="$stage_root/genaspen"
python_bin="$stage_root/python/bin/python3.13"
source_archive="$PBSWRAP_DATA/runs/$SOURCE_JOB/work/summary/native_route_julia_fmo_54156.tar.gz"
job_number="${PBS_JOBID%%.*}"
name="debug_openfmo_runtime_${job_number}"
result="$PBSWRAP_WORK/$name"
summary="$PBSWRAP_WORK/summary"
mkdir -p "$result"/{input_snapshot,logs} "$summary" extracted
exec > >(tee "$summary/run.log") 2>&1

status=FAILED
cleanup() {
    set +e
    printf '%s\n' "$status" > "$summary/JOB_STATUS.txt"
    cp "$summary/run.log" "$result/logs/job.log" 2>/dev/null
    tar -C "$PBSWRAP_WORK" -czf "$summary/${name}.tar.gz" "$name"
}
trap cleanup EXIT

for required in "$genaspen_source/aspen" "$python_bin" "$source_archive"; do
    [[ -e "$required" ]] || { echo "missing input: $required" >&2; exit 1; }
done

git clone --depth 1 --branch main --single-branch "$REPO_URL" repo
repo_root="$PBSWRAP_WORK/repo"
git -C "$repo_root" rev-parse HEAD | tee "$result/input_snapshot/repo_commit.txt"
tar -xzf "$source_archive" -C extracted
source_result="$PBSWRAP_WORK/extracted/native_route_julia_fmo_54156"
app="$source_result/evaluation/instantiated_models/fmo_direct_n58.aspen"
machine="$source_result/evaluation/machine_model/amd_mi300a_native_routes.aspen"
[[ -s "$app" && -s "$machine" ]] || { echo "missing source app/machine" >&2; exit 1; }
cp "$app" "$machine" "$result/input_snapshot/"

workspace="$PBSWRAP_WORK/genaspen_work"
mkdir -p "$workspace"
cp -a "$genaspen_source/aspen" "$workspace/"
"$python_bin" "$repo_root/type6_7/patch_prediction_sources.py" "$workspace"
cp "$workspace/aspen/tools/prediction/gpu_runtime_prediction.cpp" \
   "$result/input_snapshot/gpu_runtime_prediction.type6.cpp"
make -C "$workspace/aspen/tools/prediction" TOPDIR="$workspace/aspen" -B \
    gpu_runtime_prediction > "$result/logs/build_type6.log" 2>&1
cp "$workspace/aspen/tools/prediction/gpu_runtime_prediction" \
   "$result/input_snapshot/gpu_runtime_prediction.type6"

set +e
stdbuf -oL -eL "$result/input_snapshot/gpu_runtime_prediction.type6" \
    "$app" "$machine" > "$result/logs/type6.stdout.txt" \
    2> "$result/logs/type6.stderr.txt"
type6_rc=$?
set -e
printf '%s\n' "$type6_rc" > "$result/logs/type6.returncode.txt"

"$python_bin" "$repo_root/cross_impl_mi300a/patch_native_dedicated_routes.py" \
    "$workspace" --family fmo
cp "$workspace/aspen/tools/prediction/gpu_runtime_prediction.cpp" \
   "$result/input_snapshot/gpu_runtime_prediction.type8.cpp"
make -C "$workspace/aspen/tools/prediction" TOPDIR="$workspace/aspen" -B \
    gpu_runtime_prediction > "$result/logs/build_type8.log" 2>&1
cp "$workspace/aspen/tools/prediction/gpu_runtime_prediction" \
   "$result/input_snapshot/gpu_runtime_prediction.type8"

set +e
stdbuf -oL -eL "$result/input_snapshot/gpu_runtime_prediction.type8" \
    "$app" "$machine" > "$result/logs/type8.stdout.txt" \
    2> "$result/logs/type8.stderr.txt"
type8_rc=$?
set -e
printf '%s\n' "$type8_rc" > "$result/logs/type8.returncode.txt"

debugger=""
if command -v gdb >/dev/null 2>&1; then debugger="$(command -v gdb)"; fi
if [[ -z "$debugger" ]] && command -v rocgdb >/dev/null 2>&1; then
    debugger="$(command -v rocgdb)"
fi
if [[ -n "$debugger" && "$type8_rc" -ne 0 ]]; then
    set +e
    "$debugger" -batch -ex run -ex bt --args \
        "$result/input_snapshot/gpu_runtime_prediction.type8" "$app" "$machine" \
        > "$result/logs/type8.debugger.txt" 2>&1
    set -e
else
    printf 'debugger=%s type8_rc=%s\n' "$debugger" "$type8_rc" \
        > "$result/logs/type8.debugger.txt"
fi

printf 'type6_rc=%s\ntype8_rc=%s\n' "$type6_rc" "$type8_rc" \
    | tee "$result/summary.txt"
find "$result" -type f ! -name SHA256SUMS.txt -exec sha256sum {} + \
    > "$result/SHA256SUMS.txt"
status=SUCCESS
echo OPENFMO_RUNTIME_DEBUG_COMPLETE
