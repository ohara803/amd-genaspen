#!/bin/bash
set -euo pipefail

#PBSWRAP MODULE rocm/7.2.0

REPO_URL="https://github.com/ohara803/amd-genaspen.git"
STAGE_NAME="pbswrap_stage_type0_20261125"

cd "$PBSWRAP_WORK"
stage_root="$PBSWRAP_SRC/$STAGE_NAME"
GENASPEN_SOURCE="$stage_root/genaspen"
DATA_SOURCE="$PBSWRAP_DATA"
UV_BIN="$stage_root/bin/uv"
PYTHON_DIST="$stage_root/python"
PRIOR_ARCHIVE="$DATA_SOURCE/runs/51391.pbs/summary/type0_softmax_corrected_51391.tar.gz"

for required in \
    "$GENASPEN_SOURCE" \
    "$GENASPEN_SOURCE/.venv/lib" \
    "$UV_BIN" \
    "$PYTHON_DIST/bin/python3.13" \
    "$PRIOR_ARCHIVE"; do
    if [[ ! -e "$required" ]]; then
        echo "ERROR: PBSWRAP input is missing: $required" >&2
        exit 1
    fi
done

job_number="${PBS_JOBID%%.*}"
if [[ ! "$job_number" =~ ^[0-9]+$ ]]; then
    echo "ERROR: invalid PBS_JOBID: $PBS_JOBID" >&2
    exit 1
fi

summary_dir="$PBSWRAP_WORK/summary"
experiment_root="$PBSWRAP_WORK/type0_balanced_calibration_${job_number}"
genaspen_work="$PBSWRAP_WORK/genaspen_work"
mkdir -p "$summary_dir" "$experiment_root/logs" "$experiment_root/input_snapshot"
run_log="$summary_dir/run_${job_number}.log"
exec > >(tee "$run_log") 2>&1

final_status="FAILED"
cleanup() {
    set +e
    cp "$run_log" "$experiment_root/logs/job_${job_number}.log" 2>/dev/null
    printf '%s\n' "$final_status" > "$experiment_root/JOB_STATUS.txt"
    tar -C "$PBSWRAP_WORK" -czf \
        "$summary_dir/type0_balanced_calibration_${job_number}.tar.gz" \
        "$(basename "$experiment_root")"
    cp "$experiment_root/JOB_STATUS.txt" "$summary_dir/"
    if [[ -f "$experiment_root/evaluation/mape_summary.csv" ]]; then
        cp "$experiment_root/evaluation/mape_summary.csv" "$summary_dir/"
    fi
    if [[ -f "$experiment_root/EXECUTION_LOG.md" ]]; then
        cp "$experiment_root/EXECUTION_LOG.md" "$summary_dir/"
    fi
}
trap cleanup EXIT

echo "=== PBS job ==="
echo "PBS_JOBID=$PBS_JOBID"
echo "PBSWRAP_WORK=$PBSWRAP_WORK"

git clone --depth 1 --branch main --single-branch "$REPO_URL" repo
repo_root="$PBSWRAP_WORK/repo"
repo_commit="$(git -C "$repo_root" rev-parse HEAD)"
echo "repo_commit=$repo_commit"
printf '%s\n' "$repo_commit" > "$experiment_root/input_snapshot/repo_commit.txt"

echo "=== Extract successful 51391 measurement and baseline results ==="
mkdir -p "$PBSWRAP_WORK/prior"
tar -xzf "$PRIOR_ARCHIVE" -C "$PBSWRAP_WORK/prior"
prior_root="$PBSWRAP_WORK/prior/type0_softmax_corrected_51391"
measurement_csv="$prior_root/input_snapshot/measurement_summary.csv"
baseline_summary="$prior_root/evaluation/mape_summary.csv"
test -s "$measurement_csv"
test -s "$baseline_summary"
cp "$measurement_csv" "$experiment_root/input_snapshot/measurement_summary.csv"
cp "$baseline_summary" "$experiment_root/input_snapshot/baseline_mape_summary.csv"
cp "$GENASPEN_SOURCE/aspen/tools/prediction/gpu_runtime_prediction.cpp" \
    "$experiment_root/input_snapshot/"
cp "$GENASPEN_SOURCE/aspen/tools/prediction/gpu_power_prediction.cpp" \
    "$experiment_root/input_snapshot/"
find "$experiment_root/input_snapshot" -type f -exec sha256sum {} + \
    > "$experiment_root/input_snapshot/SHA256SUMS"

echo "=== Create isolated six-kernel GenASPEN copy ==="
mkdir -p "$genaspen_work/kernels"
cp -a "$GENASPEN_SOURCE/aspen" "$genaspen_work/"
cp -a "$GENASPEN_SOURCE/src" "$genaspen_work/"
cp -a "$GENASPEN_SOURCE/llm_assistants" "$genaspen_work/"
cp "$GENASPEN_SOURCE/config.py" "$genaspen_work/"
cp "$GENASPEN_SOURCE/pyproject.toml" "$genaspen_work/"
cp "$GENASPEN_SOURCE/uv.lock" "$genaspen_work/"
cp "$GENASPEN_SOURCE/kernels/kernel_pairs.yaml" "$genaspen_work/kernels/"
cp "$GENASPEN_SOURCE/kernels/run_kernel_size_energy.py" "$genaspen_work/kernels/"
for kernel in axpy copy dot softmax gelu relu; do
    mkdir -p "$genaspen_work/kernels/$kernel"
    cp "$repo_root/type0/cached_apps/$kernel.aspen" \
        "$genaspen_work/kernels/$kernel/app.aspen"
done

mkdir -p "$genaspen_work/.venv/bin"
ln -s "$PYTHON_DIST/bin/python3.13" "$genaspen_work/.venv/bin/python"
ln -s python "$genaspen_work/.venv/bin/python3"
ln -s python "$genaspen_work/.venv/bin/python3.13"
ln -s "$GENASPEN_SOURCE/.venv/lib" "$genaspen_work/.venv/lib"
cp "$GENASPEN_SOURCE/.venv/pyvenv.cfg" "$genaspen_work/.venv/pyvenv.cfg"
sed -i "s#^home =.*#home = $PYTHON_DIST/bin#" \
    "$genaspen_work/.venv/pyvenv.cfg"
python_bin="$genaspen_work/.venv/bin/python"

export PATH="$stage_root/bin:$PATH"
export PYTHONPATH="$genaspen_work:$genaspen_work/src"
export PYTHONDONTWRITEBYTECODE=1
export UV_PYTHON_DOWNLOADS=never

echo "=== Fit balanced Type0 coefficients and run native validation ==="
"$python_bin" "$repo_root/type0/calibrate_type0_balanced.py" \
    --measurement-csv "$measurement_csv" \
    --baseline-summary "$baseline_summary" \
    --output-dir "$experiment_root" \
    --genaspen-root "$genaspen_work" \
    --base-machine \
        "$genaspen_work/aspen/models/machine/sockets/amd_mi300a.aspen" \
    --uv "$UV_BIN" \
    --repo-commit "$repo_commit"

final_status="SUCCESS"
echo "TYPE0_BALANCED_CALIBRATION_SUCCESS"
