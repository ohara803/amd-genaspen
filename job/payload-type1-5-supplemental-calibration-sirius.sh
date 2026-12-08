#!/bin/bash
set -euo pipefail

module load rocm/7.2.0

REPO_URL="https://github.com/ohara803/amd-genaspen.git"
STAGE_ROOT="$PBSWRAP_DATA/pbswrap_stage_type0_20261125"
GENASPEN_SOURCE="$STAGE_ROOT/genaspen"
MEASURE_SOURCE="$PBSWRAP_DATA/measurement"
PRIOR_ROOT="$PBSWRAP_DATA/runs/53499.pbs/work/type1_5_calibration_53499"
OLD_LOG_A="$MEASURE_SOURCE/run_all.sh.o50858"
OLD_LOG_B="$MEASURE_SOURCE/run_all.sh.o51051"
TARGET_LOG="$PRIOR_ROOT/measurement/held_out_and_type5_measurements.log"
UV_BIN="$STAGE_ROOT/bin/uv"
PYTHON_DIST="$STAGE_ROOT/python"

job_number="${PBS_JOBID%%.*}"
if [[ ! "$job_number" =~ ^[0-9]+$ ]]; then
    echo "ERROR: invalid PBS_JOBID: $PBS_JOBID" >&2
    exit 1
fi

scratch_root="${TMPDIR:-/tmp}/amd_genaspen_type1_5_supplement_${job_number}"
repo_root="$scratch_root/repo"
genaspen_work="$scratch_root/genaspen_work"
experiment_root="$PBSWRAP_WORK/type1_5_calibration_${job_number}"
summary_dir="$PBSWRAP_WORK/summary"
mkdir -p "$scratch_root" "$experiment_root/logs" "$summary_dir"
run_log="$summary_dir/run_${job_number}.log"
exec > >(tee "$run_log") 2>&1

final_status="FAILED"
cleanup() {
    set +e
    cp "$run_log" "$experiment_root/logs/job_${job_number}.log" 2>/dev/null
    printf '%s\n' "$final_status" > "$experiment_root/JOB_STATUS.txt"
    tar -C "$PBSWRAP_WORK" -czf \
        "$summary_dir/type1_5_calibration_${job_number}.tar.gz" \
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

echo "=== PBS supplemental calibration job ==="
echo "PBS_JOBID=$PBS_JOBID"
for required in "$GENASPEN_SOURCE" "$OLD_LOG_A" "$OLD_LOG_B" "$TARGET_LOG" \
                "$PRIOR_ROOT/measurement/raw" "$MEASURE_SOURCE/mi300a_measure.py" \
                "$MEASURE_SOURCE/power_plateau.py" "$UV_BIN" \
                "$PYTHON_DIST/bin/python3.13"; do
    if [[ ! -e "$required" ]]; then
        echo "ERROR: required input missing: $required" >&2
        exit 1
    fi
done

git clone --depth 1 --branch main --single-branch "$REPO_URL" "$repo_root"
repo_commit="$(git -C "$repo_root" rev-parse HEAD)"
echo "repo_commit=$repo_commit"
mkdir -p "$experiment_root/input_snapshot" "$experiment_root/measurement"
printf '%s\n' "$repo_commit" > "$experiment_root/input_snapshot/repo_commit.txt"
printf '%s\n' "53499.pbs" > "$experiment_root/input_snapshot/reused_target_measurement_job.txt"
cp "$OLD_LOG_A" "$OLD_LOG_B" "$TARGET_LOG" "$experiment_root/input_snapshot/"
cp -a "$PRIOR_ROOT/measurement/raw" "$experiment_root/measurement/target_raw"

echo "=== Compile Type1, Type2, and Type4 HIP benchmarks ==="
bin_dir="$scratch_root/bin"
mkdir -p "$bin_dir"
rocm_path="$(hipconfig --rocmpath)"
for kernel in gemv syr trmv gemm symm trmm stencil_2d laplace; do
    hipcc -std=c++17 -O3 -pthread -x hip "$repo_root/hip_kernels/$kernel.hip" \
        -I"$rocm_path/include" -L"$rocm_path/lib" \
        -Wl,-rpath,"$rocm_path/lib" -lamd_smi -o "$bin_dir/$kernel"
done

supplemental_log="$experiment_root/measurement/supplemental_training.log"
mkdir -p "$experiment_root/measurement/training_raw"
measure_kernel() {
    local kernel="$1"
    local plan="$2"
    mkdir -p "$experiment_root/measurement/training_raw/$kernel"
    printf '%s\n' "$plan" | \
        BASELINE_SETTLE_SEC=15 python3 -B -u "$MEASURE_SOURCE/mi300a_measure.py" \
        "$bin_dir/$kernel" "$experiment_root/measurement/training_raw/$kernel"
}

echo "=== Measure disjoint supplemental training points ==="
{
    measure_kernel gemv $'train 5120 1400\ntrain 8192 900\ntrain 14336 500'
    measure_kernel syr $'train 5120 1100\ntrain 8192 450\ntrain 14336 230'
    measure_kernel trmv $'train 5120 1700\ntrain 8192 700\ntrain 14336 350'
    measure_kernel gemm $'train 640 3000\ntrain 1280 450\ntrain 2560 55'
    measure_kernel symm $'train 640 6000\ntrain 1280 850\ntrain 2560 110'
    measure_kernel trmm $'train 640 3000\ntrain 1280 450\ntrain 2560 55'
    measure_kernel stencil_2d $'train 4096 8000\ntrain 8192 2000\ntrain 16384 500'
    measure_kernel laplace $'train 4096 11000\ntrain 8192 2500\ntrain 16384 600'
} 2>&1 | tee "$supplemental_log"

echo "=== Create isolated GenASPEN working copy ==="
mkdir -p "$genaspen_work/kernels"
cp -a "$GENASPEN_SOURCE/aspen" "$genaspen_work/"
cp -a "$GENASPEN_SOURCE/src" "$genaspen_work/"
cp -a "$GENASPEN_SOURCE/llm_assistants" "$genaspen_work/"
cp "$GENASPEN_SOURCE/config.py" "$GENASPEN_SOURCE/pyproject.toml" \
   "$GENASPEN_SOURCE/uv.lock" "$genaspen_work/"
cp "$GENASPEN_SOURCE/kernels/kernel_pairs.yaml" \
   "$GENASPEN_SOURCE/kernels/run_kernel_size_energy.py" "$genaspen_work/kernels/"
mkdir -p "$genaspen_work/.venv/bin"
ln -s "$PYTHON_DIST/bin/python3.13" "$genaspen_work/.venv/bin/python"
ln -s python "$genaspen_work/.venv/bin/python3"
ln -s python "$genaspen_work/.venv/bin/python3.13"
ln -s "$GENASPEN_SOURCE/.venv/lib" "$genaspen_work/.venv/lib"
cp "$GENASPEN_SOURCE/.venv/pyvenv.cfg" "$genaspen_work/.venv/pyvenv.cfg"
sed -i "s#^home =.*#home = $PYTHON_DIST/bin#" "$genaspen_work/.venv/pyvenv.cfg"

patch -p1 -d "$genaspen_work" < "$repo_root/type1_5/runtime_type3_multiplier.patch"
make -C "$genaspen_work/aspen/tools/prediction" \
    TOPDIR="$genaspen_work/aspen" -B gpu_runtime_prediction

export PATH="$(dirname "$UV_BIN"):$PATH"
export PYTHONPATH="$genaspen_work:$genaspen_work/src"
export PYTHONDONTWRITEBYTECODE=1
export UV_PYTHON_DOWNLOADS=never

echo "=== Calibrate with supplemental train points and native held-out validation ==="
"$genaspen_work/.venv/bin/python" "$repo_root/type1_5/calibrate_type1_5.py" \
    --old-log-a "$OLD_LOG_A" \
    --old-log-b "$OLD_LOG_B" \
    --new-log "$TARGET_LOG" \
    --supplemental-log "$supplemental_log" \
    --base-machine "$repo_root/type1_5/base_machine/amd_mi300a_type0_balanced.aspen" \
    --old-power-root "$MEASURE_SOURCE/power_data" \
    --output-dir "$experiment_root" \
    --repo-root "$repo_root" \
    --genaspen-root "$genaspen_work" \
    --uv "$UV_BIN" \
    --repo-commit "$repo_commit"

find "$experiment_root/input_snapshot" -type f -exec sha256sum {} + \
    > "$experiment_root/input_snapshot/SHA256SUMS"
final_status="SUCCESS"
echo "TYPE1_5_SUPPLEMENTAL_CALIBRATION_SUCCESS"
