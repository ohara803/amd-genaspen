#!/bin/bash
set -euo pipefail

module load rocm/7.2.0

REPO_URL="https://github.com/ohara803/amd-genaspen.git"
if [[ -n "${PBSWRAP_DATA:-}" && -n "${PBSWRAP_WORK:-}" ]]; then
    SHARED_BASE="$PBSWRAP_DATA"
    STAGE_ROOT="$PBSWRAP_DATA/pbswrap_stage_type0_20261125"
    RUN_PARENT="$PBSWRAP_WORK"
else
    SHARED_BASE="/work/CSPP/ohara_803/20261120_amd_genaspen"
    STAGE_ROOT="$SHARED_BASE/pbswrap_stage_type0_20261125"
    RUN_PARENT="$SHARED_BASE/runs/type6_7_calibration_${PBS_JOBID%%.*}"
fi
GENASPEN_SOURCE="$STAGE_ROOT/genaspen"
MEASURE_SOURCE="$SHARED_BASE/measurement"
UV_BIN="$STAGE_ROOT/bin/uv"
PYTHON_DIST="$STAGE_ROOT/python"
app_model_source="${APP_MODEL_SOURCE:-$GENASPEN_SOURCE/kernels}"
if [[ "$app_model_source" != /* ]]; then
    app_model_source="$SHARED_BASE/$app_model_source"
fi

job_number="${PBS_JOBID%%.*}"
if [[ ! "$job_number" =~ ^[0-9]+$ ]]; then
    echo "ERROR: invalid PBS_JOBID: $PBS_JOBID" >&2
    exit 1
fi

scratch_root="${TMPDIR:-/tmp}/amd_genaspen_type6_7_${job_number}"
repo_root="$scratch_root/repo"
genaspen_work="$scratch_root/genaspen_work"
run_root="$RUN_PARENT"
experiment_root="$run_root/type6_7_calibration_${job_number}"
summary_dir="$run_root/summary"
mkdir -p "$scratch_root" "$experiment_root/logs" "$summary_dir"
run_log="$summary_dir/run_${job_number}.log"
exec > >(tee "$run_log") 2>&1

final_status="FAILED"
cleanup() {
    set +e
    cp "$run_log" "$experiment_root/logs/job_${job_number}.log" 2>/dev/null
    printf '%s\n' "$final_status" > "$experiment_root/JOB_STATUS.txt"
    tar -C "$run_root" -czf "$summary_dir/type6_7_calibration_${job_number}.tar.gz" \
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
echo "scratch_root=$scratch_root"
echo "run_root=$run_root"

for required in "$GENASPEN_SOURCE" "$MEASURE_SOURCE/mi300a_measure.py" \
                "$MEASURE_SOURCE/power_plateau.py" "$UV_BIN" \
                "$PYTHON_DIST/bin/python3.13"; do
    if [[ ! -e "$required" ]]; then
        echo "ERROR: required input missing: $required" >&2
        exit 1
    fi
done

echo "=== Clone authoritative repository ==="
git clone --depth 1 --branch main --single-branch "$REPO_URL" "$repo_root"
repo_commit="$(git -C "$repo_root" rev-parse HEAD)"
echo "repo_commit=$repo_commit"
mkdir -p "$experiment_root/input_snapshot"
printf '%s\n' "$repo_commit" > "$experiment_root/input_snapshot/repo_commit.txt"
cp "$MEASURE_SOURCE/mi300a_measure.py" "$MEASURE_SOURCE/power_plateau.py" \
   "$experiment_root/input_snapshot/"
hipcc --version > "$experiment_root/input_snapshot/hipcc_version.txt" 2>&1
uname -a > "$experiment_root/input_snapshot/uname.txt"

echo "=== Compile full HIP applications and all replay binaries ==="
bin_dir="$scratch_root/bin"
object_dir="$scratch_root/objects"
mkdir -p "$bin_dir" "$object_dir" "$experiment_root/compile"
hipcc -std=c++17 -O3 -x hip "$repo_root/hip_kernels/spmv.hip" \
    -pthread -lamd_smi -o "$bin_dir/spmv" \
    > "$experiment_root/compile/spmv.log" 2>&1
hipcc -std=c++17 -O3 -x hip "$repo_root/hip_kernels/spmm.hip" \
    -pthread -lamd_smi -o "$bin_dir/spmm" \
    > "$experiment_root/compile/spmm.log" 2>&1
hipcc -std=c++17 -O3 -x hip \
    "$repo_root/hip_kernels/lulesh.hip" \
    "$repo_root/hip_kernels/lulesh_init.hip" \
    "$repo_root/hip_kernels/lulesh_util.hip" \
    "$repo_root/hip_kernels/lulesh_viz.hip" \
    -o "$bin_dir/lulesh" > "$experiment_root/compile/lulesh.log" 2>&1

lulesh_kernels=(
    fill_sig integrateStress acc_final_force hgc fb collect_final_force
    accelerationForNode applyAccelerationBoundaryConditionsForNodes
    calcVelocityForNodes calcPositionForNodes calcKinematicsForElems
    calcStrainRates calcMonotonicQGradientsForElems
)
for index in "${!lulesh_kernels[@]}"; do
    kernel="${lulesh_kernels[$index]}"
    echo "[COMPILE REPLAY] $kernel"
    hipcc -std=c++17 -O3 -x hip -DREPLAY_ID="$index" \
        "$repo_root/hip_kernels/lulesh_replay.hip" \
        -pthread -lamd_smi -o "$bin_dir/lulesh_$kernel" \
        > "$experiment_root/compile/replay_${kernel}.log" 2>&1
done

echo "=== Compile every extracted kernel-only HIP source ==="
for source in "$repo_root/hip_kernels_only/spmv_kernel.hip" \
              "$repo_root/hip_kernels_only/spmm_kernel.hip" \
              "$repo_root"/hip_kernels_only/lulesh/*.hip; do
    stem="$(basename "$source" .hip)"
    hipcc -std=c++17 -O3 -x hip -c "$source" \
        -o "$object_dir/${stem}.o" \
        > "$experiment_root/compile/kernel_only_${stem}.log" 2>&1
done
find "$object_dir" -type f -name '*.o' -printf '%f\n' | sort \
    > "$experiment_root/compile/kernel_only_objects.txt"

echo "=== Correctness smoke runs ==="
mkdir -p "$experiment_root/smoke"
"$bin_dir/spmv" 10000 2 > "$experiment_root/smoke/spmv.txt" 2>&1
"$bin_dir/spmm" 1000 1 > "$experiment_root/smoke/spmm.txt" 2>&1
"$bin_dir/lulesh" -q -s 16 -i 1 -z 1 \
    > "$experiment_root/smoke/lulesh.txt" 2>&1
grep -q 'SPMV_SUCCESS' "$experiment_root/smoke/spmv.txt"
grep -q 'SPMM_SUCCESS' "$experiment_root/smoke/spmm.txt"
grep -q 'HIP Kernel Timing' "$experiment_root/smoke/lulesh.txt"
for kernel in "${lulesh_kernels[@]}"; do
    "$bin_dir/lulesh_$kernel" 16 2 \
        > "$experiment_root/smoke/lulesh_${kernel}.txt" 2>&1
    grep -q 'LULESH_REPLAY_SUCCESS' \
        "$experiment_root/smoke/lulesh_${kernel}.txt"
done
printf '%s\n' 'FULL_AND_KERNEL_ONLY_HIP_SMOKE_SUCCESS' \
    > "$experiment_root/smoke/STATUS.txt"

measurement_root="$experiment_root/measurement"
mkdir -p "$measurement_root/raw/spmv" "$measurement_root/raw/spmm" \
         "$measurement_root/pilots"

reuse_measurement_root="${REUSE_MEASUREMENT_ROOT:-}"
if [[ -n "$reuse_measurement_root" ]]; then
    if [[ "$reuse_measurement_root" != /* ]]; then
        reuse_measurement_root="$SHARED_BASE/$reuse_measurement_root"
    fi
    echo "=== Reuse complete measurements from an earlier failed job ==="
    for required in "$reuse_measurement_root/sparse_measurements.log" \
                    "$reuse_measurement_root/lulesh_measurements.log"; do
        if [[ ! -f "$required" ]]; then
            echo "ERROR: reusable measurement input missing: $required" >&2
            exit 1
        fi
    done
    sparse_done="$(grep -c '\[DONE\] 7 measurements' \
        "$reuse_measurement_root/sparse_measurements.log")"
    lulesh_done="$(grep -c '\[DONE\] 7 measurements' \
        "$reuse_measurement_root/lulesh_measurements.log")"
    if [[ "$sparse_done" != 2 || "$lulesh_done" != 13 ]]; then
        echo "ERROR: incomplete reusable measurements: sparse=$sparse_done lulesh=$lulesh_done" >&2
        exit 1
    fi
    cp -a "$reuse_measurement_root/." "$measurement_root/"
    printf '%s\n' "$reuse_measurement_root" \
        > "$experiment_root/input_snapshot/reused_measurement_root.txt"
    sparse_log="$measurement_root/sparse_measurements.log"
    lulesh_log="$measurement_root/lulesh_measurements.log"
else

pilot_ms() {
    local binary="$1"
    local size="$2"
    local iterations="$3"
    local output="$4"
    "$binary" "$size" "$iterations" > "$output" 2>&1
    sed -n 's/.*avg_ms=\([0-9.eE+-]*\).*/\1/p' "$output" | tail -n 1
}

iterations_for() {
    local pilot="$1"
    local numerator="$2"
    local denominator="$3"
    "$PYTHON_DIST/bin/python3.13" -c \
      'import math,sys; p=float(sys.argv[1]); ratio=float(sys.argv[2])/float(sys.argv[3]); e=max(p*ratio,0.003); print(max(1,min(2000000,math.ceil(2200.0/e))))' \
      "$pilot" "$numerator" "$denominator"
}

make_sparse_plan() {
    local pilot="$1"
    for item in 'train 1000000' 'target 2000000' 'train 4000000' \
                'target 6000000' 'train 8000000' 'target 12000000' \
                'train 16000000'; do
        read -r phase size <<< "$item"
        iterations="$(iterations_for "$pilot" "$size" 16000000)"
        printf '%s %s %s\n' "$phase" "$size" "$iterations"
    done
}

echo "=== Pilot and measure SpMV/SpMM ==="
spmv_pilot="$(pilot_ms "$bin_dir/spmv" 16000000 3 \
    "$measurement_root/pilots/spmv.txt")"
spmm_pilot="$(pilot_ms "$bin_dir/spmm" 16000000 1 \
    "$measurement_root/pilots/spmm.txt")"
make_sparse_plan "$spmv_pilot" > "$measurement_root/spmv_plan.txt"
make_sparse_plan "$spmm_pilot" > "$measurement_root/spmm_plan.txt"
sparse_log="$measurement_root/sparse_measurements.log"
{
    BASELINE_SETTLE_SEC=5 python3 -B -u "$MEASURE_SOURCE/mi300a_measure.py" \
        "$bin_dir/spmv" "$measurement_root/raw/spmv" \
        < "$measurement_root/spmv_plan.txt"
    BASELINE_SETTLE_SEC=5 python3 -B -u "$MEASURE_SOURCE/mi300a_measure.py" \
        "$bin_dir/spmm" "$measurement_root/raw/spmm" \
        < "$measurement_root/spmm_plan.txt"
} 2>&1 | tee "$sparse_log"

make_lulesh_plan() {
    local pilot="$1"
    local dimension="$2"
    for item in 'train 96' 'target 112' 'train 128' 'target 144' \
                'train 160' 'target 176' 'train 192'; do
        read -r phase size <<< "$item"
        if [[ "$dimension" == 2 ]]; then
            numerator=$(( (size + 1) * (size + 1) ))
            denominator=$(( 193 * 193 ))
        else
            numerator=$(( size * size * size ))
            denominator=$(( 192 * 192 * 192 ))
        fi
        iterations="$(iterations_for "$pilot" "$numerator" "$denominator")"
        printf '%s %s %s\n' "$phase" "$size" "$iterations"
    done
}

echo "=== Pilot and measure thirteen LULESH kernels ==="
lulesh_log="$measurement_root/lulesh_measurements.log"
: > "$lulesh_log"
for kernel in "${lulesh_kernels[@]}"; do
    mkdir -p "$measurement_root/raw/lulesh_$kernel"
    pilot="$(pilot_ms "$bin_dir/lulesh_$kernel" 192 3 \
        "$measurement_root/pilots/lulesh_${kernel}.txt")"
    dimension=3
    if [[ "$kernel" == applyAccelerationBoundaryConditionsForNodes ]]; then
        dimension=2
    fi
    plan="$measurement_root/lulesh_${kernel}_plan.txt"
    make_lulesh_plan "$pilot" "$dimension" > "$plan"
    BASELINE_SETTLE_SEC=5 python3 -B -u "$MEASURE_SOURCE/mi300a_measure.py" \
        "$bin_dir/lulesh_$kernel" "$measurement_root/raw/lulesh_$kernel" \
        < "$plan" 2>&1 | tee -a "$lulesh_log"
done
fi

echo "=== Create isolated GenASPEN working copy ==="
mkdir -p "$genaspen_work/kernels"
cp -a "$GENASPEN_SOURCE/aspen" "$genaspen_work/"
cp -a "$GENASPEN_SOURCE/src" "$genaspen_work/"
cp -a "$GENASPEN_SOURCE/llm_assistants" "$genaspen_work/"
cp "$GENASPEN_SOURCE/config.py" "$GENASPEN_SOURCE/pyproject.toml" \
   "$GENASPEN_SOURCE/uv.lock" "$genaspen_work/"
cp "$GENASPEN_SOURCE/kernels/kernel_pairs.yaml" \
   "$GENASPEN_SOURCE/kernels/run_kernel_size_energy.py" \
   "$genaspen_work/kernels/"
mkdir -p "$genaspen_work/.venv/bin"
ln -s "$PYTHON_DIST/bin/python3.13" "$genaspen_work/.venv/bin/python"
ln -s python "$genaspen_work/.venv/bin/python3"
ln -s python "$genaspen_work/.venv/bin/python3.13"
ln -s "$GENASPEN_SOURCE/.venv/lib" "$genaspen_work/.venv/lib"
cp "$GENASPEN_SOURCE/.venv/pyvenv.cfg" "$genaspen_work/.venv/pyvenv.cfg"
sed -i "s#^home =.*#home = $PYTHON_DIST/bin#" \
    "$genaspen_work/.venv/pyvenv.cfg"

echo "=== Patch and build job-local Type6/Type7 predictors ==="
"$genaspen_work/.venv/bin/python" \
    "$repo_root/type6_7/patch_prediction_sources.py" "$genaspen_work"
make -C "$genaspen_work/aspen/tools/prediction" \
    TOPDIR="$genaspen_work/aspen" -B \
    gpu_runtime_prediction gpu_power_prediction

export PATH="$(dirname "$UV_BIN"):$PATH"
export PYTHONPATH="$genaspen_work:$genaspen_work/src"
export PYTHONDONTWRITEBYTECODE=1
export UV_PYTHON_DOWNLOADS=never

echo "=== Calibrate Type6/Type7 and run native held-out predictions ==="
"$genaspen_work/.venv/bin/python" \
    "$repo_root/type6_7/calibrate_type6_7.py" \
    --sparse-log "$sparse_log" \
    --lulesh-log "$lulesh_log" \
    --base-machine \
      "$repo_root/type6_7/base_machine/amd_mi300a_sirius_type1_5_balanced.aspen" \
    --app-source "$app_model_source" \
    --genaspen-root "$genaspen_work" \
    --output-dir "$experiment_root" \
    --repo-commit "$repo_commit"

find "$experiment_root/input_snapshot" -type f -exec sha256sum {} + \
    > "$experiment_root/input_snapshot/SHA256SUMS"
final_status="SUCCESS"
echo "TYPE6_7_CALIBRATION_SUCCESS"
