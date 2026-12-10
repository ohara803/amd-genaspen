#!/bin/bash
set -euo pipefail

#PBSWRAP MODULE rocm/7.2.0

REPO_URL="https://github.com/ohara803/amd-genaspen.git"
STAGE_NAME="pbswrap_stage_type0_20261125"
TYPE0_MEASUREMENT_JOB=51391
OLD_LULESH_JOB=53512
REPAIRED_LULESH_JOB=53658
: "${MODEL_JOB:?submit with qsub -v MODEL_JOB=<successful regeneration job>}"

cd "$PBSWRAP_WORK"
stage_root="$PBSWRAP_SRC/$STAGE_NAME"
genaspen_source="$stage_root/genaspen"
uv_bin="$stage_root/bin/uv"
python_dist="$stage_root/python"
measure_source="$PBSWRAP_DATA/measurement"
job_number="${PBS_JOBID%%.*}"
result="$PBSWRAP_WORK/type0_lulesh_restored_${job_number}"
summary="$PBSWRAP_WORK/summary"
scratch="$PBSWRAP_WORK/scratch"
genaspen_work="$PBSWRAP_WORK/genaspen_work"
mkdir -p "$result"/{input_snapshot,compile,smoke,measurement/raw,measurement/pilots,type0,lulesh,logs} "$summary" "$scratch"
run_log="$summary/run_${job_number}.log"
exec > >(tee "$run_log") 2>&1

status=FAILED
cleanup() {
    set +e
    cp "$run_log" "$result/logs/job_${job_number}.log" 2>/dev/null
    printf '%s\n' "$status" > "$result/JOB_STATUS.txt"
    tar -C "$PBSWRAP_WORK" -czf "$summary/type0_lulesh_restored_${job_number}.tar.gz" "$(basename "$result")"
    cp "$result/JOB_STATUS.txt" "$summary/"
    [[ -f "$result/EXECUTION_LOG.md" ]] && cp "$result/EXECUTION_LOG.md" "$summary/"
    [[ -f "$result/type0/evaluation/mape_summary.csv" ]] && cp "$result/type0/evaluation/mape_summary.csv" "$summary/type0_mape_summary.csv"
    [[ -f "$result/lulesh/evaluation/mape_summary.csv" ]] && cp "$result/lulesh/evaluation/mape_summary.csv" "$summary/lulesh_mape_summary.csv"
}
trap cleanup EXIT

find_archive() {
    local job="$1" name="$2" candidate
    for candidate in \
      "$PBSWRAP_DATA/runs/${job}.pbs/work/summary/${name}_${job}.tar.gz" \
      "$PBSWRAP_DATA/runs/${job}.pbs/summary/${name}_${job}.tar.gz"; do
        if [[ -f "$candidate" ]]; then printf '%s\n' "$candidate"; return 0; fi
    done
    echo "archive not found for job=$job name=$name" >&2
    return 1
}

model_archive="$(find_archive "$MODEL_JOB" type0_lulesh_regeneration)"
type0_archive="$(find_archive "$TYPE0_MEASUREMENT_JOB" type0_softmax_corrected)"
old_lulesh_archive="$(find_archive "$OLD_LULESH_JOB" type6_7_calibration)"
repaired_lulesh_archive="$(find_archive "$REPAIRED_LULESH_JOB" spmm_lulesh_repaired)"
for required in "$genaspen_source" "$uv_bin" "$python_dist/bin/python3.13" \
                "$measure_source/mi300a_measure.py" "$model_archive" "$type0_archive" \
                "$old_lulesh_archive" "$repaired_lulesh_archive"; do
    [[ -e "$required" ]] || { echo "missing input: $required" >&2; exit 1; }
done

git clone --depth 1 --branch main --single-branch "$REPO_URL" repo
repo_root="$PBSWRAP_WORK/repo"
repo_commit="$(git -C "$repo_root" rev-parse HEAD)"
printf '%s\n' "$repo_commit" | tee "$result/input_snapshot/repo_commit.txt"
printf '%s\n' "$MODEL_JOB" > "$result/input_snapshot/model_job.txt"
printf '%s\n' "$model_archive" "$type0_archive" "$old_lulesh_archive" \
  "$repaired_lulesh_archive" > "$result/input_snapshot/input_archives.txt"

mkdir -p "$scratch/models" "$scratch/type0_old" "$scratch/lulesh_old" "$scratch/lulesh_repaired"
tar -xzf "$model_archive" -C "$scratch/models"
tar -xzf "$type0_archive" -C "$scratch/type0_old"
tar -xzf "$old_lulesh_archive" -C "$scratch/lulesh_old"
tar -xzf "$repaired_lulesh_archive" -C "$scratch/lulesh_repaired"
model_root="$scratch/models/type0_lulesh_regeneration_${MODEL_JOB}"
type0_old="$scratch/type0_old/type0_softmax_corrected_${TYPE0_MEASUREMENT_JOB}"
lulesh_old="$scratch/lulesh_old/type6_7_calibration_${OLD_LULESH_JOB}"
repaired_lulesh="$scratch/lulesh_repaired/spmm_lulesh_repaired_${REPAIRED_LULESH_JOB}"
test -d "$model_root/models/generated"
test -s "$type0_old/input_snapshot/measurement_summary.csv"
test -s "$lulesh_old/measurement/sparse_measurements.log"
test -d "$repaired_lulesh/calibrated/input_snapshot/app_models"

echo "=== Compile and smoke-test thirteen LULESH replay binaries ==="
lulesh=(
    fill_sig integrateStress acc_final_force hgc fb collect_final_force
    accelerationForNode applyAccelerationBoundaryConditionsForNodes
    calcVelocityForNodes calcPositionForNodes calcKinematicsForElems
    calcStrainRates calcMonotonicQGradientsForElems
)
bin_dir="$scratch/bin"; mkdir -p "$bin_dir"
for index in "${!lulesh[@]}"; do
    kernel="${lulesh[$index]}"
    if ! hipcc -std=c++17 -O3 -x hip -DREPLAY_ID="$index" \
      "$repo_root/hip_kernels/lulesh_replay.hip" -pthread -lamd_smi \
      -o "$bin_dir/lulesh_$kernel" > "$result/compile/${kernel}.log" 2>&1; then
        echo "compile failed: $kernel" >&2; exit 1
    fi
    [[ -x "$bin_dir/lulesh_$kernel" ]] || {
        echo "compile produced no executable: $kernel" >&2; exit 1;
    }
    "$bin_dir/lulesh_$kernel" 16 2 > "$result/smoke/${kernel}.txt" 2>&1 || exit 1
    grep -q LULESH_REPLAY_SUCCESS "$result/smoke/${kernel}.txt" || exit 1
done

pilot_ms() {
    local binary="$1" output="$2"
    "$binary" 192 3 > "$output" 2>&1
    sed -n 's/.*avg_ms=\([0-9.eE+-]*\).*/\1/p' "$output" | tail -n 1
}
iterations_for() {
    "$python_dist/bin/python3.13" -c \
      'import math,sys; p=float(sys.argv[1]); ratio=float(sys.argv[2])/float(sys.argv[3]); e=max(p*ratio,0.003); print(max(1,min(2000000,math.ceil(2200.0/e))))' \
      "$1" "$2" "$3"
}
make_plan() {
    local pilot="$1" dimension="$2" phase size numerator denominator iterations
    for item in 'train 96' 'target 112' 'train 128' 'target 144' 'train 160' 'target 176' 'train 192'; do
        read -r phase size <<< "$item"
        if [[ "$dimension" == 2 ]]; then numerator=$(( (size+1)*(size+1) )); denominator=$((193*193));
        else numerator=$((size*size*size)); denominator=$((192*192*192)); fi
        iterations="$(iterations_for "$pilot" "$numerator" "$denominator")"
        printf '%s %s %s\n' "$phase" "$size" "$iterations"
    done
}

echo "=== Measure GH1-compatible LULESH replay semantics ==="
lulesh_log="$result/measurement/lulesh_measurements.log"
: > "$lulesh_log"
for kernel in "${lulesh[@]}"; do
    raw="$result/measurement/raw/lulesh_$kernel"; mkdir -p "$raw"
    pilot="$(pilot_ms "$bin_dir/lulesh_$kernel" "$result/measurement/pilots/${kernel}.txt")"
    [[ "$pilot" =~ ^[0-9]+([.][0-9]+)?([eE][-+]?[0-9]+)?$ ]] || {
        echo "invalid pilot runtime for $kernel: $pilot" >&2; exit 1;
    }
    dimension=3
    [[ "$kernel" == applyAccelerationBoundaryConditionsForNodes ]] && dimension=2
    plan="$result/measurement/${kernel}_plan.txt"
    make_plan "$pilot" "$dimension" > "$plan"
    BASELINE_SETTLE_SEC=5 python3 -B -u "$measure_source/mi300a_measure.py" \
      "$bin_dir/lulesh_$kernel" "$raw" < "$plan" 2>&1 | tee -a "$lulesh_log"
done
[[ "$(grep -c '\[DONE\] 7 measurements' "$lulesh_log")" == 13 ]] || {
    echo "incomplete LULESH measurement log" >&2; exit 1;
}
if grep -q '\[ABORT\]' "$lulesh_log"; then
    echo "aborted LULESH measurement found" >&2; exit 1
fi

echo "=== Create isolated GenASPEN predictor copy and install regenerated apps ==="
mkdir -p "$genaspen_work/kernels"
for item in aspen src llm_assistants examples cache paper; do cp -a "$genaspen_source/$item" "$genaspen_work/"; done
cp "$genaspen_source/config.py" "$genaspen_source/pyproject.toml" "$genaspen_source/uv.lock" "$genaspen_work/"
cp "$genaspen_source/kernels/kernel_pairs.yaml" "$genaspen_source/kernels/run_kernel_size_energy.py" "$genaspen_work/kernels/"
mkdir -p "$genaspen_work/.venv/bin"
ln -s "$python_dist/bin/python3.13" "$genaspen_work/.venv/bin/python"
ln -s python "$genaspen_work/.venv/bin/python3"
ln -s python "$genaspen_work/.venv/bin/python3.13"
ln -s "$genaspen_source/.venv/lib" "$genaspen_work/.venv/lib"
cp "$genaspen_source/.venv/pyvenv.cfg" "$genaspen_work/.venv/pyvenv.cfg"
sed -i "s#^home =.*#home = $python_dist/bin#" "$genaspen_work/.venv/pyvenv.cfg"
python_bin="$genaspen_work/.venv/bin/python"
app_source="$scratch/app_source"
mkdir -p "$app_source"/{spmv,spmm,lulesh}
cp "$lulesh_old/input_snapshot/app_models/spmv.original.aspen" "$app_source/spmv/app.aspen"
cp "$lulesh_old/input_snapshot/app_models/spmm.original.aspen" "$app_source/spmm/app.aspen"
"$python_dist/bin/python3.13" - \
  "$model_root/model_validation.csv" "$model_root/models/generated" \
  "$repo_root/type0/cached_apps" \
  "$repaired_lulesh/calibrated/input_snapshot/app_models" \
  "$genaspen_work/kernels" "$app_source/lulesh" \
  "$result/input_snapshot/model_selection.csv" <<'PY'
import csv, pathlib, shutil, sys
validation, generated, type0_fallback, lulesh_fallback, type0_out, lulesh_out, audit = map(pathlib.Path, sys.argv[1:])
rows=list(csv.DictReader(validation.open()))
selected=[]
for row in rows:
    kernel=row['kernel']
    apes=[float(row[f'{metric}_ape_percent']) for metric in ('flops','loads','stores')]
    accepted=max(apes) <= 10.0
    if kernel.startswith('lulesh_'):
        short=kernel.removeprefix('lulesh_')
        source=(generated/f'{kernel}.aspen') if accepted else (lulesh_fallback/f'{short}.original.aspen')
        target=lulesh_out/f'{short}.aspen'
    else:
        source=(generated/f'{kernel}.aspen') if accepted else (type0_fallback/f'{kernel}.aspen')
        target=type0_out/kernel/'app.aspen'
    target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(source,target)
    selected.append({'kernel':kernel,'max_static_ape_percent':max(apes),
                     'selection':'regenerated' if accepted else 'validated_fallback',
                     'source':str(source),'target':str(target)})
with audit.open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(selected[0]));w.writeheader();w.writerows(selected)
PY

export PATH="$stage_root/bin:$PATH" PYTHONPATH="$genaspen_work:$genaspen_work/src"
export PYTHONDONTWRITEBYTECODE=1 UV_PYTHON_DOWNLOADS=never
"$python_bin" "$repo_root/type6_7/patch_prediction_sources.py" "$genaspen_work"
make -C "$genaspen_work/aspen/tools/prediction" TOPDIR="$genaspen_work/aspen" -B gpu_runtime_prediction gpu_power_prediction

echo "=== Calibrate Type0 with one FLOP-time coefficient and predict six kernels ==="
legacy_csv="$type0_old/input_snapshot/measurement_summary.csv"
reference_csv="$result/input_snapshot/type0_reference_measurements.csv"
"$python_bin" "$repo_root/type0/prepare_softmax_reference_measurements.py" \
  "$legacy_csv" "$reference_csv" "$result/input_snapshot/softmax_reference_audit.json"
if ! "$python_bin" "$repo_root/type0/calibrate_type0_balanced.py" \
  --measurement-csv "$reference_csv" \
  --baseline-summary "$type0_old/evaluation/mape_summary.csv" \
  --output-dir "$result/type0" --genaspen-root "$genaspen_work" \
  --base-machine "$repo_root/type6_7/base_machine/amd_mi300a_sirius_type1_5_balanced.aspen" \
  --uv "$uv_bin" --repo-commit "$repo_commit"; then
    echo "Type0 calibration failed" >&2; exit 1
fi

echo "=== Apply fixed Type0 coefficients, recalibrate LULESH, and predict ==="
type0_machine="$result/type0/machine_model/amd_mi300a_sirius_type0_balanced.aspen"
if ! "$python_bin" "$repo_root/type6_7/calibrate_type6_7.py" \
  --sparse-log "$lulesh_old/measurement/sparse_measurements.log" \
  --lulesh-log "$lulesh_log" --base-machine "$type0_machine" \
  --app-source "$app_source" --genaspen-root "$genaspen_work" \
  --output-dir "$result/lulesh" --repo-commit "$repo_commit"; then
    echo "LULESH calibration failed" >&2; exit 1
fi

cat > "$result/EXECUTION_LOG.md" <<EOF
# Type0 and LULESH restored-semantics execution log

- Status: COMPLETE
- Repository commit: $repo_commit
- Model-generation job: $MODEL_JOB
- Model selection: regenerated only when FLOP/load/store maximum APE <= 10%; otherwise validated fallback
- Type0: six target HIP models selected by static audit; runtime = bytes/bw + one FLOP-time coefficient
- Softmax: a[0] removed; no post-change measurement; MAPE uses legacy measurements as reference only
- LULESH: thirteen target HIP models selected by static audit and fresh MI300A measurements
- restore_before_each_iteration: collect_final_force, applyAccelerationBoundaryConditionsForNodes, calcVelocityForNodes, calcPositionForNodes, calcStrainRates
- Restore-kernel runtime: kernel-only HIP events
- Restore-kernel power: ENVELOPE_INCLUDES_RESTORE
- LULESH Type0 runtime: fixed Type0 coefficients plus one fitted shared LULESH multiplier
EOF
find "$result/input_snapshot" -type f -exec sha256sum {} + > "$result/input_snapshot/SHA256SUMS"
status=SUCCESS
echo "TYPE0_LULESH_RESTORED_SUCCESS"
