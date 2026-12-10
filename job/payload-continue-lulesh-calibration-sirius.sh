#!/bin/bash
set -euo pipefail

#PBSWRAP MODULE rocm/7.2.0

REPO_URL="https://github.com/ohara803/amd-genaspen.git"
STAGE_NAME="pbswrap_stage_type0_20261125"
MODEL_JOB=54083
MEASUREMENT_JOB=54087
OLD_LULESH_JOB=53512
REPAIRED_LULESH_JOB=53658

cd "$PBSWRAP_WORK"
stage_root="$PBSWRAP_SRC/$STAGE_NAME"
genaspen_source="$stage_root/genaspen"
python_dist="$stage_root/python"
job_number="${PBS_JOBID%%.*}"
result="$PBSWRAP_WORK/lulesh_continuation_${job_number}"
summary="$PBSWRAP_WORK/summary"
scratch="$PBSWRAP_WORK/scratch"
genaspen_work="$PBSWRAP_WORK/genaspen_work"
mkdir -p "$result"/{input_snapshot,lulesh,logs} "$summary" "$scratch"
run_log="$summary/run_${job_number}.log"
exec > >(tee "$run_log") 2>&1

status=FAILED
cleanup() {
  set +e
  cp "$run_log" "$result/logs/job_${job_number}.log" 2>/dev/null
  printf '%s\n' "$status" > "$result/JOB_STATUS.txt"
  tar -C "$PBSWRAP_WORK" -czf "$summary/lulesh_continuation_${job_number}.tar.gz" "$(basename "$result")"
  cp "$result/JOB_STATUS.txt" "$summary/"
  [[ -f "$result/lulesh/evaluation/mape_summary.csv" ]] && cp "$result/lulesh/evaluation/mape_summary.csv" "$summary/lulesh_mape_summary.csv"
}
trap cleanup EXIT

find_archive() {
  local job="$1" name="$2" candidate
  for candidate in \
    "$PBSWRAP_DATA/runs/${job}.pbs/work/summary/${name}_${job}.tar.gz" \
    "$PBSWRAP_DATA/runs/${job}.pbs/summary/${name}_${job}.tar.gz"; do
    [[ -f "$candidate" ]] && { printf '%s\n' "$candidate"; return 0; }
  done
  return 1
}
model_archive="$(find_archive "$MODEL_JOB" type0_lulesh_regeneration)"
measurement_archive="$(find_archive "$MEASUREMENT_JOB" type0_lulesh_restored)"
old_archive="$(find_archive "$OLD_LULESH_JOB" type6_7_calibration)"
repaired_archive="$(find_archive "$REPAIRED_LULESH_JOB" spmm_lulesh_repaired)"

git clone --depth 1 --branch main --single-branch "$REPO_URL" repo
repo_root="$PBSWRAP_WORK/repo"
repo_commit="$(git -C "$repo_root" rev-parse HEAD)"
printf '%s\n' "$repo_commit" > "$result/input_snapshot/repo_commit.txt"

for item in model measurement old repaired; do mkdir -p "$scratch/$item"; done
tar -xzf "$model_archive" -C "$scratch/model"
tar -xzf "$measurement_archive" -C "$scratch/measurement"
tar -xzf "$old_archive" -C "$scratch/old"
tar -xzf "$repaired_archive" -C "$scratch/repaired"
model_root="$scratch/model/type0_lulesh_regeneration_${MODEL_JOB}"
measurement_root="$scratch/measurement/type0_lulesh_restored_${MEASUREMENT_JOB}"
old_root="$scratch/old/type6_7_calibration_${OLD_LULESH_JOB}"
repaired_root="$scratch/repaired/spmm_lulesh_repaired_${REPAIRED_LULESH_JOB}"
test -s "$measurement_root/measurement/lulesh_measurements.log"
test -s "$measurement_root/type0/machine_model/amd_mi300a_sirius_type0_balanced.aspen"

mkdir -p "$genaspen_work"
for item in aspen src llm_assistants examples cache paper; do cp -a "$genaspen_source/$item" "$genaspen_work/"; done
cp "$genaspen_source/config.py" "$genaspen_source/pyproject.toml" "$genaspen_source/uv.lock" "$genaspen_work/"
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
cp "$old_root/input_snapshot/app_models/spmv.original.aspen" "$app_source/spmv/app.aspen"
cp "$old_root/input_snapshot/app_models/spmm.original.aspen" "$app_source/spmm/app.aspen"
"$python_bin" - "$model_root/model_validation.csv" "$model_root/models/generated" \
  "$repaired_root/calibrated/input_snapshot/app_models" "$app_source/lulesh" \
  "$result/input_snapshot/model_selection.csv" <<'PY'
import csv,pathlib,shutil,sys
validation,generated,fallback,out,audit=map(pathlib.Path,sys.argv[1:])
rows=[]
for r in csv.DictReader(validation.open()):
    if not r['kernel'].startswith('lulesh_'): continue
    short=r['kernel'].removeprefix('lulesh_')
    apes=[float(r[f'{m}_ape_percent']) for m in ('flops','loads','stores')]
    accepted=max(apes)<=10
    src=generated/f"lulesh_{short}.aspen" if accepted else fallback/f'{short}.original.aspen'
    dst=out/f'{short}.aspen'; shutil.copy2(src,dst)
    rows.append({'kernel':short,'max_static_ape_percent':max(apes),
                 'selection':'regenerated' if accepted else 'validated_fallback'})
with audit.open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
PY

export PYTHONPATH="$genaspen_work:$genaspen_work/src" PYTHONDONTWRITEBYTECODE=1
"$python_bin" "$repo_root/type6_7/patch_prediction_sources.py" "$genaspen_work"
make -C "$genaspen_work/aspen/tools/prediction" TOPDIR="$genaspen_work/aspen" -B gpu_runtime_prediction gpu_power_prediction
if ! "$python_bin" "$repo_root/type6_7/calibrate_type6_7.py" \
  --sparse-log "$old_root/measurement/sparse_measurements.log" \
  --lulesh-log "$measurement_root/measurement/lulesh_measurements.log" \
  --base-machine "$measurement_root/type0/machine_model/amd_mi300a_sirius_type0_balanced.aspen" \
  --app-source "$app_source" --genaspen-root "$genaspen_work" \
  --output-dir "$result/lulesh" --repo-commit "$repo_commit"; then
  echo "LULESH continuation failed" >&2; exit 1
fi
status=SUCCESS
echo "LULESH_CONTINUATION_SUCCESS"
