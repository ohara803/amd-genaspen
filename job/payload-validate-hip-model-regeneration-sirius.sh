#!/bin/bash
set -euo pipefail

#PBSWRAP MODULE rocm/7.2.0

REPO_URL="https://github.com/ohara803/amd-genaspen.git"
STAGE_NAME="pbswrap_stage_type0_20261125"
SOURCE_JOB=53597
SOURCE_ARCHIVE_NAME="hip_model_regeneration_53597_for_validation.tar.gz"
REFERENCE_ARCHIVE_NAME="hip_regular_reference_models_53597_for_validation.tar.gz"

cd "$PBSWRAP_WORK"
stage_root="$PBSWRAP_SRC/$STAGE_NAME"
genaspen_source="$stage_root/genaspen"
python_bin="$stage_root/python/bin/python3.13"
job_number="${PBS_JOBID%%.*}"
result="$PBSWRAP_WORK/hip_model_validation_${job_number}"
summary="$PBSWRAP_WORK/summary"
mkdir -p "$result/input_snapshot/reference_models" "$result/logs" "$summary"
run_log="$summary/run_${job_number}.log"
exec > >(tee "$run_log") 2>&1

source_archive="$PBSWRAP_DATA/$SOURCE_ARCHIVE_NAME"
regular_reference_archive="$PBSWRAP_DATA/$REFERENCE_ARCHIVE_NAME"
if [[ "${EMBEDDED_VALIDATION_INPUTS:-0}" == 1 ]]; then
    source_archive="$PBSWRAP_WORK/$SOURCE_ARCHIVE_NAME"
    regular_reference_archive="$PBSWRAP_WORK/$REFERENCE_ARCHIVE_NAME"
    awk '/^__SOURCE_ARCHIVE__$/{copy=1;next}/^__REFERENCE_ARCHIVE__$/{copy=0}copy' \
        "$0" | base64 -d > "$source_archive"
    awk '/^__REFERENCE_ARCHIVE__$/{copy=1;next}/^__END_ARCHIVES__$/{copy=0}copy' \
        "$0" | base64 -d > "$regular_reference_archive"
fi

status=FAILED
cleanup() {
    set +e
    cp "$run_log" "$result/logs/job_${job_number}.log" 2>/dev/null
    printf '%s\n' "$status" > "$result/JOB_STATUS.txt"
    tar -C "$PBSWRAP_WORK" -czf "$summary/hip_model_validation_${job_number}.tar.gz" \
        "$(basename "$result")"
    cp "$result/JOB_STATUS.txt" "$summary/"
    for file in EXECUTION_LOG.md model_validation.csv summary.json; do
        [[ -f "$result/$file" ]] && cp "$result/$file" "$summary/"
    done
}
trap cleanup EXIT

for required in "$genaspen_source/aspen/tools/prediction/flop_prediction" \
                "$genaspen_source/aspen/tools/prediction/load_prediction" \
                "$genaspen_source/aspen/tools/prediction/store_prediction" \
                "$python_bin"; do
    test -e "$required" || { echo "missing input: $required" >&2; exit 1; }
done

git clone --depth 1 --branch main --single-branch "$REPO_URL" repo
repo_root="$PBSWRAP_WORK/repo"
repo_commit="$(git -C "$repo_root" rev-parse HEAD)"
printf '%s\n' "$repo_commit" > "$result/input_snapshot/validator_repo_commit.txt"

test -f "$source_archive"
test -f "$regular_reference_archive"
tar -xzf "$source_archive" -C "$PBSWRAP_WORK"
source_result="$PBSWRAP_WORK/hip_model_regeneration_${SOURCE_JOB}"
test -f "$source_result/input_snapshot/hip_campaign.json"
test -d "$source_result/generation/generation_debug"

tar -xzf "$regular_reference_archive" -C "$result/input_snapshot"
for kernel in gemv syr trmv gemm symm trmm stencil_1d stencil_2d stencil_3d laplace; do
    cp "$result/input_snapshot/regular_reference_models/$kernel/app.aspen" \
       "$result/input_snapshot/reference_models/${kernel}.aspen"
done
cp "$source_result/input_snapshot/reference_models/"*.aspen \
   "$result/input_snapshot/reference_models/"
cp "$source_result/input_snapshot/hip_campaign.json" "$result/input_snapshot/"
printf '%s\n' "$SOURCE_JOB" > "$result/input_snapshot/source_generation_job.txt"

"$python_bin" "$repo_root/type6_7/analyze_hip_regeneration.py" \
    --config "$source_result/input_snapshot/hip_campaign.json" \
    --debug-root "$source_result/generation/generation_debug" \
    --reference-dir "$result/input_snapshot/reference_models" \
    --genaspen-root "$genaspen_source" \
    --output-dir "$result" \
    --repo-commit "$repo_commit"

find "$result/input_snapshot" -type f -exec sha256sum {} + \
    > "$result/input_snapshot/SHA256SUMS"
find "$result" -type f -exec sha256sum {} + > "$result/SHA256SUMS.txt"
status=SUCCESS
echo "HIP_MODEL_VALIDATION_SUCCESS source_job=$SOURCE_JOB kernels=27"
exit 0
