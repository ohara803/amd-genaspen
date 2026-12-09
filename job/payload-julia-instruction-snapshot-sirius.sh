#!/bin/bash
set -euo pipefail

STAGE_NAME="pbswrap_stage_type0_20261125"

cd "$PBSWRAP_WORK"
stage_root="$PBSWRAP_SRC/$STAGE_NAME"
genaspen_source="$stage_root/genaspen"
job_number="${PBS_JOBID%%.*}"
result="$PBSWRAP_WORK/julia_instruction_snapshot_${job_number}"
summary="$PBSWRAP_WORK/summary"
mkdir -p "$result" "$summary"
exec > >(tee "$summary/run.log") 2>&1

status=FAILED
cleanup() {
    set +e
    printf '%s\n' "$status" > "$summary/JOB_STATUS.txt"
    tar -C "$PBSWRAP_WORK" -czf \
        "$summary/julia_instruction_snapshot_${job_number}.tar.gz" \
        "$(basename "$result")"
}
trap cleanup EXIT

for path in src/agenticGenASPEN src/prompts llm_assistants; do
    [[ -d "$genaspen_source/$path" ]] || {
        echo "missing staged path: $genaspen_source/$path" >&2
        exit 1
    }
    mkdir -p "$result/$path"
    find "$genaspen_source/$path" -type f \
        \( -name '*.py' -o -name '*.md' -o -name '*.txt' \) -print0 |
        while IFS= read -r -d '' source; do
            relative="${source#"$genaspen_source/"}"
            mkdir -p "$result/$(dirname "$relative")"
            cp "$source" "$result/$relative"
        done
done
cp "$genaspen_source/config.py" "$result/config.py"

find "$result" -type f -exec sha256sum {} + > "$result/SHA256SUMS.txt"
status=SUCCESS
echo JULIA_INSTRUCTION_SNAPSHOT_SUCCESS
