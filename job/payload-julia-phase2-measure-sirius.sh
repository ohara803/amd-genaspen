#!/bin/bash
set -euo pipefail

#PBSWRAP MODULE rocm/7.2.0

REPO_URL="https://github.com/ohara803/amd-genaspen.git"
JULIA_STAGE_NAME="julia_stage_20261209"
SMOKE_JOB="53571.pbs"
: "${MEASUREMENT_GROUP:?set MEASUREMENT_GROUP}"

cd "$PBSWRAP_WORK"
julia_stage="$PBSWRAP_DATA/$JULIA_STAGE_NAME"
julia_bin="$julia_stage/julia-1.12.7/bin/julia"
smoke_root="$PBSWRAP_DATA/runs/$SMOKE_JOB/work"
job_number="${PBS_JOBID%%.*}"
result="$PBSWRAP_WORK/julia_phase2_measure_${MEASUREMENT_GROUP}_${job_number}"
summary="$PBSWRAP_WORK/summary"
mkdir -p "$result"/{input_snapshot,logs,measurement/raw,timings} "$summary"
exec > >(tee "$summary/run.log") 2>&1

status=FAILED
cleanup() {
    set +e
    printf '%s\n' "$status" > "$summary/JOB_STATUS.txt"
    cp "$summary/run.log" "$result/logs/job.log" 2>/dev/null
    tar -C "$PBSWRAP_WORK" -czf \
        "$summary/julia_phase2_measure_${MEASUREMENT_GROUP}_${job_number}.tar.gz" \
        "$(basename "$result")"
}
trap cleanup EXIT

test -x "$julia_bin"
test -d "$smoke_root/julia_depot"
git clone --depth 1 --branch main --single-branch "$REPO_URL" repo
git -C repo rev-parse HEAD | tee "$result/input_snapshot/repo_commit.txt"

export ROCM_PATH="$(hipconfig --rocmpath)"
export JULIA_DEPOT_PATH="$PBSWRAP_WORK/julia_depot:$smoke_root/julia_depot"
mkdir -p "$PBSWRAP_WORK/julia_project" "$PBSWRAP_WORK/julia_depot"
cp repo/julia_amd/Project.toml repo/julia_amd/LocalPreferences.toml \
    "$PBSWRAP_WORK/julia_project/"
cp "$smoke_root/julia_project/Manifest.toml" "$PBSWRAP_WORK/julia_project/"

hipcc -std=c++17 -O2 -pthread repo/julia_amd/amdsmi_power_sampler.cpp \
    -I"$ROCM_PATH/include" -L"$ROCM_PATH/lib" \
    -Wl,-rpath,"$ROCM_PATH/lib" -lamd_smi \
    -o "$PBSWRAP_WORK/amdsmi_power_sampler"

plan="$result/input_snapshot/measurement_plan.csv"
echo "kernel,phase,n,min_seconds" > "$plan"
add() { echo "$1,$2,$3,2.0" >> "$plan"; }

case "$MEASUREMENT_GROUP" in
type0a|type0b)
    if [[ "$MEASUREMENT_GROUP" == type0a ]]; then kernels=(copy dot relu); else kernels=(softmax gelu); fi
    train=(16777216 33554432 67108864 134217728 268435456 536870912 1073741824 2147483648)
    target=(23726566 47453133 94906266 189812531 379625062 759250125 1518500250)
    for kernel in "${kernels[@]}"; do
        for n in "${train[@]}"; do add "$kernel" train "$n"; done
        for n in "${target[@]}"; do add "$kernel" target "$n"; done
    done
    ;;
blas2)
    for kernel in gemv syr trmv; do
        for n in 5120 8192 14336; do add "$kernel" train "$n"; done
        for n in 6144 10240 12288; do add "$kernel" target "$n"; done
    done
    ;;
blas3)
    for kernel in gemm symm trmm; do
        for n in 640 1280 2560; do add "$kernel" train "$n"; done
        for n in 768 1536 3072; do add "$kernel" target "$n"; done
    done
    ;;
stencils)
    for n in 67108864 268435456 1073741824 2147483648; do add stencil_1d train "$n"; done
    for n in 94906266 189812531 379625062 759250125 1518500250; do add stencil_1d target "$n"; done
    for kernel in stencil_2d laplace; do
        for n in 4096 8192 16384; do add "$kernel" train "$n"; done
        for n in 6144 12288 24576; do add "$kernel" target "$n"; done
    done
    for n in 300 400 500 600 700; do add stencil_3d train "$n"; done
    for n in 350 450 550 650; do add stencil_3d target "$n"; done
    ;;
sparse)
    for kernel in spmv spmm; do
        for n in 1000000 4000000 8000000 16000000; do add "$kernel" train "$n"; done
        for n in 2000000 6000000 12000000; do add "$kernel" target "$n"; done
    done
    ;;
*) echo "unknown MEASUREMENT_GROUP=$MEASUREMENT_GROUP" >&2; exit 2 ;;
esac

cp repo/julia_amd/microkernels_amdgpu.jl \
   repo/julia_amd/measurement_campaign.jl "$result/input_snapshot/"
sha256sum "$result/input_snapshot/"*.jl "$plan" \
    > "$result/input_snapshot/SHA256SUMS"

started="$(date +%s)"
set +e
"$julia_bin" --project="$PBSWRAP_WORK/julia_project" \
    repo/julia_amd/measurement_campaign.jl "$plan" \
    "$PBSWRAP_WORK/amdsmi_power_sampler" "$result/measurement/raw" \
    "$result/measurement/measurements.csv" \
    2>&1 | tee "$result/logs/measurement.log"
measurement_rc="${PIPESTATUS[0]}"
set -e
if [[ "$measurement_rc" -ne 0 ]]; then
    echo "measurement campaign failed rc=$measurement_rc" >&2
    exit "$measurement_rc"
fi
ended="$(date +%s)"
printf '{"stage":"measure_%s","elapsed_seconds":%d}\n' \
    "$MEASUREMENT_GROUP" "$((ended-started))" > "$result/timings/stages.jsonl"

if [[ ! -s "$result/measurement/measurements.csv" ]]; then
    echo "measurement CSV missing" >&2
    exit 1
fi
expected_rows="$(($(wc -l < "$plan") - 1))"
actual_rows="$(($(wc -l < "$result/measurement/measurements.csv") - 1))"
if [[ "$actual_rows" -ne "$expected_rows" ]]; then
    echo "measurement row mismatch expected=$expected_rows actual=$actual_rows" >&2
    exit 1
fi
status=SUCCESS
echo "JULIA_PHASE2_MEASUREMENT_SUCCESS group=$MEASUREMENT_GROUP rows=$actual_rows"
