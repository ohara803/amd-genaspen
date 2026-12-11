#!/bin/bash
set -euo pipefail

#PBSWRAP MODULE rocm/7.2.0

REPO_URL="https://github.com/ohara803/amd-genaspen.git"
cd "$PBSWRAP_WORK"
job_number="${PBS_JOBID%%.*}"
result="$PBSWRAP_WORK/power_rise_hip_${job_number}"
summary="$PBSWRAP_WORK/summary"
mkdir -p "$result"/{input_snapshot,logs,measurement/raw,measurement/pilots,timings} "$summary"
exec > >(tee "$summary/run_${job_number}.log") 2>&1

status=FAILED
cleanup() {
    set +e
    printf '%s\n' "$status" > "$result/JOB_STATUS.txt"
    cp "$summary/run_${job_number}.log" "$result/logs/job.log" 2>/dev/null
    tar -C "$PBSWRAP_WORK" -czf "$summary/power_rise_hip_${job_number}.tar.gz" \
        "$(basename "$result")"
    cp "$result/JOB_STATUS.txt" "$summary/"
    [[ -f "$result/measurement/measurements.csv" ]] && \
        cp "$result/measurement/measurements.csv" "$summary/hip_measurements.csv"
}
trap cleanup EXIT

shared_base="$PBSWRAP_DATA"
measure_driver="$shared_base/measurement/mi300a_measure.py"
test -f "$measure_driver"
git clone --depth 1 --branch main --single-branch "$REPO_URL" repo
repo_commit="$(git -C repo rev-parse HEAD)"
printf '%s\n' "$repo_commit" | tee "$result/input_snapshot/repo_commit.txt"
cp repo/power_rise_sweep/README.md repo/power_rise_sweep/parse_hip_measurement_log.py \
    "$result/input_snapshot/"

export ROCM_PATH="$(hipconfig --rocmpath)"
bin_dir="$PBSWRAP_WORK/bin"
mkdir -p "$bin_dir"
kernels=(axpy copy dot softmax gelu relu stencil_1d stencil_2d stencil_3d laplace spmv spmm)
for kernel in "${kernels[@]}"; do
    hipcc -std=c++17 -O3 -pthread -x hip "repo/hip_kernels/$kernel.hip" \
        -I"$ROCM_PATH/include" -L"$ROCM_PATH/lib" \
        -Wl,-rpath,"$ROCM_PATH/lib" -lamd_smi -o "$bin_dir/$kernel"
done

sizes_for() {
    case "$1" in
        axpy|copy|dot|softmax|gelu|relu)
            echo '262144 524288 1048576 2097152 4194304 8388608 16777216' ;;
        stencil_1d)
            echo '262144 524288 1048576 2097152 4194304 8388608 16777216 33554432 67108864' ;;
        stencil_2d|laplace)
            echo '256 384 512 768 1024 1536 2048 3072 4096' ;;
        stencil_3d)
            echo '32 48 64 80 96 128 160 192 256 300' ;;
        spmv|spmm)
            echo '16384 32768 65536 131072 262144 524288 1048576' ;;
    esac
}

work_ratio() {
    python3 -c 'import sys; k=sys.argv[1]; n=int(sys.argv[2]); m=int(sys.argv[3]); p=3 if k=="stencil_3d" else (2 if k in ("stencil_2d","laplace") else 1); print((n/m)**p)' \
        "$1" "$2" "$3"
}

iterations_for() {
    python3 -c 'import math,sys; pilot=float(sys.argv[1]); ratio=float(sys.argv[2]); estimate=max(pilot*ratio,0.003); print(max(10,min(500000,math.ceil(1600.0/estimate))))' \
        "$1" "$2"
}

measurement_log="$result/measurement/measurement.log"
: > "$measurement_log"
for kernel in "${kernels[@]}"; do
    read -r -a sizes <<< "$(sizes_for "$kernel")"
    max_index=$((${#sizes[@]} - 1))
    max_size="${sizes[$max_index]}"
    pilot_file="$result/measurement/pilots/${kernel}.txt"
    "$bin_dir/$kernel" "$max_size" 3 > "$pilot_file" 2>&1
    # Most microbenchmarks report a CSV row, while SpMV/SpMM additionally
    # print an avg_ms=... success line. Parse the common CSV row so all
    # twelve kernels follow the same path.
    pilot_ms="$(awk -F, -v kernel="$kernel" \
        '$1 == kernel && $2 ~ /^[0-9]+$/ && $5 ~ /^[0-9.eE+-]+$/ {value=$5} \
         END {if (value != "") print value}' "$pilot_file")"
    if [[ -z "$pilot_ms" ]]; then
        echo "ERROR: could not parse pilot runtime for $kernel" >&2
        cat "$pilot_file" >&2
        exit 1
    fi
    plan="$result/measurement/${kernel}_plan.txt"
    : > "$plan"
    index=0
    for n in "${sizes[@]}"; do
        ratio="$(work_ratio "$kernel" "$n" "$max_size")"
        iterations="$(iterations_for "$pilot_ms" "$ratio")"
        phase=train
        (( index % 2 == 1 )) && phase=target
        printf '%s %s %s\n' "$phase" "$n" "$iterations" >> "$plan"
        index=$((index + 1))
    done
    mkdir -p "$result/measurement/raw/$kernel"
    BASELINE_SETTLE_SEC=2 python3 -B -u "$measure_driver" \
        "$bin_dir/$kernel" "$result/measurement/raw/$kernel" \
        < "$plan" 2>&1 | tee -a "$measurement_log"
done

python3 repo/power_rise_sweep/parse_hip_measurement_log.py \
    "$measurement_log" "$result/measurement/measurements.csv"
expected=93
actual="$(($(wc -l < "$result/measurement/measurements.csv") - 1))"
if [[ "$actual" != "$expected" ]]; then
    echo "ERROR: measurement row mismatch expected=$expected actual=$actual" >&2
    exit 1
fi
sha256sum "$result/input_snapshot/"* "$result/measurement/measurements.csv" \
    > "$result/input_snapshot/SHA256SUMS"
status=SUCCESS
echo "POWER_RISE_HIP_SUCCESS rows=$actual"
