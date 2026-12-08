#!/bin/bash
set -euo pipefail

#PBSWRAP MODULE rocm/7.2.0

REPO_URL="https://github.com/ohara803/amd-genaspen.git"
DEST_ROOT="/work/CSPP/ohara_803/20261120_amd_genaspen"

cd "$PBSWRAP_WORK"
summary_dir="$PBSWRAP_WORK/summary"
job_number="${PBS_JOBID%%.*}"
mkdir -p "$summary_dir" build/kernel_objects
run_log="$summary_dir/run_${job_number}.log"
exec > >(tee "$run_log") 2>&1

echo "=== PBS job ==="
echo "PBS_JOBID=$PBS_JOBID"
echo "PBSWRAP_WORK=$PBSWRAP_WORK"

git clone --depth 1 --branch main --single-branch "$REPO_URL" repo
cd repo
commit_sha="$(git rev-parse HEAD)"
echo "commit=$commit_sha"
hipcc --version

echo "=== Build standalone programs ==="
hipcc -std=c++17 -O3 -x hip hip_kernels/spmv.hip -o ../build/spmv
hipcc -std=c++17 -O3 -x hip hip_kernels/spmm.hip -o ../build/spmm
hipcc -std=c++17 -O3 -x hip \
    hip_kernels/lulesh.hip \
    hip_kernels/lulesh_init.hip \
    hip_kernels/lulesh_util.hip \
    hip_kernels/lulesh_viz.hip \
    -o ../build/lulesh

echo "=== Compile kernel-only sources ==="
hipcc -std=c++17 -O3 -x hip -c hip_kernels_only/spmv_kernel.hip \
    -o ../build/kernel_objects/spmv_kernel.o
hipcc -std=c++17 -O3 -x hip -c hip_kernels_only/spmm_kernel.hip \
    -o ../build/kernel_objects/spmm_kernel.o
for source in hip_kernels_only/lulesh/*.hip; do
    base="$(basename "$source" .hip)"
    if [[ "$base" == "lulesh_types" ]]; then
        continue
    fi
    if ! hipcc -std=c++17 -O3 -x hip -c "$source" \
        -o "../build/kernel_objects/${base}.o"; then
        echo "ERROR: failed to compile $source" >&2
        exit 1
    fi
done

echo "=== Run standalone programs ==="
../build/spmv 262144 3
../build/spmm 8192 1
../build/lulesh -i 1 -s 8 -r 3 -b 1 -c 1

object_count="$(find ../build/kernel_objects -type f -name '*.o' | wc -l)"
if [[ "$object_count" -ne 17 ]]; then
    echo "ERROR: expected 17 kernel objects, got $object_count" >&2
    exit 1
fi

echo "=== Install verified HIP sources ==="
mkdir -p "$DEST_ROOT/hip_kernels" "$DEST_ROOT/hip_kernels_only/lulesh"
install -m 0644 hip_kernels/spmv.hip hip_kernels/spmm.hip \
    hip_kernels/lulesh.hip hip_kernels/lulesh_init.hip \
    hip_kernels/lulesh_util.hip hip_kernels/lulesh_viz.hip \
    hip_kernels/lulesh_types.hip "$DEST_ROOT/hip_kernels/"
install -m 0644 hip_kernels_only/spmv_kernel.hip \
    hip_kernels_only/spmm_kernel.hip "$DEST_ROOT/hip_kernels_only/"
install -m 0644 hip_kernels_only/lulesh/*.hip \
    "$DEST_ROOT/hip_kernels_only/lulesh/"

printf '%s\n' "$commit_sha" > "$summary_dir/commit.txt"
printf '%s\n' "$object_count" > "$summary_dir/kernel_object_count.txt"
echo "THREE_KERNELS_SUCCESS"
