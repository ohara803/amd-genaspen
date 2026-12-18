#!/bin/bash
set -euo pipefail
#PBSWRAP MODULE rocm/7.2.0

cd "$PBSWRAP_WORK"
id="${PBS_JOBID%%.*}"
dest="$PBSWRAP_WORK/pflow_$id"
mkdir -p "$dest" summary coo
exec > >(tee summary/run.log) 2>&1
status=FAILED
finish() {
    set +e
    echo "$status" > summary/JOB_STATUS.txt
    cp summary/run.log summary/JOB_STATUS.txt "$dest/"
    tar -czf "summary/pflow_$id.tar.gz" "pflow_$id"
}
trap finish EXIT
echo "$PBS_JOBID $(hostname) $(date -Is)"
git clone --depth 1 --branch main --single-branch https://github.com/ohara803/amd-genaspen.git repo
git -C repo rev-parse HEAD | tee "$dest/commit.txt"
export ROCM_PATH="$(hipconfig --rocmpath)"
export JULIA_DEPOT_PATH="$PBSWRAP_WORK/julia_depot:$PBSWRAP_DATA/runs/69198.pbs/work/julia_depot:$PBSWRAP_DATA/runs/53571.pbs/work/julia_depot"
julia="$PBSWRAP_DATA/julia_stage_20261209/julia-1.12.7/bin/julia"
mkdir julia_project julia_depot
cp repo/julia_amd/{Project,LocalPreferences}.toml "$PBSWRAP_DATA/runs/53571.pbs/work/julia_project/Manifest.toml" julia_project/
test -x "$julia"
sha=4f1e5589ad793e430071a09fb4f1a11b3a577da637634e36b36ea1a40a0e6b92
name=PFlow_742/PFlow_742.mtx
for root in "$PBSWRAP_DATA" "${PBSWRAP_SRC:-$PBSWRAP_DATA}" "$PBSWRAP_DATA/pbswrap_stage_type0_20261125/genaspen" "/work/CSPP/${USER}/genaspen"; do
    file="$root/kernels/spmv/$name"
    if [[ -r "$file" ]]; then
        echo "visible $file"
        if echo "$sha  $file" | sha256sum -c -; then
            cp "$file" PFlow_742.mtx
            echo "$file" > "$dest/source.txt"
            break
        fi
    else
        echo "not readable $file"
    fi
done
cache="$PBSWRAP_DATA/runs/69198.pbs/work/PFlow_742.mtx"
if [[ ! -f PFlow_742.mtx && -r "$cache" ]] && echo "$sha  $cache" | sha256sum -c -; then
    cp "$cache" PFlow_742.mtx
    echo "$cache" | tee "$dest/source.txt"
fi
if [[ ! -f PFlow_742.mtx ]]; then
    url=https://sparse.tamu.edu/MM/Janna/PFlow_742.tar.gz
    echo "$url" | tee "$dest/source.txt"
    curl --fail --silent --show-error --location --proto '=https' --max-time 210 --retry 1 "$url" -o matrix.tar.gz
    tar -xOzf matrix.tar.gz "$name" > PFlow_742.mtx
fi
echo "$sha  PFlow_742.mtx" | sha256sum -c - || exit 1
g++ -std=c++17 -O3 repo/pflow/prepare.cpp -o prepare
(cd coo && ../prepare ../PFlow_742.mtx && sha256sum -c <<'DIGEST'
aa85894d12d8026e217d1aaf17419a147b29ff250fd4116fade0520bcfcfeb37  row.i32
77bb237bcde4d76fbfda794330f47f2eb8f07660078b300f0113d6b4cb3a8f59  col.i32
a30938bbab033a6d803721f4d198a8f69d1f07d9bf48008c6be807425cb22cdf  vals.f64
DIGEST
) || exit 1
sha256sum PFlow_742.mtx coo/* | tee "$dest/input.sha256"
date -Is
sed -n '/^__global__ void spmv(/,/^}/p' repo/hip_kernels/spmv.hip > coo_kernels.hpp
sed -n '/^constexpr int NUM_VECS/,/^}/p' repo/hip_kernels/spmm.hip >> coo_kernels.hpp
cp coo_kernels.hpp "$dest/"
hipcc -std=c++17 -O3 -x hip -I. repo/pflow/measure.hip -o pflow_hip
hipcc -std=c++17 -O2 -pthread repo/julia_amd/amdsmi_power_sampler.cpp \
    -I"$ROCM_PATH/include" -L"$ROCM_PATH/lib" -Wl,-rpath,"$ROCM_PATH/lib" -lamd_smi -o sampler
date -Is
"$julia" --project="$PBSWRAP_WORK/julia_project" --startup-file=no repo/pflow/measure.jl \
    "$PBSWRAP_WORK/coo" "$PBSWRAP_WORK/pflow_hip" "$PBSWRAP_WORK/sampler" "$dest" || exit 1
test "$(wc -l < "$dest/measurements.csv")" -eq 65 || exit 1
cp "$dest/measurements.csv" summary/
date -Is
status=SUCCESS
echo PFLOW_SUCCESS
