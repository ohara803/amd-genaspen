#!/bin/bash
#PBSWRAP MODULE rocm/7.2.0
set -euo pipefail

cd "$PBSWRAP_WORK"
summary="$PBSWRAP_WORK/summary"
mkdir -p "$summary"
exec > >(tee "$summary/run.log") 2>&1

git clone --depth 1 --branch main --single-branch https://github.com/ohara803/amd-genaspen.git repo
cd repo
git rev-parse HEAD | tee "$summary/commit.txt"
export ROCM_PATH="$(hipconfig --rocmpath)"
hipcc --version
amd-smi version
python3 --version

hipcc -std=c++17 -O3 -pthread -x hip job/gemm_smi_ab.hip \
    -I"$ROCM_PATH/include" -L"$ROCM_PATH/lib" \
    -Wl,-rpath,"$ROCM_PATH/lib" -lamd_smi -o gemm_smi_ab

python3 job/gemm_smi_ab.py ./gemm_smi_ab "$summary"
echo GEMM_SMI_AB_SUCCESS
