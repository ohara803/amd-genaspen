#!/bin/bash
set -euo pipefail

#PBSWRAP MODULE rocm/7.2.0

REPO_URL="https://github.com/ohara803/amd-genaspen.git"
STAGE_NAME="pbswrap_stage_type0_20261125"
JULIA_STAGE_NAME="julia_stage_20261209"

cd "$PBSWRAP_WORK"
stage_root="$PBSWRAP_SRC/$STAGE_NAME"
julia_stage="$PBSWRAP_DATA/$JULIA_STAGE_NAME"
genaspen_source="$stage_root/genaspen"
ollama_source="$stage_root/ollama-v0321"
ollama_models="$stage_root/ollama-models"
uv_bin="$stage_root/bin/uv"
python_dist="$stage_root/python"
julia_bin="$julia_stage/julia-1.12.7/bin/julia"
original_root="$julia_stage/gh1_original"

for required in "$genaspen_source" "$ollama_source/bin/ollama" \
    "$ollama_models" "$uv_bin" "$python_dist/bin/python3.13" \
    "$julia_bin" "$original_root/julia_kernels/ver2.0/axpy.jl" \
    "$original_root/julia_kernel_only/axpy_kernel.jl" \
    "$original_root/JLIR/axpy_kernel.jlir"; do
    [[ -e "$required" ]] || { echo "missing input: $required" >&2; exit 1; }
done

job_number="${PBS_JOBID%%.*}"
[[ "$job_number" =~ ^[0-9]+$ ]] || exit 1
summary_dir="$PBSWRAP_WORK/summary"
experiment="$PBSWRAP_WORK/julia_jlir_axpy_${job_number}"
genaspen_work="$PBSWRAP_WORK/genaspen_work"
mkdir -p "$summary_dir" "$experiment"/{logs,input_snapshot,measurement,predictions,timings,evaluation,calibration}
run_log="$summary_dir/run_${job_number}.log"
exec > >(tee "$run_log") 2>&1

ollama_pid=""
final_status="FAILED"
cleanup() {
    set +e
    if [[ -n "$ollama_pid" ]]; then
        kill "$ollama_pid" 2>/dev/null
        wait "$ollama_pid" 2>/dev/null
    fi
    cp "$run_log" "$experiment/logs/job_${job_number}.log" 2>/dev/null
    printf '%s\n' "$final_status" > "$experiment/JOB_STATUS.txt"
    tar -C "$PBSWRAP_WORK" -czf "$summary_dir/julia_jlir_axpy_${job_number}.tar.gz" \
        "$(basename "$experiment")"
    cp "$experiment/JOB_STATUS.txt" "$summary_dir/"
    [[ -f "$experiment/evaluation/mape_summary.csv" ]] && \
        cp "$experiment/evaluation/mape_summary.csv" "$summary_dir/"
}
trap cleanup EXIT

echo "=== job inventory ==="
echo "PBS_JOBID=$PBS_JOBID"
echo "PBSWRAP_WORK=$PBSWRAP_WORK"
uname -a | tee "$experiment/input_snapshot/uname.txt"
hipcc --version | tee "$experiment/input_snapshot/hipcc_version.txt"
"$julia_bin" --version | tee "$experiment/input_snapshot/julia_version.txt"

git clone --depth 1 --branch main --single-branch "$REPO_URL" repo
repo_root="$PBSWRAP_WORK/repo"
git -C "$repo_root" rev-parse HEAD | tee "$experiment/input_snapshot/repo_commit.txt"

echo "=== verify unchanged GH1 inputs ==="
(
    cd "$original_root"
    sha256sum julia_kernels/ver2.0/axpy.jl \
        julia_kernel_only/axpy_kernel.jl JLIR/axpy_kernel.jlir
) | tee "$experiment/input_snapshot/axpy_gh1_sha256.txt"
cp "$original_root/julia_kernels/ver2.0/axpy.jl" "$experiment/input_snapshot/axpy.gh1.cuda.jl"
cp "$original_root/julia_kernel_only/axpy_kernel.jl" "$experiment/input_snapshot/axpy_kernel.gh1.jl"
cp "$original_root/JLIR/axpy_kernel.jlir" "$experiment/input_snapshot/axpy_kernel.gh1.jlir"

echo "=== prepare Julia AMDGPU environment ==="
export JULIA_DEPOT_PATH="$PBSWRAP_WORK/julia_depot"
export ROCM_PATH="$(hipconfig --rocmpath)"
export JULIA_NUM_THREADS=1
reused_experiment="$PBSWRAP_DATA/runs/53501.pbs/work/julia_jlir_axpy_53501"
measurements="$experiment/measurement/measurements.csv"
if [[ -s "$reused_experiment/measurement/measurements.csv" ]]; then
    echo "Reusing validated measurements from 53501.pbs"
    rm -rf "$experiment/measurement"
    cp -a "$reused_experiment/measurement" "$experiment/"
    printf '%s\n' "$reused_experiment" \
        > "$experiment/input_snapshot/measurement_reuse_source.txt"
    cp "$reused_experiment/input_snapshot/amdgpu_versioninfo.txt" \
        "$experiment/input_snapshot/amdgpu_versioninfo.txt"
else
mkdir -p "$PBSWRAP_WORK/julia_project"
cp "$repo_root/julia_amd/Project.toml" "$repo_root/julia_amd/LocalPreferences.toml" \
    "$PBSWRAP_WORK/julia_project/"
"$julia_bin" --project="$PBSWRAP_WORK/julia_project" -e \
    'using Pkg; Pkg.instantiate(); Pkg.precompile()' \
    2>&1 | tee "$experiment/logs/julia_instantiate.log"
"$julia_bin" --project="$PBSWRAP_WORK/julia_project" -e \
    'using AMDGPU; AMDGPU.versioninfo(); @assert AMDGPU.functional()' \
    2>&1 | tee "$experiment/input_snapshot/amdgpu_versioninfo.txt"
cp "$PBSWRAP_WORK/julia_project/Manifest.toml" "$experiment/input_snapshot/"

echo "=== compile AMD SMI power sampler on compute node ==="
hipcc -std=c++17 -O2 -pthread "$repo_root/julia_amd/amdsmi_power_sampler.cpp" \
    -I"$ROCM_PATH/include" -L"$ROCM_PATH/lib" \
    -Wl,-rpath,"$ROCM_PATH/lib" -lamd_smi \
    -o "$PBSWRAP_WORK/amdsmi_power_sampler"

echo "kernel,phase,n,iterations,actual_runtime_ms,actual_power_W,actual_energy_J,power_samples" > "$measurements"
run_measurement() {
    local phase="$1" n="$2" stem="axpy_${phase}_${2}"
    local start="$PBSWRAP_WORK/${stem}.start" stop="$PBSWRAP_WORK/${stem}.stop"
    local runtime_csv="$experiment/measurement/${stem}_runtime.csv"
    local power_csv="$experiment/measurement/${stem}_power.csv"
    rm -f "$start" "$stop"
    "$PBSWRAP_WORK/amdsmi_power_sampler" "$start" "$stop" "$power_csv" &
    local sampler_pid=$!
    "$julia_bin" --project="$PBSWRAP_WORK/julia_project" \
        "$repo_root/julia_amd/axpy_amdgpu.jl" "$n" 2.0 \
        "$start" "$stop" "$runtime_csv" \
        2>&1 | tee "$experiment/logs/${stem}.log"
    wait "$sampler_pid"
    "$python_dist/bin/python3.13" - "$phase" "$runtime_csv" "$power_csv" "$measurements" <<'PY'
import csv, math, statistics, sys
phase, runtime_path, power_path, output = sys.argv[1:]
with open(runtime_path, newline="", encoding="utf-8") as f:
    runtime = next(csv.DictReader(f))
with open(power_path, newline="", encoding="utf-8") as f:
    powers = [float(r["power_W"]) for r in csv.DictReader(f)]
if len(powers) < 10:
    raise SystemExit(f"insufficient power samples: {len(powers)}")
trim = max(1, len(powers) // 10)
selected = powers[trim:-trim] if len(powers) > 2 * trim else powers
power = statistics.fmean(selected)
runtime_ms = float(runtime["avg_kernel_time_ms"])
row = ["axpy", phase, runtime["n"], runtime["iterations"],
       f"{runtime_ms:.9f}", f"{power:.9f}",
       f"{runtime_ms / 1000 * power:.12f}", len(powers)]
with open(output, "a", newline="", encoding="utf-8") as f:
    csv.writer(f).writerow(row)
print("MEASUREMENT," + ",".join(map(str, row)))
PY
}

echo "=== Julia axpy measurements ==="
for n in 16777216 67108864 268435456 1073741824; do run_measurement train "$n"; done
for n in 23726566 94906266 379625062 759250125; do run_measurement target "$n"; done
fi
[[ "$(wc -l < "$measurements")" -eq 9 ]] || {
    echo "measurement table must contain header plus eight rows" >&2
    exit 1
}

echo "=== create isolated GenASPEN copy ==="
mkdir -p "$genaspen_work/kernels"
cp -a "$genaspen_source/aspen" "$genaspen_work/"
cp -a "$genaspen_source/src" "$genaspen_work/"
cp -a "$genaspen_source/llm_assistants" "$genaspen_work/"
cp -a "$genaspen_source/examples" "$genaspen_work/"
cp -a "$genaspen_source/cache" "$genaspen_work/"
cp -a "$genaspen_source/paper" "$genaspen_work/"
cp "$genaspen_source/config.py" "$genaspen_source/pyproject.toml" \
    "$genaspen_source/uv.lock" "$genaspen_work/"
cp -a "$genaspen_source/kernels/axpy" "$genaspen_work/kernels/"
cp "$genaspen_source/kernels/kernel_pairs.yaml" \
    "$genaspen_source/kernels/run_kernel_size_energy_julia.py" \
    "$genaspen_source/kernels/run_kernel_size_energy_jlir.py" \
    "$genaspen_work/kernels/"
mkdir -p "$genaspen_work/.venv/bin"
ln -s "$python_dist/bin/python3.13" "$genaspen_work/.venv/bin/python"
ln -s python "$genaspen_work/.venv/bin/python3"
ln -s python "$genaspen_work/.venv/bin/python3.13"
ln -s "$genaspen_source/.venv/lib" "$genaspen_work/.venv/lib"
cp "$genaspen_source/.venv/pyvenv.cfg" "$genaspen_work/.venv/pyvenv.cfg"
sed -i "s#^home =.*#home = $python_dist/bin#" "$genaspen_work/.venv/pyvenv.cfg"
python_bin="$genaspen_work/.venv/bin/python"

mkdir -p "$genaspen_work/julia_aspen" "$genaspen_work/jlir_aspen"
sed -i "s#/home/k43012/20260630_genaspen/0_julia/julia_aspen#$genaspen_work/julia_aspen#g" \
    "$genaspen_work/src/agenticGenASPEN/agenticGenASPEN_cot_julia.py"
sed -i "s#/home/k43012/20260630_genaspen/0_julia/jlir_aspen#$genaspen_work/jlir_aspen#g" \
    "$genaspen_work/src/agenticGenASPEN/agenticGenASPEN_cot_jlir+llm.py"
sed -i "s#/home/k43012/20260630_genaspen/0_julia/julia_aspen#$genaspen_work/julia_aspen#g" \
    "$genaspen_work/kernels/run_kernel_size_energy_julia.py"
sed -i "s#/home/k43012/20260630_genaspen/0_julia/jlir_aspen#$genaspen_work/jlir_aspen#g" \
    "$genaspen_work/kernels/run_kernel_size_energy_jlir.py"

"$python_bin" "$repo_root/type0/instrument_genaspen.py" \
    "$genaspen_work/src/agenticGenASPEN/agenticGenASPEN_cot_julia.py"
"$python_bin" "$repo_root/type0/instrument_genaspen.py" \
    "$genaspen_work/src/agenticGenASPEN/agenticGenASPEN_cot_jlir+llm.py"

"$python_bin" - "$original_root" "$genaspen_work/examples" <<'PY'
import json, pathlib, sys
root, out = map(pathlib.Path, sys.argv[1:])
julia = {"axpy": {"kernel_file": str(root / "julia_kernel_only/axpy_kernel.jl"),
                   "device": "amd_mi300a", "metrics": ["flops", "loads", "stores", "runtime"],
                   "n": 759250125}}
jlir = {"axpy": {"kernel_file": str(root / "JLIR/axpy_kernel.jlir"),
                  "julia_file": str(root / "julia_kernel_only/axpy_kernel.jl"),
                  "device": "amd_mi300a", "metrics": ["flops", "loads", "stores", "runtime"],
                  "n": 759250125}}
(out / "inputs_axpy_julia_sirius.json").write_text(json.dumps(julia, indent=2) + "\n")
(out / "inputs_axpy_jlir_sirius.json").write_text(json.dumps(jlir, indent=2) + "\n")
PY

export PATH="$stage_root/bin:$ollama_source/bin:$PATH"
export PYTHONPATH="$genaspen_work:$genaspen_work/src"
export PYTHONDONTWRITEBYTECODE=1 UV_PYTHON_DOWNLOADS=never
export OLLAMA_MODELS="$ollama_models" OLLAMA_HOST=127.0.0.1:11434
export OLLAMA_IGPU_ENABLE=1 OLLAMA_CONTEXT_LENGTH=4096 OLLAMA_KEEP_ALIVE=-1
export NO_PROXY=localhost,127.0.0.1,::1 no_proxy=localhost,127.0.0.1,::1
export GENASPEN_JLIR_DIR="$original_root/JLIR"

echo "=== start Ollama and generate two axpy models ==="
ollama serve > "$experiment/logs/ollama.log" 2>&1 & ollama_pid=$!
ready=0
for _ in $(seq 1 90); do
    if curl --noproxy '*' -fsS http://127.0.0.1:11434/api/version \
        > "$experiment/input_snapshot/ollama_version.json" 2>/dev/null; then ready=1; break; fi
    kill -0 "$ollama_pid" 2>/dev/null || exit 1
    sleep 2
done
[[ "$ready" == 1 ]] || { echo "Ollama startup timeout"; exit 1; }

"$python_bin" "$repo_root/type0/run_logged_command.py" \
    --stage generate_julia_axpy --timing-jsonl "$experiment/timings/commands.jsonl" \
    --stdout "$experiment/logs/generate_julia.stdout.txt" \
    --stderr "$experiment/logs/generate_julia.stderr.txt" --cwd "$genaspen_work" -- \
    "$uv_bin" run --no-sync src/agenticGenASPEN/agenticGenASPEN_cot_julia.py \
    --ollama --kernel axpy --config examples/inputs_axpy_julia_sirius.json
if [[ ! -s "$genaspen_work/julia_aspen/axpy_kernel.aspen" ]]; then
    echo "Julia model generation did not produce axpy_kernel.aspen" >&2
    cat "$experiment/logs/generate_julia.stderr.txt" >&2
    exit 1
fi
"$python_bin" "$repo_root/type0/run_logged_command.py" \
    --stage generate_jlir_llm_axpy --timing-jsonl "$experiment/timings/commands.jsonl" \
    --stdout "$experiment/logs/generate_jlir_llm.stdout.txt" \
    --stderr "$experiment/logs/generate_jlir_llm.stderr.txt" --cwd "$genaspen_work" -- \
    "$uv_bin" run --no-sync 'src/agenticGenASPEN/agenticGenASPEN_cot_jlir+llm.py' \
    --ollama --kernel axpy --config examples/inputs_axpy_jlir_sirius.json
if [[ ! -s "$genaspen_work/jlir_aspen/axpy.aspen" ]]; then
    echo "JLIR+LLM model generation did not produce axpy.aspen" >&2
    cat "$experiment/logs/generate_jlir_llm.stderr.txt" >&2
    exit 1
fi
kill "$ollama_pid" 2>/dev/null || true; wait "$ollama_pid" 2>/dev/null || true; ollama_pid=""

test -s "$genaspen_work/julia_aspen/axpy_kernel.aspen"
test -s "$genaspen_work/jlir_aspen/axpy.aspen"
cp "$genaspen_work/julia_aspen/axpy_kernel.aspen" "$experiment/input_snapshot/axpy.julia.generated.aspen"
cp "$genaspen_work/jlir_aspen/axpy.aspen" "$experiment/input_snapshot/axpy.jlir_llm.generated.aspen"

echo "=== calibrate pilot machine model ==="
"$python_bin" "$repo_root/julia_amd/analyze_axpy_pilot.py" calibrate \
    --measurements "$measurements" \
    --base-machine "$genaspen_work/aspen/models/machine/sockets/amd_mi300a.aspen" \
    --output "$experiment/calibration"
# WrapperCollection derives the socket type from the requested machine-model
# filename. The calibrated file intentionally retains `socket amd_mi300a`, so
# install it under that basename inside this job's isolated GenASPEN copy.
cp "$genaspen_work/aspen/models/machine/sockets/amd_mi300a.aspen" \
    "$experiment/input_snapshot/amd_mi300a.before_calibration.aspen"
cp "$experiment/calibration/amd_mi300a_julia_axpy.aspen" \
    "$genaspen_work/aspen/models/machine/sockets/amd_mi300a.aspen"

echo "=== native predictions at held-out sizes ==="
for method in julia jlir_llm; do
    mkdir -p "$experiment/predictions/$method"
    script="kernels/run_kernel_size_energy_julia.py"
    [[ "$method" == jlir_llm ]] && script="kernels/run_kernel_size_energy_jlir.py"
    for n in 23726566 94906266 379625062 759250125; do
        "$python_bin" "$repo_root/type0/run_logged_command.py" \
            --stage "predict_${method}_axpy_${n}" \
            --timing-jsonl "$experiment/timings/commands.jsonl" \
            --stdout "$experiment/predictions/$method/axpy_n_${n}.txt" \
            --stderr "$experiment/predictions/$method/axpy_n_${n}.stderr.txt" \
            --cwd "$genaspen_work" -- \
            "$uv_bin" run --no-sync "$script" --aspen --reuse -f -l -s -r -p \
            --kernel axpy -n "$n" -mach amd_mi300a
        if ! grep -q '^energy_J ' "$experiment/predictions/$method/axpy_n_${n}.txt"; then
            echo "native prediction failed for $method n=$n" >&2
            cat "$experiment/predictions/$method/axpy_n_${n}.stderr.txt" >&2
            exit 1
        fi
    done
done

if ! "$python_bin" "$repo_root/julia_amd/analyze_axpy_pilot.py" evaluate \
        --measurements "$measurements" --prediction-root "$experiment/predictions" \
        --output "$experiment/evaluation"; then
    echo "MAPE evaluation failed" >&2
    exit 1
fi
[[ -s "$experiment/evaluation/mape_summary.csv" ]] || exit 1
cat "$experiment/evaluation/mape_summary.csv"

find "$experiment" -type f -exec sha256sum {} + > "$experiment/SHA256SUMS.txt"
final_status="SUCCESS"
echo "JULIA_JLIR_AXPY_SUCCESS"
