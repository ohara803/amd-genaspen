#!/bin/bash
set -euo pipefail

#PBSWRAP MODULE rocm/7.2.0

REPO_URL="https://github.com/ohara803/amd-genaspen.git"
STAGE_NAME="pbswrap_stage_type0_20261125"
JULIA_STAGE_NAME="julia_stage_20261209"

cd "$PBSWRAP_WORK"
stage_root="$PBSWRAP_SRC/$STAGE_NAME"
genaspen_source="$stage_root/genaspen"
ollama_source="$stage_root/ollama-v0321"
ollama_models="$stage_root/ollama-models"
uv_bin="$stage_root/bin/uv"
python_dist="$stage_root/python"
julia_stage="$PBSWRAP_DATA/$JULIA_STAGE_NAME"
julia_bin="$julia_stage/julia-1.12.7/bin/julia"
smoke_root="$PBSWRAP_DATA/runs/53571.pbs/work"
job_number="${PBS_JOBID%%.*}"
result="$PBSWRAP_WORK/cross_impl_mi300a_${job_number}"
summary="$PBSWRAP_WORK/summary"
mkdir -p "$result"/{input_snapshot,compile,logs,timings,measurement/raw,generation/models,evaluation} "$summary"
exec > >(tee "$summary/run.log") 2>&1

status=FAILED
ollama_pid=""
sampler_pid=""
job_started="$(date +%s)"
cleanup() {
    set +e
    [[ -n "$sampler_pid" ]] && kill "$sampler_pid" 2>/dev/null
    [[ -n "$ollama_pid" ]] && kill "$ollama_pid" 2>/dev/null
    [[ -n "$ollama_pid" ]] && wait "$ollama_pid" 2>/dev/null
    printf '%s\n' "$status" > "$summary/JOB_STATUS.txt"
    cp "$summary/run.log" "$result/logs/job.log" 2>/dev/null
    tar -C "$PBSWRAP_WORK" -czf "$summary/cross_impl_mi300a_${job_number}.tar.gz" \
        "$(basename "$result")"
}
trap cleanup EXIT

for required in "$genaspen_source" "$ollama_source/bin/ollama" "$ollama_models" \
    "$uv_bin" "$python_dist/bin/python3.13" "$julia_bin" \
    "$smoke_root/julia_project/Manifest.toml"; do
    [[ -e "$required" ]] || { echo "missing staged input: $required" >&2; exit 1; }
done

git clone --depth 1 --branch main --single-branch "$REPO_URL" repo
repo_root="$PBSWRAP_WORK/repo"
repo_commit="$(git -C "$repo_root" rev-parse HEAD)"
printf '%s\n' "$repo_commit" | tee "$result/input_snapshot/repo_commit.txt"
reference="$repo_root/cross_impl_mi300a/gh1_reference"
test -d "$reference/fmo/models"
find "$reference" -type f -exec sha256sum {} + > "$result/input_snapshot/gh1_reference_SHA256SUMS.txt"
hipcc --version > "$result/input_snapshot/hipcc_version.txt" 2>&1
"$julia_bin" --version > "$result/input_snapshot/julia_version.txt" 2>&1
uname -a > "$result/input_snapshot/uname.txt"

export ROCM_PATH="$(hipconfig --rocmpath)"
export JULIA_DEPOT_PATH="$PBSWRAP_WORK/julia_depot:$smoke_root/julia_depot"
mkdir -p "$PBSWRAP_WORK/julia_project" "$PBSWRAP_WORK/julia_depot"
cp "$repo_root/julia_amd/Project.toml" "$repo_root/julia_amd/LocalPreferences.toml" \
    "$PBSWRAP_WORK/julia_project/"
cp "$smoke_root/julia_project/Manifest.toml" "$PBSWRAP_WORK/julia_project/"

echo '=== Create job-local HIP and AMDGPU ports ==='
stage_started="$(date +%s)"
ports="$PBSWRAP_WORK/ports"
"$python_dist/bin/python3.13" "$repo_root/cross_impl_mi300a/prepare_julia_ports.py" \
    --reference "$reference" --output "$ports/julia"
mkdir -p "$ports/hip/fmo" "$ports/hip/xscg_cg" "$ports/hip/xsbench"
cp -a "$reference/fmo/cuda_snapshot/." "$ports/hip/fmo/"
cp "$reference/xscg/measurement_drivers/cg_power_driver.cu" "$ports/hip/xscg_cg/"
cp -a "$reference/xscg/measurement_drivers/xsbench_measurement_src/." "$ports/hip/xsbench/"
for source in "$ports/hip/fmo"/*.{cu,cuh} "$ports/hip/xscg_cg"/*.cu \
              "$ports/hip/xsbench"/*.{cu,h}; do
    [[ -f "$source" ]] || continue
    "$ROCM_PATH/bin/hipify-perl" "$source" > "$source.converted"
    mv "$source.converted" "$source"
done
find "$ports" -type f -exec sha256sum {} + > "$result/input_snapshot/ported_SHA256SUMS.txt"

echo '=== Compile measurement programs ==='
bin="$PBSWRAP_WORK/bin"; mkdir -p "$bin"
measurement_reuse="$repo_root/cross_impl_mi300a/reuse/measurements_53615.csv"
if [[ ! -f "$measurement_reuse" ]]; then
hipcc -std=c++17 -O2 -pthread "$repo_root/cross_impl_mi300a/absolute_power_sampler.cpp" \
    -I"$ROCM_PATH/include" -L"$ROCM_PATH/lib" -Wl,-rpath,"$ROCM_PATH/lib" \
    -lamd_smi -o "$bin/absolute_power_sampler" \
    > "$result/compile/power_sampler.log" 2>&1
hipcc -std=c++17 -O3 -x hip "$repo_root/cross_impl_mi300a/fmo_hip_measure.cpp" \
    -I"$ports/hip/fmo" -o "$bin/fmo_hip_measure" \
    > "$result/compile/fmo_hip.log" 2>&1
hipcc -std=c++17 -O3 -x hip "$ports/hip/xscg_cg/cg_power_driver.cu" \
    -o "$bin/cg_hip_measure" > "$result/compile/cg_hip.log" 2>&1
hipcc -std=c++17 -O3 -x hip \
    "$ports/hip/xsbench/Main.cu" "$ports/hip/xsbench/Simulation.cu" \
    "$ports/hip/xsbench/io.cu" "$ports/hip/xsbench/GridInit.cu" \
    "$ports/hip/xsbench/Materials.cu" "$ports/hip/xsbench/XSutils.cu" \
    -I"$ports/hip/xsbench" -lm -o "$bin/xsbench_hip_measure" \
    > "$result/compile/xsbench_hip.log" 2>&1
fi
printf '{"stage":"port_and_compile","elapsed_seconds":%d}\n' "$(( $(date +%s)-stage_started ))" \
    >> "$result/timings/stages.jsonl"

measurements="$result/measurement/measurements.csv"
run_sampled() {
    local stem="$1"; shift
    local stop="$result/measurement/raw/${stem}.stop"
    local power="$result/measurement/raw/${stem}.power.csv"
    local log="$result/logs/${stem}.log"
    rm -f "$stop" "$power"
    "$bin/absolute_power_sampler" "$stop" "$power" & sampler_pid=$!
    set +e
    "$@" > "$log" 2>&1
    local command_status=$?
    set -e
    touch "$stop"
    wait "$sampler_pid"; sampler_pid=""
    [[ "$command_status" -eq 0 ]] || { cat "$log"; return "$command_status"; }
}

merge_row() {
    "$python_dist/bin/python3.13" "$repo_root/cross_impl_mi300a/merge_power.py" \
        --runtime "$1" --interval "$2" --power "$3" --output "$measurements"
}

if [[ -f "$measurement_reuse" ]]; then
    echo '=== Reuse complete MI300A measurements from failed post-measurement job 53615 ==='
    cp "$measurement_reuse" "$measurements"
    "$python_dist/bin/python3.13" - "$measurements" <<'PY'
import csv, pathlib, sys
path = pathlib.Path(sys.argv[1])
rows = list(csv.DictReader(path.open()))
keys = {(r['implementation'], r['family'], r['kernel'], r['phase'], r['n']) for r in rows}
if len(rows) != 162 or len(keys) != 162:
    raise SystemExit(f'invalid reused measurement coverage: rows={len(rows)} keys={len(keys)}')
if {r['implementation'] for r in rows} != {'hip', 'julia'}:
    raise SystemExit('reused measurements lack one implementation')
if min(int(r['power_samples']) for r in rows) < 8:
    raise SystemExit('reused measurements contain insufficient power coverage')
print('MEASUREMENT_REUSE_AUDIT_OK rows=162 source_job=53615')
PY
    cp "$measurement_reuse" "$result/input_snapshot/measurements_53615.csv"
    cp "$repo_root/cross_impl_mi300a/reuse/README.md" "$result/input_snapshot/MEASUREMENT_PROVENANCE.md"
    printf '{"stage":"measurement_reuse","elapsed_seconds":0,"source_job":53615,"rows":162}\n' \
        >> "$result/timings/stages.jsonl"
else
echo '=== FMO measurements: exact GH1 target sizes plus four training sizes ==='
stage_started="$(date +%s)"
fmo_inputs="$PBSWRAP_WORK/fmo_inputs"; mkdir -p "$fmo_inputs"
for item in 'train 24' 'train 32' 'target 44' 'train 48' 'target 58' 'train 60' 'target 67'; do
    read -r phase n <<< "$item"
    input="$fmo_inputs/N${n}"
    "$julia_bin" --project="$PBSWRAP_WORK/julia_project" \
        "$repo_root/cross_impl_mi300a/fmo_export_inputs.jl" "$ports/julia/fmo" \
        "$reference/fmo/capture_seed" "$n" "$input"
    for implementation in hip julia; do
        stem="fmo_${implementation}_${phase}_n${n}"
        runtime="$result/measurement/raw/${stem}.runtime.csv"
        interval="$result/measurement/raw/${stem}.interval.csv"
        if [[ "$implementation" == hip ]]; then
            run_sampled "$stem" "$bin/fmo_hip_measure" "$input" "$phase" 0.8 "$runtime" "$interval"
        else
            run_sampled "$stem" "$julia_bin" --project="$PBSWRAP_WORK/julia_project" \
                "$repo_root/cross_impl_mi300a/fmo_julia_measure.jl" "$ports/julia/fmo" \
                "$reference/fmo/capture_seed" "$n" "$phase" 0.8 "$runtime" "$interval"
        fi
        merge_row "$runtime" "$interval" "$result/measurement/raw/${stem}.power.csv"
    done
    rm -rf "$input"
done
printf '{"stage":"fmo_measurement","elapsed_seconds":%d}\n' "$(( $(date +%s)-stage_started ))" \
    >> "$result/timings/stages.jsonl"

echo '=== XSBench/CG measurements on MI300A-safe held-out grid ==='
stage_started="$(date +%s)"
xscg_plan=(
  'train 16777216' 'target 33554432' 'train 67108864' 'target 134217728'
  'train 268435456' 'target 402653184' 'train 536870912'
)
cg_kernels=(stencil_ap dot_partial reduce_partial update_x_r_z update_p)
for item in "${xscg_plan[@]}"; do
    read -r phase n <<< "$item"
    for kernel in "${cg_kernels[@]}"; do
        for implementation in hip julia; do
            stem="xscg_${implementation}_${kernel}_${phase}_n${n}"
            runtime="$result/measurement/raw/${stem}.runtime.csv"
            interval="$result/measurement/raw/${stem}.interval.csv"
            if [[ "$implementation" == hip ]]; then
                run_sampled "$stem" env POWER_TARGET_SECONDS=0.8 POWER_INTERVAL_CSV="$interval" \
                    "$bin/cg_hip_measure" "$kernel" "$n" 0
                "$python_dist/bin/python3.13" "$repo_root/cross_impl_mi300a/xscg_log_to_runtime.py" \
                    --log "$result/logs/${stem}.log" --phase "$phase" --output "$runtime"
            else
                run_sampled "$stem" "$julia_bin" --project="$PBSWRAP_WORK/julia_project" \
                    "$repo_root/cross_impl_mi300a/xscg_julia_measure.jl" "$ports/julia/xscg" \
                    cg "$kernel" "$n" "$phase" 0.8 "$runtime" "$interval"
            fi
            merge_row "$runtime" "$interval" "$result/measurement/raw/${stem}.power.csv"
        done
    done
done

# XSBench's constant nuclear-data initialization is expensive, so one training
# size is sufficient; the shared XSCG fit still has 21 training rows.
for item in 'train 67108864' 'target 33554432' 'target 134217728' 'target 402653184'; do
    read -r phase n <<< "$item"
    for implementation in hip julia; do
        stem="xscg_${implementation}_xsbench_${phase}_n${n}"
        runtime="$result/measurement/raw/${stem}.runtime.csv"
        interval="$result/measurement/raw/${stem}.interval.csv"
        if [[ "$implementation" == hip ]]; then
            iterations=$(( (100000000 + n - 1) / n ))
            run_sampled "$stem" env POWER_MEASUREMENT_ONLY=1 POWER_TARGET_SECONDS=0.8 \
                POWER_INTERVAL_CSV="$interval" \
                "$bin/xsbench_hip_measure" -m event -s large -l "$n" -r "$iterations"
            "$python_dist/bin/python3.13" "$repo_root/cross_impl_mi300a/xscg_log_to_runtime.py" \
                --log "$result/logs/${stem}.log" --phase "$phase" --output "$runtime"
        else
            run_sampled "$stem" "$julia_bin" --project="$PBSWRAP_WORK/julia_project" \
                "$repo_root/cross_impl_mi300a/xscg_julia_measure.jl" "$ports/julia/xscg" \
                xsbench lookup "$n" "$phase" 0.8 "$runtime" "$interval"
        fi
        merge_row "$runtime" "$interval" "$result/measurement/raw/${stem}.power.csv"
    done
done
printf '{"stage":"xscg_measurement","elapsed_seconds":%d}\n' "$(( $(date +%s)-stage_started ))" \
    >> "$result/timings/stages.jsonl"
fi

echo '=== Create isolated GenASPEN workspace ==='
genaspen_work="$PBSWRAP_WORK/genaspen_work"
mkdir -p "$genaspen_work/kernels"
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
make -C "$genaspen_work/aspen/tools/prediction" TOPDIR="$genaspen_work/aspen" -B \
    flop_prediction load_prediction store_prediction > "$result/compile/aspen_tools.log" 2>&1

echo '=== Representative AMD model regeneration: FMO direct and XSBench ==='
stage_started="$(date +%s)"
mkdir -p "$genaspen_work/julia_aspen" "$genaspen_work/jlir_aspen" \
    "$genaspen_work/result_agentic_workflow/generation_debug"
sed -i "s#/home/k43012/20260630_genaspen/0_julia/julia_aspen#$genaspen_work/julia_aspen#g" \
    "$genaspen_work/src/agenticGenASPEN/agenticGenASPEN_cot_julia.py"
sed -i "s#/home/k43012/20260630_genaspen/0_julia/jlir_aspen#$genaspen_work/jlir_aspen#g" \
    "$genaspen_work/src/agenticGenASPEN/agenticGenASPEN_cot_jlir+llm.py"
"$python_bin" "$repo_root/type0/instrument_genaspen.py" \
    "$genaspen_work/src/agenticGenASPEN/agenticGenASPEN_cot.py"
for script in agenticGenASPEN_cot_julia.py 'agenticGenASPEN_cot_jlir+llm.py'; do
    "$python_bin" "$repo_root/type0/instrument_genaspen.py" --response-durations-only \
        "$genaspen_work/src/agenticGenASPEN/$script"
done
"$python_bin" -m py_compile \
    "$genaspen_work/src/agenticGenASPEN/agenticGenASPEN_cot.py" \
    "$genaspen_work/src/agenticGenASPEN/agenticGenASPEN_cot_julia.py" \
    "$genaspen_work/src/agenticGenASPEN/agenticGenASPEN_cot_jlir+llm.py"
cp "$genaspen_work/src/agenticGenASPEN"/agenticGenASPEN_cot*.py "$result/input_snapshot/"

"$python_bin" - "$ports" "$reference" "$genaspen_work/examples" <<'PY'
import json, pathlib, sys
ports, ref, out = map(pathlib.Path, sys.argv[1:])
common = {"device":"amd_mi300a", "metrics":["flops","loads","stores","runtime"]}
generated = out.parent/'amd_generated'; generated.mkdir(exist_ok=True)
fmo_size = 58
fmo_pairs = fmo_size * (fmo_size + 1) // 2
fmo_direct_trip_count = fmo_pairs * (fmo_pairs + 1) // 2
hip = {
 "direct": {"kernel_file":str(ports/'hip/fmo/gpu_twoint_direct_ssss_static_mixed.cu'), "app_output_path":str(generated/'hip_direct.aspen'), "n":fmo_direct_trip_count, "prompt_profile":"generic", "use_shared_machine_model":True, **common},
 "xsbench": {"kernel_file":str(ref/'xscg/generation_sources/xsbench_kernel.cu'), "app_output_path":str(generated/'hip_xsbench.aspen'), "n":134217728, "prompt_profile":"generic", "use_shared_machine_model":True, **common},
}
julia = {
 "direct": {"kernel_file":str(ports/'julia/fmo/gpu_twoint_direct_ssss_static_mixed_kernel.jl'), "app_output_path":str(generated/'julia_direct.aspen'), "n":fmo_direct_trip_count, "prompt_profile":"generic", "use_shared_machine_model":True, **common},
 "xsbench": {"kernel_file":str(ports/'julia/xscg/kernel_only/xsbench_kernel.jl'), "app_output_path":str(generated/'julia_xsbench.aspen'), "n":134217728, "prompt_profile":"generic", "use_shared_machine_model":True, **common},
}
jlir = {
 "direct": {"kernel_file":str(ports/'julia/fmo/gpu_twoint_direct_ssss_static_mixed.jl'),
   "jlir_file":str(ref/'fmo/jlir_raw/gpu_twoint_direct_ssss_static_mixed.jlir'),
   "julia_file":str(ports/'julia/fmo/gpu_twoint_direct_ssss_static_mixed.jl'), "entry_function":"gpu_twoint_direct_ssss_static_mixed!",
   "app_output_path":str(generated/'jlir_direct.aspen'), "n":fmo_direct_trip_count, "prompt_profile":"generic", "use_shared_machine_model":True, **common},
 "xsbench": {"kernel_file":julia['xsbench']['kernel_file'],
   "jlir_file":str(ref/'xscg/xsbench_kernel.jlir'),
   "julia_file":julia['xsbench']['kernel_file'], "entry_function":"xsbench_lookup_kernel!",
   "app_output_path":str(generated/'jlir_xsbench.aspen'), "n":134217728, "prompt_profile":"generic", "use_shared_machine_model":True, **common},
}
for name,value in (("amd_hip.json",hip),("amd_julia.json",julia),("amd_jlir.json",jlir)):
 (out/name).write_text(json.dumps(value,indent=2)+"\n")
PY
cp "$genaspen_work/examples"/amd_*.json "$result/input_snapshot/"
mkdir -p "$genaspen_work/examples/application_context"
cp "$reference/xscg/generation_cases/cuda_direct/xsbench_n1400000000/config/application_context/xsbench.json" \
    "$genaspen_work/examples/application_context/"

export PATH="$stage_root/bin:$ollama_source/bin:$PATH"
export PYTHONPATH="$genaspen_work:$genaspen_work/src" PYTHONDONTWRITEBYTECODE=1 UV_PYTHON_DOWNLOADS=never
export OLLAMA_MODELS="$ollama_models" OLLAMA_HOST=127.0.0.1:11434 OLLAMA_IGPU_ENABLE=1
export OLLAMA_CONTEXT_LENGTH=4096 OLLAMA_KEEP_ALIVE=-1
export NO_PROXY=localhost,127.0.0.1,::1 no_proxy=localhost,127.0.0.1,::1
export GENASPEN_JLIR_DIR="$reference"
ollama serve > "$result/logs/ollama.log" 2>&1 & ollama_pid=$!
ready=0
for _ in $(seq 1 90); do
    if curl --noproxy '*' -fsS http://127.0.0.1:11434/api/version > "$result/input_snapshot/ollama_version.json" 2>/dev/null; then ready=1; break; fi
    kill -0 "$ollama_pid" 2>/dev/null || exit 1; sleep 2
done
[[ "$ready" == 1 ]]

copy_generated() {
    local method="$1" key="$2" destination="$3"
    "$python_bin" - "$genaspen_work" "$method" "$key" "$destination" <<'PY'
import pathlib, shutil, sys
root, method, key, destination = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3], pathlib.Path(sys.argv[4])
if method == 'cuda_direct':
    found = sorted((root/'result_agentic_workflow/generation_debug'/key).glob('*/application_model.aspen'), key=lambda p:p.stat().st_mtime)
elif method == 'julia_direct':
    found = sorted((root/'julia_aspen').glob('*.aspen'), key=lambda p:p.stat().st_mtime)
elif method == 'jlir_llm':
    found = [root/'jlir_aspen'/f'{key}.aspen']
else:
    raise SystemExit(f'unknown method {method}')
if not found: raise SystemExit(f'generated model missing for {key}')
if not found[-1].is_file(): raise SystemExit(f'generated model missing: {found[-1]}')
destination.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(found[-1],destination)
PY
}

generation_status="$result/generation/status.csv"
printf 'method,kernel,command_returncode,model_copied,model_parser_valid\n' > "$generation_status"
for key in direct xsbench; do
    for method in cuda_direct julia_direct jlir_llm; do
        case "$method" in
          cuda_direct) script=agenticGenASPEN_cot.py; config=amd_hip.json ;;
          julia_direct) script=agenticGenASPEN_cot_julia.py; config=amd_julia.json ;;
          jlir_llm) script='agenticGenASPEN_cot_jlir+llm.py'; config=amd_jlir.json ;;
        esac
        set +e
        "$python_bin" "$repo_root/type0/run_logged_command.py" \
            --stage "amd_generate_${method}_${key}" --timing-jsonl "$result/timings/generation.jsonl" \
            --stdout "$result/logs/generate_${method}_${key}.stdout" \
            --stderr "$result/logs/generate_${method}_${key}.stderr" --cwd "$genaspen_work" -- \
            "$uv_bin" run --no-sync "src/agenticGenASPEN/$script" --ollama --kernel "$key" --config "examples/$config"
        command_status=$?
        if [[ "$key" == direct ]]; then destination="$result/generation/models/$method/fmo_direct.aspen";
        else destination="$result/generation/models/$method/xscg_XSBENCH_lookup.aspen"; fi
        rm -f "$destination"
        copy_generated "$method" "$key" "$destination"
        copy_status=$?
        parser_valid=0
        if [[ "$copy_status" -eq 0 ]]; then
            validation_log="$result/logs/validate_${method}_${key}.log"
            "$genaspen_work/aspen/tools/prediction/flop_prediction" "$destination" > "$validation_log" 2>&1 && \
            "$genaspen_work/aspen/tools/prediction/load_prediction" "$destination" >> "$validation_log" 2>&1 && \
            "$genaspen_work/aspen/tools/prediction/store_prediction" "$destination" >> "$validation_log" 2>&1
            [[ "$?" -eq 0 ]] && parser_valid=1
        fi
        set -e
        printf '%s,%s,%d,%d,%d\n' "$method" "$key" "$command_status" \
            "$(( copy_status == 0 ))" "$parser_valid" >> "$generation_status"
    done
done
mkdir -p "$result/generation/debug"
cp -a "$genaspen_work/result_agentic_workflow/generation_debug" \
    "$result/generation/debug/result_agentic_workflow" 2>/dev/null || true
cp -a "$genaspen_work/jlir_result_agentic_workflow/generation_debug" \
    "$result/generation/debug/jlir_result_agentic_workflow" 2>/dev/null || true
cp -a "$genaspen_work/julia_aspen" "$result/generation/debug/julia_aspen" 2>/dev/null || true
cp -a "$genaspen_work/jlir_aspen" "$result/generation/debug/jlir_aspen" 2>/dev/null || true
kill "$ollama_pid" 2>/dev/null || true; wait "$ollama_pid" 2>/dev/null || true; ollama_pid=""
printf '{"stage":"amd_model_generation","elapsed_seconds":%d}\n' "$(( $(date +%s)-stage_started ))" \
    >> "$result/timings/stages.jsonl"

echo '=== Calibrate and compare all GH1 models plus AMD regenerated representatives ==='
stage_started="$(date +%s)"
"$python_bin" "$repo_root/cross_impl_mi300a/calibrate_compare.py" \
    --measurements "$measurements" --reference "$reference" \
    --amd-models "$result/generation/models" --genaspen "$genaspen_work" \
    --output "$result/evaluation" 2>&1 | tee "$result/logs/calibrate_compare.log"
"$python_bin" - "$result" <<'PY'
import csv, pathlib, sys
root = pathlib.Path(sys.argv[1])
performance = list(csv.DictReader((root/'evaluation/performance_per_size.csv').open()))
static = list(csv.DictReader((root/'evaluation/static_generation_per_size.csv').open()))
status = list(csv.DictReader((root/'generation/status.csv').open()))
if len(performance) < 90 or len(static) != 4 * len(performance):
    raise SystemExit(f'incomplete evaluation: performance={len(performance)} static={len(static)}')
if len(status) != 6:
    raise SystemExit(f'incomplete AMD generation audit: {len(status)}')
print(f'FINAL_AUDIT_OK performance={len(performance)} static={len(static)} generation_attempts=6')
PY
printf '{"stage":"calibration_and_evaluation","elapsed_seconds":%d}\n' "$(( $(date +%s)-stage_started ))" \
    >> "$result/timings/stages.jsonl"

"$python_bin" - "$result" "$repo_commit" "$PBS_JOBID" "$job_started" <<'PY'
import csv, json, pathlib, sys, time
root, commit, job_id, started = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4])
metadata=[]
for debug_root in (
    root.parent/'genaspen_work/result_agentic_workflow/generation_debug',
    root.parent/'genaspen_work/jlir_result_agentic_workflow/generation_debug',
):
    for path in debug_root.glob('**/*_metadata.json'):
        try: metadata.append(json.loads(path.read_text()))
        except Exception: pass
commands=[]
path=root/'timings/generation.jsonl'
if path.exists():
    for line in path.read_text().splitlines():
        if line.strip(): commands.append(json.loads(line))
generation_status=list(csv.DictReader((root/'generation/status.csv').open()))
summary={
 "models_attempted":6,
 "models_saved":len(list((root/'generation/models').glob('*/*.aspen'))),
 "models_parser_valid":sum(int(x['model_parser_valid']) for x in generation_status),
 "prompt_tokens":sum(int(x.get('prompt_eval_count') or x.get('prompt_tokens') or 0) for x in metadata),
 "completion_tokens":sum(int(x.get('eval_count') or x.get('completion_tokens') or 0) for x in metadata),
 "llm_metadata_elapsed_seconds":sum(
     float(x.get('elapsed_seconds') or 0) + float(x.get('total_duration_ns') or 0)/1e9
     for x in metadata),
 "generation_command_elapsed_seconds":sum(float(x.get('elapsed_seconds') or 0) for x in commands),
}
(root/'generation_token_time_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
measurements=list(csv.DictReader((root/'measurement/measurements.csv').open()))
stages=[json.loads(x) for x in (root/'timings/stages.jsonl').read_text().splitlines() if x.strip()]
lines=[
 '# Sirius CUDA-lineage / Julia / JLIR+LLM comparison log','',
 f'- PBS job: {job_id}', f'- Repository commit: {commit}',
 f'- Status: SUCCESS', f'- Total elapsed seconds: {int(time.time())-started}',
 f'- Measurement rows: {len(measurements)}',
 f'- AMD representative raw models saved: {summary["models_saved"]}/6',
 f'- AMD representative parser-valid models: {summary["models_parser_valid"]}/6',
 f'- LLM prompt/completion tokens: {summary["prompt_tokens"]}/{summary["completion_tokens"]}',
 '', '## Measurement grids','',
 '- FMO train N: 24, 32, 48, 60; target N: 44, 58, 67.',
 '- CG train N: 16,777,216; 67,108,864; 268,435,456; 536,870,912.',
 '- CG target N: 33,554,432; 134,217,728; 402,653,184.',
 '- XSBench train N: 67,108,864; same three target sizes as CG.',
 '', '## Model generation','',
 '- All GH1 models are hash-audited, read-only snapshots.',
 '- Sirius attempted direct (FMO) and XSBench lookup generation from HIP, AMDGPU.jl, and JLIR.',
 '- generation/status.csv distinguishes command completion, raw-model capture, and parser validity.',
 '- Full-panel FLOP/load/store/MOP and runtime/power/energy tables are under evaluation/.',
 '', '## Stage elapsed times','',
]
lines += [f'- {x["stage"]}: {x["elapsed_seconds"]} s' for x in stages]
(root/'EXECUTION_LOG.md').write_text('\n'.join(lines)+'\n')
PY

find "$result" -type f -exec sha256sum {} + > "$result/SHA256SUMS.txt"
status=SUCCESS
echo CROSS_IMPL_MI300A_SUCCESS
