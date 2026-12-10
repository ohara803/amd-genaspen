#!/bin/bash
set -euo pipefail

#PBSWRAP MODULE rocm/7.2.0

REPO_URL="https://github.com/ohara803/amd-genaspen.git"
JULIA_STAGE_NAME="julia_stage_20261209"
ARCHIVE_SHA256="151c95a654d9ad2b5d226c38a1fb700266b517015d833373af8493f5032b5270"

cd "$PBSWRAP_WORK"
job_number="${PBS_JOBID%%.*}"
julia_stage="$PBSWRAP_DATA/$JULIA_STAGE_NAME"
original_root="$julia_stage/gh1_original"
julia_bin="$julia_stage/julia-1.12.7/bin/julia"
archive="$PBSWRAP_DATA/runs/jlir_20261211.tar.gz"
extract_root="$PBSWRAP_WORK/jlir_archive"
result="$PBSWRAP_WORK/jlir_reproduce_three_${job_number}"
summary="$PBSWRAP_WORK/summary"
mkdir -p "$extract_root" "$result"/{comparison,generated,input_snapshot,logs,timings} "$summary"
exec > >(tee "$summary/run.log") 2>&1

status=FAILED
cleanup() {
    set +e
    printf '%s\n' "$status" > "$summary/JOB_STATUS.txt"
    cp "$summary/run.log" "$result/logs/job.log" 2>/dev/null
    tar -C "$PBSWRAP_WORK" -czf \
        "$summary/jlir_reproduce_three_${job_number}.tar.gz" \
        "$(basename "$result")"
}
trap cleanup EXIT

for required in "$archive" "$julia_bin" "$original_root/JLIR" \
                "$original_root/julia_kernel_only"; do
    [[ -e "$required" ]] || { echo "missing input: $required" >&2; exit 1; }
done

actual_archive_sha="$(sha256sum "$archive" | awk '{print $1}')"
[[ "$actual_archive_sha" == "$ARCHIVE_SHA256" ]] || {
    echo "archive SHA-256 mismatch: $actual_archive_sha" >&2
    exit 1
}
printf '%s  %s\n' "$actual_archive_sha" "$archive" \
    > "$result/input_snapshot/archive_sha256.txt"
tar -tzf "$archive" > "$result/input_snapshot/archive_members.txt"
tar -xzf "$archive" -C "$extract_root"
jlir_root="$extract_root/jlir"
for required in "$jlir_root/Project.toml" "$jlir_root/Manifest.toml" \
                "$jlir_root/bin/jlir_opt.jl"; do
    [[ -s "$required" ]] || { echo "missing extracted JLIR file: $required" >&2; exit 1; }
done

git clone --depth 1 --branch main --single-branch "$REPO_URL" repo
repo_root="$PBSWRAP_WORK/repo"
git -C "$repo_root" rev-parse HEAD | tee "$result/input_snapshot/repo_commit.txt"

"$julia_bin" --version | tee "$result/input_snapshot/julia_version.txt"
"$julia_bin" --project="$jlir_root" -e \
    'using Pkg; Pkg.status(; mode=Pkg.PKGMODE_MANIFEST)' \
    > "$result/input_snapshot/jlir_project_status.txt" 2>&1
cp "$jlir_root/Project.toml" "$jlir_root/Manifest.toml" \
   "$result/input_snapshot/"
find "$jlir_root" -type f -exec sha256sum {} + \
    > "$result/input_snapshot/extracted_jlir_tool_sha256.txt"

cat > "$result/input_snapshot/gh1_reference.txt" <<'EOF'
GH1 access path: ssh gh1 (ProxyJump Mercury01)
GH1 tool archive: /home/k43012/jlir_20261211.tar.gz
GH1 archive SHA-256: 151c95a654d9ad2b5d226c38a1fb700266b517015d833373af8493f5032b5270
GH1 Julia: 1.12.7
GH1 JLIR git HEAD: 4251d49d7b323a997a76cf592d388ab87d30aea1
GH1 kernel_to_jlir.sh SHA-256: 2142c6f2c0aa640c74a21fdbf50b18e09ae7718490cbe73fd102da24054fc037
The archive contains the current GH1 working tree, including uncommitted tool changes.
EOF
cat > "$result/input_snapshot/conversion_command.txt" <<'EOF'
Reference command from /home/k43012/20260630_genaspen/0_julia/kernel_to_jlir.sh:

julia --project=/home/k43012/jlir \
  /home/k43012/jlir/bin/jlir_opt.jl \
  --format jlir \
  -o OUTPUT.jlir \
  INPUT.jl

Sirius keeps the same conversion options and ordering, with archive/work paths
substituted. It additionally uses Julia's --compiled-modules=no loader option
because the supplied archive intentionally contains no GH1 depot cache; this
does not alter JLIR parsing or output options.
EOF

declare -A source_sha=(
    [axpy]=0d41018b0d9ed2cfb5872d6aea83136ddf9f0ff92ff90ea3009ede166575ce31
    [gemv]=8d6da3c57ef21951d219a662c99495f312b8fe5a19fd3b56f048a2c9444f52cd
    [gemm]=6fb683bf6f64be13e063e53b11644054a73484a8920e540cc604fb23f3358c2d
)
declare -A reference_sha=(
    [axpy]=f2a47a1ba19039dd5261707b2466d7ce88f0ef3083af694ec03f1c2882fbe3f1
    [gemv]=5a8a22877a9c53c685be1911c9d613aa0efd24ab5340dc9427eefabc3be2cb82
    [gemm]=d8bb1767c47972aae54b462327f91ed834d37fd013509f6cf9d426b8444187d5
)
kernels=(axpy gemv gemm)
printf 'kernel\tsource_sha256\treference_sha256\n' \
    > "$result/input_snapshot/gh1_inputs.tsv"
for kernel in "${kernels[@]}"; do
    source="$original_root/julia_kernel_only/${kernel}_kernel.jl"
    reference="$original_root/JLIR/${kernel}_kernel.jlir"
    [[ -s "$source" && -s "$reference" ]] || {
        echo "missing source/reference for $kernel" >&2
        exit 1
    }
    actual_source_sha="$(sha256sum "$source" | awk '{print $1}')"
    actual_reference_sha="$(sha256sum "$reference" | awk '{print $1}')"
    [[ "$actual_source_sha" == "${source_sha[$kernel]}" ]] || {
        echo "$kernel source differs from current GH1" >&2
        exit 1
    }
    [[ "$actual_reference_sha" == "${reference_sha[$kernel]}" ]] || {
        echo "$kernel reference differs from current GH1" >&2
        exit 1
    }
    cp "$source" "$result/input_snapshot/"
    cp "$reference" "$result/input_snapshot/${kernel}_kernel.gh1.jlir"
    printf '%s\t%s\t%s\n' "$kernel" "$actual_source_sha" \
        "$actual_reference_sha" >> "$result/input_snapshot/gh1_inputs.tsv"
done

export JULIA_DEPOT_PATH="$PBSWRAP_WORK/julia_depot"
export JULIA_PKG_PRECOMPILE_AUTO=0
mkdir -p "$JULIA_DEPOT_PATH"
for kernel in "${kernels[@]}"; do
    source="$original_root/julia_kernel_only/${kernel}_kernel.jl"
    generated="$result/generated/${kernel}_kernel.jlir"
    python3 "$repo_root/type0/run_logged_command.py" \
        --stage "jlir_convert_${kernel}" \
        --timing-jsonl "$result/timings/commands.jsonl" \
        --stdout "$result/logs/generate_${kernel}.stdout.txt" \
        --stderr "$result/logs/generate_${kernel}.stderr.txt" \
        --cwd "$PBSWRAP_WORK" -- \
        "$julia_stage/julia-1.12.7/bin/julia" --compiled-modules=no \
        --project="$jlir_root" \
        "$jlir_root/bin/jlir_opt.jl" --format jlir \
        -o "$generated" "$source"
    [[ -s "$generated" ]] || { echo "empty output for $kernel" >&2; exit 1; }
done

printf 'kernel,source_sha256,gh1_sha256,sirius_sha256,gh1_bytes,sirius_bytes,byte_equal,line_equal,diff_lines\n' \
    > "$result/comparison/comparison.csv"
all_equal=1
for kernel in "${kernels[@]}"; do
    reference="$original_root/JLIR/${kernel}_kernel.jlir"
    generated="$result/generated/${kernel}_kernel.jlir"
    diff_file="$result/comparison/${kernel}.diff"
    if cmp -s "$reference" "$generated"; then
        byte_equal=true
        : > "$diff_file"
    else
        byte_equal=false
        all_equal=0
        diff -u "$reference" "$generated" > "$diff_file" || true
    fi
    if diff -q -b -B "$reference" "$generated" >/dev/null; then
        line_equal=true
    else
        line_equal=false
    fi
    generated_sha="$(sha256sum "$generated" | awk '{print $1}')"
    reference_bytes="$(wc -c < "$reference" | tr -d ' ')"
    generated_bytes="$(wc -c < "$generated" | tr -d ' ')"
    diff_lines="$(wc -l < "$diff_file" | tr -d ' ')"
    printf '%s,%s,%s,%s,%s,%s,%s,%s,%s\n' \
        "$kernel" "${source_sha[$kernel]}" "${reference_sha[$kernel]}" \
        "$generated_sha" "$reference_bytes" "$generated_bytes" \
        "$byte_equal" "$line_equal" "$diff_lines" \
        >> "$result/comparison/comparison.csv"
done
printf 'all_byte_equal=%s\n' "$all_equal" \
    > "$result/comparison/summary.txt"

cat "$result/comparison/comparison.csv"
cat "$result/comparison/summary.txt"
find "$result" -type f ! -name SHA256SUMS.txt -exec sha256sum {} + \
    > "$result/SHA256SUMS.txt"
status=SUCCESS
echo JLIR_REPRODUCE_THREE_SUCCESS
