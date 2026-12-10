#!/bin/bash
set -euo pipefail

#PBSWRAP MODULE rocm/7.2.0

REPO_URL="https://github.com/ohara803/amd-genaspen.git"
JULIA_STAGE_NAME="julia_stage_20261209"
ARCHIVE_SHA256="151c95a654d9ad2b5d226c38a1fb700266b517015d833373af8493f5032b5270"
: "${AUDIT_FAMILY:?set AUDIT_FAMILY=xscg or fmo}"
case "$AUDIT_FAMILY" in xscg|fmo) ;; *) exit 2 ;; esac

cd "$PBSWRAP_WORK"
job_number="${PBS_JOBID%%.*}"
julia_stage="$PBSWRAP_DATA/$JULIA_STAGE_NAME"
julia_bin="$julia_stage/julia-1.12.7/bin/julia"
archive="$PBSWRAP_DATA/runs/jlir_20261211.tar.gz"
extract_root="$PBSWRAP_WORK/jlir_archive"
name="native_julia_to_jlir_audit_${AUDIT_FAMILY}_${job_number}"
result="$PBSWRAP_WORK/$name"
summary="$PBSWRAP_WORK/summary"
mkdir -p "$extract_root" "$result"/{comparison,generated,input_snapshot/{julia,gh1_jlir},logs,timings} "$summary"
exec > >(tee "$summary/run.log") 2>&1

status=FAILED
cleanup() {
    set +e
    printf '%s\n' "$status" > "$summary/JOB_STATUS.txt"
    cp "$summary/run.log" "$result/logs/job.log" 2>/dev/null
    tar -C "$PBSWRAP_WORK" -czf "$summary/${name}.tar.gz" "$name"
}
trap cleanup EXIT

for required in "$archive" "$julia_bin"; do
    [[ -e "$required" ]] || { echo "missing input: $required" >&2; exit 1; }
done
actual_archive_sha="$(sha256sum "$archive" | awk '{print $1}')"
[[ "$actual_archive_sha" == "$ARCHIVE_SHA256" ]] || {
    echo "JLIR tool archive hash mismatch: $actual_archive_sha" >&2
    exit 1
}
printf '%s  %s\n' "$actual_archive_sha" "$archive" \
    > "$result/input_snapshot/archive_sha256.txt"
tar -xzf "$archive" -C "$extract_root"
jlir_root="$extract_root/jlir"
for required in "$jlir_root/Project.toml" "$jlir_root/Manifest.toml" \
                "$jlir_root/bin/jlir_opt.jl"; do
    [[ -s "$required" ]] || { echo "missing JLIR tool file: $required" >&2; exit 1; }
done

git clone --depth 1 --branch main --single-branch "$REPO_URL" repo
repo_root="$PBSWRAP_WORK/repo"
git -C "$repo_root" rev-parse HEAD | tee "$result/input_snapshot/repo_commit.txt"
"$julia_bin" --version | tee "$result/input_snapshot/julia_version.txt"
cp "$jlir_root/Project.toml" "$jlir_root/Manifest.toml" "$result/input_snapshot/"

python3 - "$repo_root" "$AUDIT_FAMILY" "$result" <<'PY'
import hashlib, pathlib, shutil, sys
repo, family, result = pathlib.Path(sys.argv[1]), sys.argv[2], pathlib.Path(sys.argv[3])
reference = repo / "cross_impl_mi300a/gh1_reference"
if family == "xscg":
    cases = [
        ("xsbench", reference / "xscg/xsbench_kernel.jl", reference / "xscg/xsbench_kernel.jlir"),
        ("cg_stencil_ap", reference / "xscg/julia_kernel_only_cg/stencil_ap.jl", reference / "xscg/stencil_ap.jlir"),
        ("cg_dot_partial", reference / "xscg/julia_kernel_only_cg/dot_partial.jl", reference / "xscg/dot_partial.jlir"),
        ("cg_reduce_partial", reference / "xscg/julia_kernel_only_cg/reduce_partial.jl", reference / "xscg/reduce_partial.jlir"),
        ("cg_update_x_r_z", reference / "xscg/julia_kernel_only_cg/update_x_r_z.jl", reference / "xscg/update_x_r_z.jlir"),
        ("cg_update_p", reference / "xscg/julia_kernel_only_cg/update_p.jl", reference / "xscg/update_p.jlir"),
    ]
else:
    names = (
        "gpu_Gmat_clr", "gpu_twoint_direct_ssss_static_mixed", "gpu_Gmat_add",
        "gpu_ifc4c_ClearVfrg", "gpu_ifc4c_os_ssss_static_mixed", "gpu_ifc4c_PsumVfrg",
    )
    cases = [
        (name, reference / "fmo/julia_snapshot" / f"{name}.jl",
         reference / "fmo/jlir_raw" / f"{name}.jlir")
        for name in names
    ]
lines = ["key\tsource\treference\tsource_sha256\treference_sha256"]
for key, source, gh1 in cases:
    if not source.is_file() or not gh1.is_file():
        raise SystemExit(f"missing captured GH1 input: {key}: {source}, {gh1}")
    staged_source = result / "input_snapshot/julia" / f"{key}.jl"
    staged_reference = result / "input_snapshot/gh1_jlir" / f"{key}.jlir"
    shutil.copy2(source, staged_source); shutil.copy2(gh1, staged_reference)
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    lines.append("\t".join((key, str(staged_source), str(staged_reference),
                            digest(staged_source), digest(staged_reference))))
(result / "input_snapshot/cases.tsv").write_text("\n".join(lines) + "\n")
PY

export JULIA_DEPOT_PATH="$PBSWRAP_WORK/julia_depot"
export JULIA_PKG_PRECOMPILE_AUTO=0
mkdir -p "$JULIA_DEPOT_PATH"
tail -n +2 "$result/input_snapshot/cases.tsv" | while IFS=$'\t' read -r key source reference source_sha reference_sha; do
    generated="$result/generated/${key}.jlir"
    python3 "$repo_root/type0/run_logged_command.py" \
        --stage "jlir_convert_${key}" \
        --timing-jsonl "$result/timings/commands.jsonl" \
        --stdout "$result/logs/generate_${key}.stdout.txt" \
        --stderr "$result/logs/generate_${key}.stderr.txt" \
        --cwd "$PBSWRAP_WORK" -- \
        "$julia_bin" --compiled-modules=no --project="$jlir_root" \
        "$jlir_root/bin/jlir_opt.jl" --format jlir -o "$generated" "$source"
    [[ -s "$generated" ]] || { echo "empty JLIR output: $key" >&2; exit 1; }
done

printf 'key,source_sha256,gh1_sha256,sirius_sha256,gh1_bytes,sirius_bytes,byte_equal,whitespace_equal,diff_lines\n' \
    > "$result/comparison/comparison.csv"
all_equal=1
tail -n +2 "$result/input_snapshot/cases.tsv" | while IFS=$'\t' read -r key source reference source_sha reference_sha; do
    generated="$result/generated/${key}.jlir"
    diff_file="$result/comparison/${key}.diff"
    if cmp -s "$reference" "$generated"; then
        byte_equal=true
        : > "$diff_file"
    else
        byte_equal=false
        diff -u "$reference" "$generated" > "$diff_file" || true
    fi
    if diff -q -b -B "$reference" "$generated" >/dev/null; then
        whitespace_equal=true
    else
        whitespace_equal=false
    fi
    generated_sha="$(sha256sum "$generated" | awk '{print $1}')"
    reference_bytes="$(wc -c < "$reference" | tr -d ' ')"
    generated_bytes="$(wc -c < "$generated" | tr -d ' ')"
    diff_lines="$(wc -l < "$diff_file" | tr -d ' ')"
    printf '%s,%s,%s,%s,%s,%s,%s,%s,%s\n' \
        "$key" "$source_sha" "$reference_sha" "$generated_sha" \
        "$reference_bytes" "$generated_bytes" "$byte_equal" \
        "$whitespace_equal" "$diff_lines" \
        >> "$result/comparison/comparison.csv"
done
if grep -q ',false,' "$result/comparison/comparison.csv"; then all_equal=0; fi
printf 'all_byte_equal=%s\n' "$all_equal" > "$result/comparison/summary.txt"

cat "$result/comparison/comparison.csv"
cat "$result/comparison/summary.txt"
find "$result" -type f ! -name SHA256SUMS.txt -exec sha256sum {} + \
    > "$result/SHA256SUMS.txt"
status=SUCCESS
echo "NATIVE_JULIA_TO_JLIR_AUDIT_SUCCESS family=$AUDIT_FAMILY all_byte_equal=$all_equal"
