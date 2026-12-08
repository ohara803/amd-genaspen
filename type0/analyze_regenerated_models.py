#!/usr/bin/env python3
"""Compare regenerated softmax/gelu ASPEN models with source-derived counts."""

from __future__ import annotations

import argparse
import csv
import difflib
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


KERNELS = ("softmax", "gelu")
TARGET_SIZES = (
    270_000_000,
    1_000_000_000,
    4_000_000_000,
)
NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"

# Counts are per logical element.  loads/stores are bytes, matching Aspen.
SOURCE_PROFILES = {
    "softmax": {"flops": 3.0, "loads": 16.0, "stores": 8.0},
    "gelu": {"flops": 8.0, "loads": 8.0, "stores": 8.0},
}
GELU_WITH_TRANSCENDENTAL = 9.0


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise RuntimeError(f"refusing to write an empty CSV: {path}")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def parse_metric(stdout: str, name: str) -> Optional[float]:
    match = re.search(rf"(?m)^{re.escape(name)}\s+({NUMBER})\s*$", stdout)
    return float(match.group(1)) if match else None


def semantic_tokens(text: str) -> list[str]:
    """Tokenize an ASPEN model while ignoring formatting and param-n value."""
    text = re.sub(r"//.*$", "", text, flags=re.MULTILINE)
    text, count = re.subn(
        r"(?m)(\bparam\s+n\s*=\s*)[^\n}]+", r"\g<1>$SIZE", text, count=1
    )
    if count != 1:
        raise RuntimeError("model has no unique 'param n = ...' declaration")
    return re.findall(
        r"\$?[A-Za-z_][A-Za-z0-9_]*|(?:\d+(?:\.\d*)?|\.\d+)"
        r"(?:[eE][-+]?\d+)?|[{}()[\],=*+\-/]",
        text,
    )


def verify_source_assumptions(source_dir: Path) -> dict:
    checks = {
        "softmax": {
            "kernel": source_dir / "hip_kernels_only/softmax_kernel.hip",
            "benchmark": source_dir / "hip_kernels/softmax.hip",
            "required_kernel_fragments": (
                "double max_val = a[0];",
                "double ai = a[i];",
                "double sum = expf(ai - max_val);",
                "sum /= sum;",
                "b[i] = sum;",
            ),
            "required_benchmark_fragment": (
                "double flops_per_iteration(size_t n) const { return 3.0 * n; }"
            ),
            "derivation": {
                "flops_per_element": "subtract + expf-as-one + divide = 3",
                "load_bytes_per_element": "a[0] + a[i] = 2 * sizeof(double) = 16",
                "store_bytes_per_element": "b[i] = sizeof(double) = 8",
            },
        },
        "gelu": {
            "kernel": source_dir / "hip_kernels_only/gelu_kernel.hip",
            "benchmark": source_dir / "hip_kernels/gelu.hip",
            "required_kernel_fragments": (
                "const double x = a[i];",
                "const double arg = 0.7978845608 * (x + 0.044715 * x * x * x);",
                "b[i] = 0.5 * x * (1.0 + tanh(arg));",
            ),
            "required_benchmark_fragment": (
                "double flops_per_iteration(size_t n) const { return 8.0 * n; }"
            ),
            "derivation": {
                "flops_per_element_benchmark": "8 arithmetic operations; tanh excluded",
                "flops_per_element_tanh_as_one": "8 arithmetic + tanh-as-one = 9",
                "load_bytes_per_element": "a[i] = sizeof(double) = 8",
                "store_bytes_per_element": "b[i] = sizeof(double) = 8",
            },
        },
    }
    result = {}
    for kernel, spec in checks.items():
        kernel_text = spec["kernel"].read_text(encoding="utf-8")
        benchmark_text = spec["benchmark"].read_text(encoding="utf-8")
        missing = [
            fragment for fragment in spec["required_kernel_fragments"]
            if fragment not in kernel_text
        ]
        if spec["required_benchmark_fragment"] not in benchmark_text:
            missing.append(spec["required_benchmark_fragment"])
        if missing:
            raise RuntimeError(f"source assumptions changed for {kernel}: {missing}")
        result[kernel] = {
            "kernel_source": str(spec["kernel"]),
            "kernel_source_sha256": sha256(spec["kernel"]),
            "benchmark_source": str(spec["benchmark"]),
            "benchmark_source_sha256": sha256(spec["benchmark"]),
            "source_profile_per_element": SOURCE_PROFILES[kernel],
            "derivation": spec["derivation"],
        }
    return result


def collect_generation_metrics(debug_root: Path, output_dir: Path) -> dict:
    pattern = re.compile(r"(.+)_attempt(\d+)_metadata\.json$")
    rows = []
    for kernel in KERNELS:
        for path in sorted((debug_root / kernel).glob("*/*_metadata.json")):
            match = pattern.match(path.name)
            if not match:
                continue
            metadata = json.loads(path.read_text(encoding="utf-8"))
            if metadata.get("elapsed_seconds") is None:
                raise RuntimeError(f"instrumented elapsed time missing: {path}")
            rows.append({
                "kernel": kernel,
                "run_id": path.parent.name,
                "stage": match.group(1),
                "attempt": int(match.group(2)),
                "prompt_tokens": metadata.get("prompt_eval_count"),
                "completion_tokens": metadata.get("eval_count"),
                "elapsed_seconds": metadata["elapsed_seconds"],
                "done": metadata.get("done"),
                "done_reason": metadata.get("done_reason"),
                "metadata_path": str(path),
            })
    if not rows:
        raise RuntimeError(f"no generation metadata found under {debug_root}")
    for kernel in KERNELS:
        stages = {(row["stage"], row["attempt"]) for row in rows if row["kernel"] == kernel}
        if ("json_ir", 1) not in stages or ("aspen", 1) not in stages:
            raise RuntimeError(f"required generation stages missing for {kernel}: {stages}")
    write_csv(output_dir / "generation_stage_metrics.csv", rows)
    summary = {
        "records": len(rows),
        "prompt_tokens": sum(int(row["prompt_tokens"] or 0) for row in rows),
        "completion_tokens": sum(int(row["completion_tokens"] or 0) for row in rows),
        "elapsed_seconds": sum(float(row["elapsed_seconds"]) for row in rows),
        "by_kernel": {},
    }
    for kernel in KERNELS:
        selected = [row for row in rows if row["kernel"] == kernel]
        summary["by_kernel"][kernel] = {
            "attempt_records": len(selected),
            "prompt_tokens": sum(int(row["prompt_tokens"] or 0) for row in selected),
            "completion_tokens": sum(int(row["completion_tokens"] or 0) for row in selected),
            "elapsed_seconds": sum(float(row["elapsed_seconds"]) for row in selected),
        }
    write_json(output_dir / "generation_token_time_summary.json", summary)
    return summary


def compare_models(debug_root: Path, reference_dir: Path, output_dir: Path) -> tuple[dict, list[dict]]:
    model_paths = {}
    rows = []
    model_dir = output_dir / "models"
    diff_dir = output_dir / "model_diffs"
    model_dir.mkdir(parents=True, exist_ok=True)
    diff_dir.mkdir(parents=True, exist_ok=True)
    for kernel in KERNELS:
        candidates = sorted((debug_root / kernel).glob("*/application_model.aspen"))
        if len(candidates) != 1:
            raise RuntimeError(f"expected one regenerated {kernel} model, found {len(candidates)}")
        generated_source = candidates[0]
        reference_source = reference_dir / f"{kernel}.aspen"
        generated = model_dir / f"{kernel}.regenerated.aspen"
        reference = model_dir / f"{kernel}.reference.aspen"
        shutil.copy2(generated_source, generated)
        shutil.copy2(reference_source, reference)
        generated_text = generated.read_text(encoding="utf-8")
        reference_text = reference.read_text(encoding="utf-8")
        generated_tokens = semantic_tokens(generated_text)
        reference_tokens = semantic_tokens(reference_text)
        diff = "".join(difflib.unified_diff(
            reference_text.splitlines(keepends=True),
            generated_text.splitlines(keepends=True),
            fromfile=f"{kernel}.reference.aspen",
            tofile=f"{kernel}.regenerated.aspen",
        ))
        (diff_dir / f"{kernel}.diff").write_text(diff, encoding="utf-8")
        rows.append({
            "kernel": kernel,
            "reference_sha256": sha256(reference),
            "regenerated_sha256": sha256(generated),
            "exact_bytes_same": sha256(reference) == sha256(generated),
            "semantic_tokens_same_ignoring_n_and_formatting": generated_tokens == reference_tokens,
            "reference_param_n": re.search(r"(?m)^\s*param\s+n\s*=\s*(.+)$", reference_text).group(1),
            "regenerated_param_n": re.search(r"(?m)^\s*param\s+n\s*=\s*(.+)$", generated_text).group(1),
            "diff_path": str(diff_dir / f"{kernel}.diff"),
        })
        model_paths[kernel] = generated
    write_csv(output_dir / "model_comparison.csv", rows)
    return model_paths, rows


def run_static_predictions(
    genaspen_root: Path,
    model_paths: dict,
    output_dir: Path,
    uv: str,
) -> tuple[list[dict], list[dict], list[dict]]:
    raw_out = output_dir / "raw_stdout"
    raw_err = output_dir / "raw_stderr"
    raw_out.mkdir(parents=True, exist_ok=True)
    raw_err.mkdir(parents=True, exist_ok=True)
    rows = []
    commands = []
    originals = {}
    try:
        for kernel in KERNELS:
            app_path = genaspen_root / "kernels" / kernel / "app.aspen"
            originals[kernel] = app_path.read_text(encoding="utf-8")
            app_path.write_text(model_paths[kernel].read_text(encoding="utf-8"), encoding="utf-8")
            regenerated = app_path.read_text(encoding="utf-8")
            for n in TARGET_SIZES:
                app_path.write_text(regenerated, encoding="utf-8")
                command = [
                    uv, "run", "--no-sync", "kernels/run_kernel_size_energy.py",
                    "--aspen", "--reuse", "-f", "-l", "-s",
                    "--kernel", kernel, "-n", str(n), "-mach", "amd_mi300a",
                ]
                started = utc_now()
                clock = time.perf_counter()
                completed = subprocess.run(
                    command,
                    cwd=genaspen_root,
                    capture_output=True,
                    text=True,
                    timeout=120,
                    check=False,
                )
                elapsed = time.perf_counter() - clock
                stem = f"{kernel}_n_{n}"
                stdout_path = raw_out / f"{stem}.txt"
                stderr_path = raw_err / f"{stem}.txt"
                stdout_path.write_text(completed.stdout, encoding="utf-8")
                stderr_path.write_text(completed.stderr, encoding="utf-8")
                commands.append({
                    "kernel": kernel,
                    "n": n,
                    "started_at_utc": started,
                    "ended_at_utc": utc_now(),
                    "elapsed_seconds": elapsed,
                    "returncode": completed.returncode,
                    "command": command,
                    "stdout": str(stdout_path),
                    "stderr": str(stderr_path),
                })
                if completed.returncode != 0:
                    raise RuntimeError(
                        f"prediction failed for {kernel} n={n}: {completed.stderr}"
                    )
                actual = {name: parse_metric(completed.stdout, name) for name in ("flops", "loads", "stores")}
                if any(value is None or not math.isfinite(value) for value in actual.values()):
                    raise RuntimeError(f"invalid prediction for {kernel} n={n}: {actual}")
                profile = SOURCE_PROFILES[kernel]
                for metric in ("flops", "loads", "stores"):
                    expected = profile[metric] * n
                    signed = 100.0 * (actual[metric] / expected - 1.0)
                    rows.append({
                        "kernel": kernel,
                        "n": n,
                        "metric": metric,
                        "predicted": actual[metric],
                        "source_static_expected": expected,
                        "signed_error_percent": signed,
                        "absolute_percentage_error": abs(signed),
                        "source_convention": "benchmark flops_per_iteration; memory bytes from kernel source",
                    })
    finally:
        for kernel, original in originals.items():
            (genaspen_root / "kernels" / kernel / "app.aspen").write_text(
                original, encoding="utf-8"
            )

    summary_rows = []
    for kernel in KERNELS:
        for metric in ("flops", "loads", "stores"):
            selected = [row for row in rows if row["kernel"] == kernel and row["metric"] == metric]
            summary_rows.append({
                "kernel": kernel,
                "metric": metric,
                "points": len(selected),
                "mape_percent": sum(row["absolute_percentage_error"] for row in selected) / len(selected),
                "mean_signed_error_percent": sum(row["signed_error_percent"] for row in selected) / len(selected),
                "max_ape_percent": max(row["absolute_percentage_error"] for row in selected),
            })
    alternative = []
    for n in TARGET_SIZES:
        predicted = next(
            row["predicted"] for row in rows
            if row["kernel"] == "gelu" and row["n"] == n and row["metric"] == "flops"
        )
        expected = GELU_WITH_TRANSCENDENTAL * n
        signed = 100.0 * (predicted / expected - 1.0)
        alternative.append({
            "kernel": "gelu",
            "n": n,
            "metric": "flops",
            "predicted": predicted,
            "source_static_expected": expected,
            "signed_error_percent": signed,
            "absolute_percentage_error": abs(signed),
            "source_convention": "tanh counted as one operation",
        })
    with (output_dir / "prediction_commands.jsonl").open("w", encoding="utf-8") as stream:
        for command in commands:
            stream.write(json.dumps(command) + "\n")
    write_csv(output_dir / "static_feature_errors.csv", rows)
    write_csv(output_dir / "static_feature_summary.csv", summary_rows)
    write_csv(output_dir / "gelu_tanh_as_one_errors.csv", alternative)
    return rows, summary_rows, alternative


def write_execution_log(
    root: Path,
    repo_commit: str,
    comparisons: list[dict],
    summary: list[dict],
    alternative: list[dict],
    generation: dict,
) -> None:
    job_id = os.environ.get("PBS_JOBID", "unknown")
    lines = [
        "# Softmax/GELU model regeneration execution log",
        "",
        f"- PBS job: `{job_id}`",
        f"- Repository commit: `{repo_commit}`",
        f"- Generated at (UTC): `{utc_now()}`",
        f"- Validation sizes: `{', '.join(str(n) for n in TARGET_SIZES)}`",
        "- Prediction path: `uv run --no-sync kernels/run_kernel_size_energy.py --aspen --reuse -f -l -s`",
        "",
        "## Model reproducibility",
        "",
        "| kernel | exact bytes | semantic tokens (ignore n/format) |",
        "|---|---:|---:|",
    ]
    for row in comparisons:
        lines.append(
            f"| {row['kernel']} | {row['exact_bytes_same']} | "
            f"{row['semantic_tokens_same_ignoring_n_and_formatting']} |"
        )
    lines.extend([
        "",
        "## Static feature error against source-derived counts",
        "",
        "| kernel | metric | MAPE (%) | mean signed error (%) |",
        "|---|---|---:|---:|",
    ])
    for row in summary:
        lines.append(
            f"| {row['kernel']} | {row['metric']} | {row['mape_percent']:.9f} | "
            f"{row['mean_signed_error_percent']:.9f} |"
        )
    alt_mape = sum(row["absolute_percentage_error"] for row in alternative) / len(alternative)
    alt_signed = sum(row["signed_error_percent"] for row in alternative) / len(alternative)
    lines.extend([
        "",
        f"GELU FLOP alternative (count tanh as one): MAPE `{alt_mape:.9f}%`, "
        f"mean signed error `{alt_signed:.9f}%`.",
        "",
        "## Generation cost",
        "",
        f"- Prompt tokens: `{generation['prompt_tokens']}`",
        f"- Completion tokens: `{generation['completion_tokens']}`",
        f"- Sum of instrumented LLM stage time: `{generation['elapsed_seconds']:.6f} s`",
        "",
        "Loads/stores are byte counts. GELU's benchmark helper explicitly defines "
        "8 FLOPs per element, excluding `tanh`; the 9-FLOP convention is retained as a separate comparison.",
        "",
    ])
    (root / "EXECUTION_LOG.md").write_text("\n".join(lines), encoding="utf-8")


def write_manifest(root: Path) -> None:
    entries = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != "sha256_manifest.json":
            entries.append({"path": str(path.relative_to(root)), "sha256": sha256(path)})
    write_json(root / "sha256_manifest.json", entries)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--genaspen-root", required=True, type=Path)
    parser.add_argument("--debug-root", required=True, type=Path)
    parser.add_argument("--reference-dir", required=True, type=Path)
    parser.add_argument("--source-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--repo-commit", required=True)
    parser.add_argument("--uv", default="uv")
    args = parser.parse_args()

    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    source_analysis = verify_source_assumptions(args.source_dir.resolve())
    write_json(root / "source_static_analysis.json", source_analysis)
    generation = collect_generation_metrics(args.debug_root.resolve(), root / "generation_metrics")
    model_paths, comparisons = compare_models(
        args.debug_root.resolve(), args.reference_dir.resolve(), root
    )
    _, summary, alternative = run_static_predictions(
        args.genaspen_root.resolve(), model_paths, root / "static_predictions", args.uv
    )
    write_execution_log(root, args.repo_commit, comparisons, summary, alternative, generation)
    write_manifest(root)
    print("MODEL_REGENERATION_ANALYSIS_SUCCESS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
