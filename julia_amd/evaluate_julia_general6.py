#!/usr/bin/env python3
"""Evaluate six Julia-direct ASPEN models with the fixed MI300A calibration."""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import time
from pathlib import Path


KERNELS = ("axpy", "copy", "dot", "gemv", "syr", "trmv")
GENERATION_SIZES = {
    "axpy": 759250125,
    "copy": 2147483648,
    "dot": 2147483648,
    "gemv": 14336,
    "syr": 14336,
    "trmv": 14336,
}
NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"empty output table: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def resolve_model(root: Path, kernel: str) -> Path:
    candidates = (root / f"{kernel}_kernel.aspen", root / f"{kernel}.aspen")
    found = [path for path in candidates if path.is_file()]
    if len(found) != 1:
        raise ValueError(f"expected one model for {kernel}, found {found}")
    return found[0]


def parse_prediction(text: str) -> dict[str, float]:
    result = {}
    for key in ("flops", "loads", "stores", "runtime", "power_W", "energy_J"):
        values = re.findall(rf"(?m)^{re.escape(key)}\s+({NUMBER})\s*$", text)
        if not values:
            raise ValueError(f"prediction output is missing {key}")
        result[key] = float(values[-1])
    return result


def source_truth(kernel: str, n: int) -> tuple[int, int, int]:
    """Return source-derived FLOPs, load bytes, and store bytes."""
    triangular = n * (n + 1) // 2
    formulas = {
        "axpy": (2 * n, 16 * n, 8 * n),
        "copy": (0, 8 * n, 8 * n),
        "dot": (n, 16 * n, 8 * n),
        "gemv": (2 * n * n, 16 * n * n, 8 * n),
        "syr": (2 * triangular, 24 * triangular, 8 * triangular),
        "trmv": (2 * triangular, 16 * triangular, 8 * n),
    }
    return formulas[kernel]


def percentage_error(predicted: float, actual: float) -> float:
    if actual == 0:
        return 0.0 if predicted == 0 else float("inf")
    return abs(predicted / actual - 1.0) * 100.0


def run_prediction(
    *, uv: str, genaspen: Path, kernel: str, n: int, raw_root: Path
) -> tuple[dict[str, float], float]:
    command = [
        uv,
        "run",
        "--no-sync",
        "kernels/run_kernel_size_energy_julia.py",
        "--aspen",
        "--reuse",
        "-f",
        "-l",
        "-s",
        "-r",
        "-p",
        "--kernel",
        kernel,
        "-n",
        str(n),
        "-mach",
        "amd_mi300a",
    ]
    started = time.perf_counter()
    completed = subprocess.run(
        command,
        cwd=genaspen,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    elapsed = time.perf_counter() - started
    raw_root.mkdir(parents=True, exist_ok=True)
    stem = f"{kernel}_n{n}"
    (raw_root / f"{stem}.stdout.txt").write_text(completed.stdout, encoding="utf-8")
    (raw_root / f"{stem}.stderr.txt").write_text(completed.stderr, encoding="utf-8")
    if completed.returncode:
        raise RuntimeError(
            f"prediction failed for {kernel} n={n}, rc={completed.returncode}:\n"
            f"{completed.stderr}"
        )
    return parse_prediction(completed.stdout), elapsed


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--genaspen", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--measurements", type=Path, required=True)
    parser.add_argument("--machine", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--uv", required=True)
    parser.add_argument("--baseline-summary", type=Path)
    args = parser.parse_args()

    genaspen = args.genaspen.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    model_target = genaspen / "julia_aspen"
    model_target.mkdir(parents=True, exist_ok=True)
    for kernel in KERNELS:
        source = resolve_model(args.models, kernel)
        shutil.copy2(source, model_target / f"{kernel}_kernel.aspen")

    machine_target = genaspen / "aspen/models/machine/sockets/amd_mi300a.aspen"
    shutil.copy2(args.machine, machine_target)

    measurements = [
        row
        for row in read_csv(args.measurements)
        if row["phase"] == "target" and row["kernel"] in KERNELS
    ]
    if {row["kernel"] for row in measurements} != set(KERNELS):
        raise ValueError("target measurements do not cover all six kernels")

    predictions = []
    comparisons = []
    timings = []
    raw = output / "predictions/raw"
    for row in measurements:
        kernel, n = row["kernel"], int(row["n"])
        metrics, elapsed = run_prediction(
            uv=args.uv, genaspen=genaspen, kernel=kernel, n=n, raw_root=raw
        )
        predictions.append({"method": "julia", "kernel": kernel, "n": n, **metrics})
        item = {"method": "julia", "kernel": kernel, "n": n}
        for metric, actual_key, predicted_key in (
            ("runtime", "actual_runtime_ms", "runtime"),
            ("power", "actual_power_W", "power_W"),
            ("energy", "actual_energy_J", "energy_J"),
        ):
            actual = float(row[actual_key])
            predicted = metrics[predicted_key]
            item[f"actual_{metric}"] = actual
            item[f"predicted_{metric}"] = predicted
            item[f"{metric}_ape_percent"] = percentage_error(predicted, actual)
        comparisons.append(item)
        timings.append(
            {"stage": "target_prediction", "kernel": kernel, "n": n, "elapsed_seconds": elapsed}
        )

    static_rows = []
    for kernel in KERNELS:
        n = GENERATION_SIZES[kernel]
        metrics, elapsed = run_prediction(
            uv=args.uv,
            genaspen=genaspen,
            kernel=kernel,
            n=n,
            raw_root=output / "static_audit/raw",
        )
        expected_flops, expected_loads, expected_stores = source_truth(kernel, n)
        predicted_mop = metrics["loads"] + metrics["stores"]
        expected_mop = expected_loads + expected_stores
        flop_ape = percentage_error(metrics["flops"], expected_flops)
        mop_ape = percentage_error(predicted_mop, expected_mop)
        if flop_ape == 0 and mop_ape == 0:
            status = "EXACT"
        elif max(flop_ape, mop_ape) <= 0.001:
            status = "ROUNDING_ONLY"
        else:
            status = "MISMATCH"
        static_rows.append(
            {
                "method": "julia",
                "kernel": kernel,
                "n": n,
                "status": status,
                "predicted_flops": metrics["flops"],
                "expected_flops": expected_flops,
                "flop_ape_percent": flop_ape,
                "predicted_loads": metrics["loads"],
                "expected_loads": expected_loads,
                "predicted_stores": metrics["stores"],
                "expected_stores": expected_stores,
                "predicted_mop": predicted_mop,
                "expected_mop": expected_mop,
                "mop_ape_percent": mop_ape,
            }
        )
        timings.append(
            {"stage": "static_audit", "kernel": kernel, "n": n, "elapsed_seconds": elapsed}
        )

    summary = []
    for kernel in ("all", *KERNELS):
        selected = comparisons if kernel == "all" else [r for r in comparisons if r["kernel"] == kernel]
        summary.append(
            {
                "method": "julia",
                "kernel": kernel,
                "points": len(selected),
                "runtime_mape_percent": sum(r["runtime_ape_percent"] for r in selected) / len(selected),
                "power_mape_percent": sum(r["power_ape_percent"] for r in selected) / len(selected),
                "energy_mape_percent": sum(r["energy_ape_percent"] for r in selected) / len(selected),
            }
        )

    static_summary = [{
        "method": "julia",
        "kernels": len(static_rows),
        "exact": sum(row["status"] == "EXACT" for row in static_rows),
        "rounding_only": sum(row["status"] == "ROUNDING_ONLY" for row in static_rows),
        "mismatch": sum(row["status"] == "MISMATCH" for row in static_rows),
        "flop_mape_percent": sum(row["flop_ape_percent"] for row in static_rows) / len(static_rows),
        "mop_mape_percent": sum(row["mop_ape_percent"] for row in static_rows) / len(static_rows),
    }]
    write_csv(output / "predictions/predictions.csv", predictions)
    write_csv(output / "evaluation/per_size.csv", comparisons)
    write_csv(output / "evaluation/mape_summary.csv", summary)
    kernel_rows = [row for row in summary if row["kernel"] != "all"]
    balance = []
    for metric in ("runtime", "power", "energy"):
        worst = max(kernel_rows, key=lambda row: row[f"{metric}_mape_percent"])
        overall = next(row for row in summary if row["kernel"] == "all")
        balance.append({
            "metric": metric,
            "overall_mape_percent": overall[f"{metric}_mape_percent"],
            "max_kernel_mape_percent": worst[f"{metric}_mape_percent"],
            "worst_kernel": worst["kernel"],
        })
    write_csv(output / "evaluation/balance_summary.csv", balance)
    if args.baseline_summary:
        with args.baseline_summary.open(newline="", encoding="utf-8") as stream:
            baseline_rows = {
                row["kernel"]: row for row in csv.DictReader(stream)
            }
        comparison = []
        for current in summary:
            old = baseline_rows[current["kernel"]]
            item = {"kernel": current["kernel"], "points": current["points"]}
            for metric in ("runtime", "power", "energy"):
                before = float(old[f"{metric}_mape_percent"])
                after = float(current[f"{metric}_mape_percent"])
                item[f"baseline_{metric}_mape_percent"] = before
                item[f"calibrated_{metric}_mape_percent"] = after
                item[f"change_{metric}_mape_points"] = after - before
            comparison.append(item)
        write_csv(output / "evaluation/baseline_vs_calibrated.csv", comparison)
    write_csv(output / "static_audit/per_model.csv", static_rows)
    write_csv(output / "static_audit/summary.csv", static_summary)
    write_csv(output / "timings/prediction_commands.csv", timings)
    (output / "evaluation/summary.json").write_text(
        json.dumps({
            "performance": summary, "balance": balance, "static": static_summary,
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "status": "SUCCESS", "performance": summary,
        "balance": balance, "static": static_summary,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
