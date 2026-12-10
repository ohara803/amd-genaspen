#!/usr/bin/env python3
"""Run fixed-machine JLIR predictions and report full-kernel MAPE tables."""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import time
from pathlib import Path


ORDINARY = (
    "axpy", "copy", "dot", "gemv", "syr", "trmv",
    "gemm", "symm", "trmm", "softmax", "gelu", "relu",
    "stencil_1d", "stencil_2d", "stencil_3d", "laplace",
    "spmv", "spmm",
)
LULESH = (
    "fill_sig", "integrateStress", "acc_final_force", "hgc", "fb",
    "collect_final_force", "accelerationForNode",
    "applyAccelerationBoundaryConditionsForNodes", "calcVelocityForNodes",
    "calcPositionForNodes", "calcKinematicsForElems", "calcStrainRates",
    "calcMonotonicQGradientsForElems",
)
EXPECTED_POINTS = {name: 3 for name in ORDINARY}
EXPECTED_POINTS.update({
    "axpy": 4, "copy": 7, "dot": 7, "softmax": 7, "gelu": 7,
    "relu": 7, "stencil_1d": 5, "stencil_3d": 4,
})
EXPECTED_POINTS.update({f"lulesh_{name}": 3 for name in LULESH})
NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"empty output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_targets(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        source = list(csv.DictReader(stream))
    rows = []
    for row in source:
        if row["phase"] != "target":
            continue
        converted = dict(row)
        converted["n"] = int(row["n"])
        for key in ("actual_runtime_ms", "actual_power_W", "actual_energy_J"):
            converted[key] = float(row[key])
        rows.append(converted)
    counts = {
        kernel: sum(row["kernel"] == kernel for row in rows)
        for kernel in EXPECTED_POINTS
    }
    if counts != EXPECTED_POINTS:
        raise ValueError(f"target grid mismatch: {counts}")
    if len(rows) != 117:
        raise ValueError(f"expected 117 target rows, found {len(rows)}")
    return rows


def parse_prediction(text: str) -> dict[str, float]:
    result = {}
    for key in ("flops", "loads", "stores", "runtime", "power_W", "energy_J"):
        values = re.findall(rf"(?m)^{re.escape(key)}\s+({NUMBER})\s*$", text)
        if not values:
            raise ValueError(f"missing {key} in prediction output")
        result[key] = float(values[-1])
    return result


def ape(predicted: float, expected: float) -> float:
    if expected == 0:
        return 0.0 if predicted == 0 else float("inf")
    return abs(predicted / expected - 1.0) * 100.0


def static_truth(kernel: str, n: int) -> tuple[int, int, int]:
    tri = n * (n + 1) // 2
    if kernel == "axpy": return 2*n, 16*n, 8*n
    if kernel == "copy": return 0, 8*n, 8*n
    if kernel == "dot": return n, 16*n, 8*n
    if kernel == "gemv": return 2*n*n, 16*n*n, 8*n
    if kernel == "syr": return 2*tri, 24*tri, 8*tri
    if kernel == "trmv": return 2*tri, 16*tri, 8*n
    if kernel in {"gemm", "symm"}: return 2*n**3, 16*n**3, 8*n*n
    if kernel == "trmm": return 2*n*tri, 16*n*tri, 8*n*n
    if kernel == "softmax": return 3*n, 8*n, 8*n
    if kernel == "gelu": return 9*n, 8*n, 8*n
    if kernel == "relu": return 0, 8*n, 8*n
    if kernel == "stencil_1d": return 5*(n-2), 24*(n-2), 8*(n-2)
    if kernel == "stencil_2d": return 12*(n-2)**2, 72*(n-2)**2, 8*(n-2)**2
    if kernel == "stencil_3d": return 10*(n-2)**3, 56*(n-2)**3, 8*(n-2)**3
    if kernel == "laplace": return 9*(n-2)**2, 40*(n-2)**2, 8*(n-2)**2
    if kernel in {"spmv", "spmm"}:
        q = n * (1024 if kernel == "spmm" else 1)
        return 2*q, 32*q, 8*q

    component = kernel.removeprefix("lulesh_")
    ne, nn, face = n**3, (n+1)**3, (n+1)**2
    values = {
        "fill_sig": (2*ne, 16*ne, 24*ne),
        "integrateStress": (401*ne, 416*ne, 200*ne),
        "acc_final_force": (24*ne, 224*ne + 8*nn, 24*nn),
        "hgc": (593*ne, 240*ne, 392*ne),
        "fb": (798*ne, 632*ne, 192*ne),
        "collect_final_force": (24*ne + 3*nn, 224*ne + 32*nn, 24*nn),
        "accelerationForNode": (4*nn, 32*nn, 24*nn),
        "applyAccelerationBoundaryConditionsForNodes": (0, 12*face, 24*face),
        "calcVelocityForNodes": (9*nn, 48*nn, 24*nn),
        "calcPositionForNodes": (6*nn, 48*nn, 24*nn),
        "calcKinematicsForElems": (542*ne, 432*ne, 48*ne),
        "calcStrainRates": (6*ne, 48*ne, 32*ne),
        "calcMonotonicQGradientsForElems": (216*ne, 432*ne, 48*ne),
    }
    return values[component]


def summarize(name: str, rows: list[dict]) -> dict:
    return {
        "kernel": name,
        "points": len(rows),
        "runtime_mape_percent": sum(row["runtime_ape_percent"] for row in rows)/len(rows),
        "power_mape_percent": sum(row["power_ape_percent"] for row in rows)/len(rows),
        "energy_mape_percent": sum(row["energy_ape_percent"] for row in rows)/len(rows),
        "flop_mape_percent": sum(row["flop_ape_percent"] for row in rows)/len(rows),
        "load_mape_percent": sum(row["load_ape_percent"] for row in rows)/len(rows),
        "store_mape_percent": sum(row["store_ape_percent"] for row in rows)/len(rows),
        "prediction_elapsed_seconds": sum(row["prediction_elapsed_seconds"] for row in rows),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--genaspen", type=Path, required=True)
    parser.add_argument("--uv", type=Path, required=True)
    parser.add_argument("--measurement", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    targets = read_targets(args.measurement)
    raw = args.output / "predictions/raw"
    raw.mkdir(parents=True, exist_ok=True)
    rows = []
    timings = []
    for actual in targets:
        kernel, n = actual["kernel"], actual["n"]
        command = [
            str(args.uv), "run", "--no-sync",
            "kernels/run_kernel_size_energy_jlir.py", "--aspen", "--reuse",
            "-f", "-l", "-s", "-r", "-p", "--kernel", kernel,
            "-n", str(n), "-mach", "amd_mi300a",
        ]
        started = time.perf_counter()
        completed = subprocess.run(
            command, cwd=args.genaspen, capture_output=True, text=True,
            timeout=180, check=False,
        )
        elapsed = time.perf_counter() - started
        stem = f"jlir_llm_{kernel}_n{n}"
        (raw / f"{stem}.stdout.txt").write_text(completed.stdout, encoding="utf-8")
        (raw / f"{stem}.stderr.txt").write_text(completed.stderr, encoding="utf-8")
        if completed.returncode:
            raise RuntimeError(
                f"prediction failed for {kernel} n={n}:\n{completed.stderr}"
            )
        predicted = parse_prediction(completed.stdout)
        expected_flops, expected_loads, expected_stores = static_truth(kernel, n)
        row = {
            "kernel": kernel, "n": n,
            "actual_runtime_ms": actual["actual_runtime_ms"],
            "predicted_runtime_ms": predicted["runtime"],
            "runtime_ape_percent": ape(predicted["runtime"], actual["actual_runtime_ms"]),
            "actual_power_W": actual["actual_power_W"],
            "predicted_power_W": predicted["power_W"],
            "power_ape_percent": ape(predicted["power_W"], actual["actual_power_W"]),
            "actual_energy_J": actual["actual_energy_J"],
            "predicted_energy_J": predicted["energy_J"],
            "energy_ape_percent": ape(predicted["energy_J"], actual["actual_energy_J"]),
            "predicted_flops": predicted["flops"], "expected_flops": expected_flops,
            "flop_ape_percent": ape(predicted["flops"], expected_flops),
            "predicted_loads": predicted["loads"], "expected_loads": expected_loads,
            "load_ape_percent": ape(predicted["loads"], expected_loads),
            "predicted_stores": predicted["stores"], "expected_stores": expected_stores,
            "store_ape_percent": ape(predicted["stores"], expected_stores),
            "prediction_elapsed_seconds": elapsed,
        }
        rows.append(row)
        timings.append({
            "kernel": kernel, "n": n, "elapsed_seconds": elapsed,
            "returncode": completed.returncode,
            "command": json.dumps(command),
        })

    write_csv(args.output / "evaluation/per_size.csv", rows)
    write_csv(args.output / "timings/prediction_commands.csv", timings)
    lulesh_rows = [row for row in rows if row["kernel"].startswith("lulesh_")]
    main_rows = [summarize("all", rows)]
    main_rows.extend(summarize(kernel, [r for r in rows if r["kernel"] == kernel])
                     for kernel in ORDINARY)
    main_rows.append(summarize("lulesh", lulesh_rows))
    write_csv(args.output / "evaluation/mape_summary_main.csv", main_rows)
    component_rows = [
        summarize(component, [
            row for row in lulesh_rows
            if row["kernel"] == f"lulesh_{component}"
        ])
        for component in LULESH
    ]
    write_csv(
        args.output / "evaluation/mape_summary_lulesh_components.csv",
        component_rows,
    )
    time_rows = []
    for summary in main_rows[1:]:
        time_rows.append({
            "kernel": summary["kernel"], "points": summary["points"],
            "prediction_elapsed_seconds": summary["prediction_elapsed_seconds"],
            "mean_prediction_elapsed_seconds": (
                summary["prediction_elapsed_seconds"] / summary["points"]
            ),
        })
    write_csv(args.output / "timings/prediction_time_by_kernel.csv", time_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
