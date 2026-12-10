#!/usr/bin/env python3
"""Evaluate Julia-direct and JLIR+LLM models for a small kernel pilot."""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
from pathlib import Path


KERNELS = ("axpy", "gemv", "gemm")
METHODS = ("julia", "jlir_llm")
NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"


def read_measurements(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    selected = []
    for row in rows:
        if row["phase"] != "target" or row["kernel"] not in KERNELS:
            continue
        converted = dict(row)
        converted["n"] = int(row["n"])
        for name in ("actual_runtime_ms", "actual_power_W", "actual_energy_J"):
            converted[name] = float(row[name])
        selected.append(converted)
    expected = {"axpy": 4, "gemv": 3, "gemm": 3}
    actual = {name: sum(row["kernel"] == name for row in selected) for name in KERNELS}
    if actual != expected:
        raise ValueError(f"unexpected target coverage: {actual}")
    return selected


def parse_prediction(path: Path) -> dict[str, float]:
    text = path.read_text(encoding="utf-8", errors="replace")
    values = {}
    for name in ("flops", "loads", "stores", "runtime", "power_W", "energy_J"):
        found = re.findall(rf"(?m)^{re.escape(name)}\s+({NUMBER})\s*$", text)
        if not found:
            raise ValueError(f"missing {name}: {path}")
        values[name] = float(found[-1])
    return values


def static_truth(kernel: str, n: int) -> tuple[float, float, float]:
    if kernel == "axpy":
        return 2*n, 16*n, 8*n
    if kernel == "gemv":
        return 2*n*n, 16*n*n, 8*n
    if kernel == "gemm":
        return 2*n**3, 16*n**3, 8*n*n
    raise KeyError(kernel)


def ape(predicted: float, actual: float) -> float:
    if actual == 0:
        return 0.0 if predicted == 0 else float("inf")
    return abs(predicted/actual - 1.0)*100.0


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"empty output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def resolve_model(root: Path, kernel: str, method: str) -> Path:
    names = (
        (f"{kernel}_kernel.aspen", f"{kernel}.aspen")
        if method == "julia" else
        (f"{kernel}.aspen", f"{kernel}_kernel.aspen")
    )
    for name in names:
        path = root/name
        if path.is_file():
            return path
    raise FileNotFoundError(f"{method} model missing for {kernel}: {root}")


def canonical_model(path: Path) -> str:
    text = path.read_text(encoding="utf-8").strip()
    text, count = re.subn(
        r"(?m)^(\s*model\s+)[^\s{]+(\s*\{)", r"\1MODEL\2", text, count=1
    )
    if count != 1:
        raise ValueError(f"model declaration missing: {path}")
    return "\n".join(line.rstrip() for line in text.splitlines()) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--measurement", type=Path, required=True)
    parser.add_argument("--prediction-root", type=Path, required=True)
    parser.add_argument("--julia-models", type=Path, required=True)
    parser.add_argument("--jlir-models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    measurements = read_measurements(args.measurement)
    rows = []
    for method in METHODS:
        for actual in measurements:
            kernel, n = actual["kernel"], actual["n"]
            values = parse_prediction(
                args.prediction_root/method/f"{kernel}_n{n}.stdout.txt"
            )
            expected_flops, expected_loads, expected_stores = static_truth(kernel, n)
            rows.append({
                "method": method, "kernel": kernel, "n": n,
                "actual_runtime_ms": actual["actual_runtime_ms"],
                "predicted_runtime_ms": values["runtime"],
                "runtime_ape_percent": ape(values["runtime"], actual["actual_runtime_ms"]),
                "actual_power_W": actual["actual_power_W"],
                "predicted_power_W": values["power_W"],
                "power_ape_percent": ape(values["power_W"], actual["actual_power_W"]),
                "actual_energy_J": actual["actual_energy_J"],
                "predicted_energy_J": values["energy_J"],
                "energy_ape_percent": ape(values["energy_J"], actual["actual_energy_J"]),
                "predicted_flops": values["flops"], "expected_flops": expected_flops,
                "flop_ape_percent": ape(values["flops"], expected_flops),
                "predicted_loads": values["loads"], "expected_loads": expected_loads,
                "load_ape_percent": ape(values["loads"], expected_loads),
                "predicted_stores": values["stores"], "expected_stores": expected_stores,
                "store_ape_percent": ape(values["stores"], expected_stores),
            })
    write_csv(args.output/"per_size.csv", rows)

    summary = []
    for method in METHODS:
        method_rows = [row for row in rows if row["method"] == method]
        for group in ("all", *KERNELS):
            chosen = (
                method_rows if group == "all" else
                [row for row in method_rows if row["kernel"] == group]
            )
            summary.append({
                "method": method, "kernel": group, "points": len(chosen),
                "runtime_mape_percent": sum(row["runtime_ape_percent"] for row in chosen)/len(chosen),
                "power_mape_percent": sum(row["power_ape_percent"] for row in chosen)/len(chosen),
                "energy_mape_percent": sum(row["energy_ape_percent"] for row in chosen)/len(chosen),
                "flop_mape_percent": sum(row["flop_ape_percent"] for row in chosen)/len(chosen),
                "load_mape_percent": sum(row["load_ape_percent"] for row in chosen)/len(chosen),
                "store_mape_percent": sum(row["store_ape_percent"] for row in chosen)/len(chosen),
            })
    write_csv(args.output/"mape_summary.csv", summary)

    comparisons = []
    for kernel in KERNELS:
        direct = resolve_model(args.julia_models, kernel, "julia")
        lowered = resolve_model(args.jlir_models, kernel, "jlir_llm")
        direct_text = canonical_model(direct)
        lowered_text = canonical_model(lowered)
        comparisons.append({
            "kernel": kernel,
            "julia_model": str(direct), "jlir_llm_model": str(lowered),
            "semantic_text_equal_after_model_name": direct_text == lowered_text,
            "julia_canonical_sha256": hashlib.sha256(direct_text.encode()).hexdigest(),
            "jlir_llm_canonical_sha256": hashlib.sha256(lowered_text.encode()).hexdigest(),
        })
    write_csv(args.output/"model_comparison.csv", comparisons)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
