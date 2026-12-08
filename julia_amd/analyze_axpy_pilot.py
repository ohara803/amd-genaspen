#!/usr/bin/env python3
"""Calibrate the axpy pilot and evaluate Julia/JLIR native predictions."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def calibrate(measurements: Path, base_machine: Path, output: Path) -> None:
    rows = read_csv(measurements)
    train = [r for r in rows if r["phase"] == "train"]
    if len(train) < 3:
        raise ValueError("at least three training rows are required")
    # Type0 runtime is bytes/bw.  Weighted least squares in ratio space gives
    # every size equal influence, matching the earlier MI300A calibration.
    ratios = []
    for row in train:
        n = int(row["n"])
        runtime_ms = float(row["actual_runtime_ms"])
        ratios.append(runtime_ms / ((24.0 * n) / 1.0e9))
    inverse_bw_ms_per_gb = sum(ratios) / len(ratios)
    bandwidth_gbps = 1000.0 / inverse_bw_ms_per_gb

    powers = [float(r["actual_power_W"]) for r in train]
    power_intercept = sum(powers) / len(powers)
    model = {
        "runtime": {
            "equation": "runtime_ms=(loads_bytes+stores_bytes)/bw_B_per_s*1000",
            "bandwidth_GB_per_s": bandwidth_gbps,
            "training_points": len(train),
        },
        "power": {
            "equation": "power_W=power_intercept_0",
            "power_intercept_0": power_intercept,
            "power_warp_0": 0.0,
            "power_flop_0": 0.0,
            "power_load_0": 0.0,
            "power_store_0": 0.0,
            "identifiability": (
                "axpy-only pilot cannot identify four rate coefficients; "
                "the multi-kernel campaign must refit them"
            ),
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "calibration.json").write_text(
        json.dumps(model, indent=2) + "\n", encoding="utf-8"
    )
    text = base_machine.read_text(encoding="utf-8")
    text, count = re.subn(
        r"(?m)^param bw\s*=.*$",
        f"param bw = {bandwidth_gbps:.17g} * giga",
        text,
        count=1,
    )
    if count != 1:
        raise RuntimeError("unique param bw not found")
    block = "\n".join([
        "// Sirius MI300A Julia axpy pilot calibration",
        "param power_warp_size = 64",
        f"param power_intercept_0 = {power_intercept:.17g}",
        "param power_warp_0 = 0",
        "param power_flop_0 = 0",
        "param power_load_0 = 0",
        "param power_store_0 = 0",
        "",
    ])
    anchor = "socket amd_mi300a {"
    if text.count(anchor) != 1:
        raise RuntimeError("unique MI300A socket anchor not found")
    (output / "amd_mi300a_julia_axpy.aspen").write_text(
        text.replace(anchor, block + anchor, 1), encoding="utf-8"
    )


NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"


def parse_prediction(path: Path) -> dict[str, float]:
    text = path.read_text(encoding="utf-8")
    values = {}
    for name in ("flops", "loads", "stores", "runtime", "power_W", "energy_J"):
        matches = re.findall(rf"(?m)^{re.escape(name)}\s+({NUMBER})\s*$", text)
        if not matches:
            raise ValueError(f"missing {name} in {path}")
        values[name] = float(matches[-1])
    return values


def evaluate(measurements: Path, prediction_root: Path, output: Path) -> None:
    truth = {
        int(r["n"]): r for r in read_csv(measurements) if r["phase"] == "target"
    }
    details = []
    for method in ("julia", "jlir_llm"):
        for n, actual in sorted(truth.items()):
            pred = parse_prediction(prediction_root / method / f"axpy_n_{n}.txt")
            expected = (2.0 * n, 16.0 * n, 8.0 * n)
            for name, wanted in zip(("flops", "loads", "stores"), expected):
                if not math.isclose(pred[name], wanted, rel_tol=5e-6, abs_tol=1.0):
                    raise ValueError(f"{method} {n}: {name}={pred[name]} expected={wanted}")
            actual_runtime = float(actual["actual_runtime_ms"])
            actual_power = float(actual["actual_power_W"])
            actual_energy = actual_runtime / 1000.0 * actual_power
            details.append({
                "method": method,
                "kernel": "axpy",
                "n": n,
                "actual_runtime_ms": actual_runtime,
                "predicted_runtime_ms": pred["runtime"],
                "runtime_ape_percent": abs(pred["runtime"] / actual_runtime - 1) * 100,
                "actual_power_W": actual_power,
                "predicted_power_W": pred["power_W"],
                "power_ape_percent": abs(pred["power_W"] / actual_power - 1) * 100,
                "actual_energy_J": actual_energy,
                "predicted_energy_J": pred["energy_J"],
                "energy_ape_percent": abs(pred["energy_J"] / actual_energy - 1) * 100,
            })
    write_csv(output / "per_size.csv", details)
    summary = []
    for method in ("julia", "jlir_llm"):
        selected = [r for r in details if r["method"] == method]
        summary.append({
            "method": method,
            "kernel": "axpy",
            "points": len(selected),
            "runtime_mape_percent": sum(r["runtime_ape_percent"] for r in selected) / len(selected),
            "power_mape_percent": sum(r["power_ape_percent"] for r in selected) / len(selected),
            "energy_mape_percent": sum(r["energy_ape_percent"] for r in selected) / len(selected),
        })
    write_csv(output / "mape_summary.csv", summary)


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("calibrate")
    fit.add_argument("--measurements", type=Path, required=True)
    fit.add_argument("--base-machine", type=Path, required=True)
    fit.add_argument("--output", type=Path, required=True)
    ev = sub.add_parser("evaluate")
    ev.add_argument("--measurements", type=Path, required=True)
    ev.add_argument("--prediction-root", type=Path, required=True)
    ev.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "calibrate":
        calibrate(args.measurements, args.base_machine, args.output)
    else:
        evaluate(args.measurements, args.prediction_root, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
