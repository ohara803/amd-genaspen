#!/usr/bin/env python3
"""Create focused before/after tables for the MI300A instruction-v2 campaign."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


TARGETS = (
    "gelu",
    "spmv",
    "spmm",
    "lulesh_fill_sig",
    "lulesh_integrateStress",
    "lulesh_hgc",
    "lulesh_applyAccelerationBoundaryConditionsForNodes",
    "lulesh_calcVelocityForNodes",
    "lulesh_calcPositionForNodes",
    "lulesh_calcKinematicsForElems",
    "lulesh_fb",
    "lulesh_calcMonotonicQGradientsForElems",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"empty table: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def f(row: dict[str, str], key: str) -> float:
    return float(row[key])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()

    baseline_mape = read_csv(args.baseline / "evaluation/mape_summary.csv")
    new_mape = read_csv(args.result / "evaluation/mape_summary.csv")
    old_by_key = {(r["method"], r["kernel"]): r for r in baseline_mape}
    new_by_key = {(r["method"], r["kernel"]): r for r in new_mape}

    metric_keys = (
        "runtime_mape_percent",
        "power_mape_percent",
        "energy_mape_percent",
    )
    runtime_rows = []
    for method in ("julia", "jlir_llm"):
        for kernel in TARGETS:
            old = old_by_key[(method, kernel)]
            new = new_by_key[(method, kernel)]
            row = {
                "method": method,
                "kernel": kernel,
                "points": new["points"],
            }
            for key in metric_keys:
                short = key.removesuffix("_mape_percent")
                old_value = f(old, key)
                new_value = f(new, key)
                row[f"baseline_{short}_mape_percent"] = old_value
                row[f"v2_{short}_mape_percent"] = new_value
                row[f"delta_{short}_mape_points"] = new_value - old_value
            runtime_rows.append(row)
    write_csv(args.result / "evaluation/target_mape_comparison.csv", runtime_rows)

    per_size = read_csv(args.result / "evaluation/per_size.csv")
    target_set = set(TARGETS)
    runtime_summary = []
    for method in ("julia", "jlir_llm"):
        selected = [
            row for row in per_size
            if row["method"] == method and row["kernel"] in target_set
        ]
        item = {
            "method": method,
            "kernels": len({row["kernel"] for row in selected}),
            "points": len(selected),
        }
        for metric in ("runtime", "power", "energy"):
            item[f"{metric}_mape_percent"] = sum(
                f(row, f"{metric}_ape_percent") for row in selected
            ) / len(selected)
        runtime_summary.append(item)
    write_csv(args.result / "evaluation/target_mape_summary.csv", runtime_summary)

    baseline_static = read_csv(args.baseline / "static_audit/per_model.csv")
    new_static = read_csv(args.result / "static_audit/per_model.csv")
    old_static = {(r["method"], r["kernel"]): r for r in baseline_static}
    new_static_by_key = {(r["method"], r["kernel"]): r for r in new_static}
    static_rows = []
    for method in ("julia", "jlir_llm"):
        for kernel in TARGETS:
            old = old_static[(method, kernel)]
            new = new_static_by_key[(method, kernel)]
            static_rows.append({
                "method": method,
                "kernel": kernel,
                "baseline_flop_ape_percent": f(old, "flop_ape_percent"),
                "v2_flop_ape_percent": f(new, "flop_ape_percent"),
                "baseline_mop_ape_percent": f(old, "mop_ape_percent"),
                "v2_mop_ape_percent": f(new, "mop_ape_percent"),
                "v2_status": new["status"],
            })
    write_csv(args.result / "static_audit/target_static_comparison.csv", static_rows)

    static_summary = []
    for method in ("julia", "jlir_llm"):
        selected = [
            row for row in new_static
            if row["method"] == method and row["kernel"] in target_set
        ]
        static_summary.append({
            "method": method,
            "kernels": len(selected),
            "exact": sum(row["status"] == "EXACT" for row in selected),
            "flop_mape_percent": sum(f(row, "flop_ape_percent") for row in selected)
            / len(selected),
            "mop_mape_percent": sum(f(row, "mop_ape_percent") for row in selected)
            / len(selected),
        })
    write_csv(args.result / "static_audit/target_static_summary.csv", static_summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
