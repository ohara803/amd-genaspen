#!/usr/bin/env python3
"""Evaluate the corrected XSBench app with the frozen legacy common model.

The Aspen application model is immutable apart from instantiating ``param n``.
Runtime and common power coefficients come verbatim from the pre-Type-6
``hip:xscg`` calibration.  The saved XSBench dedicated-four power model is
reported as an ablation using the same frozen runtime prediction.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from calibrate_compare import extract, predict, read_csv, reference_features, write_csv
from dedicated4_compare import predict_dedicated4


TARGET_SIZES = {33_554_432, 134_217_728, 402_653_184}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mape(rows: list[dict], actual: str, predicted: str) -> float:
    return sum(
        abs(float(row[predicted]) / float(row[actual]) - 1.0) * 100.0
        for row in rows
    ) / len(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--app", required=True, type=Path)
    parser.add_argument("--measurements", required=True, type=Path)
    parser.add_argument("--calibration", required=True, type=Path)
    parser.add_argument("--genaspen", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    app_hash = sha256(args.app)
    measurements = [
        row for row in read_csv(args.measurements)
        if row["implementation"] == "hip"
        and row["family"] == "xscg"
        and row["kernel"] == "XSBENCH_lookup"
        and row["phase"] == "target"
    ]
    if {int(row["n"]) for row in measurements} != TARGET_SIZES:
        raise ValueError("XSBench target measurement coverage mismatch")

    calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
    common = calibration["existing"]["hip:xscg"]
    dedicated4 = calibration["dedicated4"]["hip:xsbench"]
    tools = args.genaspen / "aspen/tools/prediction"

    rows: list[dict] = []
    static_rows: list[dict] = []
    for source in sorted(measurements, key=lambda row: int(row["n"])):
        n = int(source["n"])
        instantiated = args.output / "instantiated_models" / f"xsbench_n{n}.aspen"
        features = extract(args.app, n, tools, args.genaspen, instantiated)
        features["threads"] = float(n)

        actual_runtime = float(source["runtime_ms"])
        actual_power = float(source["power_W"])
        actual_energy = float(source["energy_J"])
        runtime = predict(common["runtime"], features, False, actual_runtime)
        if not math.isfinite(runtime) or runtime <= 0:
            raise RuntimeError(f"invalid frozen common runtime n={n}: {runtime}")

        common_power = predict(common["power"], features, True, runtime)
        dedicated_power = predict_dedicated4(dedicated4, features, runtime)
        if any(not math.isfinite(value) or value <= 0
               for value in (common_power, dedicated_power)):
            raise RuntimeError(f"invalid power prediction n={n}")
        common_energy = runtime / 1000.0 * common_power
        dedicated_energy = runtime / 1000.0 * dedicated_power

        rows.append({
            "n": n,
            "actual_runtime_ms": actual_runtime,
            "predicted_runtime_ms": runtime,
            "runtime_APE_percent": abs(runtime / actual_runtime - 1.0) * 100.0,
            "actual_power_W": actual_power,
            "predicted_common_power_W": common_power,
            "common_power_APE_percent": abs(common_power / actual_power - 1.0) * 100.0,
            "predicted_dedicated4_power_W": dedicated_power,
            "dedicated4_power_APE_percent": abs(dedicated_power / actual_power - 1.0) * 100.0,
            "actual_energy_J": actual_energy,
            "predicted_common_energy_J": common_energy,
            "common_energy_APE_percent": abs(common_energy / actual_energy - 1.0) * 100.0,
            "predicted_dedicated4_energy_J": dedicated_energy,
            "dedicated4_energy_APE_percent": abs(dedicated_energy / actual_energy - 1.0) * 100.0,
            "flops": features["flops"],
            "loads": features["loads"],
            "stores": features["stores"],
        })

        reference = reference_features("xscg", "XSBENCH_lookup", n)
        for metric, generated, expected in (
            ("flops", features["flops"], reference["flops"]),
            ("mop_bytes", features["loads"] + features["stores"],
             reference["loads"] + reference["stores"]),
        ):
            static_rows.append({
                "n": n,
                "metric": metric,
                "reference": expected,
                "generated": generated,
                "APE_percent": abs(generated / expected - 1.0) * 100.0,
            })

    summary = []
    for power_variant, power_column, energy_column in (
        ("frozen common hip:xscg", "predicted_common_power_W",
         "predicted_common_energy_J"),
        ("saved XSBench dedicated4", "predicted_dedicated4_power_W",
         "predicted_dedicated4_energy_J"),
    ):
        summary.append({
            "runtime_model": "frozen legacy common hip:xscg",
            "power_model": power_variant,
            "points": len(rows),
            "runtime_MAPE_percent": mape(rows, "actual_runtime_ms", "predicted_runtime_ms"),
            "power_MAPE_percent": mape(rows, "actual_power_W", power_column),
            "energy_MAPE_percent": mape(rows, "actual_energy_J", energy_column),
        })

    static_summary = []
    for metric in ("flops", "mop_bytes"):
        selected = [row for row in static_rows if row["metric"] == metric]
        static_summary.append({
            "metric": metric,
            "points": len(selected),
            "MAPE_percent": sum(float(row["APE_percent"]) for row in selected) / len(selected),
        })

    write_csv(args.output / "target_predictions.csv", rows)
    write_csv(args.output / "mape_summary.csv", summary)
    write_csv(args.output / "static_generation_per_size.csv", static_rows)
    write_csv(args.output / "static_generation_mape.csv", static_summary)
    (args.output / "model_provenance.json").write_text(json.dumps({
        "corrected_app_sha256": app_hash,
        "semantic_model_edits": 0,
        "allowed_instantiation": "param n substitution only",
        "runtime_calibration_key": "existing:hip:xscg",
        "runtime_recalibrated_for_xsbench": False,
        "target_sizes": sorted(TARGET_SIZES),
    }, indent=2) + "\n", encoding="utf-8")

    if sha256(args.app) != app_hash:
        raise RuntimeError("source application model changed during evaluation")
    print(
        "XSBENCH_FROZEN_COMMON_SUCCESS "
        f"runtime_mape={summary[0]['runtime_MAPE_percent']:.9g} "
        f"common_power_mape={summary[0]['power_MAPE_percent']:.9g} "
        f"dedicated4_power_mape={summary[1]['power_MAPE_percent']:.9g}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
