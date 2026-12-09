#!/usr/bin/env python3
"""Regenerate/evaluate CUDA-direct XSBench with the MI300A Type-6 route.

The generated Aspen application model is treated as immutable semantic input.
Only its declared problem-size parameter is instantiated for each measured
size. Runtime Type-6 coefficients are balanced across SpMV, SpMM, and XSBench;
the three XSBench target sizes remain held out. Power uses the existing
XSBench-only four-rate calibration.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
for import_root in (REPO_ROOT, SCRIPT_DIR):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from cross_impl_mi300a.calibrate_compare import (  # noqa: E402
    extract,
    read_csv,
    reference_features,
    set_n,
    write_csv,
)
from cross_impl_mi300a.dedicated4_compare import (  # noqa: E402
    fit_ridgecv_loo,
    predict_dedicated4,
)
from type6_7.calibrate_type6_7 import (  # noqa: E402
    COEFFICIENT_NAMES,
    feature_vector,
    fit_balanced_ridge,
    parse_runtime,
    run_tool,
)


TARGET_SIZES = {33_554_432, 134_217_728, 402_653_184}
EXPECTED_TRAIN_SIZES = {
    1_048_576,
    4_194_304,
    16_777_216,
    67_108_864,
    268_435_456,
    536_870_912,
    1_073_741_824,
    1_600_000_000,
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def numeric_sparse_row(source: dict[str, str]) -> dict:
    row: dict[str, object] = dict(source)
    row["n"] = int(source["n"])
    for key in (
        "actual_runtime_ms",
        "actual_power_W",
        "actual_energy_J",
        "flops",
        "loads",
        "stores",
        "logical_threads",
        "warps",
    ):
        row[key] = float(source[key])
    return row


def load_sparse_rows(path: Path) -> list[dict]:
    rows = [
        numeric_sparse_row(row)
        for row in read_csv(path)
        if row["kernel"] in {"spmv", "spmm"}
    ]
    expected = {
        (kernel, phase, n)
        for kernel in ("spmv", "spmm")
        for phase, sizes in (
            ("train", (1_000_000, 4_000_000, 8_000_000, 16_000_000)),
            ("target", (2_000_000, 6_000_000, 12_000_000)),
        )
        for n in sizes
    }
    actual = {(row["kernel"], row["phase"], row["n"]) for row in rows}
    if actual != expected:
        raise ValueError(
            f"sparse measurement coverage mismatch: missing={sorted(expected-actual)} "
            f"extra={sorted(actual-expected)}"
        )
    return rows


def load_xsbench_measurements(paths: list[Path]) -> list[dict]:
    keyed: dict[tuple[str, int], dict] = {}
    for path in paths:
        for source in read_csv(path):
            if source["implementation"] != "hip" or source["kernel"] != "XSBENCH_lookup":
                continue
            row = {
                **source,
                "kernel": "xsbench",
                "n": int(source["n"]),
                "actual_runtime_ms": float(source["runtime_ms"]),
                "actual_power_W": float(source["power_W"]),
                "actual_energy_J": float(source["energy_J"]),
            }
            key = (row["phase"], row["n"])
            if key in keyed:
                raise ValueError(f"duplicate XSBench measurement {key}")
            keyed[key] = row
    rows = list(keyed.values())
    train_sizes = {row["n"] for row in rows if row["phase"] == "train"}
    target_sizes = {row["n"] for row in rows if row["phase"] == "target"}
    if train_sizes != EXPECTED_TRAIN_SIZES or target_sizes != TARGET_SIZES:
        raise ValueError(
            f"XSBench grid mismatch: train={sorted(train_sizes)} "
            f"target={sorted(target_sizes)}"
        )
    return rows


def collect_generated_features(
    rows: list[dict], app: Path, genaspen: Path, output: Path
) -> tuple[dict[int, dict[str, float]], list[dict]]:
    tools = genaspen / "aspen/tools/prediction"
    generated_by_n: dict[int, dict[str, float]] = {}
    static_rows: list[dict] = []
    for n in sorted({row["n"] for row in rows}):
        instantiated = output / "instantiated_models" / f"xsbench_n{n}.aspen"
        generated = extract(app, n, tools, genaspen, instantiated)
        generated["threads"] = float(n)
        generated_by_n[n] = generated
        reference = reference_features("xscg", "XSBENCH_lookup", n)
        pairs = (
            ("flops", reference["flops"], generated["flops"]),
            ("loads", reference["loads"], generated["loads"]),
            ("stores", reference["stores"], generated["stores"]),
            (
                "mop_bytes",
                reference["loads"] + reference["stores"],
                generated["loads"] + generated["stores"],
            ),
        )
        for metric, expected, estimated in pairs:
            static_rows.append(
                {
                    "n": n,
                    "metric": metric,
                    "reference": expected,
                    "generated": estimated,
                    "APE_percent": abs(estimated / expected - 1.0) * 100.0,
                }
            )
    return generated_by_n, static_rows


def attach_xsbench_features(
    rows: list[dict], generated_by_n: dict[int, dict[str, float]]
) -> None:
    for row in rows:
        generated = generated_by_n[row["n"]]
        row.update(
            {
                "flops": generated["flops"],
                "loads": generated["loads"],
                "stores": generated["stores"],
                "logical_threads": float(row["n"]),
                "warps": float(row["n"]) / 64.0,
                "features": generated,
                "runtime_ms": row["actual_runtime_ms"],
                "power_W": row["actual_power_W"],
            }
        )


def replace_sparse_runtime(machine: str, model: dict) -> str:
    values = {
        "intercept_ms": model["intercept"],
        **dict(zip(COEFFICIENT_NAMES, model["coefficients"])),
    }
    updated = machine
    for name, value in values.items():
        pattern = rf"(?m)^(\s*property\s+sparse_ridge_{re.escape(name)}\s*)\[[^\]]+\]\s*$"
        updated, count = re.subn(
            pattern,
            lambda match, number=value: f"{match.group(1)}[{number:.17g}]",
            updated,
            count=1,
        )
        if count != 1:
            raise ValueError(f"missing unique sparse_ridge_{name} machine property")
    return updated


def machine_wrapper(model_name: str) -> str:
    return (
        f"include ../../aspen/models/machine/sockets/{model_name}.aspen\n"
        "machine Machine { node [1] Node }\n"
        "node Node { socket [1] amd_mi300a }\n"
    )


def formula_runtime(model: dict, row: dict) -> float:
    return float(
        model["intercept"]
        + feature_vector(row, False) @ np.asarray(model["coefficients"], dtype=float)
    )


def grouped_runtime_validation(rows: list[dict], model: dict) -> tuple[list[dict], list[dict]]:
    details: list[dict] = []
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in rows:
        prediction = formula_runtime(model, row)
        ape = abs(prediction / row["actual_runtime_ms"] - 1.0) * 100.0
        details.append(
            {
                "kernel": row["kernel"],
                "phase": row["phase"],
                "n": row["n"],
                "actual_runtime_ms": row["actual_runtime_ms"],
                "predicted_runtime_ms": prediction,
                "runtime_APE_percent": ape,
            }
        )
        grouped[(row["kernel"], row["phase"])].append(ape)
    summary = [
        {
            "kernel": key[0],
            "phase": key[1],
            "points": len(values),
            "runtime_MAPE_percent": float(np.mean(values)),
        }
        for key, values in sorted(grouped.items())
    ]
    return details, summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generated-app", required=True, type=Path)
    parser.add_argument("--base-measurements", required=True, type=Path)
    parser.add_argument("--extra-xsbench-measurements", required=True, type=Path)
    parser.add_argument("--sparse-summary", required=True, type=Path)
    parser.add_argument("--base-machine", required=True, type=Path)
    parser.add_argument("--genaspen", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    generated_hash = sha256(args.generated_app)
    sparse_rows = load_sparse_rows(args.sparse_summary)
    xsbench_rows = load_xsbench_measurements(
        [args.base_measurements, args.extra_xsbench_measurements]
    )
    generated_by_n, static_rows = collect_generated_features(
        xsbench_rows, args.generated_app, args.genaspen, args.output
    )
    attach_xsbench_features(xsbench_rows, generated_by_n)

    all_type6_rows = sparse_rows + xsbench_rows
    train = [row for row in all_type6_rows if row["phase"] == "train"]
    runtime_model = fit_balanced_ridge(train, "actual_runtime_ms", power=False)
    power_model = fit_ridgecv_loo(
        [row for row in xsbench_rows if row["phase"] == "train"]
    )
    write_json(args.output / "calibration/type6_runtime_model.json", runtime_model)
    write_json(args.output / "calibration/xsbench_dedicated4_power_model.json", power_model)

    runtime_detail, runtime_summary = grouped_runtime_validation(
        all_type6_rows, runtime_model
    )
    write_csv(args.output / "calibration/type6_runtime_detail.csv", runtime_detail)
    write_csv(args.output / "calibration/type6_runtime_mape.csv", runtime_summary)
    write_csv(args.output / "static_generation_per_size.csv", static_rows)

    model_name = "amd_mi300a_sirius_type6_xsbench_balanced"
    machine_text = replace_sparse_runtime(
        args.base_machine.read_text(encoding="utf-8"), runtime_model
    )
    socket = args.genaspen / "aspen/models/machine/sockets" / f"{model_name}.aspen"
    socket.write_text(machine_text, encoding="utf-8")
    archived_machine = args.output / "machine_model" / socket.name
    archived_machine.parent.mkdir(parents=True, exist_ok=True)
    archived_machine.write_text(machine_text, encoding="utf-8")

    staged = args.genaspen / "kernels/xsbench_cuda_type6_regenerated"
    staged.mkdir(parents=True, exist_ok=True)
    staged_app = staged / "app.aspen"
    staged_mach = staged / "mach.aspen"
    shutil.copy2(args.generated_app, staged_app)
    staged_mach.write_text(machine_wrapper(model_name), encoding="utf-8")
    pristine_staged_hash = sha256(staged_app)
    if pristine_staged_hash != generated_hash:
        raise RuntimeError("staged application model differs from generated model")

    runtime_tool = args.genaspen / "aspen/tools/prediction/gpu_runtime_prediction"
    target_rows: list[dict] = []
    routes: list[dict] = []
    for row in sorted(
        (item for item in xsbench_rows if item["phase"] == "target"),
        key=lambda item: item["n"],
    ):
        set_n(args.generated_app, staged_app, row["n"])
        runtime_stdout = run_tool(
            [str(runtime_tool), str(staged_app), str(staged_mach)], args.genaspen
        )
        if "Type6 Ridge" not in runtime_stdout:
            raise RuntimeError(
                f"XSBench n={row['n']} did not select the native Type-6 route"
            )
        runtime = parse_runtime(runtime_stdout)
        if not math.isfinite(runtime) or runtime <= 0:
            raise RuntimeError(f"invalid Type-6 runtime n={row['n']}: {runtime}")
        features = generated_by_n[row["n"]]
        power = predict_dedicated4(power_model, features, runtime)
        if not math.isfinite(power) or power <= 0:
            raise RuntimeError(f"invalid dedicated4 power n={row['n']}: {power}")
        energy = runtime / 1000.0 * power
        target_rows.append(
            {
                "n": row["n"],
                "runtime_model": "native Type-6 balanced SpMV+SpMM+XSBench",
                "power_model": "XSBench dedicated4",
                "actual_runtime_ms": row["actual_runtime_ms"],
                "predicted_runtime_ms": runtime,
                "runtime_APE_percent": abs(runtime / row["actual_runtime_ms"] - 1.0) * 100.0,
                "actual_power_W": row["actual_power_W"],
                "predicted_power_W": power,
                "power_APE_percent": abs(power / row["actual_power_W"] - 1.0) * 100.0,
                "actual_energy_J": row["actual_energy_J"],
                "predicted_energy_J": energy,
                "energy_APE_percent": abs(energy / row["actual_energy_J"] - 1.0) * 100.0,
                "flops": features["flops"],
                "loads": features["loads"],
                "stores": features["stores"],
            }
        )
        raw_path = args.output / "native_runtime" / f"xsbench_n{row['n']}.txt"
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_text(runtime_stdout, encoding="utf-8")
        routes.append(
            {
                "n": row["n"],
                "runtime_route": "Type6 Ridge",
                "generated_model_sha256": generated_hash,
            }
        )

    write_csv(args.output / "target_predictions.csv", target_rows)
    write_csv(args.output / "routing_audit.csv", routes)
    summary = {
        "implementation": "CUDA direct -> HIP execution",
        "benchmark": "XSBench",
        "points": len(target_rows),
        "runtime_MAPE_percent": float(
            np.mean([row["runtime_APE_percent"] for row in target_rows])
        ),
        "power_MAPE_percent": float(
            np.mean([row["power_APE_percent"] for row in target_rows])
        ),
        "energy_MAPE_percent": float(
            np.mean([row["energy_APE_percent"] for row in target_rows])
        ),
    }
    write_csv(args.output / "mape_summary.csv", [summary])

    static_selected = [
        row for row in static_rows if row["metric"] in {"flops", "mop_bytes"}
    ]
    static_summary = []
    for metric in ("flops", "mop_bytes"):
        selected = [row for row in static_selected if row["metric"] == metric]
        static_summary.append(
            {
                "metric": metric,
                "points": len(selected),
                "MAPE_percent": float(
                    np.mean([row["APE_percent"] for row in selected])
                ),
            }
        )
    write_csv(args.output / "static_generation_mape.csv", static_summary)
    write_json(
        args.output / "model_provenance.json",
        {
            "generated_app": str(args.generated_app.resolve()),
            "generated_app_sha256": generated_hash,
            "semantic_model_edits": 0,
            "allowed_instantiation": "param n substitution only",
            "native_runtime_route": "Type6 Ridge",
            "runtime_training_kernels": ["spmv", "spmm", "xsbench"],
            "xsbench_training_sizes": sorted(EXPECTED_TRAIN_SIZES),
            "xsbench_held_out_sizes": sorted(TARGET_SIZES),
        },
    )

    max_static_mape = max(row["MAPE_percent"] for row in static_summary)
    if max_static_mape > 5.0:
        raise RuntimeError(
            f"generated model FLOP/MOP MAPE exceeds 5%: {max_static_mape}"
        )
    if len(target_rows) != 3 or {row["n"] for row in target_rows} != TARGET_SIZES:
        raise RuntimeError("incomplete held-out XSBench predictions")
    print(
        "XSBENCH_TYPE6_SUCCESS "
        f"runtime_mape={summary['runtime_MAPE_percent']:.9g} "
        f"power_mape={summary['power_MAPE_percent']:.9g} "
        f"energy_mape={summary['energy_MAPE_percent']:.9g} "
        f"generated_sha256={generated_hash}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
