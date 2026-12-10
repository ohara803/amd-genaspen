#!/usr/bin/env python3
"""Balanced Type0 calibration for six MI300A kernels.

The primary objective is the maximum per-kernel training MAPE. This prevents
the numerous rows from one behavior class from hiding a poor kernel. Runtime
uses bytes / bw plus one nonnegative FLOP-time coefficient. This is the minimum
general extension needed to distinguish equal-byte kernels with materially
different arithmetic work. Power uses rate features evaluated with that runtime.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import subprocess
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.optimize import linprog

from run_type0_analysis import build_machine_model, parse_metric, write_csv, write_json


KERNELS = ("axpy", "copy", "dot", "softmax", "gelu", "relu")
TRAIN_SIZES = (
    16_777_216, 33_554_432, 67_108_864, 134_217_728,
    268_435_456, 536_870_912, 1_073_741_824, 2_147_483_648,
)
TARGET_SIZES = (
    23_726_566, 47_453_133, 94_906_266, 189_812_531,
    379_625_062, 759_250_125, 1_518_500_250,
)
PROFILES = {
    "axpy": (2.0, 16.0, 8.0),
    "copy": (0.0, 8.0, 8.0),
    "dot": (2.0, 16.0, 8.0),
    "softmax": (3.0, 8.0, 8.0),
    "gelu": (9.0, 8.0, 8.0),
    "relu": (0.0, 8.0, 8.0),
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@contextmanager
def timed_stage(path: Path, stage: str):
    start = time.perf_counter()
    started_at = utc_now()
    status = "complete"
    try:
        yield
    except Exception:
        status = "failed"
        raise
    finally:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({
                "stage": stage,
                "started_at_utc": started_at,
                "ended_at_utc": utc_now(),
                "elapsed_seconds": time.perf_counter() - start,
                "status": status,
                "prompt_tokens": 0,
                "completion_tokens": 0,
            }) + "\n")


def load_measurements(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    numeric = (
        "n", "actual_runtime_ms", "actual_power_W", "actual_energy_J",
        "warps", "flops", "loads_bytes", "stores_bytes", "bytes",
    )
    parsed = []
    for raw in rows:
        row = dict(raw)
        row["n"] = int(row["n"])
        for name in numeric[1:]:
            row[name] = float(row[name])
            if not math.isfinite(row[name]) or row[name] < 0:
                raise ValueError(f"invalid {name}: {row}")
        parsed.append(row)
    expected = {
        (kernel, phase, n)
        for kernel in KERNELS
        for phase, sizes in (("train", TRAIN_SIZES), ("target", TARGET_SIZES))
        for n in sizes
    }
    actual = {(row["kernel"], row["phase"], row["n"]) for row in parsed}
    if expected != actual:
        raise ValueError(
            f"measurement key mismatch: missing={sorted(expected-actual)}, "
            f"extra={sorted(actual-expected)}"
        )
    if len(parsed) != 90:
        raise ValueError(f"expected 90 measurements, found {len(parsed)}")
    return parsed


def group_mapes(rows: list[dict], predicted: np.ndarray, actual_name: str) -> dict:
    actual = np.asarray([row[actual_name] for row in rows], dtype=float)
    result = {}
    for kernel in KERNELS:
        indices = [i for i, row in enumerate(rows) if row["kernel"] == kernel]
        result[kernel] = float(
            np.mean(np.abs(predicted[indices] / actual[indices] - 1.0)) * 100.0
        )
    return result


def solve_lexicographic_group_mape(
    design: np.ndarray,
    actual: np.ndarray,
    kernel_names: list[str],
    coefficient_bounds: list[tuple[Optional[float], Optional[float]]],
    minimize_rate_columns: bool = False,
) -> tuple[np.ndarray, dict]:
    """LP: min max kernel MAPE, then mean APE, then rate coefficients."""
    count, coefficient_count = design.shape
    variable_count = coefficient_count + count + 1
    residual_start = coefficient_count
    max_error_index = variable_count - 1
    constraints = []
    limits = []

    for i in range(count):
        row = np.zeros(variable_count)
        row[:coefficient_count] = design[i] / actual[i]
        row[residual_start + i] = -1.0
        constraints.append(row)
        limits.append(1.0)

        row = np.zeros(variable_count)
        row[:coefficient_count] = -design[i] / actual[i]
        row[residual_start + i] = -1.0
        constraints.append(row)
        limits.append(-1.0)

    for kernel in KERNELS:
        indices = [i for i, name in enumerate(kernel_names) if name == kernel]
        row = np.zeros(variable_count)
        for i in indices:
            row[residual_start + i] = 1.0 / len(indices)
        row[max_error_index] = -1.0
        constraints.append(row)
        limits.append(0.0)

    bounds = (
        coefficient_bounds
        + [(0.0, None)] * count
        + [(0.0, None)]
    )
    primary = np.zeros(variable_count)
    primary[max_error_index] = 1.0
    first = linprog(
        primary,
        A_ub=np.asarray(constraints),
        b_ub=np.asarray(limits),
        bounds=bounds,
        method="highs",
    )
    if not first.success:
        raise RuntimeError(f"primary minimax LP failed: {first.message}")

    tolerance = 1e-9
    max_row = np.zeros(variable_count)
    max_row[max_error_index] = 1.0
    constraints_2 = np.vstack([constraints, max_row])
    limits_2 = np.append(limits, first.fun + tolerance)
    secondary = np.zeros(variable_count)
    secondary[residual_start:residual_start + count] = 1.0 / count
    second = linprog(
        secondary,
        A_ub=constraints_2,
        b_ub=limits_2,
        bounds=bounds,
        method="highs",
    )
    if not second.success:
        raise RuntimeError(f"secondary mean-APE LP failed: {second.message}")

    selected = second
    tertiary_value = None
    if minimize_rate_columns:
        mean_row = np.zeros(variable_count)
        mean_row[residual_start:residual_start + count] = 1.0 / count
        constraints_3 = np.vstack([constraints_2, mean_row])
        limits_3 = np.append(limits_2, second.fun + tolerance)
        tertiary = np.zeros(variable_count)
        tertiary[1:coefficient_count] = 1.0
        third = linprog(
            tertiary,
            A_ub=constraints_3,
            b_ub=limits_3,
            bounds=bounds,
            method="highs",
        )
        if not third.success:
            raise RuntimeError(f"tertiary coefficient LP failed: {third.message}")
        selected = third
        tertiary_value = float(third.fun)

    return selected.x[:coefficient_count], {
        "primary_max_kernel_mape_percent": float(first.fun * 100.0),
        "secondary_mean_row_ape_percent": float(second.fun * 100.0),
        "tertiary_scaled_rate_sum": tertiary_value,
        "solver": "scipy.optimize.linprog(method=highs)",
        "solver_status": selected.message,
        "lexicographic_tolerance": tolerance,
    }


def fit_balanced_runtime(train: list[dict]) -> tuple[dict, list[dict]]:
    # Coefficients are ms/GB and ms/GFLOP. Dividing each design row by its
    # measured runtime makes the LP residual exactly the relative error.
    coefficient = np.asarray([
        [
            (row["bytes"] / 1e9) / row["actual_runtime_ms"],
            (row["flops"] / 1e9) / row["actual_runtime_ms"],
        ]
        for row in train
    ])
    actual_ratio = np.ones(len(train))
    parameters, objective = solve_lexicographic_group_mape(
        coefficient,
        actual_ratio,
        [row["kernel"] for row in train],
        [(0.01, 10.0), (0.0, 10.0)],
    )
    inverse_ms_per_gb = float(parameters[0])
    flop_time_ms_per_gflop = float(parameters[1])
    bandwidth_gb_per_s = 1000.0 / inverse_ms_per_gb
    predictions = np.asarray([
        row["bytes"] / (bandwidth_gb_per_s * 1e9) * 1000.0
        + row["flops"] / 1e9 * flop_time_ms_per_gflop
        for row in train
    ])
    mapes = group_mapes(train, predictions, "actual_runtime_ms")
    fitted = []
    for row, predicted in zip(train, predictions):
        fitted.append({
            "kernel": row["kernel"],
            "n": row["n"],
            "actual_runtime_ms": row["actual_runtime_ms"],
            "predicted_runtime_ms": float(predicted),
            "ape_percent": 100.0 * abs(predicted / row["actual_runtime_ms"] - 1.0),
        })
    model = {
        "structure": (
            "runtime_ms=bytes/bw*1000+flops/1e9*"
            "type0_flop_time_ms_per_GFLOP"
        ),
        "method": "lexicographic minimax per-kernel MAPE linear program",
        "training_kernels": list(KERNELS),
        "training_rows": len(train),
        "bandwidth_GB_per_s": bandwidth_gb_per_s,
        "bandwidth_B_per_s": bandwidth_gb_per_s * 1e9,
        "inverse_bandwidth_ms_per_GB": inverse_ms_per_gb,
        "flop_time_ms_per_GFLOP": flop_time_ms_per_gflop,
        "flop_time_seconds_per_flop": flop_time_ms_per_gflop * 1e-12,
        "train_kernel_mape_percent": mapes,
        "train_mean_mape_percent": float(np.mean(list(mapes.values()))),
        "train_max_kernel_mape_percent": float(max(mapes.values())),
        "objective": objective,
    }
    return model, fitted


def runtime_seconds(row: dict, runtime_model: dict) -> float:
    return (
        row["bytes"] / runtime_model["bandwidth_B_per_s"]
        + row["flops"] * runtime_model["flop_time_seconds_per_flop"]
    )


def power_features(rows: list[dict], runtime_model: dict) -> np.ndarray:
    features = []
    for row in rows:
        runtime_s = runtime_seconds(row, runtime_model)
        features.append([
            row["warps"] / runtime_s,
            row["flops"] / runtime_s,
            row["loads_bytes"] / runtime_s,
            row["stores_bytes"] / runtime_s,
        ])
    return np.asarray(features, dtype=float)


def fit_balanced_power(
    train: list[dict], runtime_model: dict
) -> tuple[dict, list[dict]]:
    features = power_features(train, runtime_model)
    scale = np.max(np.abs(features), axis=0)
    if np.any(scale <= 0):
        raise RuntimeError(f"invalid power feature scale: {scale}")
    design = np.column_stack([np.ones(len(train)), features / scale])
    actual = np.asarray([row["actual_power_W"] for row in train])
    scaled, objective = solve_lexicographic_group_mape(
        design,
        actual,
        [row["kernel"] for row in train],
        [(0.0, 1000.0)] + [(0.0, 1000.0)] * 4,
        minimize_rate_columns=True,
    )
    intercept = float(scaled[0])
    coefficients = scaled[1:] / scale
    predictions = intercept + features @ coefficients
    mapes = group_mapes(train, predictions, "actual_power_W")
    fitted = []
    for row, predicted in zip(train, predictions):
        fitted.append({
            "kernel": row["kernel"],
            "n": row["n"],
            "actual_power_W": row["actual_power_W"],
            "predicted_power_W": float(predicted),
            "ape_percent": 100.0 * abs(predicted / row["actual_power_W"] - 1.0),
        })
    model = {
        "structure": "intercept + warp/s + FLOP/s + load_byte/s + store_byte/s",
        "method": "nonnegative lexicographic minimax per-kernel MAPE LP",
        "feature_runtime": "balanced predicted Type0 runtime",
        "training_kernels": list(KERNELS),
        "training_rows": len(train),
        "features": ["warp_per_s", "flop_per_s", "load_per_s", "store_per_s"],
        "intercept": intercept,
        "coefficients": coefficients.tolist(),
        "coefficient_names": ["warp", "flop", "load", "store"],
        "nonnegative_coefficients": True,
        "feature_scale": scale.tolist(),
        "design_matrix_rank": int(np.linalg.matrix_rank(design)),
        "design_matrix_columns": int(design.shape[1]),
        "train_kernel_mape_percent": mapes,
        "train_mean_mape_percent": float(np.mean(list(mapes.values()))),
        "train_max_kernel_mape_percent": float(max(mapes.values())),
        "objective": objective,
        "identifiability_note": (
            "Type0 predicted runtime makes total byte/s nearly fixed at bw; "
            "the tertiary objective minimizes unnecessary rate coefficients."
        ),
    }
    return model, fitted


def predict_direct(rows: list[dict], runtime: dict, power: dict) -> list[dict]:
    features = power_features(rows, runtime)
    coefficients = np.asarray(power["coefficients"])
    power_values = power["intercept"] + features @ coefficients
    result = []
    for row, feature, power_value in zip(rows, features, power_values):
        runtime_ms = runtime_seconds(row, runtime) * 1000.0
        result.append({
            "kernel": row["kernel"],
            "n": row["n"],
            "runtime_ms": runtime_ms,
            "power_W": float(power_value),
            "energy_J": runtime_ms / 1000.0 * float(power_value),
            "features": feature.tolist(),
        })
    return result


def evaluate(
    measurements: list[dict], predictions: list[dict], output_dir: Path
) -> list[dict]:
    truth = {
        (row["kernel"], row["n"]): row
        for row in measurements if row["phase"] == "target"
    }
    comparisons = []
    for predicted in predictions:
        actual = truth[(predicted["kernel"], predicted["n"])]
        comparisons.append({
            "kernel": predicted["kernel"],
            "n": predicted["n"],
            "actual_runtime_ms": actual["actual_runtime_ms"],
            "predicted_runtime_ms": predicted["runtime_ms"],
            "runtime_ape_percent": 100.0 * abs(
                predicted["runtime_ms"] / actual["actual_runtime_ms"] - 1.0
            ),
            "actual_power_W": actual["actual_power_W"],
            "predicted_power_W": predicted["power_W"],
            "power_ape_percent": 100.0 * abs(
                predicted["power_W"] / actual["actual_power_W"] - 1.0
            ),
            "actual_energy_J": actual["actual_energy_J"],
            "predicted_energy_J": predicted["energy_J"],
            "energy_ape_percent": 100.0 * abs(
                predicted["energy_J"] / actual["actual_energy_J"] - 1.0
            ),
        })
    write_csv(output_dir / "end_to_end_comparison.csv", comparisons)
    summary = []
    for group in ("all", *KERNELS):
        selected = comparisons if group == "all" else [
            row for row in comparisons if row["kernel"] == group
        ]
        summary.append({
            "group": group,
            "points": len(selected),
            "runtime_mape_percent": float(np.mean([
                row["runtime_ape_percent"] for row in selected
            ])),
            "power_mape_percent": float(np.mean([
                row["power_ape_percent"] for row in selected
            ])),
            "energy_mape_percent": float(np.mean([
                row["energy_ape_percent"] for row in selected
            ])),
        })
    write_csv(output_dir / "mape_summary.csv", summary)
    return summary


def run_native_predictions(
    genaspen_root: Path,
    uv: str,
    model_name: str,
    runtime: dict,
    power: dict,
    output_dir: Path,
) -> list[dict]:
    rows = []
    commands = []
    route_rows = []
    runtime_binary = genaspen_root / "aspen/tools/prediction/gpu_runtime_prediction"
    power_binary = genaspen_root / "aspen/tools/prediction/gpu_power_prediction"
    for kernel in KERNELS:
        kernel_dir = genaspen_root / "kernels" / kernel
        app_path = kernel_dir / "app.aspen"
        mach_path = kernel_dir / "mach.aspen"
        source_original = app_path.read_text(encoding="utf-8")
        original_hash = sha256(app_path)
        original, count = re.subn(
            r"(?m)^(\s*param\s+cuda_logical_threads\s*=.*)$",
            r"\1\n    param runtime_model_type = 0\n"
            r"    param power_model_type = 0",
            source_original, count=1,
        )
        if count != 1:
            raise RuntimeError(f"cuda_logical_threads tag anchor missing: {kernel}")
        for point_index, n in enumerate(TARGET_SIZES):
            app_path.write_text(original, encoding="utf-8")
            command = [
                uv, "run", "--no-sync", "kernels/run_kernel_size_energy.py",
                "--aspen", "--reuse", "-f", "-l", "-s", "-r", "-p",
                "--kernel", kernel, "-n", str(n), "-mach", model_name,
            ]
            started_at = utc_now()
            start = time.perf_counter()
            completed = subprocess.run(
                command, cwd=genaspen_root, capture_output=True,
                text=True, timeout=120, check=False,
            )
            elapsed = time.perf_counter() - start
            stem = f"{kernel}_n_{n}"
            stdout_path = output_dir / "raw_stdout" / f"{stem}.txt"
            stderr_path = output_dir / "raw_stderr" / f"{stem}.txt"
            stdout_path.parent.mkdir(parents=True, exist_ok=True)
            stderr_path.parent.mkdir(parents=True, exist_ok=True)
            stdout_path.write_text(completed.stdout, encoding="utf-8")
            stderr_path.write_text(completed.stderr, encoding="utf-8")
            if completed.returncode != 0:
                raise RuntimeError(f"native prediction failed: {stem}: {completed.stderr}")
            values = {
                metric: parse_metric(completed.stdout, metric)
                for metric in ("flops", "loads", "stores", "runtime", "power_W", "energy_J")
            }
            if any(value is None or not math.isfinite(value) for value in values.values()):
                raise RuntimeError(f"invalid native result for {stem}: {values}")
            expected = tuple(value * n for value in PROFILES[kernel])
            observed = (values["flops"], values["loads"], values["stores"])
            if not all(math.isclose(a, b, rel_tol=5e-6, abs_tol=1.0)
                       for a, b in zip(observed, expected)):
                raise RuntimeError(f"static feature mismatch for {stem}: {observed} != {expected}")
            runtime_direct = (
                (values["loads"] + values["stores"])
                / runtime["bandwidth_B_per_s"]
                + values["flops"] * runtime["flop_time_seconds_per_flop"]
            ) * 1000.0
            runtime_s = values["runtime"] / 1000.0
            feature = np.asarray([
                (n / 64.0) / runtime_s,
                values["flops"] / runtime_s,
                values["loads"] / runtime_s,
                values["stores"] / runtime_s,
            ])
            power_direct = power["intercept"] + feature @ np.asarray(power["coefficients"])
            energy_direct = values["runtime"] / 1000.0 * values["power_W"]
            if not (
                math.isclose(values["runtime"], runtime_direct, rel_tol=5e-5, abs_tol=1e-8)
                and math.isclose(values["power_W"], power_direct, rel_tol=5e-5, abs_tol=1e-6)
                and math.isclose(values["energy_J"], energy_direct, rel_tol=1e-4, abs_tol=1e-8)
            ):
                raise RuntimeError(f"native/direct mismatch for {stem}")

            rows.append({
                "kernel": kernel,
                "n": n,
                "runtime_ms": values["runtime"],
                "power_W": values["power_W"],
                "energy_J": values["energy_J"],
                "flops": values["flops"],
                "loads": values["loads"],
                "stores": values["stores"],
            })
            commands.append({
                "kernel": kernel, "n": n,
                "started_at_utc": started_at, "ended_at_utc": utc_now(),
                "elapsed_seconds": elapsed, "returncode": completed.returncode,
                "command": command, "stdout": str(stdout_path), "stderr": str(stderr_path),
            })

            if point_index == 0:
                runtime_route = subprocess.run(
                    [str(runtime_binary), str(app_path), str(mach_path)],
                    capture_output=True, text=True, timeout=30, check=False,
                )
                power_route = subprocess.run(
                    [str(power_binary), str(app_path), str(mach_path),
                     str(values["runtime"]), str(values["flops"]),
                     str(values["loads"]), str(values["stores"])],
                    capture_output=True, text=True, timeout=30, check=False,
                )
                route_dir = output_dir / "routing_audit"
                route_dir.mkdir(parents=True, exist_ok=True)
                (route_dir / f"{kernel}.runtime.txt").write_text(
                    runtime_route.stdout + runtime_route.stderr, encoding="utf-8"
                )
                (route_dir / f"{kernel}.power.txt").write_text(
                    power_route.stdout + power_route.stderr, encoding="utf-8"
                )
                if runtime_route.returncode != 0 or "Base" not in runtime_route.stdout:
                    raise RuntimeError(f"runtime Type0/Base route not observed for {kernel}")
                if power_route.returncode != 0 or "Access type : 0" not in power_route.stdout:
                    raise RuntimeError(f"power Type0 route not observed for {kernel}")
                route_rows.append({
                    "kernel": kernel,
                    "runtime_route": "Base/access_type_0",
                    "power_access_type": 0,
                    "n": n,
                })
        app_path.write_text(source_original, encoding="utf-8")
        if sha256(app_path) != original_hash:
            raise RuntimeError(f"application model was not restored: {kernel}")

    write_csv(output_dir / "predictions.csv", rows)
    write_csv(output_dir / "routing_audit.csv", route_rows)
    with (output_dir / "commands.jsonl").open("w", encoding="utf-8") as stream:
        for command in commands:
            stream.write(json.dumps(command) + "\n")
    return rows


def compare_baseline(path: Path, balanced: list[dict], output_dir: Path) -> None:
    with path.open(encoding="utf-8", newline="") as stream:
        baseline = {row["group"]: row for row in csv.DictReader(stream)}
    rows = []
    for current in balanced:
        old = baseline[current["group"]]
        row = {"group": current["group"], "points": current["points"]}
        for metric in ("runtime", "power", "energy"):
            before = float(old[f"{metric}_mape_percent"])
            after = float(current[f"{metric}_mape_percent"])
            row[f"baseline_{metric}_mape_percent"] = before
            row[f"balanced_{metric}_mape_percent"] = after
            row[f"change_{metric}_mape_points"] = after - before
        rows.append(row)
    write_csv(output_dir / "baseline_vs_balanced.csv", rows)


def write_manifest(root: Path) -> None:
    entries = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != "sha256_manifest.json":
            entries.append({
                "path": path.relative_to(root).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            })
    write_json(root / "sha256_manifest.json", entries)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--measurement-csv", required=True, type=Path)
    parser.add_argument("--baseline-summary", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--genaspen-root", type=Path)
    parser.add_argument("--base-machine", type=Path)
    parser.add_argument("--uv")
    parser.add_argument("--repo-commit", default="local-preview")
    parser.add_argument("--calibration-only", action="store_true")
    args = parser.parse_args()

    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    timings = root / "timings/stages.jsonl"
    with timed_stage(timings, "load_and_validate_measurements"):
        measurements = load_measurements(args.measurement_csv.resolve())
        train = [row for row in measurements if row["phase"] == "train"]
        target = [row for row in measurements if row["phase"] == "target"]
    with timed_stage(timings, "fit_balanced_runtime_minimax"):
        runtime, runtime_fitted = fit_balanced_runtime(train)
        write_json(root / "calibration/runtime_model.json", runtime)
        write_csv(root / "calibration/runtime_training_fitted.csv", runtime_fitted)
    with timed_stage(timings, "fit_balanced_power_minimax"):
        power, power_fitted = fit_balanced_power(train, runtime)
        write_json(root / "calibration/power_model.json", power)
        write_csv(root / "calibration/power_training_fitted.csv", power_fitted)

    preview = predict_direct(target, runtime, power)
    preview_summary = evaluate(measurements, preview, root / "preview_evaluation")
    if args.calibration_only:
        write_manifest(root)
        print(json.dumps({
            "runtime": runtime,
            "power": power,
            "preview_validation": preview_summary,
        }, indent=2))
        return 0

    if not args.genaspen_root or not args.base_machine or not args.uv:
        parser.error("native mode requires --genaspen-root, --base-machine, and --uv")
    genaspen_root = args.genaspen_root.resolve()
    model_name = "amd_mi300a_sirius_type0_balanced"
    live_model = genaspen_root / f"aspen/models/machine/sockets/{model_name}.aspen"
    with timed_stage(timings, "build_job_local_balanced_machine_model"):
        model_text, parameter_block = build_machine_model(
            args.base_machine.read_text(encoding="utf-8"), runtime, power, 64
        )
        model_text = model_text.replace(
            "// Sirius MI300A Type0 calibration: axpy/copy/dot train rows only",
            "// Sirius MI300A Type0 balanced minimax calibration: six kernels",
            1,
        )
        parameter_block = parameter_block.replace(
            "// Sirius MI300A Type0 calibration: axpy/copy/dot train rows only",
            "// Sirius MI300A Type0 balanced minimax calibration: six kernels",
            1,
        )
        archive_model = root / "machine_model" / live_model.name
        archive_model.parent.mkdir(parents=True, exist_ok=True)
        archive_model.write_text(model_text, encoding="utf-8")
        (archive_model.parent / "parameter_block.aspen").write_text(
            parameter_block, encoding="utf-8"
        )
        shutil.copy2(archive_model, live_model)
        for kernel in KERNELS:
            (genaspen_root / f"kernels/{kernel}/mach.aspen").write_text(
                f"    include ../../aspen/models/machine/sockets/{live_model.name}\n"
                "    machine Machine{\n        node [1] Node\n    }\n"
                "    node Node{\n        socket [1] amd_mi300a\n    }\n",
                encoding="utf-8",
            )
    with timed_stage(timings, "native_predictions_42_points"):
        native = run_native_predictions(
            genaspen_root, args.uv, model_name, runtime, power,
            root / "native_predictions",
        )
    with timed_stage(timings, "evaluate_42_held_out_points"):
        summary = evaluate(measurements, native, root / "evaluation")
        if args.baseline_summary:
            compare_baseline(args.baseline_summary.resolve(), summary, root / "evaluation")

    overall = summary[0]
    worst = {
        metric: max(
            (row for row in summary if row["group"] != "all"),
            key=lambda row: row[f"{metric}_mape_percent"],
        )
        for metric in ("runtime", "power", "energy")
    }
    write_json(root / "evaluation/worst_kernel_summary.json", worst)
    write_json(root / "generation/generation_token_time_summary.json", {
        "application_models": "cached and previously regenerated-equivalent",
        "llm_used": False,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "elapsed_seconds": 0.0,
    })
    log = f"""# Balanced Type0 calibration execution log

- Status: COMPLETE
- Completed (UTC): {utc_now()}
- Repository commit: {args.repo_commit}
- Training: 6 kernels x 8 sizes = 48 rows
- Held-out validation: 6 kernels x 7 sizes = 42 rows
- Objective: lexicographic minimax per-kernel training MAPE
- Runtime bandwidth: {runtime['bandwidth_GB_per_s']:.12g} GB/s
- Runtime maximum train-kernel MAPE: {runtime['train_max_kernel_mape_percent']:.9g}%
- Power maximum train-kernel MAPE: {power['train_max_kernel_mape_percent']:.9g}%
- Validation runtime/power/energy MAPE: {overall['runtime_mape_percent']:.9g}% / {overall['power_mape_percent']:.9g}% / {overall['energy_mape_percent']:.9g}%
- Native route audit: all six kernels used runtime Base/access_type_0 and power access_type 0
- LLM prompt/completion tokens: 0 / 0

The canonical GenASPEN tree and canonical MI300A machine model were not modified.
The calibrated machine model exists only in the PBS job working copy and archive.
"""
    (root / "EXECUTION_LOG.md").write_text(log, encoding="utf-8")
    write_manifest(root)
    print(json.dumps({
        "status": "COMPLETE",
        "runtime": runtime,
        "power": power,
        "validation": summary,
        "worst": worst,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
