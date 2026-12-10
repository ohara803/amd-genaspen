#!/usr/bin/env python3
"""Calibrate and validate MI300A Type6/Type7 runtime and power models.

Training and target rows must come from the same Sirius measurement session.
Target rows are never used for coefficient selection.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import math
import re
import shutil
import subprocess
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar


SPARSE = ("spmv", "spmm")
LULESH = (
    "fill_sig", "integrateStress", "acc_final_force", "hgc", "fb",
    "collect_final_force", "accelerationForNode",
    "applyAccelerationBoundaryConditionsForNodes", "calcVelocityForNodes",
    "calcPositionForNodes", "calcKinematicsForElems", "calcStrainRates",
    "calcMonotonicQGradientsForElems",
)
TYPE7_RUNTIME = {
    "integrateStress", "acc_final_force", "hgc", "fb",
    "collect_final_force", "applyAccelerationBoundaryConditionsForNodes",
    "calcKinematicsForElems", "calcMonotonicQGradientsForElems",
}
REGULAR_RUNTIME = set(LULESH) - TYPE7_RUNTIME
ALL_KERNELS = SPARSE + LULESH
SPARSE_TRAIN = (1_000_000, 4_000_000, 8_000_000, 16_000_000)
SPARSE_TARGET = (2_000_000, 6_000_000, 12_000_000)
LULESH_TRAIN = (96, 128, 160, 192)
LULESH_TARGET = (112, 144, 176)
FEATURE_NAMES = (
    "warps", "flops", "loads", "stores", "bytes_per_warp",
    "flops_per_warp", "arith_intensity", "store_fraction",
    "load_store_ratio",
)
COEFFICIENT_NAMES = (
    "warp", "flop", "load", "store", "bytes_per_warp",
    "flops_per_warp", "arith_intensity", "store_fraction",
    "load_store_ratio",
)
NUM = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"refusing to write empty CSV: {path}")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@contextlib.contextmanager
def timed_stage(path: Path, name: str):
    started = utc_now(); begin = time.perf_counter()
    try:
        yield
    finally:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({
                "stage": name, "started_at_utc": started,
                "ended_at_utc": utc_now(),
                "elapsed_seconds": time.perf_counter() - begin,
            }) + "\n")


def normalize_kernel(name: str) -> str:
    return name.removeprefix("lulesh_")


def parse_measurement_log(path: Path) -> list[dict]:
    rows, current = [], None
    run_re = re.compile(
        r"^\[RUN\]\s+(\S+)\s+(train|target)\s+n=(\d+)\s+iterations=(\d+)"
    )
    power_re = re.compile(
        rf"^\[POWER\]\s+mean=({NUM})\s+W\s+std=({NUM})\s+W\s+"
        rf"CV=({NUM})%\s+selected=(\d+)/(\d+)\s+quality=(\S+)"
    )
    success_re = re.compile(
        rf"^(?:SPMV|SPMM)_SUCCESS.*?avg_ms=({NUM})"
    )
    replay_re = re.compile(
        rf"^LULESH_REPLAY_SUCCESS\s+kernel=(\S+)\s+n=(\d+)\s+"
        rf"iterations=(\d+)\s+avg_ms=({NUM})"
    )

    def finish() -> None:
        nonlocal current
        if current is None:
            return
        required = ("actual_runtime_ms", "actual_power_W", "power_quality")
        missing = [name for name in required if name not in current]
        if missing:
            raise ValueError(f"{path}: incomplete row {current}; missing={missing}")
        current["actual_energy_J"] = (
            current["actual_runtime_ms"] / 1000.0 * current["actual_power_W"]
        )
        current["source"] = path.name
        rows.append(current)
        current = None

    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        match = run_re.match(line)
        if match:
            finish()
            current = {
                "kernel": normalize_kernel(match.group(1)),
                "phase": match.group(2), "n": int(match.group(3)),
                "iterations": int(match.group(4)),
            }
            continue
        if current is None:
            continue
        match = success_re.match(line)
        if match:
            current["actual_runtime_ms"] = float(match.group(1))
            continue
        match = replay_re.match(line)
        if match:
            if normalize_kernel(match.group(1)) != current["kernel"]:
                raise ValueError(f"{path}: replay kernel mismatch: {line}")
            current["actual_runtime_ms"] = float(match.group(4))
            continue
        match = power_re.match(line)
        if match:
            current.update({
                "actual_power_W": float(match.group(1)),
                "power_std_W": float(match.group(2)),
                "power_cv_percent": float(match.group(3)),
                "power_selected_samples": int(match.group(4)),
                "power_total_samples": int(match.group(5)),
                "power_quality": match.group(6),
            })
            continue
        if line.startswith("[RAW]"):
            current["raw_power_csv"] = line.split(None, 1)[1]
    finish()
    return rows


def validate_measurements(rows: list[dict]) -> None:
    expected = set()
    for kernel in SPARSE:
        expected.update((kernel, "train", n) for n in SPARSE_TRAIN)
        expected.update((kernel, "target", n) for n in SPARSE_TARGET)
    for kernel in LULESH:
        expected.update((kernel, "train", n) for n in LULESH_TRAIN)
        expected.update((kernel, "target", n) for n in LULESH_TARGET)
    actual = {(row["kernel"], row["phase"], row["n"]) for row in rows}
    if actual != expected or len(rows) != len(expected):
        raise ValueError(
            f"measurement grid mismatch; missing={sorted(expected-actual)}, "
            f"extra={sorted(actual-expected)}, rows={len(rows)}"
        )
    bad = [row for row in rows if row["power_quality"] == "INSUFFICIENT_SAMPLES"
           or row["power_cv_percent"] > 10]
    if bad:
        raise ValueError(f"invalid power measurements: {bad}")
    train = {(r["kernel"], r["n"]) for r in rows if r["phase"] == "train"}
    target = {(r["kernel"], r["n"]) for r in rows if r["phase"] == "target"}
    if train & target:
        raise ValueError("training and target sets overlap")


def replace_param_n(path: Path, n: int) -> None:
    text = path.read_text(encoding="utf-8")
    updated, count = re.subn(
        r"(?m)^(\s*param\s+n\s*=\s*).*$",
        lambda match: match.group(1) + str(n), text, count=1,
    )
    if count != 1:
        raise ValueError(f"param n not found: {path}")
    path.write_text(updated, encoding="utf-8")


def runtime_model_type(text: str, kernel: str) -> int:
    """Classify a generated model from access semantics, not kernel identity."""
    if kernel in SPARSE:
        return 6
    if kernel not in LULESH:
        raise ValueError(f"runtime route is undefined for {kernel}")
    return 7 if re.search(r"\bstride\s*\(\s*sparse\s*\)", text) else 0


def tag_model(text: str, kernel: str) -> str:
    for name in ("runtime_model_type", "power_model_type", "lulesh_regular_model"):
        text = re.sub(
            rf"(?m)^[ \t]*param[ \t]+{name}[ \t]*=.*(?:\n|$)", "", text
        )
    route = runtime_model_type(text, kernel)
    tags = []
    if kernel in SPARSE:
        tags.extend((f"   param runtime_model_type = {route}",
                     "   param power_model_type = 6"))
    else:
        tags.append("   param power_model_type = 7")
        tags.append(f"   param runtime_model_type = {route}")
        if route == 0:
            tags.append("   param lulesh_regular_model = 1")
    marker = re.search(r"(?m)^\s*param\s+cuda_logical_threads\s*=.*$", text)
    if not marker:
        raise ValueError(f"cuda_logical_threads missing for {kernel}")
    return text[:marker.end()] + "\n" + "\n".join(tags) + text[marker.end():]


def prepare_apps(source: Path, genaspen: Path, snapshot: Path) -> dict[str, Path]:
    apps = {}
    snapshot.mkdir(parents=True, exist_ok=True)
    for kernel in ALL_KERNELS:
        original = (source/kernel/"app.aspen" if kernel in SPARSE
                    else source/"lulesh"/f"{kernel}.aspen")
        if not original.is_file():
            raise FileNotFoundError(original)
        archived = snapshot/f"{kernel}.original.aspen"
        shutil.copy2(original, archived)
        destination = (genaspen/"kernels"/kernel/"app.aspen" if kernel in SPARSE
                       else genaspen/"kernels/lulesh"/f"{kernel}.aspen")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            tag_model(original.read_text(encoding="utf-8"), kernel),
            encoding="utf-8",
        )
        apps[kernel] = destination
    return apps


def machine_wrapper(model_name: str) -> str:
    return (
        f"include ../../aspen/models/machine/sockets/{model_name}.aspen\n"
        "machine Machine { node [1] Node }\n"
        "node Node { socket [1] amd_mi300a }\n"
    )


def run_tool(command: list[str], cwd: Path, timeout: int = 60) -> str:
    completed = subprocess.run(
        command, cwd=cwd, capture_output=True, text=True,
        timeout=timeout, check=False,
    )
    if completed.returncode:
        raise RuntimeError(
            f"command failed ({completed.returncode}): {command}\n"
            f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        )
    return completed.stdout


def parse_last_number(text: str) -> float:
    values = re.findall(NUM, text)
    if not values:
        raise ValueError(f"numeric result not found: {text!r}")
    return float(values[-1])


def logical_threads(kernel: str, n: int) -> float:
    if kernel in SPARSE:
        return float(n)
    if kernel in {"acc_final_force", "collect_final_force",
                  "accelerationForNode", "calcVelocityForNodes",
                  "calcPositionForNodes"}:
        return float((n + 1) ** 3)
    if kernel == "applyAccelerationBoundaryConditionsForNodes":
        return float((n + 1) ** 2)
    return float(n ** 3)


def collect_static(rows: list[dict], apps: dict[str, Path], tools: Path,
                   genaspen: Path) -> None:
    for row in rows:
        app = apps[row["kernel"]]
        replace_param_n(app, row["n"])
        for key, executable in (("flops", "flop_prediction"),
                                ("loads", "load_prediction"),
                                ("stores", "store_prediction")):
            row[key] = parse_last_number(run_tool(
                [str(tools/executable), str(app)], genaspen
            ))
        row["logical_threads"] = logical_threads(row["kernel"], row["n"])
        row["warps"] = row["logical_threads"] / 64.0
        if min(row["warps"], row["loads"], row["stores"]) <= 0:
            raise ValueError(f"invalid static feature row: {row}")


def feature_vector(row: dict, power: bool,
                   runtime_ms: float | None = None) -> np.ndarray:
    raw = np.asarray([
        row["warps"], row["flops"], row["loads"], row["stores"]
    ], dtype=float)
    if power:
        used_runtime = (runtime_ms if runtime_ms is not None
                        else row["actual_runtime_ms"])
        raw = raw / (used_runtime / 1000.0)
    total = row["loads"] + row["stores"]
    derived = np.asarray([
        total / row["warps"], row["flops"] / row["warps"],
        row["flops"] / total, row["stores"] / total,
        row["loads"] / row["stores"],
    ])
    return np.concatenate((raw, derived))


def ridge_fit(x: np.ndarray, y: np.ndarray, alpha: float) -> tuple[float, np.ndarray]:
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1.0e-15] = 1.0
    xs = (x - mean) / scale
    design = np.column_stack((np.ones(len(xs)), xs))
    weights = 1.0 / np.square(y)
    gram = design.T @ (weights[:, None] * design)
    penalty = np.eye(design.shape[1]); penalty[0, 0] = 0
    beta = np.linalg.pinv(gram + alpha * penalty) @ (design.T @ (weights * y))
    raw_coef = beta[1:] / scale
    raw_intercept = beta[0] - float(raw_coef @ mean)
    return float(raw_intercept), raw_coef


def balanced_score(rows: list[dict], actual: np.ndarray,
                   predicted: np.ndarray) -> tuple[float, dict[str, float]]:
    if np.any(~np.isfinite(predicted)) or np.any(predicted <= 0):
        return 1.0e12, {}
    grouped = defaultdict(list)
    for row, y, p in zip(rows, actual, predicted):
        grouped[row["kernel"]].append(abs(p / y - 1.0) * 100.0)
    mapes = {key: float(np.mean(value)) for key, value in grouped.items()}
    score = max(mapes.values()) + 0.25 * float(np.mean(list(mapes.values())))
    return score, mapes


def fit_balanced_ridge(rows: list[dict], target_name: str,
                       power: bool) -> dict:
    x = np.asarray([feature_vector(row, power) for row in rows])
    y = np.asarray([row[target_name] for row in rows], dtype=float)
    sizes = sorted({row["n"] for row in rows})
    candidates = np.concatenate(([0.0], np.logspace(-14, 6, 41)))
    records = []
    for alpha in candidates:
        folded = np.empty(len(rows))
        valid = True
        for size in sizes:
            train_idx = np.asarray([i for i, row in enumerate(rows) if row["n"] != size])
            test_idx = np.asarray([i for i, row in enumerate(rows) if row["n"] == size])
            try:
                intercept, coefficient = ridge_fit(x[train_idx], y[train_idx], float(alpha))
                folded[test_idx] = intercept + x[test_idx] @ coefficient
            except np.linalg.LinAlgError:
                valid = False; break
        score, mapes = balanced_score(rows, y, folded) if valid else (1.0e12, {})
        records.append({"alpha": float(alpha), "balanced_cv_score": score,
                        "cv_kernel_mape_percent": mapes})
    best = min(records, key=lambda record: record["balanced_cv_score"])
    intercept, coefficient = ridge_fit(x, y, best["alpha"])
    fitted = intercept + x @ coefficient
    score, mapes = balanced_score(rows, y, fitted)
    return {
        "intercept": intercept, "coefficients": coefficient.tolist(),
        "coefficient_names": list(COEFFICIENT_NAMES), "alpha": best["alpha"],
        "selection": "leave-one-size-out; minimize max kernel MAPE + 0.25 mean kernel MAPE",
        "cv_balanced_score": best["balanced_cv_score"],
        "cv_kernel_mape_percent": best["cv_kernel_mape_percent"],
        "training_balanced_score": score,
        "training_kernel_mape_percent": mapes,
        "training_prediction": fitted.tolist(),
        "alpha_records": records,
    }


def placeholder_machine(base: str) -> str:
    zero = {"intercept": 1.0, "coefficients": [0.0] * 9}
    return build_machine(base, zero, zero, zero, zero, 1.0)[0]


def coefficient_lines(prefix: str, model: dict, indent: str = "") -> list[str]:
    result = [f"{indent}{prefix}_intercept_ms [{model['intercept']:.17g}]"]
    result.extend(
        f"{indent}{prefix}_{name} [{value:.17g}]"
        for name, value in zip(COEFFICIENT_NAMES, model["coefficients"])
    )
    return result


def power_lines(access: int, model: dict) -> list[str]:
    result = [f"param power_intercept_{access} = {model['intercept']:.17g}"]
    result.extend(
        f"param power_{name}_{access} = {value:.17g}"
        for name, value in zip(COEFFICIENT_NAMES, model["coefficients"])
    )
    return result


def build_machine(base: str, type6_runtime: dict, type7_runtime: dict,
                  type6_power: dict, type7_power: dict,
                  regular_multiplier: float) -> tuple[str, str]:
    power_block = "\n".join(
        ["// Sirius MI300A Type6/Type7 power calibration"]
        + power_lines(6, type6_power) + power_lines(7, type7_power)
    )
    runtime_block = "\n".join(
        ["  // Sirius MI300A Type6 sparse Ridge runtime"]
        + coefficient_lines("property sparse_ridge", type6_runtime, "  ")
        + ["", "  // Sirius MI300A Type7 LULESH Ridge runtime"]
        + coefficient_lines("property lulesh_ridge", type7_runtime, "  ")
        + [f"  property lulesh_regular_multiplier [{regular_multiplier:.17g}]"]
    )
    # coefficient_lines intentionally starts with "property ..." as its prefix.
    updated = base.replace("socket amd_mi300a {", power_block + "\n\nsocket amd_mi300a {", 1)
    updated = updated.replace("  resource loads(numBytes)",
                              runtime_block + "\n\n  resource loads(numBytes)", 1)
    return updated, power_block + "\n\n" + runtime_block + "\n"


def parse_runtime(stdout: str) -> float:
    match = re.search(r"Total execution time\s*:\s*(" + NUM + r")", stdout)
    if not match:
        raise ValueError(f"runtime not found: {stdout}")
    return float(match.group(1))


def runtime_prediction(runtime_tool: Path, app: Path, mach: Path,
                       genaspen: Path) -> tuple[float, str]:
    stdout = run_tool([str(runtime_tool), str(app), str(mach)], genaspen)
    return parse_runtime(stdout), stdout


def fit_regular_multiplier(rows: list[dict], apps: dict[str, Path],
                           runtime_tool: Path, mach: Path,
                           genaspen: Path) -> tuple[dict, list[dict]]:
    predictions, records = [], []
    for row in rows:
        replace_param_n(apps[row["kernel"]], row["n"])
        value, _ = runtime_prediction(runtime_tool, apps[row["kernel"]], mach, genaspen)
        predictions.append(value)
        records.append({"kernel": row["kernel"], "n": row["n"],
                        "actual_runtime_ms": row["actual_runtime_ms"],
                        "base_runtime_ms": value})
    actual = np.asarray([row["actual_runtime_ms"] for row in rows])
    base_values = np.asarray(predictions)
    ratio = actual / base_values

    def objective(multiplier: float) -> float:
        return balanced_score(rows, actual, multiplier * base_values)[0]

    result = minimize_scalar(
        objective, bounds=(max(float(ratio.min()) / 5, 1.0e-8),
                           float(ratio.max()) * 5), method="bounded",
        options={"xatol": 1.0e-12},
    )
    if not result.success:
        raise RuntimeError(f"regular multiplier fit failed: {result.message}")
    fitted = result.x * base_values
    score, mapes = balanced_score(rows, actual, fitted)
    for record, value in zip(records, fitted):
        record["fitted_runtime_ms"] = float(value)
        record["runtime_ape_percent"] = abs(
            value / record["actual_runtime_ms"] - 1
        ) * 100
    return ({"multiplier": float(result.x), "training_balanced_score": score,
             "training_kernel_mape_percent": mapes}, records)


def prepare_machine(genaspen: Path, model_name: str, text: str,
                    apps: dict[str, Path]) -> tuple[Path, dict[str, Path]]:
    socket = genaspen/"aspen/models/machine/sockets"/f"{model_name}.aspen"
    socket.parent.mkdir(parents=True, exist_ok=True)
    socket.write_text(text, encoding="utf-8")
    mach_paths = {}
    for kernel, app in apps.items():
        mach = app.parent/"mach.aspen"
        mach.write_text(machine_wrapper(model_name), encoding="utf-8")
        mach_paths[kernel] = mach
    return socket, mach_paths


def add_native_prediction(rows: list[dict], apps: dict[str, Path],
                          mach: dict[str, Path], tools: Path,
                          genaspen: Path, output: Path) -> list[dict]:
    result, routes = [], []
    for row in rows:
        app = apps[row["kernel"]]; replace_param_n(app, row["n"])
        runtime, runtime_stdout = runtime_prediction(
            tools/"gpu_runtime_prediction", app, mach[row["kernel"]], genaspen
        )
        power_stdout = run_tool([
            str(tools/"gpu_power_prediction"), str(app), str(mach[row["kernel"]]),
            str(runtime), str(row["flops"]), str(row["loads"]), str(row["stores"]),
        ], genaspen)
        match = re.search(r"Predicted GPU power \[W\]\s*:\s*(" + NUM + r")",
                          power_stdout)
        if not match:
            raise ValueError(f"power not found: {power_stdout}")
        power = float(match.group(1)); energy = runtime / 1000.0 * power
        stem = f"{row['kernel']}_n_{row['n']}"
        (output/"raw_runtime").mkdir(parents=True, exist_ok=True)
        (output/"raw_power").mkdir(parents=True, exist_ok=True)
        (output/"raw_runtime"/f"{stem}.txt").write_text(runtime_stdout, encoding="utf-8")
        (output/"raw_power"/f"{stem}.txt").write_text(power_stdout, encoding="utf-8")
        expected_runtime_route = (
            "Type6 Ridge" if row["kernel"] in SPARSE else
            "Type7 Ridge" if row["kernel"] in TYPE7_RUNTIME else
            "LULESH regular Type0 multiplier"
        )
        expected_power_type = 6 if row["kernel"] in SPARSE else 7
        if expected_runtime_route not in runtime_stdout:
            raise RuntimeError(f"runtime route mismatch for {stem}")
        if f"Access type : {expected_power_type}" not in power_stdout:
            raise RuntimeError(f"power route mismatch for {stem}")
        record = {
            "kernel": row["kernel"], "n": row["n"],
            "runtime_ms": runtime, "power_W": power, "energy_J": energy,
            "flops": row["flops"], "loads": row["loads"],
            "stores": row["stores"],
        }
        result.append(record)
        if not any(item["kernel"] == row["kernel"] for item in routes):
            routes.append({"kernel": row["kernel"],
                           "runtime_route": expected_runtime_route,
                           "power_access_type": expected_power_type})
    write_csv(output/"predictions.csv", result)
    write_csv(output/"routing_audit.csv", routes)
    return result


def evaluate(measurements: list[dict], predictions: list[dict],
             output: Path) -> list[dict]:
    truth = {(row["kernel"], row["n"]): row for row in measurements
             if row["phase"] == "target"}
    comparisons = []
    for prediction in predictions:
        actual = truth[(prediction["kernel"], prediction["n"])]
        comparisons.append({
            "kernel": prediction["kernel"], "n": prediction["n"],
            "actual_runtime_ms": actual["actual_runtime_ms"],
            "predicted_runtime_ms": prediction["runtime_ms"],
            "runtime_ape_percent": abs(
                prediction["runtime_ms"] / actual["actual_runtime_ms"] - 1
            ) * 100,
            "actual_power_W": actual["actual_power_W"],
            "predicted_power_W": prediction["power_W"],
            "power_ape_percent": abs(
                prediction["power_W"] / actual["actual_power_W"] - 1
            ) * 100,
            "actual_energy_J": actual["actual_energy_J"],
            "predicted_energy_J": prediction["energy_J"],
            "energy_ape_percent": abs(
                prediction["energy_J"] / actual["actual_energy_J"] - 1
            ) * 100,
            "power_quality": actual["power_quality"],
        })
    write_csv(output/"end_to_end_comparison.csv", comparisons)
    groups = [("all", set(ALL_KERNELS)), ("spmv_spmm", set(SPARSE)),
              ("lulesh_all", set(LULESH))]
    groups.extend((kernel, {kernel}) for kernel in ALL_KERNELS)
    summary = []
    for name, members in groups:
        selected = [row for row in comparisons if row["kernel"] in members]
        summary.append({
            "group": name, "points": len(selected),
            "runtime_mape_percent": float(np.mean(
                [row["runtime_ape_percent"] for row in selected])),
            "power_mape_percent": float(np.mean(
                [row["power_ape_percent"] for row in selected])),
            "energy_mape_percent": float(np.mean(
                [row["energy_ape_percent"] for row in selected])),
        })
    write_csv(output/"mape_summary.csv", summary)
    return summary


def write_manifest(root: Path) -> None:
    records = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != "sha256_manifest.json":
            records.append({
                "path": path.relative_to(root).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            })
    write_json(root/"sha256_manifest.json", records)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sparse-log", required=True, type=Path)
    parser.add_argument("--lulesh-log", required=True, type=Path)
    parser.add_argument("--base-machine", required=True, type=Path)
    parser.add_argument("--app-source", required=True, type=Path)
    parser.add_argument("--genaspen-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--repo-commit", required=True)
    args = parser.parse_args()
    root = args.output_dir.resolve(); root.mkdir(parents=True, exist_ok=True)
    timings = root/"timings/stages.jsonl"
    genaspen = args.genaspen_root.resolve()
    tools = genaspen/"aspen/tools/prediction"

    with timed_stage(timings, "parse_and_validate_measurements"):
        rows = (parse_measurement_log(args.sparse_log)
                + parse_measurement_log(args.lulesh_log))
        validate_measurements(rows)
        apps = prepare_apps(args.app_source, genaspen,
                            root/"input_snapshot/app_models")
        collect_static(rows, apps, tools, genaspen)
        write_csv(root/"input_snapshot/measurement_summary.csv", rows)
        train = [row for row in rows if row["phase"] == "train"]
        target = [row for row in rows if row["phase"] == "target"]

    base_text = args.base_machine.read_text(encoding="utf-8")
    model_name = "amd_mi300a_sirius_type6_type7_balanced"
    with timed_stage(timings, "fit_runtime_models"):
        type6_rows = [row for row in train if row["kernel"] in SPARSE]
        type7_rows = [row for row in train if row["kernel"] in TYPE7_RUNTIME]
        type6_runtime = fit_balanced_ridge(
            type6_rows, "actual_runtime_ms", power=False
        )
        type7_runtime = fit_balanced_ridge(
            type7_rows, "actual_runtime_ms", power=False
        )
        placeholder, _ = build_machine(
            base_text, {"intercept": 1.0, "coefficients": [0.0] * 9},
            {"intercept": 1.0, "coefficients": [0.0] * 9},
            {"intercept": 1.0, "coefficients": [0.0] * 9},
            {"intercept": 1.0, "coefficients": [0.0] * 9}, 1.0,
        )
        _, placeholder_mach = prepare_machine(
            genaspen, model_name, placeholder, apps
        )
        regular_rows = [row for row in train if row["kernel"] in REGULAR_RUNTIME]
        regular_model, regular_fitted = fit_regular_multiplier(
            regular_rows, apps, tools/"gpu_runtime_prediction",
            placeholder_mach[regular_rows[0]["kernel"]], genaspen,
        )
        write_json(root/"calibration/type6_runtime_model.json", type6_runtime)
        write_json(root/"calibration/type7_runtime_model.json", type7_runtime)
        write_json(root/"calibration/lulesh_regular_runtime_model.json", regular_model)
        write_csv(root/"calibration/lulesh_regular_runtime_fitted.csv", regular_fitted)

    with timed_stage(timings, "fit_power_models"):
        type6_power = fit_balanced_ridge(
            type6_rows, "actual_power_W", power=True
        )
        type7_power_rows = [row for row in train if row["kernel"] in LULESH]
        type7_power = fit_balanced_ridge(
            type7_power_rows, "actual_power_W", power=True
        )
        write_json(root/"calibration/type6_power_model.json", type6_power)
        write_json(root/"calibration/type7_power_model.json", type7_power)

    with timed_stage(timings, "build_job_local_machine"):
        machine_text, parameter_block = build_machine(
            base_text, type6_runtime, type7_runtime,
            type6_power, type7_power, regular_model["multiplier"],
        )
        socket, mach = prepare_machine(genaspen, model_name, machine_text, apps)
        archived_machine = root/"machine_model"/socket.name
        archived_machine.parent.mkdir(parents=True, exist_ok=True)
        archived_machine.write_text(machine_text, encoding="utf-8")
        (root/"machine_model/parameter_block.aspen").write_text(
            parameter_block, encoding="utf-8"
        )

    with timed_stage(timings, "native_held_out_predictions"):
        predictions = add_native_prediction(
            target, apps, mach, tools, genaspen, root/"native_predictions"
        )
    with timed_stage(timings, "evaluate_held_out_targets"):
        summary = evaluate(rows, predictions, root/"evaluation")

    overall = summary[0]
    log = f"""# MI300A Type6/Type7 calibration execution log

- Status: COMPLETE
- Completed (UTC): {utc_now()}
- Repository commit: {args.repo_commit}
- Training rows: {len(train)}
- Held-out validation rows: {len(target)}
- Sparse sizes (train/target): {list(SPARSE_TRAIN)} / {list(SPARSE_TARGET)}
- LULESH sizes (train/target): {list(LULESH_TRAIN)} / {list(LULESH_TARGET)}
- Validation runtime/power/energy MAPE: {overall['runtime_mape_percent']:.9g}% / {overall['power_mape_percent']:.9g}% / {overall['energy_mape_percent']:.9g}%
- Native routes: Type6 SpMV/SpMM; Type7 LULESH irregular; Type0 plus one shared multiplier for five regular LULESH runtime kernels; Type7 all-13 LULESH power
- LLM prompt/completion tokens: 0 / 0

The canonical GenASPEN source and canonical MI300A machine model were not modified.
Both prediction patches and the calibrated machine were applied only to the job-local copy.
"""
    (root/"EXECUTION_LOG.md").write_text(log, encoding="utf-8")
    write_json(root/"generation/generation_token_time_summary.json", {
        "application_models": "cached source-audited models from staged GenASPEN",
        "llm_used": False, "prompt_tokens": 0, "completion_tokens": 0,
        "elapsed_seconds": 0.0,
    })
    write_manifest(root)
    print(json.dumps({"status": "COMPLETE", "validation": summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
