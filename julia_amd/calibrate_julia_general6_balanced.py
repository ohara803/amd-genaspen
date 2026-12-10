#!/usr/bin/env python3
"""Balanced coefficient-only calibration for six Julia-direct MI300A models.

The application models are inputs and are never regenerated.  Training uses
only rows labelled ``train``.  Runtime minimizes the maximum per-kernel MAPE;
power then minimizes the maximum per-kernel MAPE across both power and energy.
The BLAS2 feature calculation reads ``cuda_logical_threads`` from each cached
ASPEN model so calibration uses the same denominator as the native predictor.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import re
import time
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.optimize import differential_evolution, linprog


KERNELS = ("axpy", "copy", "dot", "gemv", "syr", "trmv")
TYPE0 = ("axpy", "copy", "dot")
TYPE1 = ("gemv", "syr", "trmv")
PROFILES = {
    "axpy": (2.0, 16.0, 8.0),
    "copy": (0.0, 8.0, 8.0),
    "dot": (1.0, 16.0, 8.0),
}
NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        raw = list(csv.DictReader(stream))
    rows = []
    for source in raw:
        if source["kernel"] not in KERNELS:
            continue
        row = dict(source)
        row["n"] = int(row["n"])
        for name in ("actual_runtime_ms", "actual_power_W", "actual_energy_J"):
            row[name] = float(row[name])
            if not math.isfinite(row[name]) or row[name] <= 0:
                raise ValueError(f"invalid {name}: {row}")
        if row["phase"] not in {"train", "target"}:
            raise ValueError(f"invalid phase: {row}")
        rows.append(row)
    if {row["kernel"] for row in rows} != set(KERNELS):
        raise ValueError("measurements do not cover all six kernels")
    keys = [(row["kernel"], row["phase"], row["n"]) for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate measurement key")
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def resolve_model(root: Path, kernel: str) -> Path:
    candidates = (root / f"{kernel}_kernel.aspen", root / f"{kernel}.aspen")
    found = [path for path in candidates if path.is_file()]
    if len(found) != 1:
        raise ValueError(f"expected one cached model for {kernel}, found {found}")
    return found[0]


def safe_n_expression(expression: str) -> Callable[[float], float]:
    tree = ast.parse(expression.strip(), mode="eval")
    allowed_binary = {
        ast.Add: lambda a, b: a + b,
        ast.Sub: lambda a, b: a - b,
        ast.Mult: lambda a, b: a * b,
        ast.Div: lambda a, b: a / b,
        ast.Pow: lambda a, b: a**b,
    }
    allowed_unary = {ast.UAdd: lambda a: a, ast.USub: lambda a: -a}

    def evaluate(node: ast.AST, n: float) -> float:
        if isinstance(node, ast.Expression):
            return evaluate(node.body, n)
        if isinstance(node, ast.Name) and node.id == "n":
            return n
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in allowed_binary:
            return allowed_binary[type(node.op)](
                evaluate(node.left, n), evaluate(node.right, n)
            )
        if isinstance(node, ast.UnaryOp) and type(node.op) in allowed_unary:
            return allowed_unary[type(node.op)](evaluate(node.operand, n))
        raise ValueError(f"unsupported cuda_logical_threads expression: {expression}")

    return lambda n: float(evaluate(tree, n))


def load_thread_models(models: Path) -> tuple[dict[str, Callable[[float], float]], dict]:
    functions = {}
    audit = {}
    for kernel in KERNELS:
        path = resolve_model(models, kernel)
        text = path.read_text(encoding="utf-8")
        match = re.search(
            r"(?m)^\s*param\s+cuda_logical_threads\s*=\s*(.+?)\s*$", text
        )
        if match is None:
            raise ValueError(f"cuda_logical_threads missing: {path}")
        expression = match.group(1).split("//", 1)[0].strip()
        function = safe_n_expression(expression)
        probe = function(8192.0)
        if not math.isfinite(probe) or probe <= 0:
            raise ValueError(f"invalid logical thread expression in {path}: {expression}")
        functions[kernel] = function
        audit[kernel] = {
            "model": str(path),
            "cuda_logical_threads_expression": expression,
            "value_at_n_8192": probe,
        }
    return functions, audit


def kernel_mapes(rows: list[dict], predicted: np.ndarray, actual: str) -> dict[str, float]:
    result = {}
    actual_values = np.asarray([row[actual] for row in rows], dtype=float)
    for kernel in sorted({row["kernel"] for row in rows}):
        indices = [i for i, row in enumerate(rows) if row["kernel"] == kernel]
        result[kernel] = float(
            np.mean(np.abs(predicted[indices] / actual_values[indices] - 1.0)) * 100.0
        )
    return result


def solve_group_minimax(
    design: np.ndarray,
    actual: np.ndarray,
    kernels: list[str],
    coefficient_bounds: list[tuple[float | None, float | None]],
) -> tuple[np.ndarray, dict]:
    count, coefficient_count = design.shape
    variable_count = coefficient_count + count + 1
    residual_start = coefficient_count
    max_index = variable_count - 1
    constraints, limits = [], []
    for index in range(count):
        upper = np.zeros(variable_count)
        upper[:coefficient_count] = design[index] / actual[index]
        upper[residual_start + index] = -1.0
        constraints.append(upper)
        limits.append(1.0)
        lower = np.zeros(variable_count)
        lower[:coefficient_count] = -design[index] / actual[index]
        lower[residual_start + index] = -1.0
        constraints.append(lower)
        limits.append(-1.0)
    for kernel in sorted(set(kernels)):
        indices = [i for i, name in enumerate(kernels) if name == kernel]
        group = np.zeros(variable_count)
        for index in indices:
            group[residual_start + index] = 1.0 / len(indices)
        group[max_index] = -1.0
        constraints.append(group)
        limits.append(0.0)
    bounds = coefficient_bounds + [(0.0, None)] * count + [(0.0, None)]
    primary = np.zeros(variable_count)
    primary[max_index] = 1.0
    first = linprog(
        primary, A_ub=np.asarray(constraints), b_ub=np.asarray(limits),
        bounds=bounds, method="highs",
    )
    if not first.success:
        raise RuntimeError(f"minimax LP failed: {first.message}")
    max_row = np.zeros(variable_count)
    max_row[max_index] = 1.0
    secondary = np.zeros(variable_count)
    secondary[residual_start:residual_start + count] = 1.0 / count
    second = linprog(
        secondary,
        A_ub=np.vstack([constraints, max_row]),
        b_ub=np.append(limits, first.fun + 1e-9),
        bounds=bounds,
        method="highs",
    )
    if not second.success:
        raise RuntimeError(f"secondary LP failed: {second.message}")
    return second.x[:coefficient_count], {
        "selection": "lexicographic minimax per-kernel MAPE, then mean row APE",
        "training_max_kernel_mape_percent": float(first.fun * 100.0),
        "training_mean_row_ape_percent": float(second.fun * 100.0),
        "solver": "scipy.optimize.linprog(method=highs)",
    }


def fit_type0_runtime(train: list[dict]) -> dict:
    rows = [row for row in train if row["kernel"] in TYPE0]
    design = np.asarray([
        [((PROFILES[row["kernel"]][1] + PROFILES[row["kernel"]][2])
          * row["n"] / 1e9) / row["actual_runtime_ms"]]
        for row in rows
    ])
    inverse, objective = solve_group_minimax(
        design, np.ones(len(rows)), [row["kernel"] for row in rows], [(0.01, 10.0)]
    )
    bandwidth = 1000.0 / float(inverse[0])
    predicted = np.asarray([
        (PROFILES[row["kernel"]][1] + PROFILES[row["kernel"]][2])
        * row["n"] / (bandwidth * 1e9) * 1000.0
        for row in rows
    ])
    return {
        "structure": "runtime_ms=(loads_bytes+stores_bytes)/bw_B_per_s*1000",
        "bandwidth_GB_per_s": bandwidth,
        "bandwidth_B_per_s": bandwidth * 1e9,
        "inverse_bandwidth_ms_per_GB": float(inverse[0]),
        "training_rows": len(rows),
        "training_kernel_mape_percent": kernel_mapes(rows, predicted, "actual_runtime_ms"),
        "objective": objective,
    }


def type1_runtime_values(
    rows: list[dict], model: dict, thread_functions: dict[str, Callable[[float], float]]
) -> np.ndarray:
    bandwidth = model["bandwidth_B_per_s"]
    p = model["type1"]
    values = []
    for row in rows:
        kernel = row["kernel"]
        n = float(row["n"])
        logical_threads = thread_functions[kernel](n)
        matrix_factor = p["mv_xl1"] + p["mv_xthread"] / logical_threads
        if kernel == "gemv":
            seconds = ((matrix_factor * n * n + n) * 8.0 + n * 8.0) / bandwidth
        else:
            triangular = n * (n + 1.0) / 2.0
            triangular_factor = 1.0
            if kernel == "trmv" and math.isclose(logical_threads, n, rel_tol=0, abs_tol=1):
                triangular_factor = max(
                    1.0, p["mv_xtri"] / (n ** p["mv_xtri_exp"])
                )
            if kernel == "syr":
                weighted = (
                    matrix_factor * triangular
                    + p["mv_xs1"] * triangular
                    + 2.0 * n
                )
                seconds = weighted * triangular_factor * 8.0 / bandwidth
            else:
                weighted = matrix_factor * triangular + n
                seconds = (
                    weighted * triangular_factor * 8.0 / bandwidth
                    + n * 8.0 / bandwidth
                )
        values.append(seconds * 1000.0)
    return np.asarray(values)


def fit_type1_runtime(
    train: list[dict], bandwidth_bps: float,
    thread_functions: dict[str, Callable[[float], float]],
) -> dict:
    rows = [row for row in train if row["kernel"] in TYPE1]
    base = {"bandwidth_B_per_s": bandwidth_bps}

    def unpack(z: np.ndarray) -> dict:
        return {
            "mv_xl1": float(math.exp(z[0])),
            "mv_xs1": float(math.exp(z[1])),
            "mv_xthread": float(math.exp(z[2])),
            "mv_xtri": float(math.exp(z[3])),
            "mv_xtri_exp": float(z[4]),
        }

    def objective(z: np.ndarray) -> float:
        candidate = {**base, "type1": unpack(z)}
        predicted = type1_runtime_values(rows, candidate, thread_functions)
        mapes = np.asarray(list(kernel_mapes(rows, predicted, "actual_runtime_ms").values()))
        return float(np.max(mapes) + 0.05 * np.mean(mapes))

    fitted = differential_evolution(
        objective,
        bounds=((-10, 6), (-10, 8), (5, 15), (-20, 15), (-1, 1)),
        seed=803, tol=1e-11, popsize=30, maxiter=3000,
        polish=True, workers=1, updating="immediate",
    )
    if not fitted.success:
        raise RuntimeError(f"Type1 runtime fit failed: {fitted.message}")
    result = {**base, "type1": unpack(fitted.x)}
    predicted = type1_runtime_values(rows, result, thread_functions)
    result.update({
        "selection": "minimize max per-kernel MAPE + 0.05 * mean per-kernel MAPE",
        "training_rows": len(rows),
        "training_kernel_mape_percent": kernel_mapes(rows, predicted, "actual_runtime_ms"),
        "training_max_kernel_mape_percent": float(max(
            kernel_mapes(rows, predicted, "actual_runtime_ms").values()
        )),
        "solver": "scipy.optimize.differential_evolution",
        "solver_objective": float(fitted.fun),
    })
    return result


def static_counts(
    row: dict, thread_functions: dict[str, Callable[[float], float]]
) -> tuple[float, float, float, float]:
    kernel, n = row["kernel"], float(row["n"])
    if kernel in TYPE0:
        flops, loads, stores = PROFILES[kernel]
        return n, flops * n, loads * n, stores * n
    threads = thread_functions[kernel](n)
    triangular = n * (n + 1.0) / 2.0
    if kernel == "gemv":
        return threads, 2*n*n, 16*n*n, 8*n
    if kernel == "syr":
        return threads, 2*triangular, 24*triangular, 8*triangular
    return threads, 2*triangular, 16*triangular, 8*n


def runtime_for_row(
    row: dict, runtime0: dict, runtime1: dict,
    thread_functions: dict[str, Callable[[float], float]],
) -> float:
    if row["kernel"] in TYPE0:
        _, loads, stores = PROFILES[row["kernel"]]
        return (loads + stores) * row["n"] / runtime0["bandwidth_B_per_s"] * 1000.0
    return float(type1_runtime_values([row], runtime1, thread_functions)[0])


def fit_joint_power_energy(
    train: list[dict], kernels: tuple[str, ...], runtime0: dict, runtime1: dict,
    thread_functions: dict[str, Callable[[float], float]],
) -> dict:
    rows = [row for row in train if row["kernel"] in kernels]
    features = []
    runtimes = []
    for row in rows:
        runtime_ms = runtime_for_row(row, runtime0, runtime1, thread_functions)
        threads, flops, loads, stores = static_counts(row, thread_functions)
        seconds = runtime_ms / 1000.0
        runtimes.append(runtime_ms)
        features.append([
            (threads / 64.0) / seconds,
            flops / seconds,
            loads / seconds,
            stores / seconds,
        ])
    features_array = np.asarray(features)
    scale = np.maximum(np.max(np.abs(features_array), axis=0), 1.0)
    design = np.column_stack([np.ones(len(rows)), features_array / scale])
    count, coefficient_count = design.shape
    residual_count = 2 * count
    variable_count = coefficient_count + residual_count + 1
    max_index = variable_count - 1
    constraints, limits = [], []
    metric_names = ("power", "energy")
    for metric_index, metric in enumerate(metric_names):
        for index, row in enumerate(rows):
            if metric == "power":
                normalizer = row["actual_power_W"]
            else:
                normalizer = row["actual_energy_J"] / (runtimes[index] / 1000.0)
            residual_index = coefficient_count + metric_index * count + index
            upper = np.zeros(variable_count)
            upper[:coefficient_count] = design[index] / normalizer
            upper[residual_index] = -1.0
            constraints.append(upper)
            limits.append(1.0)
            lower = np.zeros(variable_count)
            lower[:coefficient_count] = -design[index] / normalizer
            lower[residual_index] = -1.0
            constraints.append(lower)
            limits.append(-1.0)
    for metric_index, _ in enumerate(metric_names):
        for kernel in kernels:
            indices = [i for i, row in enumerate(rows) if row["kernel"] == kernel]
            group = np.zeros(variable_count)
            for index in indices:
                group[coefficient_count + metric_index * count + index] = 1.0 / len(indices)
            group[max_index] = -1.0
            constraints.append(group)
            limits.append(0.0)
    bounds = (
        [(0.0, 1000.0)] * coefficient_count
        + [(0.0, None)] * residual_count
        + [(0.0, None)]
    )
    primary = np.zeros(variable_count)
    primary[max_index] = 1.0
    first = linprog(
        primary, A_ub=np.asarray(constraints), b_ub=np.asarray(limits),
        bounds=bounds, method="highs",
    )
    if not first.success:
        raise RuntimeError(f"power/energy minimax LP failed: {first.message}")
    max_row = np.zeros(variable_count)
    max_row[max_index] = 1.0
    secondary = np.zeros(variable_count)
    secondary[coefficient_count:coefficient_count + residual_count] = 1.0 / residual_count
    second = linprog(
        secondary,
        A_ub=np.vstack([constraints, max_row]),
        b_ub=np.append(limits, first.fun + 1e-9),
        bounds=bounds,
        method="highs",
    )
    if not second.success:
        raise RuntimeError(f"secondary power/energy LP failed: {second.message}")
    scaled = second.x[:coefficient_count]
    coefficients = scaled[1:] / scale
    predicted_power = scaled[0] + features_array @ coefficients
    predicted_energy = predicted_power * np.asarray(runtimes) / 1000.0
    return {
        "selection": (
            "lexicographic minimax over per-kernel power and energy MAPE, "
            "then mean row APE"
        ),
        "intercept": float(scaled[0]),
        "coefficients": coefficients.tolist(),
        "coefficient_names": ["warp", "flop", "load", "store"],
        "nonnegative_coefficients": True,
        "feature_scale": scale.tolist(),
        "training_rows": len(rows),
        "training_power_kernel_mape_percent": kernel_mapes(
            rows, predicted_power, "actual_power_W"
        ),
        "training_energy_kernel_mape_percent": kernel_mapes(
            rows, predicted_energy, "actual_energy_J"
        ),
        "training_max_kernel_metric_mape_percent": float(first.fun * 100.0),
        "training_mean_row_metric_ape_percent": float(second.fun * 100.0),
        "solver": "scipy.optimize.linprog(method=highs)",
    }


def replace_param(text: str, name: str, value: float) -> str:
    updated, count = re.subn(
        rf"(?m)^param\s+{re.escape(name)}\s*=.*$", f"param {name} = {value:.17g}",
        text, count=1,
    )
    if count != 1:
        raise ValueError(f"machine parameter not found exactly once: {name}")
    return updated


def replace_property(text: str, name: str, value: float) -> str:
    updated, count = re.subn(
        rf"(?m)^(\s*property\s+{re.escape(name)}\s*)\[[^\]]+\]",
        rf"\g<1>[{value:.17g}]", text, count=1,
    )
    if count != 1:
        raise ValueError(f"machine property not found exactly once: {name}")
    return updated


def build_machine(base: str, runtime0: dict, runtime1: dict,
                  power0: dict, power1: dict) -> tuple[str, list[dict]]:
    before = {}
    names = ["bw"]
    for access in (0, 1):
        names.extend(f"power_{name}_{access}" for name in ("intercept", "warp", "flop", "load", "store"))
    for name in names:
        match = re.search(rf"(?m)^param\s+{re.escape(name)}\s*=\s*({NUMBER})", base)
        if match:
            before[name] = float(match.group(1))
    for name in ("mv_xl1", "mv_xs1", "mv_xthread", "mv_xtri", "mv_xtri_exp"):
        match = re.search(rf"(?m)^\s*property\s+{name}\s*\[({NUMBER})\]", base)
        if match:
            before[name] = float(match.group(1))

    text, bw_count = re.subn(
        r"(?m)^param\s+bw\s*=.*$",
        f"param bw = {runtime0['bandwidth_GB_per_s']:.17g} * giga",
        base,
        count=1,
    )
    if bw_count != 1:
        raise ValueError("machine parameter not found exactly once: bw")
    for access, power in ((0, power0), (1, power1)):
        values = {"intercept": power["intercept"]}
        values.update(dict(zip(power["coefficient_names"], power["coefficients"])))
        for name, value in values.items():
            text = replace_param(text, f"power_{name}_{access}", value)
    for name, value in runtime1["type1"].items():
        text = replace_property(text, name, value)

    after = {
        "bw": runtime0["bandwidth_GB_per_s"],
        **{f"power_{name}_0": value for name, value in {
            "intercept": power0["intercept"],
            **dict(zip(power0["coefficient_names"], power0["coefficients"])),
        }.items()},
        **{f"power_{name}_1": value for name, value in {
            "intercept": power1["intercept"],
            **dict(zip(power1["coefficient_names"], power1["coefficients"])),
        }.items()},
        **runtime1["type1"],
    }
    comparison = [
        {"coefficient": name, "before": before.get(name, ""), "after": value}
        for name, value in after.items()
    ]
    return text, comparison


def predict_rows(rows: list[dict], runtime0: dict, runtime1: dict,
                 power0: dict, power1: dict,
                 thread_functions: dict[str, Callable[[float], float]]) -> list[dict]:
    output = []
    for row in rows:
        runtime_ms = runtime_for_row(row, runtime0, runtime1, thread_functions)
        threads, flops, loads, stores = static_counts(row, thread_functions)
        seconds = runtime_ms / 1000.0
        features = np.asarray([
            (threads / 64.0) / seconds,
            flops / seconds,
            loads / seconds,
            stores / seconds,
        ])
        power = power0 if row["kernel"] in TYPE0 else power1
        power_w = power["intercept"] + features @ np.asarray(power["coefficients"])
        energy_j = seconds * power_w
        output.append({
            "kernel": row["kernel"], "phase": row["phase"], "n": row["n"],
            "actual_runtime_ms": row["actual_runtime_ms"],
            "predicted_runtime_ms": runtime_ms,
            "runtime_ape_percent": abs(runtime_ms / row["actual_runtime_ms"] - 1.0) * 100.0,
            "actual_power_W": row["actual_power_W"],
            "predicted_power_W": float(power_w),
            "power_ape_percent": abs(power_w / row["actual_power_W"] - 1.0) * 100.0,
            "actual_energy_J": row["actual_energy_J"],
            "predicted_energy_J": float(energy_j),
            "energy_ape_percent": abs(energy_j / row["actual_energy_J"] - 1.0) * 100.0,
        })
    return output


def summarize(rows: list[dict]) -> list[dict]:
    summary = []
    for kernel in ("all", *KERNELS):
        selected = rows if kernel == "all" else [row for row in rows if row["kernel"] == kernel]
        summary.append({
            "kernel": kernel,
            "points": len(selected),
            "runtime_mape_percent": float(np.mean([row["runtime_ape_percent"] for row in selected])),
            "power_mape_percent": float(np.mean([row["power_ape_percent"] for row in selected])),
            "energy_mape_percent": float(np.mean([row["energy_ape_percent"] for row in selected])),
        })
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--measurements", required=True, type=Path)
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--base-machine", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    timings = []

    started = time.perf_counter()
    rows = read_rows(args.measurements)
    train = [row for row in rows if row["phase"] == "train"]
    target = [row for row in rows if row["phase"] == "target"]
    thread_functions, thread_audit = load_thread_models(args.models.resolve())
    timings.append({"stage": "load_inputs", "elapsed_seconds": time.perf_counter() - started,
                    "prompt_tokens": 0, "completion_tokens": 0})

    started = time.perf_counter()
    runtime0 = fit_type0_runtime(train)
    runtime1 = fit_type1_runtime(
        train, runtime0["bandwidth_B_per_s"], thread_functions
    )
    timings.append({"stage": "fit_runtime", "elapsed_seconds": time.perf_counter() - started,
                    "prompt_tokens": 0, "completion_tokens": 0})

    started = time.perf_counter()
    power0 = fit_joint_power_energy(
        train, TYPE0, runtime0, runtime1, thread_functions
    )
    power1 = fit_joint_power_energy(
        train, TYPE1, runtime0, runtime1, thread_functions
    )
    timings.append({"stage": "fit_power_energy", "elapsed_seconds": time.perf_counter() - started,
                    "prompt_tokens": 0, "completion_tokens": 0})

    machine, coefficient_comparison = build_machine(
        args.base_machine.read_text(encoding="utf-8"),
        runtime0, runtime1, power0, power1,
    )
    machine_path = output / "machine_model/amd_mi300a.general6_balanced.aspen"
    machine_path.parent.mkdir(parents=True, exist_ok=True)
    machine_path.write_text(machine, encoding="utf-8")
    write_csv(output / "calibration/coefficient_comparison.csv", coefficient_comparison)
    write_json(output / "calibration/runtime_type0.json", runtime0)
    write_json(output / "calibration/runtime_type1.json", runtime1)
    write_json(output / "calibration/power_type0.json", power0)
    write_json(output / "calibration/power_type1.json", power1)
    write_json(output / "input_snapshot/logical_threads_audit.json", thread_audit)

    train_predictions = predict_rows(
        train, runtime0, runtime1, power0, power1, thread_functions
    )
    target_predictions = predict_rows(
        target, runtime0, runtime1, power0, power1, thread_functions
    )
    write_csv(output / "calibration/training_fitted.csv", train_predictions)
    write_csv(output / "preview_evaluation/per_size.csv", target_predictions)
    preview_summary = summarize(target_predictions)
    write_csv(output / "preview_evaluation/mape_summary.csv", preview_summary)
    write_csv(output / "timings/calibration_stages.csv", timings)
    result = {
        "status": "SUCCESS",
        "application_models_regenerated": False,
        "training_policy": "phase=train only; phase=target held out",
        "runtime_type0": runtime0,
        "runtime_type1": runtime1,
        "power_type0": power0,
        "power_type1": power1,
        "preview_target_mape": preview_summary,
    }
    write_json(output / "calibration/summary.json", result)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
