#!/usr/bin/env python3
"""Calibrate MI300A GenASPEN Type1--5 runtime and power coefficients.

Only explicitly selected stable rows are used for training.  Newly measured
and previously unused rows are held out until the final native prediction run.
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
from scipy.optimize import differential_evolution, linprog, minimize_scalar


KERNELS = (
    "gemv", "syr", "trmv", "gemm", "symm", "trmm",
    "stencil_1d", "stencil_2d", "stencil_3d", "laplace",
)
ACCESS_TYPE = {
    "gemv": 1, "syr": 1, "trmv": 1,
    "gemm": 2, "symm": 2, "trmm": 2,
    "stencil_1d": 3,
    "stencil_2d": 4, "laplace": 4,
    "stencil_3d": 5,
}
TYPE2_COEFFICIENT_NAMES = (
    "mm_xl1", "mm_xln", "mm_xs", "mem_xstream", "mm_xtri",
)
TRAIN_SIZES = {
    "gemv": (5120, 8192, 14336),
    "syr": (5120, 8192, 14336),
    "trmv": (5120, 8192, 14336),
    "gemm": (640, 1280, 2560),
    "symm": (640, 1280, 2560),
    "trmm": (640, 1280, 2560),
    "stencil_1d": (67_108_864, 268_435_456, 1_073_741_824, 2_147_483_648),
    "stencil_2d": (4096, 8192, 16384),
    "laplace": (4096, 8192, 16384),
    "stencil_3d": (300, 400, 500, 600, 700),
}
OLD_TARGET_SIZES: dict[str, tuple[int, ...]] = {}
NEW_TARGET_SIZES = {
    "gemv": (6144, 10240, 12288),
    "syr": (6144, 10240, 12288),
    "trmv": (6144, 10240, 12288),
    "gemm": (768, 1536, 3072),
    "symm": (768, 1536, 3072),
    "trmm": (768, 1536, 3072),
    "stencil_1d": (94_906_266, 189_812_531, 379_625_062, 759_250_125, 1_518_500_250),
    "stencil_2d": (6144, 12288, 24576),
    "laplace": (6144, 12288, 24576),
    "stencil_3d": (350, 450, 550, 650),
}
EXPECTED_ROUTE = {
    1: "Blas 2", 2: "Blas 3", 3: "Stencil 1d",
    4: "Stencil 2D", 5: "Stencil 3d",
}
NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"refusing to write empty CSV: {path}")
    names = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)


@contextmanager
def timed_stage(path: Path, name: str):
    started = utc_now()
    begin = time.perf_counter()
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
                "stage": name,
                "started_at_utc": started,
                "ended_at_utc": utc_now(),
                "elapsed_seconds": time.perf_counter() - begin,
                "status": status,
                "prompt_tokens": 0,
                "completion_tokens": 0,
            }) + "\n")


def parse_measurement_log(path: Path, source: str) -> list[dict]:
    run_re = re.compile(r"^\[RUN\] (\S+) (train|target) n=(\d+) iterations=(\d+)$")
    data_re = re.compile(rf"^(\S+),(\d+),(\d+),({NUMBER}),({NUMBER}),")
    mean_re = re.compile(
        rf"^\[POWER\] mean=({NUMBER}) W std=({NUMBER}) W CV=({NUMBER})% "
        r"selected=(\d+)/(\d+) quality=(\S+)$"
    )
    no_mean_re = re.compile(r"^\[POWER\] quality=(\S+)")
    rows = []
    current = None

    def finish():
        nonlocal current
        if current is not None and "actual_runtime_ms" in current:
            rows.append(current)
        current = None

    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = run_re.match(line)
        if match:
            finish()
            current = {
                "kernel": match.group(1),
                "original_phase": match.group(2),
                "n": int(match.group(3)),
                "iterations": int(match.group(4)),
                "source": source,
                "actual_power_W": None,
                "power_cv_percent": None,
                "power_quality": "MISSING",
                "raw_power_csv": "",
            }
            continue
        match = data_re.match(line)
        if match and current is not None and match.group(1) == current["kernel"]:
            if int(match.group(2)) == current["n"]:
                current["actual_runtime_ms"] = float(match.group(5))
            continue
        match = mean_re.match(line)
        if match and current is not None:
            current["actual_power_W"] = float(match.group(1))
            current["power_cv_percent"] = float(match.group(3))
            current["power_quality"] = match.group(6)
            continue
        match = no_mean_re.match(line)
        if match and current is not None:
            current["power_quality"] = match.group(1)
            continue
        if line.startswith("[RAW] ") and current is not None:
            current["raw_power_csv"] = line[6:]
            finish()
    finish()
    return [row for row in rows if row["kernel"] in KERNELS]


def select_measurements(old_a: Path, old_b: Path, new_log: Path,
                        supplemental_log: Optional[Path] = None) -> list[dict]:
    candidates = (
        parse_measurement_log(old_a, old_a.name)
        + parse_measurement_log(old_b, old_b.name)
        + parse_measurement_log(new_log, new_log.name)
        + (parse_measurement_log(supplemental_log, supplemental_log.name)
           if supplemental_log else [])
    )
    chosen: dict[tuple[str, str, int], dict] = {}
    for row in candidates:
        kernel, n = row["kernel"], row["n"]
        phase = None
        if supplemental_log and row["source"] == supplemental_log.name:
            if n in TRAIN_SIZES.get(kernel, ()):
                phase = "train"
        elif row["source"] == new_log.name:
            if kernel == "stencil_3d" and row["original_phase"] == "train":
                phase = "train"
            elif n in NEW_TARGET_SIZES.get(kernel, ()):
                phase = "target"
        elif n in TRAIN_SIZES[kernel]:
            phase = "train"
        elif n in OLD_TARGET_SIZES.get(kernel, ()):
            phase = "target"
        if phase is None:
            continue
        selected = dict(row)
        selected["phase"] = phase
        if selected["actual_power_W"] is None:
            raise ValueError(f"selected row has no plateau power: {selected}")
        selected["actual_energy_J"] = (
            selected["actual_runtime_ms"] / 1000.0 * selected["actual_power_W"]
        )
        key = (kernel, phase, n)
        if key in chosen:
            # Prefer the newly measured row; otherwise retain the first complete row.
            if row["source"] == new_log.name:
                chosen[key] = selected
        else:
            chosen[key] = selected

    expected = set()
    for kernel in KERNELS:
        expected.update((kernel, "train", n) for n in TRAIN_SIZES[kernel])
        expected.update((kernel, "target", n) for n in OLD_TARGET_SIZES.get(kernel, ()))
        expected.update((kernel, "target", n) for n in NEW_TARGET_SIZES[kernel])
    actual = set(chosen)
    if expected != actual:
        raise ValueError(
            f"measurement key mismatch; missing={sorted(expected-actual)}, "
            f"extra={sorted(actual-expected)}"
        )
    result = [chosen[key] for key in sorted(chosen)]
    return result


def static_counts(kernel: str, n: int) -> dict[str, float]:
    d = float(n)
    if kernel == "gemv":
        return {"threads": d, "flops": 2*d*d, "loads": 16*d*d, "stores": 8*d}
    if kernel == "syr":
        tri = d*(d+1)/2
        return {"threads": d, "flops": 2*tri, "loads": 24*tri, "stores": 8*tri}
    if kernel == "trmv":
        tri = d*(d+1)/2
        return {"threads": d, "flops": 2*tri, "loads": 16*tri, "stores": 8*d}
    if kernel == "gemm":
        return {"threads": d*d, "flops": 2*d**3, "loads": 16*d**3, "stores": 8*d*d}
    if kernel == "symm":
        return {"threads": d*d, "flops": 2*d**3, "loads": 16*d**3, "stores": 8*d*d}
    if kernel == "trmm":
        operations = d*d*(d+1)/2
        return {
            "threads": d*d, "flops": 2*operations,
            "loads": 16*operations, "stores": 8*d*d,
        }
    if kernel == "stencil_1d":
        interior = max(d-2, 0)
        return {"threads": d, "flops": 5*interior, "loads": 24*interior, "stores": 8*d}
    if kernel == "stencil_2d":
        interior = max(d-2, 0)**2
        return {"threads": interior, "flops": 12*interior, "loads": 72*interior, "stores": 8*interior}
    if kernel == "laplace":
        interior = max(d-2, 0)**2
        return {"threads": d*d, "flops": 9*interior, "loads": 40*interior, "stores": 8*d*d}
    if kernel == "stencil_3d":
        interior = max(d-2, 0)**3
        return {"threads": d**3, "flops": 10*interior, "loads": 56*interior, "stores": 8*d**3}
    raise KeyError(kernel)


def group_mapes(rows: list[dict], predicted: np.ndarray, actual_name: str) -> dict[str, float]:
    result = {}
    actual = np.asarray([row[actual_name] for row in rows], dtype=float)
    for kernel in sorted({row["kernel"] for row in rows}):
        idx = [i for i, row in enumerate(rows) if row["kernel"] == kernel]
        result[kernel] = float(np.mean(np.abs(predicted[idx]/actual[idx]-1))*100)
    return result


def balanced_objective(rows: list[dict], predicted: np.ndarray) -> float:
    mapes = group_mapes(rows, predicted, "actual_runtime_ms")
    values = np.asarray(list(mapes.values()))
    return float(np.max(values) + 0.05*np.mean(values))


def runtime_values(rows: list[dict], model: dict) -> np.ndarray:
    bw = model["bandwidth_B_per_s"]
    values = []
    for row in rows:
        kernel, n = row["kernel"], float(row["n"])
        logical_threads = float(row.get("logical_threads", n))
        access = ACCESS_TYPE[kernel]
        if access == 1:
            p = model["type1"]
            matrix_factor = p["mv_xl1"] + p["mv_xthread"]/logical_threads
            if kernel == "gemv":
                elements = matrix_factor*n*n + n
                seconds = elements*8/bw + n*8/bw
            else:
                tri_count = n*(n+1)/2
                if kernel == "syr":
                    # The native predictor applies the triangular serial-loop
                    # factor only when logical_threads ~= n.  Julia syr uses
                    # n*n independent work items, so its factor is one.
                    triangle = 1.0
                    elements = matrix_factor*tri_count + p["mv_xs1"]*tri_count + 2*n
                    seconds = elements*triangle*8/bw
                else:
                    triangle = max(1.0, p["mv_xtri"]/(n**p["mv_xtri_exp"]))
                    elements = matrix_factor*tri_count + n
                    seconds = elements*triangle*8/bw + n*8/bw
        elif access == 2:
            p = model["type2"]
            if kernel == "gemm":
                stride1 = n**3
                striden = n**3
                extra_stream = 0.0
                triangular_access = 0.0
            elif kernel == "trmm":
                triangular = n*n*(n+1)/2
                stride1 = triangular
                striden = triangular
                extra_stream = 0.0
                triangular_access = triangular
            else:
                lower = n*n*(n-1)/2
                upper = n*n*(n+1)/2
                stride1 = 2*lower + upper
                striden = upper
                # The first symmetric-matrix loop has two distinct stride-1
                # load streams in the same execute block.  This is the native
                # predictor's generic extra_stream_access bucket.
                extra_stream = lower
                # Both execute blocks have triangular parallelism.  This is
                # derived from their Aspen structure, not the kernel name, in
                # the native predictor.
                triangular_access = lower + upper
            elements = (
                p["mm_xl1"]*stride1
                + p["mm_xln"]*striden
                + p["mm_xs"]*n*n
                + p["mem_xstream"]*extra_stream
                + p["mm_xtri"]*triangular_access
            )
            seconds = elements*8/bw
        elif access == 3:
            interior = max(n-2, 0)
            seconds = (
                model["type3"]["stencil_1d_multiplier"]*2*interior*8/bw
                + (n-interior)*8/bw
            )
        else:
            dim = 2 if access == 4 else 3
            points = 9 if kernel == "stencil_2d" else 5 if kernel == "laplace" else 7
            p = model["stencil_constants"]
            multiplier = p["c1"]*points**p["c2"]*math.exp(p["c3"]*dim)+p["c4"]
            interior = max(n-2, 0)**dim
            seconds = multiplier*(interior*2*8)/bw
        values.append(seconds*1000.0)
    return np.asarray(values)


def fit_runtime(train: list[dict], bandwidth_bps: float) -> dict:
    model: dict = {"bandwidth_B_per_s": bandwidth_bps}
    type1 = [row for row in train if ACCESS_TYPE[row["kernel"]] == 1]

    def type1_objective(z):
        x = (math.exp(z[0]), math.exp(z[1]), math.exp(z[2]),
             math.exp(z[3]), z[4])
        candidate = dict(model)
        candidate["type1"] = {
            "mv_xl1": x[0], "mv_xs1": x[1], "mv_xthread": x[2],
            "mv_xtri": x[3], "mv_xtri_exp": x[4],
        }
        return balanced_objective(type1, runtime_values(type1, candidate))

    fit1 = differential_evolution(
        type1_objective,
        bounds=((-10, 6), (-10, 8), (5, 15), (-20, 15), (-1, 1)),
        seed=803, tol=1e-10, popsize=30, maxiter=3000,
        polish=True, workers=1, updating="immediate",
    )
    if not fit1.success:
        raise RuntimeError(f"Type1 runtime fit failed: {fit1.message}")
    model["type1"] = {
        "mv_xl1": float(math.exp(fit1.x[0])),
        "mv_xs1": float(math.exp(fit1.x[1])),
        "mv_xthread": float(math.exp(fit1.x[2])),
        "mv_xtri": float(math.exp(fit1.x[3])),
        "mv_xtri_exp": float(fit1.x[4]), "objective": float(fit1.fun),
    }

    type2 = [row for row in train if ACCESS_TYPE[row["kernel"]] == 2]

    def type2_objective(x):
        candidate = dict(model)
        candidate["type2"] = dict(zip(TYPE2_COEFFICIENT_NAMES, x))
        return balanced_objective(type2, runtime_values(type2, candidate))

    fit2 = differential_evolution(
        type2_objective,
        bounds=((0, 100), (0, 100), (0, 100_000), (0, 100), (0, 100)),
        seed=804, tol=1e-11, polish=True, workers=1, updating="immediate",
    )
    if not fit2.success:
        raise RuntimeError(f"Type2 runtime fit failed: {fit2.message}")
    model["type2"] = {
        **dict(zip(TYPE2_COEFFICIENT_NAMES, map(float, fit2.x))),
        "coefficient_names": list(TYPE2_COEFFICIENT_NAMES),
        "selection": (
            "shared five-coefficient Type2 equation with one general "
            "triangular-access term; balanced kernel MAPE"
        ),
        "objective": float(fit2.fun),
    }

    multipliers = {}
    for kernel, dim in (("stencil_1d", 1), ("stencil_2d", 2),
                        ("laplace", 2), ("stencil_3d", 3)):
        rows = [row for row in train if row["kernel"] == kernel]
        if dim == 1:
            cores = np.asarray([
                2*max(row["n"]-2, 0)*8/bandwidth_bps*1000 for row in rows
            ])
            offsets = np.asarray([
                min(row["n"], 2)*8/bandwidth_bps*1000 for row in rows
            ])
        else:
            cores = np.asarray([
                max(row["n"]-2, 0)**dim*2*8/bandwidth_bps*1000
                for row in rows
            ])
            # The native Type4/Type5 predictor has no boundary or Type2-store
            # offset.  Fit against exactly the expression used by C++.
            offsets = np.zeros(len(rows))
        actual = np.asarray([row["actual_runtime_ms"] for row in rows])
        upper = max(1.0, float(np.max(np.maximum(actual-offsets, 0)/cores))*10)
        fitted = minimize_scalar(
            lambda value: float(np.mean(np.abs((value*cores+offsets)/actual-1))),
            bounds=(1e-9, upper), method="bounded",
            options={"xatol": 1e-13},
        )
        if not fitted.success:
            raise RuntimeError(f"{kernel} multiplier fit failed: {fitted.message}")
        multipliers[kernel] = float(fitted.x)

    model["type3"] = {"stencil_1d_multiplier": multipliers["stencil_1d"]}
    matrix = np.asarray([
        [1.0, math.log(9.0), 2.0],
        [1.0, math.log(5.0), 2.0],
        [1.0, math.log(7.0), 3.0],
    ])
    vector = np.log([
        multipliers["stencil_2d"],
        multipliers["laplace"],
        multipliers["stencil_3d"],
    ])
    log_c1, c2, c3 = np.linalg.solve(matrix, vector)
    model["stencil_constants"] = {
        "c1": float(math.exp(log_c1)), "c2": float(c2),
        "c3": float(c3), "c4": 0.0,
        "fitted_multipliers": multipliers,
    }
    predictions = runtime_values(train, model)
    model["training_kernel_mape_percent"] = group_mapes(
        train, predictions, "actual_runtime_ms"
    )
    model["training_mean_kernel_mape_percent"] = float(np.mean(
        list(model["training_kernel_mape_percent"].values())
    ))
    model["training_max_kernel_mape_percent"] = float(max(
        model["training_kernel_mape_percent"].values()
    ))
    return model


def solve_power_lp(design: np.ndarray, actual: np.ndarray,
                   kernels: list[str]) -> tuple[np.ndarray, dict]:
    count, coefficient_count = design.shape
    groups = sorted(set(kernels))
    variable_count = coefficient_count + count + 1
    residual_start = coefficient_count
    max_index = variable_count - 1
    constraints, limits = [], []
    for i in range(count):
        row = np.zeros(variable_count)
        row[:coefficient_count] = design[i]/actual[i]
        row[residual_start+i] = -1
        constraints.append(row); limits.append(1)
        row = np.zeros(variable_count)
        row[:coefficient_count] = -design[i]/actual[i]
        row[residual_start+i] = -1
        constraints.append(row); limits.append(-1)
    for group in groups:
        indices = [i for i, kernel in enumerate(kernels) if kernel == group]
        row = np.zeros(variable_count)
        for i in indices:
            row[residual_start+i] = 1/len(indices)
        row[max_index] = -1
        constraints.append(row); limits.append(0)
    bounds = [(0, 1000)]*coefficient_count + [(0, None)]*count + [(0, None)]
    primary = np.zeros(variable_count); primary[max_index] = 1
    first = linprog(primary, A_ub=np.asarray(constraints), b_ub=np.asarray(limits),
                    bounds=bounds, method="highs")
    if not first.success:
        raise RuntimeError(f"power minimax LP failed: {first.message}")
    max_row = np.zeros(variable_count); max_row[max_index] = 1
    constraints2 = np.vstack([constraints, max_row])
    limits2 = np.append(limits, first.fun+1e-9)
    secondary = np.zeros(variable_count)
    secondary[residual_start:residual_start+count] = 1/count
    second = linprog(secondary, A_ub=constraints2, b_ub=limits2,
                     bounds=bounds, method="highs")
    if not second.success:
        raise RuntimeError(f"power mean-APE LP failed: {second.message}")
    return second.x[:coefficient_count], {
        "max_kernel_mape_percent": float(first.fun*100),
        "mean_row_ape_percent": float(second.fun*100),
        "solver": "scipy.optimize.linprog(method=highs)",
    }


def power_features(rows: list[dict], runtime_model: dict) -> np.ndarray:
    runtimes = runtime_values(rows, runtime_model)/1000.0
    values = []
    for row, seconds in zip(rows, runtimes):
        counts = static_counts(row["kernel"], row["n"])
        logical_threads = float(row.get("logical_threads", counts["threads"]))
        values.append([
            (logical_threads/64.0)/seconds,
            counts["flops"]/seconds,
            counts["loads"]/seconds,
            counts["stores"]/seconds,
        ])
    return np.asarray(values)


def fit_power(train: list[dict], runtime_model: dict) -> dict:
    models = {}
    for access in range(1, 6):
        rows = [row for row in train if ACCESS_TYPE[row["kernel"]] == access]
        features = power_features(rows, runtime_model)
        scale = np.maximum(np.max(np.abs(features), axis=0), 1.0)
        design = np.column_stack([np.ones(len(rows)), features/scale])
        actual = np.asarray([row["actual_power_W"] for row in rows])
        fitted, objective = solve_power_lp(
            design, actual, [row["kernel"] for row in rows]
        )
        coefficients = fitted[1:]/scale
        predicted = fitted[0]+features@coefficients
        models[str(access)] = {
            "intercept": float(fitted[0]),
            "coefficients": coefficients.tolist(),
            "coefficient_names": ["warp", "flop", "load", "store"],
            "feature_scale": scale.tolist(),
            "training_rows": len(rows),
            "training_kernel_mape_percent": group_mapes(rows, predicted, "actual_power_W"),
            "objective": objective,
        }
    return models


def direct_predictions(rows: list[dict], runtime_model: dict,
                       power_models: dict) -> list[dict]:
    runtimes = runtime_values(rows, runtime_model)
    result = []
    for row, runtime_ms in zip(rows, runtimes):
        counts = static_counts(row["kernel"], row["n"])
        seconds = runtime_ms/1000.0
        logical_threads = float(row.get("logical_threads", counts["threads"]))
        feature = np.asarray([
            (logical_threads/64.0)/seconds,
            counts["flops"]/seconds,
            counts["loads"]/seconds,
            counts["stores"]/seconds,
        ])
        power = power_models[str(ACCESS_TYPE[row["kernel"]])]
        power_w = power["intercept"]+feature@np.asarray(power["coefficients"])
        result.append({
            "kernel": row["kernel"], "n": row["n"],
            "runtime_ms": float(runtime_ms), "power_W": float(power_w),
            "energy_J": float(runtime_ms/1000.0*power_w),
            "flops": counts["flops"], "loads": counts["loads"],
            "stores": counts["stores"],
        })
    return result


def build_machine_model(base: str, runtime: dict, power: dict) -> tuple[str, str]:
    power_lines = ["// Sirius MI300A Type1--5 balanced calibration"]
    for access in range(1, 6):
        values = power[str(access)]
        power_lines.append(f"param power_intercept_{access} = {values['intercept']:.17g}")
        for name, value in zip(("warp", "flop", "load", "store"), values["coefficients"]):
            power_lines.append(f"param power_{name}_{access} = {value:.17g}")
    power_block = "\n".join(power_lines)
    updated = base.replace("socket amd_mi300a {", power_block+"\n\nsocket amd_mi300a {", 1)
    p1, p2, ps = runtime["type1"], runtime["type2"], runtime["stencil_constants"]
    if p2.get("coefficient_names") != list(TYPE2_COEFFICIENT_NAMES):
        raise ValueError("Type2 coefficients do not match the five-term equation")
    property_block = f"""  // Sirius MI300A Type1--5 runtime calibration
  property mv_xl1 [{p1['mv_xl1']:.17g}]
  property mv_xs [0]
  property mv_xs1 [{p1['mv_xs1']:.17g}]
  property mv_xthread [{p1['mv_xthread']:.17g}]
  property mv_xtri [{p1['mv_xtri']:.17g}]
  property mv_xtri_exp [{p1['mv_xtri_exp']:.17g}]

  property mm_xl1 [{p2['mm_xl1']:.17g}]
  property mm_xln [{p2['mm_xln']:.17g}]
  property mm_xs [{p2['mm_xs']:.17g}]
  property mem_xstream [{p2['mem_xstream']:.17g}]
  property mm_xtri [{p2['mm_xtri']:.17g}]

  property stencil_1d_multiplier [{runtime['type3']['stencil_1d_multiplier']:.17g}]
  property stencil_constant_1 [{ps['c1']:.17g}]
  property stencil_constant_2 [{ps['c2']:.17g}]
  property stencil_constant_3 [{ps['c3']:.17g}]
  property stencil_constant_4 [{ps['c4']:.17g}]
  property stencil_constant_5 [0]"""
    pattern = re.compile(
        r"  property mv_xl1 .*?  property stencil_constant_5 \[[^\]]+\]",
        re.S,
    )
    updated, count = pattern.subn(property_block, updated, count=1)
    if count != 1:
        raise ValueError("base machine runtime property block was not found")
    return updated, power_block+"\n\n"+property_block+"\n"


def parse_metric(stdout: str, name: str):
    match = re.search(rf"(?m)^{re.escape(name)}\s+({NUMBER})\s*$", stdout)
    return float(match.group(1)) if match else None


def prepare_native(genaspen: Path, repo: Path, model_name: str,
                   model_text: str, archive_root: Path) -> Path:
    live = genaspen/f"aspen/models/machine/sockets/{model_name}.aspen"
    live.write_text(model_text, encoding="utf-8")
    archive = archive_root/"machine_model"/live.name
    archive.parent.mkdir(parents=True, exist_ok=True)
    archive.write_text(model_text, encoding="utf-8")
    for kernel in KERNELS:
        kernel_dir = genaspen/"kernels"/kernel
        kernel_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(repo/"type1_5/cached_apps"/f"{kernel}.aspen", kernel_dir/"app.aspen")
        (kernel_dir/"mach.aspen").write_text(
            f"    include ../../aspen/models/machine/sockets/{live.name}\n"
            "    machine Machine{\n        node [1] Node\n    }\n"
            "    node Node{\n        socket [1] amd_mi300a\n    }\n",
            encoding="utf-8",
        )
    return live


def run_native(rows: list[dict], genaspen: Path, uv: str, model_name: str,
               runtime_model: dict, power_models: dict, output: Path) -> list[dict]:
    results, commands, routes = [], [], []
    runtime_binary = genaspen/"aspen/tools/prediction/gpu_runtime_prediction"
    power_binary = genaspen/"aspen/tools/prediction/gpu_power_prediction"
    for row in rows:
        kernel, n = row["kernel"], row["n"]
        command = [
            uv, "run", "--no-sync", "kernels/run_kernel_size_energy.py",
            "--aspen", "--reuse", "-f", "-l", "-s", "-r", "-p",
            "--kernel", kernel, "-n", str(n), "-mach", model_name,
        ]
        started = utc_now(); begin = time.perf_counter()
        completed = subprocess.run(
            command, cwd=genaspen, capture_output=True, text=True,
            timeout=180, check=False,
        )
        elapsed = time.perf_counter()-begin
        stem = f"{kernel}_n_{n}"
        stdout_path = output/"raw_stdout"/f"{stem}.txt"
        stderr_path = output/"raw_stderr"/f"{stem}.txt"
        stdout_path.parent.mkdir(parents=True, exist_ok=True)
        stderr_path.parent.mkdir(parents=True, exist_ok=True)
        stdout_path.write_text(completed.stdout, encoding="utf-8")
        stderr_path.write_text(completed.stderr, encoding="utf-8")
        if completed.returncode:
            raise RuntimeError(f"native prediction failed for {stem}: {completed.stderr}")
        values = {name: parse_metric(completed.stdout, name) for name in
                  ("flops", "loads", "stores", "runtime", "power_W", "energy_J")}
        if any(value is None or not math.isfinite(value) for value in values.values()):
            raise RuntimeError(f"invalid native metrics for {stem}: {values}")
        expected = static_counts(kernel, n)
        for name in ("flops", "loads", "stores"):
            if not math.isclose(values[name], expected[name], rel_tol=5e-6, abs_tol=1.0):
                raise RuntimeError(
                    f"static {name} mismatch for {stem}: {values[name]} != {expected[name]}"
                )
        direct = direct_predictions([row], runtime_model, power_models)[0]
        for name, native_name in (("runtime_ms", "runtime"), ("power_W", "power_W"),
                                  ("energy_J", "energy_J")):
            if not math.isclose(direct[name], values[native_name], rel_tol=1e-4, abs_tol=1e-7):
                raise RuntimeError(
                    f"native/direct {name} mismatch for {stem}: "
                    f"{values[native_name]} != {direct[name]}"
                )
        results.append({
            "kernel": kernel, "n": n, "runtime_ms": values["runtime"],
            "power_W": values["power_W"], "energy_J": values["energy_J"],
            "flops": values["flops"], "loads": values["loads"], "stores": values["stores"],
        })
        commands.append({
            "kernel": kernel, "n": n, "command": command,
            "started_at_utc": started, "ended_at_utc": utc_now(),
            "elapsed_seconds": elapsed, "returncode": completed.returncode,
        })
        if not any(route["kernel"] == kernel for route in routes):
            app = genaspen/"kernels"/kernel/"app.aspen"
            mach = genaspen/"kernels"/kernel/"mach.aspen"
            runtime_route = subprocess.run(
                [str(runtime_binary), str(app), str(mach)],
                capture_output=True, text=True, timeout=30, check=False,
            )
            power_route = subprocess.run(
                [str(power_binary), str(app), str(mach), str(values["runtime"]),
                 str(values["flops"]), str(values["loads"]), str(values["stores"])],
                capture_output=True, text=True, timeout=30, check=False,
            )
            route_dir = output/"routing_audit"; route_dir.mkdir(parents=True, exist_ok=True)
            (route_dir/f"{kernel}.runtime.txt").write_text(
                runtime_route.stdout+runtime_route.stderr, encoding="utf-8"
            )
            (route_dir/f"{kernel}.power.txt").write_text(
                power_route.stdout+power_route.stderr, encoding="utf-8"
            )
            access = ACCESS_TYPE[kernel]
            if runtime_route.returncode or EXPECTED_ROUTE[access] not in runtime_route.stdout:
                raise RuntimeError(f"runtime route mismatch for {kernel}")
            if power_route.returncode or f"Access type : {access}" not in power_route.stdout:
                raise RuntimeError(f"power route mismatch for {kernel}")
            routes.append({
                "kernel": kernel, "runtime_route": EXPECTED_ROUTE[access],
                "power_access_type": access, "n": n,
            })
    write_csv(output/"predictions.csv", results)
    write_csv(output/"routing_audit.csv", routes)
    with (output/"commands.jsonl").open("w", encoding="utf-8") as stream:
        for command in commands:
            stream.write(json.dumps(command)+"\n")
    return results


def evaluate(measurements: list[dict], predictions: list[dict], output: Path) -> list[dict]:
    truth = {(row["kernel"], row["n"]): row for row in measurements if row["phase"] == "target"}
    comparisons = []
    for predicted in predictions:
        actual = truth[(predicted["kernel"], predicted["n"])]
        record = {
            "kernel": predicted["kernel"], "n": predicted["n"],
            "actual_runtime_ms": actual["actual_runtime_ms"],
            "predicted_runtime_ms": predicted["runtime_ms"],
            "runtime_ape_percent": abs(predicted["runtime_ms"]/actual["actual_runtime_ms"]-1)*100,
            "actual_power_W": actual["actual_power_W"],
            "predicted_power_W": predicted["power_W"],
            "power_ape_percent": abs(predicted["power_W"]/actual["actual_power_W"]-1)*100,
            "actual_energy_J": actual["actual_energy_J"],
            "predicted_energy_J": predicted["energy_J"],
            "energy_ape_percent": abs(predicted["energy_J"]/actual["actual_energy_J"]-1)*100,
            "measurement_source": actual["source"],
            "power_quality": actual["power_quality"],
        }
        comparisons.append(record)
    write_csv(output/"end_to_end_comparison.csv", comparisons)
    summary = []
    for group in ("all", *KERNELS):
        selected = comparisons if group == "all" else [row for row in comparisons if row["kernel"] == group]
        summary.append({
            "group": group, "points": len(selected),
            "runtime_mape_percent": float(np.mean([row["runtime_ape_percent"] for row in selected])),
            "power_mape_percent": float(np.mean([row["power_ape_percent"] for row in selected])),
            "energy_mape_percent": float(np.mean([row["energy_ape_percent"] for row in selected])),
        })
    write_csv(output/"mape_summary.csv", summary)
    return summary


def write_manifest(root: Path) -> None:
    rows = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != "sha256_manifest.json":
            rows.append({
                "path": path.relative_to(root).as_posix(),
                "bytes": path.stat().st_size, "sha256": sha256(path),
            })
    write_json(root/"sha256_manifest.json", rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--old-log-a", required=True, type=Path)
    parser.add_argument("--old-log-b", required=True, type=Path)
    parser.add_argument("--new-log", required=True, type=Path)
    parser.add_argument("--supplemental-log", type=Path)
    parser.add_argument("--base-machine", required=True, type=Path)
    parser.add_argument("--old-power-root", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--repo-root", required=True, type=Path)
    parser.add_argument("--genaspen-root", type=Path)
    parser.add_argument("--uv")
    parser.add_argument("--repo-commit", default="local-preview")
    parser.add_argument("--calibration-only", action="store_true")
    args = parser.parse_args()
    root = args.output_dir.resolve(); root.mkdir(parents=True, exist_ok=True)
    timings = root/"timings/stages.jsonl"
    with timed_stage(timings, "load_and_validate_measurements"):
        measurements = select_measurements(
            args.old_log_a, args.old_log_b, args.new_log,
            args.supplemental_log,
        )
        write_csv(root/"input_snapshot/measurement_summary.csv", measurements)
        old_raw_dir = root/"input_snapshot/old_power_csv"
        old_raw_dir.mkdir(parents=True, exist_ok=True)
        for row in measurements:
            raw = Path(row["raw_power_csv"])
            generated_logs = {args.new_log.name}
            if args.supplemental_log:
                generated_logs.add(args.supplemental_log.name)
            if (not raw.is_file() and args.old_power_root
                    and row["source"] not in generated_logs):
                raw = args.old_power_root/row["kernel"]/raw.name
            if row["source"] not in generated_logs and raw.is_file():
                shutil.copy2(raw, old_raw_dir/f"{row['kernel']}_{row['phase']}_n{row['n']}_{raw.name}")
        train = [row for row in measurements if row["phase"] == "train"]
        target = [row for row in measurements if row["phase"] == "target"]
        if {(row["kernel"], row["n"]) for row in train} & {(row["kernel"], row["n"]) for row in target}:
            raise ValueError("training and target sets overlap")
    bandwidth = 3833.328781108055e9
    with timed_stage(timings, "fit_balanced_runtime"):
        runtime = fit_runtime(train, bandwidth)
        write_json(root/"calibration/runtime_model.json", runtime)
        fitted_runtime = runtime_values(train, runtime)
        write_csv(root/"calibration/runtime_training_fitted.csv", [
            {"kernel": row["kernel"], "n": row["n"],
             "actual_runtime_ms": row["actual_runtime_ms"],
             "predicted_runtime_ms": value,
             "ape_percent": abs(value/row["actual_runtime_ms"]-1)*100}
            for row, value in zip(train, fitted_runtime)
        ])
    with timed_stage(timings, "fit_balanced_power"):
        power = fit_power(train, runtime)
        write_json(root/"calibration/power_model.json", power)
    model_text, parameter_block = build_machine_model(
        args.base_machine.read_text(encoding="utf-8"), runtime, power
    )
    (root/"machine_model").mkdir(parents=True, exist_ok=True)
    (root/"machine_model/parameter_block.aspen").write_text(parameter_block, encoding="utf-8")
    preview = direct_predictions(target, runtime, power)
    preview_summary = evaluate(measurements, preview, root/"preview_evaluation")
    if args.calibration_only:
        write_manifest(root)
        print(json.dumps({"runtime": runtime, "power": power,
                          "preview": preview_summary}, indent=2))
        return 0
    if not args.genaspen_root or not args.uv:
        parser.error("native mode requires --genaspen-root and --uv")
    model_name = "amd_mi300a_sirius_type1_5_balanced"
    with timed_stage(timings, "prepare_job_local_native_models"):
        prepare_native(args.genaspen_root.resolve(), args.repo_root.resolve(),
                       model_name, model_text, root)
    with timed_stage(timings, "native_predictions"):
        native = run_native(target, args.genaspen_root.resolve(), args.uv,
                            model_name, runtime, power, root/"native_predictions")
    with timed_stage(timings, "evaluate_held_out_targets"):
        summary = evaluate(measurements, native, root/"evaluation")
    overall = summary[0]
    log = f"""# MI300A Type1--5 calibration execution log

- Status: COMPLETE
- Completed (UTC): {utc_now()}
- Repository commit: {args.repo_commit}
- Training rows: {len(train)}
- Held-out validation rows: {len(target)}
- Runtime train mean/max kernel MAPE: {runtime['training_mean_kernel_mape_percent']:.9g}% / {runtime['training_max_kernel_mape_percent']:.9g}%
- Validation runtime/power/energy MAPE: {overall['runtime_mape_percent']:.9g}% / {overall['power_mape_percent']:.9g}% / {overall['energy_mape_percent']:.9g}%
- Native route audit: Type1--5 routes verified for all ten kernels
- LLM prompt/completion tokens: 0 / 0

The canonical GenASPEN source and canonical MI300A machine model were not modified.
The Type3 multiplier patch and calibrated model were used only in the job-local copy.
"""
    (root/"EXECUTION_LOG.md").write_text(log, encoding="utf-8")
    write_json(root/"generation/generation_token_time_summary.json", {
        "application_models": "cached, source-audited models",
        "llm_used": False, "prompt_tokens": 0, "completion_tokens": 0,
        "elapsed_seconds": 0.0,
    })
    write_manifest(root)
    print(json.dumps({"status": "COMPLETE", "validation": summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
