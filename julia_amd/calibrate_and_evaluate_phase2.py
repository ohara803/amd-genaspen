#!/usr/bin/env python3
"""Fit one Julia/MI300A machine model and evaluate Julia and JLIR+LLM."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linprog


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader
    spec.loader.exec_module(module)
    return module


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row["n"] = int(row["n"])
        row["iterations"] = int(row["iterations"])
        for key in ("actual_runtime_ms", "actual_power_W", "actual_energy_J"):
            row[key] = float(row[key])
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def resolve_model(root: Path, kernel: str) -> Path:
    if kernel.startswith("lulesh_"):
        bare = kernel.removeprefix("lulesh_")
        names = (f"{bare}.aspen", f"{kernel}.aspen",
                 f"{bare}_kernel.aspen", f"{kernel}_kernel.aspen")
    else:
        names = (f"{kernel}_kernel.aspen", f"{kernel}.aspen")
    found = [root / name for name in names if (root / name).is_file()]
    if not found:
        raise FileNotFoundError(f"model missing for {kernel} in {root}")
    return found[0]


def run(command: list[str], cwd: Path, timeout: int = 180) -> subprocess.CompletedProcess:
    completed = subprocess.run(command, cwd=cwd, capture_output=True, text=True,
                               timeout=timeout, check=False)
    if completed.returncode:
        raise RuntimeError(
            f"command failed ({completed.returncode}): {command}\n"
            f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}")
    return completed


NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"


def parse_prediction(text: str) -> dict[str, float]:
    result = {}
    for key in ("flops", "loads", "stores", "runtime", "power_W", "energy_J"):
        values = re.findall(rf"(?m)^{re.escape(key)}\s+({NUMBER})\s*$", text)
        if not values:
            raise ValueError(f"missing {key} in prediction output")
        result[key] = float(values[-1])
    return result


def logical_threads(kernel: str, n: int) -> float:
    bare = kernel.removeprefix("lulesh_")
    if bare == "applyAccelerationBoundaryConditionsForNodes":
        return float((n + 1) ** 2)
    if bare in {
        "acc_final_force", "collect_final_force", "accelerationForNode",
        "calcVelocityForNodes", "calcPositionForNodes",
    }:
        return float((n + 1) ** 3)
    if kernel.startswith("lulesh_") or bare in {
        "fill_sig", "integrateStress", "hgc", "fb",
        "calcKinematicsForElems", "calcStrainRates",
        "calcMonotonicQGradientsForElems",
    }:
        return float(n ** 3)
    return float(n)


def fit_positive_affine_runtime(rows: list[dict]) -> tuple[dict, list[dict]]:
    """Fit nonnegative overhead + per-work-item time by mean training APE."""
    if not rows:
        raise ValueError("empty affine runtime training set")
    work = np.asarray(
        [logical_threads(row["kernel"], row["n"]) for row in rows],
        dtype=float,
    )
    actual = np.asarray([row["actual_runtime_ms"] for row in rows], dtype=float)
    scale = float(work.max())
    normalized = work / scale
    count = len(rows)
    objective = np.concatenate((np.zeros(2), np.ones(count) / count))
    constraints, limits = [], []
    for index, (x_value, y_value) in enumerate(zip(normalized, actual)):
        upper = np.zeros(2 + count)
        upper[:2] = (1.0 / y_value, x_value / y_value)
        upper[2 + index] = -1.0
        constraints.append(upper); limits.append(1.0)
        lower = np.zeros(2 + count)
        lower[:2] = (-1.0 / y_value, -x_value / y_value)
        lower[2 + index] = -1.0
        constraints.append(lower); limits.append(-1.0)
    result = linprog(
        objective,
        A_ub=np.asarray(constraints),
        b_ub=np.asarray(limits),
        bounds=[(0.0, None), (0.0, None)] + [(0.0, None)] * count,
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"affine runtime fit failed: {result.message}")
    intercept_ms = float(result.x[0])
    per_thread_ms = float(result.x[1] / scale)
    predicted = intercept_ms + per_thread_ms * work
    fitted_rows = []
    for row, work_items, value in zip(rows, work, predicted):
        fitted_rows.append({
            "kernel": row["kernel"], "n": row["n"],
            "logical_threads": int(work_items),
            "actual_runtime_ms": row["actual_runtime_ms"],
            "fitted_runtime_ms": float(value),
            "runtime_ape_percent": float(
                abs(value / row["actual_runtime_ms"] - 1.0) * 100.0
            ),
        })
    return ({
        "structure": "runtime_ms=intercept_ms+per_thread_ms*cuda_logical_threads",
        "method": "nonnegative mean-training-APE linear program",
        "intercept_ms": intercept_ms,
        "per_thread_ms": per_thread_ms,
        "training_mape_percent": float(np.mean([
            row["runtime_ape_percent"] for row in fitted_rows
        ])),
    }, fitted_rows)


def install_affine_runtime(text: str, fitted: dict, *, lulesh: bool) -> str:
    """Install an app-local affine runtime route before sparse auto-routing."""
    names = (
        "runtime_model_type", "runtime_affine_model", "runtime_intercept_ms",
        "runtime_per_thread_ms", "lulesh_regular_model",
        "lulesh_kernel_multiplier",
    )
    for name in names:
        text = re.sub(
            rf"(?m)^[ \t]*param[ \t]+{name}[ \t]*=.*(?:\n|$)", "", text
        )
    marker = re.search(
        r"(?m)^[ \t]*param[ \t]+cuda_logical_threads[ \t]*=.*$", text
    )
    if marker is None:
        raise ValueError("cuda_logical_threads missing in affine runtime app")
    params = []
    if lulesh:
        params.append("   param lulesh_regular_model = 1")
    params.extend((
        "   param runtime_affine_model = 1",
        f"   param runtime_intercept_ms = {fitted['intercept_ms']:.17g}",
        f"   param runtime_per_thread_ms = {fitted['per_thread_ms']:.17g}",
    ))
    return text[:marker.end()] + "\n" + "\n".join(params) + text[marker.end():]


def machine_wrapper() -> str:
    return ("include ../../aspen/models/machine/sockets/amd_mi300a.aspen\n"
            "machine Machine { node [1] Node }\n"
            "node Node { socket [1] amd_mi300a }\n")


GENERATION_SIZES = {
    "axpy": 759250125,
    "copy": 2147483648, "dot": 2147483648,
    "softmax": 2147483648, "gelu": 2147483648, "relu": 2147483648,
    "stencil_1d": 2147483648,
    "gemv": 14336, "syr": 14336, "trmv": 14336,
    "gemm": 3072, "symm": 3072, "trmm": 3072,
    "stencil_2d": 24576, "laplace": 24576, "stencil_3d": 700,
    "spmv": 16000000, "spmm": 16000000,
}


def static_truth(kernel: str, n: int) -> tuple[int, int, int]:
    """Source-derived FLOP/load/store bytes, matching the GH1 audit."""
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
    ne = n**3
    nn = (n+1)**3
    face = (n+1)**2
    lulesh = {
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
    if component not in lulesh:
        raise KeyError(kernel)
    return lulesh[component]


def static_ape(predicted: float, expected: float) -> float:
    if expected == 0:
        return 0.0 if predicted == 0 else float("inf")
    return abs(predicted - expected) / abs(expected) * 100.0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--genaspen", type=Path, required=True)
    parser.add_argument("--base-machine", type=Path, required=True)
    parser.add_argument("--julia-models", type=Path, required=True)
    parser.add_argument("--jlir-models", type=Path, required=True)
    parser.add_argument("--measurement", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--uv", required=True)
    parser.add_argument("--gh1-static-summary", type=Path, required=True)
    args = parser.parse_args()
    repo = args.repo.resolve(); genaspen = args.genaspen.resolve()
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(repo / "type0"), str(repo / "type1_5"), str(repo / "type6_7")]
    t0 = load_module("julia_phase2_t0", repo / "type0/calibrate_type0_balanced.py")
    t0base = load_module("julia_phase2_t0base", repo / "type0/run_type0_analysis.py")
    t15 = load_module("julia_phase2_t15", repo / "type1_5/calibrate_type1_5.py")
    t67 = load_module("julia_phase2_t67", repo / "type6_7/calibrate_type6_7.py")

    measurements = []
    for path in args.measurement:
        measurements.extend(read_csv(path))
    keys = [(r["kernel"], r["phase"], r["n"]) for r in measurements]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate measurement keys")
    if any(not math.isfinite(r[k]) or r[k] <= 0 for r in measurements
           for k in ("actual_runtime_ms", "actual_power_W", "actual_energy_J")):
        raise ValueError("invalid measurement")
    write_csv(output / "input_snapshot/combined_measurements.csv", measurements)

    type0_names = set(t0.KERNELS)
    type15_names = set(t15.KERNELS)
    type67_names = set(t67.SPARSE) | {f"lulesh_{x}" for x in t67.LULESH}
    observed = {r["kernel"] for r in measurements}
    required = type0_names | type15_names | type67_names
    if observed != required:
        raise ValueError(f"kernel coverage mismatch missing={required-observed} extra={observed-required}")

    # Type0 uses source-known operation and byte profiles, so model-generation
    # errors cannot leak into hardware-coefficient fitting.
    rows0 = []
    for row in measurements:
        if row["kernel"] not in type0_names:
            continue
        flops, loads, stores = t0.PROFILES[row["kernel"]]
        enriched = dict(row)
        enriched.update({
            "warps": row["n"] / 64.0, "flops": flops * row["n"],
            "loads_bytes": loads * row["n"], "stores_bytes": stores * row["n"],
            "bytes": (loads + stores) * row["n"],
        })
        rows0.append(enriched)
    train0 = [r for r in rows0 if r["phase"] == "train"]
    runtime0, runtime0_fit = t0.fit_balanced_runtime(train0)
    power0, power0_fit = t0.fit_balanced_power(train0, runtime0)
    write_json(output / "calibration/type0_runtime.json", runtime0)
    write_json(output / "calibration/type0_power.json", power0)
    write_csv(output / "calibration/type0_runtime_fitted.csv", runtime0_fit)
    write_csv(output / "calibration/type0_power_fitted.csv", power0_fit)
    gelu_runtime, gelu_runtime_fit = fit_positive_affine_runtime(
        [row for row in train0 if row["kernel"] == "gelu"]
    )
    write_json(output / "calibration/gelu_affine_runtime.json", gelu_runtime)
    write_csv(
        output / "calibration/gelu_affine_runtime_fitted.csv",
        gelu_runtime_fit,
    )

    rows15 = [dict(r) for r in measurements if r["kernel"] in type15_names]
    train15 = [r for r in rows15 if r["phase"] == "train"]
    runtime15 = t15.fit_runtime(train15, runtime0["bandwidth_B_per_s"])
    power15 = t15.fit_power(train15, runtime15)
    write_json(output / "calibration/type1_5_runtime.json", runtime15)
    write_json(output / "calibration/type1_5_power.json", power15)

    base_text = args.base_machine.read_text(encoding="utf-8")
    model0, block0 = t0base.build_machine_model(base_text, runtime0, power0, 64)
    model15, block15 = t15.build_machine_model(model0, runtime15, power15)

    # Type6/7 static features use the Julia-direct generated models.  The
    # resulting hardware coefficients are then held fixed for JLIR+LLM.
    apps = {}
    snapshot = output / "input_snapshot/direct_tagged_apps"
    for external in sorted(type67_names):
        internal = external.removeprefix("lulesh_")
        source = resolve_model(args.julia_models, external)
        destination = (genaspen / "kernels" / internal / "app.aspen"
                       if internal in t67.SPARSE else
                       genaspen / "kernels/lulesh" / f"{internal}.aspen")
        destination.parent.mkdir(parents=True, exist_ok=True)
        tagged = t67.tag_model(source.read_text(encoding="utf-8"), internal)
        destination.write_text(tagged, encoding="utf-8")
        snapshot.mkdir(parents=True, exist_ok=True)
        (snapshot / f"{internal}.aspen").write_text(tagged, encoding="utf-8")
        apps[internal] = destination
    rows67 = []
    for row in measurements:
        if row["kernel"] in type67_names:
            converted = dict(row); converted["kernel"] = row["kernel"].removeprefix("lulesh_")
            rows67.append(converted)
    t67.collect_static(rows67, apps, genaspen / "aspen/tools/prediction", genaspen)
    write_csv(output / "input_snapshot/type6_7_measurements_with_static.csv", rows67)
    train67 = [r for r in rows67 if r["phase"] == "train"]
    rows6 = [r for r in train67 if r["kernel"] in t67.SPARSE]
    runtime6 = t67.fit_balanced_ridge(rows6, "actual_runtime_ms", power=False)
    # A single 9-feature Type7 ridge can become negative after correcting the
    # source models because LULESH kernels span very different geometries.
    # Keep a harmless, unused Type7 block in the machine model and fit a
    # nonnegative fixed overhead plus per-work-item time for each component.
    runtime7 = {
        "intercept": 1.0,
        "coefficients": [0.0] * 9,
        "selection": "unused; per-kernel nonnegative affine runtime",
    }
    zero = {"intercept": 1.0, "coefficients": [0.0] * 9}
    placeholder, _ = t67.build_machine(model15, zero, zero, zero, zero, 1.0)
    t67.prepare_machine(
        genaspen, "amd_mi300a", placeholder, apps)
    per_kernel_runtime = {}
    regular_fit = []
    for kernel in t67.LULESH:
        kernel_rows = [r for r in train67 if r["kernel"] == kernel]
        fitted, fitted_rows = fit_positive_affine_runtime(kernel_rows)
        per_kernel_runtime[kernel] = fitted
        regular_fit.extend(fitted_rows)
        path = apps[kernel]
        path.write_text(
            install_affine_runtime(
                path.read_text(encoding="utf-8"), fitted, lulesh=True
            ),
            encoding="utf-8",
        )
    regular = {
        "mode": "per-application nonnegative affine runtime",
        "per_kernel": per_kernel_runtime,
    }
    power6 = t67.fit_balanced_ridge(rows6, "actual_power_W", power=True)
    power7_rows = [r for r in train67 if r["kernel"] in t67.LULESH]
    power7 = t67.fit_balanced_ridge(power7_rows, "actual_power_W", power=True)
    for name, value in (("type6_runtime", runtime6), ("type7_runtime", runtime7),
                        ("lulesh_regular_runtime", regular),
                        ("type6_power", power6), ("type7_power", power7)):
        write_json(output / f"calibration/{name}.json", value)
    write_csv(output / "calibration/lulesh_regular_runtime_fitted.csv", regular_fit)

    final_machine, block67 = t67.build_machine(
        model15, runtime6, runtime7, power6, power7, 1.0)
    machine_path = genaspen / "aspen/models/machine/sockets/amd_mi300a.aspen"
    machine_path.write_text(final_machine, encoding="utf-8")
    (output / "machine_model").mkdir(parents=True, exist_ok=True)
    (output / "machine_model/amd_mi300a.aspen").write_text(final_machine, encoding="utf-8")
    (output / "machine_model/parameter_blocks.aspen").write_text(
        block0 + "\n" + block15 + "\n" + block67, encoding="utf-8")

    # Tag the Type6/7 models in both method directories, preserving originals
    # in the generation archives.
    for model_root in (args.julia_models, args.jlir_models):
        for external in sorted(type67_names):
            internal = external.removeprefix("lulesh_")
            path = resolve_model(model_root, external)
            text = path.read_text(encoding="utf-8")
            if "power_model_type" not in text:
                text = t67.tag_model(text, internal)
            if internal in t67.LULESH:
                text = install_affine_runtime(
                    text, per_kernel_runtime[internal], lulesh=True
                )
            path.write_text(text, encoding="utf-8")
    for model_root in (args.julia_models, args.jlir_models):
        path = resolve_model(model_root, "gelu")
        path.write_text(
            install_affine_runtime(
                path.read_text(encoding="utf-8"), gelu_runtime, lulesh=False
            ),
            encoding="utf-8",
        )

    predictions = []
    timing_rows = []
    target = [r for r in measurements if r["phase"] == "target"]
    scripts = {"julia": "kernels/run_kernel_size_energy_julia.py",
               "jlir_llm": "kernels/run_kernel_size_energy_jlir.py"}
    for method, script in scripts.items():
        for row in target:
            started = time.perf_counter()
            completed = run([
                args.uv, "run", "--no-sync", script, "--aspen", "--reuse",
                "-f", "-l", "-s", "-r", "-p", "--kernel", row["kernel"],
                "-n", str(row["n"]), "-mach", "amd_mi300a",
            ], genaspen)
            elapsed = time.perf_counter() - started
            stem = f"{method}_{row['kernel']}_n{row['n']}"
            raw = output / "predictions/raw"
            raw.mkdir(parents=True, exist_ok=True)
            (raw / f"{stem}.stdout.txt").write_text(completed.stdout, encoding="utf-8")
            (raw / f"{stem}.stderr.txt").write_text(completed.stderr, encoding="utf-8")
            metrics = parse_prediction(completed.stdout)
            predictions.append({"method": method, "kernel": row["kernel"],
                                "n": row["n"], **metrics})
            timing_rows.append({"stage": "predict", "method": method,
                                "kernel": row["kernel"], "n": row["n"],
                                "elapsed_seconds": elapsed})
    write_csv(output / "predictions/predictions.csv", predictions)
    write_csv(output / "timings/prediction_commands.csv", timing_rows)

    # GH1 audits one generated model per kernel at the generation size.  Run
    # the same audit through the native prediction path on MI300A so this also
    # verifies that every generated model parses and evaluates on AMD.
    static_rows = []
    for method, script in scripts.items():
        for kernel in sorted(required):
            n = 192 if kernel.startswith("lulesh_") else GENERATION_SIZES[kernel]
            expected_flops, expected_loads, expected_stores = static_truth(kernel, n)
            started = time.perf_counter()
            completed = run([
                args.uv, "run", "--no-sync", script, "--aspen", "--reuse",
                "-f", "-l", "-s", "-r", "-p", "--kernel", kernel,
                "-n", str(n), "-mach", "amd_mi300a",
            ], genaspen)
            elapsed = time.perf_counter() - started
            metrics = parse_prediction(completed.stdout)
            flop_ape = static_ape(metrics["flops"], expected_flops)
            predicted_mop = metrics["loads"] + metrics["stores"]
            expected_mop = expected_loads + expected_stores
            mop_ape = static_ape(predicted_mop, expected_mop)
            static_rows.append({
                "method": method, "kernel": kernel, "n": n,
                "status": "EXACT" if flop_ape == 0 and mop_ape == 0 else "MISMATCH",
                "predicted_flops": metrics["flops"], "expected_flops": expected_flops,
                "flop_ape_percent": flop_ape,
                "predicted_loads": metrics["loads"], "expected_loads": expected_loads,
                "predicted_stores": metrics["stores"], "expected_stores": expected_stores,
                "predicted_mop": predicted_mop, "expected_mop": expected_mop,
                "mop_ape_percent": mop_ape,
            })
            timing_rows.append({"stage": "static_audit", "method": method,
                                "kernel": kernel, "n": n,
                                "elapsed_seconds": elapsed})
            raw = output / "static_audit/raw"
            raw.mkdir(parents=True, exist_ok=True)
            stem = f"{method}_{kernel}_n{n}"
            (raw / f"{stem}.stdout.txt").write_text(completed.stdout, encoding="utf-8")
            (raw / f"{stem}.stderr.txt").write_text(completed.stderr, encoding="utf-8")
    write_csv(output / "static_audit/per_model.csv", static_rows)
    write_csv(output / "timings/prediction_commands.csv", timing_rows)
    static_summary = []
    for method in scripts:
        selected = [r for r in static_rows if r["method"] == method]
        static_summary.append({
            "system": "sirius_mi300a",
            "variant": f"amd_gpt_oss_120b_plus_gh1_fallback_{method}",
            "exact": sum(r["status"] == "EXACT" for r in selected),
            "mismatch": sum(r["status"] == "MISMATCH" for r in selected),
            "error": 0,
            "flop_mape_percent_valid": np.mean([r["flop_ape_percent"] for r in selected]),
            "mop_mape_percent_valid": np.mean([r["mop_ape_percent"] for r in selected]),
        })
    write_csv(output / "static_audit/amd_summary.csv", static_summary)
    with args.gh1_static_summary.open(newline="", encoding="utf-8") as stream:
        gh1_summary = list(csv.DictReader(stream))
    comparison = static_summary + gh1_summary
    write_csv(output / "static_audit/amd_vs_gh1_summary.csv", comparison)

    truth = {(r["kernel"], r["n"]): r for r in target}
    comparisons = []
    for pred in predictions:
        actual = truth[(pred["kernel"], pred["n"])]
        item = {"method": pred["method"], "kernel": pred["kernel"], "n": pred["n"]}
        for metric, actual_key, pred_key in (
            ("runtime", "actual_runtime_ms", "runtime"),
            ("power", "actual_power_W", "power_W"),
            ("energy", "actual_energy_J", "energy_J"),
        ):
            item[f"actual_{metric}"] = actual[actual_key]
            item[f"predicted_{metric}"] = pred[pred_key]
            item[f"{metric}_ape_percent"] = abs(pred[pred_key] / actual[actual_key] - 1) * 100
        comparisons.append(item)
    write_csv(output / "evaluation/per_size.csv", comparisons)
    summary = []
    for method in scripts:
        method_rows = [r for r in comparisons if r["method"] == method]
        for kernel in ("all", *sorted(required)):
            selected = method_rows if kernel == "all" else [r for r in method_rows if r["kernel"] == kernel]
            summary.append({
                "method": method, "kernel": kernel, "points": len(selected),
                "runtime_mape_percent": np.mean([r["runtime_ape_percent"] for r in selected]),
                "power_mape_percent": np.mean([r["power_ape_percent"] for r in selected]),
                "energy_mape_percent": np.mean([r["energy_ape_percent"] for r in selected]),
            })
    write_csv(output / "evaluation/mape_summary.csv", summary)
    print(json.dumps({"status": "SUCCESS", "mape": summary,
                      "static_mape": static_summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
