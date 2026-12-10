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


def fit_shared_minimax_model(
    rows: list[dict], target: str, *, power: bool, t67,
    signed: bool = False, minimum_prediction_fraction: float = 0.0,
) -> tuple[dict, list[dict]]:
    """Fit one shared model while limiting the worst per-kernel MAPE."""
    if not rows:
        raise ValueError("empty shared-model training set")
    features = np.vstack([
        t67.feature_vector(row, power=power) for row in rows
    ])
    scale = np.max(np.abs(features), axis=0)
    scale[scale <= 0.0] = 1.0
    design = np.column_stack((np.ones(len(rows)), features / scale))
    actual = np.asarray([row[target] for row in rows], dtype=float)
    kernels = sorted({row["kernel"] for row in rows})
    kernel_index = {name: index for index, name in enumerate(kernels)}
    weight_count = design.shape[1]
    error_start = weight_count
    group_start = error_start + len(rows)
    max_index = group_start + len(kernels)
    variable_count = max_index + 1
    objective = np.zeros(variable_count)
    objective[max_index] = 1.0
    objective[group_start:max_index] = 0.25 / len(kernels)
    constraints, limits = [], []
    for index, (vector, value) in enumerate(zip(design, actual)):
        upper = np.zeros(variable_count)
        upper[:weight_count] = vector / value
        upper[error_start + index] = -1.0
        constraints.append(upper); limits.append(1.0)
        lower = np.zeros(variable_count)
        lower[:weight_count] = -vector / value
        lower[error_start + index] = -1.0
        constraints.append(lower); limits.append(-1.0)
        if signed and minimum_prediction_fraction > 0.0:
            positive = np.zeros(variable_count)
            positive[:weight_count] = -vector
            constraints.append(positive)
            limits.append(-minimum_prediction_fraction * value)
    for kernel in kernels:
        members = [
            index for index, row in enumerate(rows) if row["kernel"] == kernel
        ]
        group = np.zeros(variable_count)
        for index in members:
            group[error_start + index] = 1.0 / len(members)
        group[group_start + kernel_index[kernel]] = -1.0
        constraints.append(group); limits.append(0.0)
        maximum = np.zeros(variable_count)
        maximum[group_start + kernel_index[kernel]] = 1.0
        maximum[max_index] = -1.0
        constraints.append(maximum); limits.append(0.0)
    coefficient_bounds = (
        [(None, None)] * weight_count if signed
        else [(0.0, None)] * weight_count
    )
    result = linprog(
        objective,
        A_ub=np.asarray(constraints),
        b_ub=np.asarray(limits),
        bounds=coefficient_bounds + [(0.0, None)] * (variable_count-weight_count),
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"shared-model fit failed: {result.message}")
    scaled = result.x[:weight_count]
    intercept = float(scaled[0])
    coefficients = scaled[1:] / scale
    predicted = intercept + features @ coefficients
    metric = target.removeprefix("actual_")
    mapes = {}
    for kernel in kernels:
        indices = [i for i, row in enumerate(rows) if row["kernel"] == kernel]
        mapes[kernel] = float(np.mean([
            abs(predicted[i] / actual[i] - 1.0) * 100.0 for i in indices
        ]))
    fitted_rows = []
    for row, expected, value in zip(rows, actual, predicted):
        fitted_rows.append({
            "kernel": row["kernel"], "n": row["n"],
            f"actual_{metric}": float(expected),
            f"fitted_{metric}": float(value),
            "ape_percent": float(abs(value / expected - 1.0) * 100.0),
        })
    return ({
        "intercept": intercept,
        "coefficients": coefficients.tolist(),
        "coefficient_names": list(t67.COEFFICIENT_NAMES),
        "selection": (
            "shared signed minimax-kernel-MAPE linear program"
            if signed else
            "shared nonnegative minimax-kernel-MAPE linear program"
        ),
        "minimum_training_prediction_fraction": minimum_prediction_fraction,
        "training_kernel_mape_percent": mapes,
        "training_max_kernel_mape_percent": float(max(mapes.values())),
        "training_mean_kernel_mape_percent": float(np.mean(list(mapes.values()))),
    }, fitted_rows)


def force_runtime_model_type(text: str, model_type: int) -> str:
    """Install one type-level runtime route without kernel-specific coefficients."""
    for name in (
        "runtime_model_type", "runtime_affine_model", "runtime_intercept_ms",
        "runtime_per_thread_ms", "lulesh_regular_model",
        "lulesh_kernel_multiplier",
    ):
        text = re.sub(
            rf"(?m)^[ \t]*param[ \t]+{name}[ \t]*=.*(?:\n|$)", "", text
        )
    marker = re.search(
        r"(?m)^[ \t]*param[ \t]+cuda_logical_threads[ \t]*=.*$", text
    )
    if marker is None:
        raise ValueError("cuda_logical_threads missing for runtime model route")
    return (
        text[:marker.end()]
        + f"\n   param runtime_model_type = {model_type}"
        + text[marker.end():]
    )


def install_type0_flop_property(text: str, seconds_per_flop: float) -> str:
    """Install the one general Type0 arithmetic-time machine property."""
    line = (
        "  property type0_flop_seconds_per_flop "
        f"[{seconds_per_flop:.17g}]"
    )
    pattern = (
        r"(?m)^\s*property\s+type0_flop_seconds_per_flop"
        r"\s+\[[^\]]+\]\s*$"
    )
    if re.search(pattern, text):
        return re.sub(pattern, line, text, count=1)
    marker = re.search(
        r"(?m)^\s*property\s+bandwidth\s+\[bw\]\s*$", text
    )
    if not marker:
        raise ValueError("memory bandwidth property not found")
    return text[:marker.end()] + "\n" + line + text[marker.end():]


def install_type2_triangular_property(text: str, value: float) -> str:
    """Install the general Type2 triangular-access coefficient."""
    line = f"  property mm_xtri [{value:.17g}]"
    pattern = r"(?m)^\s*property\s+mm_xtri\s+\[[^\]]+\]\s*$"
    if re.search(pattern, text):
        return re.sub(pattern, line, text, count=1)
    marker = re.search(
        r"(?m)^\s*property\s+mem_xstream\s+\[[^\]]+\]\s*$", text
    )
    if not marker:
        raise ValueError("Type2 mem_xstream property not found")
    return text[:marker.end()] + "\n" + line + text[marker.end():]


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
    parser.add_argument("--jlir-models", type=Path)
    parser.add_argument("--julia-only", action="store_true")
    parser.add_argument("--baseline-machine", type=Path)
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
    g6 = load_module(
        "julia_phase2_general6",
        repo / "julia_amd/calibrate_julia_general6_balanced.py",
    )
    if not args.julia_only and args.jlir_models is None:
        parser.error("--jlir-models is required unless --julia-only is selected")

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

    # Julia source truth differs from the legacy HIP profile for dot and
    # softmax.  Keep calibration on the unchanged Julia source semantics.
    t0.PROFILES.update({
        "dot": (1.0, 16.0, 8.0),
        "softmax": (3.0, 8.0, 8.0),
    })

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

    thread_functions, thread_audit = g6.load_thread_models(args.julia_models)
    write_json(output / "input_snapshot/logical_threads_audit.json", thread_audit)
    rows15 = [dict(r) for r in measurements if r["kernel"] in type15_names]
    for row in rows15:
        function = thread_functions.get(row["kernel"])
        if function is not None:
            row["logical_threads"] = function(float(row["n"]))
    train15 = [r for r in rows15 if r["phase"] == "train"]
    runtime15 = t15.fit_runtime(train15, runtime0["bandwidth_B_per_s"])
    power15 = t15.fit_power(train15, runtime15)
    write_json(output / "calibration/type1_5_runtime.json", runtime15)
    write_json(output / "calibration/type1_5_power.json", power15)

    base_text = args.base_machine.read_text(encoding="utf-8")
    model0, block0 = t0base.build_machine_model(base_text, runtime0, power0, 64)
    model0 = install_type0_flop_property(
        model0, runtime0["flop_time_seconds_per_flop"]
    )
    block0 += (
        "\nproperty type0_flop_seconds_per_flop "
        f"[{runtime0['flop_time_seconds_per_flop']:.17g}]"
    )
    model15, block15 = t15.build_machine_model(model0, runtime15, power15)

    # Type6/7 static features use the Julia-direct generated models.  The
    # resulting hardware coefficients are then held fixed for JLIR+LLM.
    apps = {}
    runtime_routes = {}
    snapshot = output / "input_snapshot/direct_tagged_apps"
    for external in sorted(type67_names):
        internal = external.removeprefix("lulesh_")
        source = resolve_model(args.julia_models, external)
        destination = (genaspen / "kernels" / internal / "app.aspen"
                       if internal in t67.SPARSE else
                       genaspen / "kernels/lulesh" / f"{internal}.aspen")
        destination.parent.mkdir(parents=True, exist_ok=True)
        tagged = t67.tag_model(source.read_text(encoding="utf-8"), internal)
        runtime_routes[internal] = t67.runtime_model_type(tagged, internal)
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
    runtime7_rows = [
        r for r in train67 if runtime_routes[r["kernel"]] == 7
    ]
    regular_runtime_rows = [
        r for r in train67 if runtime_routes[r["kernel"]] == 0
    ]
    if {r["kernel"] for r in runtime7_rows} != set(t67.TYPE7_RUNTIME):
        raise ValueError(
            "generated access semantics do not reproduce the expected "
            f"LULESH runtime split: {runtime_routes}"
        )
    if {r["kernel"] for r in regular_runtime_rows} != set(t67.REGULAR_RUNTIME):
        raise ValueError(f"invalid regular LULESH runtime split: {runtime_routes}")
    runtime7, runtime7_fit = fit_shared_minimax_model(
        runtime7_rows, "actual_runtime_ms", power=False, t67=t67,
        signed=True, minimum_prediction_fraction=0.2,
    )
    power6 = t67.fit_balanced_ridge(rows6, "actual_power_W", power=True)
    power7_rows = [r for r in train67 if r["kernel"] in t67.LULESH]
    power7, power7_fit = fit_shared_minimax_model(
        power7_rows, "actual_power_W", power=True, t67=t67
    )
    for name, value in (("type6_runtime", runtime6), ("type7_runtime", runtime7),
                        ("type6_power", power6), ("type7_power", power7)):
        write_json(output / f"calibration/{name}.json", value)
    write_csv(output / "calibration/type7_runtime_fitted.csv", runtime7_fit)
    write_csv(output / "calibration/type7_power_fitted.csv", power7_fit)

    final_machine, block67 = t67.build_machine(
        model15, runtime6, runtime7, power6, power7, 1.0)
    machine_path, _ = t67.prepare_machine(
        genaspen, "amd_mi300a", final_machine, apps
    )
    (output / "machine_model").mkdir(parents=True, exist_ok=True)
    (output / "machine_model/amd_mi300a.aspen").write_text(final_machine, encoding="utf-8")
    (output / "machine_model/parameter_blocks.aspen").write_text(
        block0 + "\n" + block15 + "\n" + block67, encoding="utf-8")

    # Tag the Type6/7 models in the selected method directories, preserving
    # originals in the generation archives.
    model_roots = [args.julia_models]
    if not args.julia_only:
        model_roots.append(args.jlir_models)
    for model_root in model_roots:
        for external in sorted(type0_names):
            path = resolve_model(model_root, external)
            path.write_text(
                force_runtime_model_type(
                    path.read_text(encoding="utf-8"), 0
                ),
                encoding="utf-8",
            )
        for external in sorted(type67_names):
            internal = external.removeprefix("lulesh_")
            path = resolve_model(model_root, external)
            path.write_text(
                t67.tag_model(path.read_text(encoding="utf-8"), internal),
                encoding="utf-8",
            )

    predictions = []
    timing_rows = []
    target = [r for r in measurements if r["phase"] == "target"]
    scripts = {"julia": "kernels/run_kernel_size_energy_julia.py"}
    if not args.julia_only:
        scripts["jlir_llm"] = "kernels/run_kernel_size_energy_jlir.py"
    machine_passes = []
    if args.baseline_machine:
        machine_passes.append(
            (
                "baseline",
                install_type2_triangular_property(
                    install_type0_flop_property(
                        args.baseline_machine.read_text(encoding="utf-8"), 0.0
                    ),
                    0.0,
                ),
            )
        )
    machine_passes.append(("calibrated", final_machine))
    for calibration, machine_text in machine_passes:
        t67.prepare_machine(genaspen, "amd_mi300a", machine_text, apps)
        for method, script in scripts.items():
            for row in target:
                started = time.perf_counter()
                completed = run([
                    args.uv, "run", "--no-sync", script, "--aspen", "--reuse",
                    "-f", "-l", "-s", "-r", "-p", "--kernel", row["kernel"],
                    "-n", str(row["n"]), "-mach", "amd_mi300a",
                ], genaspen)
                elapsed = time.perf_counter() - started
                stem = f"{calibration}_{method}_{row['kernel']}_n{row['n']}"
                raw = output / "predictions/raw"
                raw.mkdir(parents=True, exist_ok=True)
                (raw / f"{stem}.stdout.txt").write_text(completed.stdout, encoding="utf-8")
                (raw / f"{stem}.stderr.txt").write_text(completed.stderr, encoding="utf-8")
                metrics = parse_prediction(completed.stdout)
                predictions.append({
                    "calibration": calibration, "method": method,
                    "kernel": row["kernel"], "n": row["n"], **metrics,
                })
                timing_rows.append({
                    "stage": "predict", "calibration": calibration,
                    "method": method, "kernel": row["kernel"], "n": row["n"],
                    "elapsed_seconds": elapsed,
                })
    # Static audit is independent of coefficient choice; leave the calibrated
    # machine installed for the audit and archive.
    t67.prepare_machine(genaspen, "amd_mi300a", final_machine, apps)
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
            if flop_ape == 0 and mop_ape == 0:
                static_status = "EXACT"
            elif max(flop_ape, mop_ape) <= 0.001:
                static_status = "ROUNDING_ONLY"
            else:
                static_status = "MISMATCH"
            static_rows.append({
                "method": method, "kernel": kernel, "n": n,
                "status": static_status,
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
            "variant": f"amd_general_instruction_{method}",
            "exact": sum(r["status"] == "EXACT" for r in selected),
            "rounding_only": sum(r["status"] == "ROUNDING_ONLY" for r in selected),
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
        item = {
            "calibration": pred["calibration"], "method": pred["method"],
            "kernel": pred["kernel"], "n": pred["n"],
        }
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
    remaining = required - set(g6.KERNELS)
    group_sets = [("all", required), ("remaining_all", remaining)]
    group_sets.extend((kernel, {kernel}) for kernel in sorted(required))
    for calibration, _ in machine_passes:
        for method in scripts:
            method_rows = [
                r for r in comparisons
                if r["method"] == method and r["calibration"] == calibration
            ]
            for group, members in group_sets:
                selected = [r for r in method_rows if r["kernel"] in members]
                summary.append({
                    "calibration": calibration, "method": method,
                    "kernel": group, "points": len(selected),
                    "runtime_mape_percent": np.mean([
                        r["runtime_ape_percent"] for r in selected
                    ]),
                    "power_mape_percent": np.mean([
                        r["power_ape_percent"] for r in selected
                    ]),
                    "energy_mape_percent": np.mean([
                        r["energy_ape_percent"] for r in selected
                    ]),
                })
    write_csv(output / "evaluation/mape_summary.csv", summary)
    balance = []
    for calibration, _ in machine_passes:
        for method in scripts:
            kernel_rows = [
                row for row in summary
                if row["calibration"] == calibration
                and row["method"] == method
                and row["kernel"] in required
            ]
            for scope, members in (("all", required), ("remaining", remaining)):
                scoped = [row for row in kernel_rows if row["kernel"] in members]
                for metric in ("runtime", "power", "energy"):
                    worst = max(
                        scoped, key=lambda row: row[f"{metric}_mape_percent"]
                    )
                    aggregate = next(
                        row for row in summary
                        if row["calibration"] == calibration
                        and row["method"] == method
                        and row["kernel"] == (
                            "all" if scope == "all" else "remaining_all"
                        )
                    )
                    balance.append({
                        "calibration": calibration, "method": method,
                        "scope": scope, "metric": metric,
                        "overall_mape_percent": aggregate[f"{metric}_mape_percent"],
                        "max_kernel_mape_percent": worst[f"{metric}_mape_percent"],
                        "worst_kernel": worst["kernel"],
                    })
    write_csv(output / "evaluation/balance_summary.csv", balance)
    if args.baseline_machine:
        indexed = {
            (row["calibration"], row["method"], row["kernel"]): row
            for row in summary
        }
        delta = []
        for method in scripts:
            for group, _ in group_sets:
                before = indexed[("baseline", method, group)]
                after = indexed[("calibrated", method, group)]
                item = {"method": method, "kernel": group, "points": after["points"]}
                for metric in ("runtime", "power", "energy"):
                    old = before[f"{metric}_mape_percent"]
                    new = after[f"{metric}_mape_percent"]
                    item[f"baseline_{metric}_mape_percent"] = old
                    item[f"calibrated_{metric}_mape_percent"] = new
                    item[f"change_{metric}_mape_points"] = new - old
                delta.append(item)
        write_csv(output / "evaluation/baseline_vs_calibrated.csv", delta)
    print(json.dumps({"status": "SUCCESS", "mape": summary,
                      "balance": balance,
                      "static_mape": static_summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
