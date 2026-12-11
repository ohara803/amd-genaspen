#!/usr/bin/env python3
"""Calibrate and validate MI300A runtime/power on selected size ranges."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linprog, minimize_scalar


ROOT = Path(__file__).resolve().parents[1]
for module_root in (ROOT, ROOT / "type0", ROOT / "type1_5", ROOT / "type6_7",
                    ROOT / "power_recalibration_actual_train"):
    sys.path.insert(0, str(module_root))

from type0 import calibrate_type0_balanced as t0
from type1_5 import calibrate_type1_5 as t15
from type6_7 import calibrate_type6_7 as t67
from power_recalibration_actual_train import recalibrate_type0_5_actual_runtime as actual_fit


TYPE0_TRAIN = (4_194_304, 8_388_608, 16_777_216, 67_108_864,
               268_435_456, 536_870_912, 1_073_741_824, 2_147_483_648)
TYPE0_TARGET = (23_726_566, 94_906_266, 759_250_125)
JULIA_AXPY_TRAIN = (4_194_304, 8_388_608, 16_777_216, 67_108_864,
                    268_435_456, 536_870_912, 759_250_125, 1_073_741_824)
JULIA_AXPY_TARGET = (23_726_566, 94_906_266, 379_625_062)
STENCIL_SIZES = {
    "stencil_1d": {
        "train": (4_194_304, 8_388_608, 16_777_216, 67_108_864,
                  268_435_456, 759_250_125, 1_073_741_824, 2_147_483_648),
        "target": (33_554_432, 189_812_531, 1_518_500_250),
    },
    "stencil_2d": {
        "train": (1024, 2048, 4096, 6144, 8192, 12_288, 16_384, 24_576),
        "target": (1536, 3072, 20_480),
    },
    "laplace": {
        "train": (1024, 2048, 4096, 6144, 8192, 12_288, 16_384, 24_576),
        "target": (1536, 3072, 20_480),
    },
    "stencil_3d": {
        "train": (128, 192, 256, 300, 400, 500, 600, 700),
        "target": (160, 350, 450),
    },
}
SPARSE_TRAIN = (65_536, 131_072, 524_288, 1_048_576,
                2_000_000, 4_000_000, 8_000_000, 16_000_000)
SPARSE_TARGET = (262_144, 6_000_000, 12_000_000)
TYPE0_PROFILES = {
    "HIP": dict(t0.PROFILES),
    "Julia": {**t0.PROFILES, "dot": (1.0, 16.0, 8.0)},
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"empty CSV output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0])
    fieldnames.extend(
        key for row in rows for key in row
        if key not in fieldnames
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader(); writer.writerows(rows)


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def numeric_row(raw: dict, system: str, phase: str | None = None) -> dict:
    runtime = float(raw["actual_runtime_ms"])
    power = float(raw["actual_power_W"])
    return {
        "system": system, "kernel": raw["kernel"], "n": int(float(raw["n"])),
        "phase": phase or raw.get("phase", ""),
        "actual_runtime_ms": runtime, "actual_power_W": power,
        "actual_energy_J": runtime / 1000.0 * power,
        "source": raw.get("source", ""),
    }


def indexed_extended(path: Path) -> dict[tuple[str, str, int], dict]:
    candidates: dict[tuple[str, str, int], list[dict]] = defaultdict(list)
    for raw in read_csv(path):
        row = numeric_row(raw, raw["system"])
        row["campaign"] = raw["campaign"]
        candidates[(row["system"], row["kernel"], row["n"])].append(row)
    chosen = {}
    for key, values in candidates.items():
        values.sort(key=lambda row: row["campaign"] == "lower sweep", reverse=True)
        chosen[key] = values[0]
    return chosen


def load_continuous(path: Path, system: str) -> list[dict]:
    return [numeric_row(raw, system) for raw in read_csv(path)]


def select_regular(index: dict, system: str) -> list[dict]:
    selected = []
    for kernel in t0.KERNELS:
        size_sets = (("train", TYPE0_TRAIN), ("target", TYPE0_TARGET))
        if system == "Julia" and kernel == "axpy":
            size_sets = (("train", JULIA_AXPY_TRAIN),
                         ("target", JULIA_AXPY_TARGET))
        for phase, sizes in size_sets:
            for n in sizes:
                row = dict(index[(system, kernel, n)]); row["phase"] = phase
                selected.append(row)
    for kernel, phases in STENCIL_SIZES.items():
        for phase, sizes in phases.items():
            for n in sizes:
                row = dict(index[(system, kernel, n)]); row["phase"] = phase
                selected.append(row)
    return selected


def merge_continuous_supplement(index: dict, rows: list[dict]) -> None:
    for row in rows:
        if ((row["kernel"] in {"stencil_2d", "laplace"} and row["n"] == 20_480)
                or (row["system"] == "Julia" and row["kernel"] == "axpy"
                    and row["n"] == 536_870_912)):
            index[(row["system"], row["kernel"], row["n"])] = row


def enrich_type0(row: dict, profiles: dict) -> dict:
    result = dict(row)
    flops, loads, stores = profiles[row["kernel"]]
    n = float(row["n"])
    result.update({
        "bytes": (loads + stores) * n, "flops": flops * n,
        "warps": n / 64.0, "loads_bytes": loads * n,
        "stores_bytes": stores * n,
    })
    return result


def fit_stencil_runtime(train: list[dict], bandwidth: float) -> dict:
    multipliers = {}
    for kernel, dimension in (("stencil_1d", 1), ("stencil_2d", 2),
                              ("laplace", 2), ("stencil_3d", 3)):
        rows = [row for row in train if row["kernel"] == kernel]
        if dimension == 1:
            cores = np.asarray([2 * max(r["n"] - 2, 0) * 8 / bandwidth * 1000
                                for r in rows])
            offsets = np.asarray([min(r["n"], 2) * 8 / bandwidth * 1000
                                  for r in rows])
        else:
            cores = np.asarray([max(r["n"] - 2, 0) ** dimension * 16
                                / bandwidth * 1000 for r in rows])
            offsets = np.zeros(len(rows))
        actual = np.asarray([r["actual_runtime_ms"] for r in rows])
        upper = max(1.0, float(np.max(np.maximum(actual - offsets, 0) / cores)) * 10)
        fitted = minimize_scalar(
            lambda value: float(np.mean(np.abs((value * cores + offsets) / actual - 1))),
            bounds=(1e-9, upper), method="bounded", options={"xatol": 1e-13},
        )
        if not fitted.success:
            raise RuntimeError(f"runtime multiplier failed: {kernel}")
        multipliers[kernel] = float(fitted.x)
    matrix = np.asarray([[1.0, math.log(9.0), 2.0],
                         [1.0, math.log(5.0), 2.0],
                         [1.0, math.log(7.0), 3.0]])
    vector = np.log([multipliers["stencil_2d"], multipliers["laplace"],
                     multipliers["stencil_3d"]])
    log_c1, c2, c3 = np.linalg.solve(matrix, vector)
    return {
        "bandwidth_B_per_s": bandwidth,
        "type3": {"stencil_1d_multiplier": multipliers["stencil_1d"]},
        "stencil_constants": {"c1": float(math.exp(log_c1)), "c2": float(c2),
                              "c3": float(c3), "c4": 0.0,
                              "fitted_multipliers": multipliers},
    }


def fit_stencil_power(train: list[dict]) -> dict[str, dict]:
    result = {}
    for access in (3, 4, 5):
        rows = [row for row in train if t15.ACCESS_TYPE[row["kernel"]] == access]
        features = []
        for row in rows:
            counts = t15.static_counts(row["kernel"], row["n"])
            seconds = row["actual_runtime_ms"] / 1000.0
            features.append([(counts["threads"] / 64.0) / seconds,
                             counts["flops"] / seconds,
                             counts["loads"] / seconds,
                             counts["stores"] / seconds])
        x = np.asarray(features); scale = np.maximum(np.max(np.abs(x), axis=0), 1.0)
        design = np.column_stack([np.ones(len(rows)), x / scale])
        actual = np.asarray([row["actual_power_W"] for row in rows])
        fitted, objective = solve_power_lp_stable(
            design, actual, [row["kernel"] for row in rows])
        result[str(access)] = {
            "intercept": float(fitted[0]),
            "coefficients": (fitted[1:] / scale).tolist(),
            "coefficient_names": ["warp", "flop", "load", "store"],
            "training_rows": len(rows), "objective": objective,
        }
    return result


def solve_power_lp_stable(design: np.ndarray, actual: np.ndarray,
                          kernels: list[str]) -> tuple[np.ndarray, dict]:
    """Use the existing minimax/mean-APE objective with a numeric fallback."""
    count, coefficient_count = design.shape
    groups = sorted(set(kernels))
    variable_count = coefficient_count + count + 1
    residual_start = coefficient_count
    max_index = variable_count - 1
    constraints, limits = [], []
    for i in range(count):
        row = np.zeros(variable_count); row[:coefficient_count] = design[i] / actual[i]
        row[residual_start + i] = -1.0
        constraints.append(row); limits.append(1.0)
        row = np.zeros(variable_count); row[:coefficient_count] = -design[i] / actual[i]
        row[residual_start + i] = -1.0
        constraints.append(row); limits.append(-1.0)
    for group in groups:
        indices = [i for i, kernel in enumerate(kernels) if kernel == group]
        row = np.zeros(variable_count)
        for i in indices:
            row[residual_start + i] = 1.0 / len(indices)
        row[max_index] = -1.0
        constraints.append(row); limits.append(0.0)
    bounds = [(0.0, 1000.0)] * coefficient_count + [(0.0, None)] * count + [(0.0, None)]
    primary = np.zeros(variable_count); primary[max_index] = 1.0
    first = linprog(primary, A_ub=np.asarray(constraints), b_ub=np.asarray(limits),
                    bounds=bounds, method="highs")
    if not first.success:
        raise RuntimeError(f"power minimax LP failed: {first.message}")
    max_row = np.zeros(variable_count); max_row[max_index] = 1.0
    secondary = np.zeros(variable_count)
    secondary[residual_start:residual_start + count] = 1.0 / count
    second = None; used_tolerance = None
    for tolerance in (1e-9, 1e-8, 1e-7, 1e-6):
        constraints2 = np.vstack([constraints, max_row])
        limits2 = np.append(limits, first.fun + tolerance)
        candidate = linprog(secondary, A_ub=constraints2, b_ub=limits2,
                            bounds=bounds, method="highs")
        if candidate.success:
            second = candidate; used_tolerance = tolerance; break
    if second is None:
        raise RuntimeError(f"power mean-APE LP failed: {candidate.message}")
    return second.x[:coefficient_count], {
        "max_kernel_mape_percent": float(first.fun * 100.0),
        "mean_row_ape_percent": float(second.fun * 100.0),
        "solver": "scipy.optimize.linprog(method=highs)",
        "lexicographic_tolerance": used_tolerance,
    }


def sparse_static(row: dict) -> dict:
    result = dict(row); n = float(row["n"])
    factor = 1024.0 if row["kernel"] == "spmm" else 1.0
    result.update({"logical_threads": n, "warps": n / 64.0,
                   "flops": 2.0 * factor * n,
                   "loads": 40.0 * factor * n,
                   "stores": 8.0 * factor * n})
    return result


def predict_type0(rows, runtime_model, power_model, profiles):
    output = []
    coefficients = np.asarray(power_model["coefficients"])
    for source in rows:
        row = enrich_type0(source, profiles)
        runtime_ms = t0.runtime_seconds(row, runtime_model) * 1000.0
        feature = actual_fit.type0_features(row, runtime_ms, profiles)
        power = power_model["intercept"] + feature @ coefficients
        output.append(prediction_record(row, runtime_ms, float(power), "type0"))
    return output


def predict_stencil(rows, runtime_model, power_models):
    output = []; runtimes = t15.runtime_values(rows, runtime_model)
    for row, runtime_ms in zip(rows, runtimes):
        counts = t15.static_counts(row["kernel"], row["n"])
        seconds = runtime_ms / 1000.0
        feature = np.asarray([(counts["threads"] / 64.0) / seconds,
                              counts["flops"] / seconds,
                              counts["loads"] / seconds,
                              counts["stores"] / seconds])
        access = t15.ACCESS_TYPE[row["kernel"]]; model = power_models[str(access)]
        power = model["intercept"] + feature @ np.asarray(model["coefficients"])
        output.append(prediction_record(row, float(runtime_ms), float(power), f"type{access}"))
    return output


def predict_sparse(rows, runtime_model, power_model):
    output = []
    for row in rows:
        runtime_feature = t67.feature_vector(row, power=False)
        runtime_ms = runtime_model["intercept"] + runtime_feature @ np.asarray(
            runtime_model["coefficients"])
        power_feature = t67.feature_vector(row, power=True, runtime_ms=float(runtime_ms))
        power = power_model["intercept"] + power_feature @ np.asarray(
            power_model["coefficients"])
        output.append(prediction_record(row, float(runtime_ms), float(power), "type6"))
    return output


def prediction_record(row, runtime_ms, power, model_type):
    if not (math.isfinite(runtime_ms) and runtime_ms > 0):
        raise ValueError(f"invalid predicted runtime: {row['system']} {row['kernel']} n={row['n']} {runtime_ms}")
    if not (math.isfinite(power) and power > 0):
        raise ValueError(f"invalid predicted power: {row['system']} {row['kernel']} n={row['n']} {power}")
    energy = runtime_ms / 1000.0 * power
    return {
        "system": row["system"], "kernel": row["kernel"], "model_type": model_type,
        "n": row["n"], "actual_runtime_ms": row["actual_runtime_ms"],
        "predicted_runtime_ms": runtime_ms,
        "runtime_ape_percent": abs(runtime_ms / row["actual_runtime_ms"] - 1) * 100,
        "actual_power_W": row["actual_power_W"], "predicted_power_W": power,
        "power_ape_percent": abs(power / row["actual_power_W"] - 1) * 100,
        "actual_energy_J": row["actual_energy_J"], "predicted_energy_J": energy,
        "energy_ape_percent": abs(energy / row["actual_energy_J"] - 1) * 100,
    }


def validate_selection(rows: list[dict], system: str) -> None:
    expected_kernels = set(t0.KERNELS) | set(STENCIL_SIZES) | {"spmv", "spmm"}
    for kernel in sorted(expected_kernels):
        selected = [row for row in rows if row["kernel"] == kernel]
        train = [row["n"] for row in selected if row["phase"] == "train"]
        target = [row["n"] for row in selected if row["phase"] == "target"]
        if len(train) != 8 or len(set(train)) != 8:
            raise ValueError(f"{system} {kernel}: expected 8 unique train points, got {train}")
        if len(target) != 3 or len(set(target)) != 3:
            raise ValueError(f"{system} {kernel}: expected 3 unique targets, got {target}")
        if set(train) & set(target):
            raise ValueError(f"{system} {kernel}: train/target overlap")


def summaries(predictions):
    grouped = defaultdict(list)
    for row in predictions:
        grouped[(row["system"], row["kernel"])].append(row)
    rows = []
    for (system, kernel), values in sorted(grouped.items()):
        rows.append({"system": system, "kernel": kernel, "points": len(values),
                     "runtime_mape_percent": float(np.mean([r["runtime_ape_percent"] for r in values])),
                     "power_mape_percent": float(np.mean([r["power_ape_percent"] for r in values])),
                     "energy_mape_percent": float(np.mean([r["energy_ape_percent"] for r in values]))})
    for system in ("HIP", "Julia"):
        values = [r for r in predictions if r["system"] == system]
        rows.append({"system": system, "kernel": "ALL", "points": len(values),
                     "runtime_mape_percent": float(np.mean([r["runtime_ape_percent"] for r in values])),
                     "power_mape_percent": float(np.mean([r["power_ape_percent"] for r in values])),
                     "energy_mape_percent": float(np.mean([r["energy_ape_percent"] for r in values]))})
    return rows


def sparse_power_figure(rows, output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5), sharey=False)
    colors = {"spmv": "#2878b5", "spmm": "#e17c05"}
    for ax, system in zip(axes, ("HIP", "Julia")):
        selected = [r for r in rows if r["system"] == system and r["kernel"] in {"spmv", "spmm"}]
        for kernel in ("spmv", "spmm"):
            values = sorted((r for r in selected if r["kernel"] == kernel), key=lambda r: r["n"])
            ax.plot([r["n"] for r in values], [r["actual_power_W"] for r in values],
                    color=colors[kernel], marker="o", linewidth=1.8, label=kernel)
            for row in values:
                marker = "X" if row["phase"] == "target" else "o"
                ax.scatter(row["n"], row["actual_power_W"], marker=marker,
                           color=colors[kernel], s=48, zorder=3)
        sizes = sorted({r["n"] for r in selected})
        for index, n in enumerate(sizes):
            ax.axvline(n, color="#555", linestyle=":", linewidth=0.6, alpha=0.35)
            ax.annotate(f"{n:,}", xy=(n, 0.02), xycoords=("data", "axes fraction"),
                        xytext=(0, 15 + 8 * (index % 2)), textcoords="offset points",
                        rotation=90, ha="center", va="bottom", fontsize=6.8,
                        arrowprops=dict(arrowstyle="-|>", linestyle=":", linewidth=0.6,
                                        color="#444"))
        ax.set_xscale("log"); ax.set_title(system); ax.set_xlabel("Problem size n (log scale)")
        ax.set_ylabel("Measured power (W)")
        ax.grid(True, which="major", alpha=0.22); ax.legend(frameon=False)
    fig.suptitle("MI300A continuous same-node Sparse power measurements")
    fig.text(0.5, 0.015, "Independent Y scales; circle: coefficient-training point; X: held-out prediction point",
             ha="center", fontsize=10)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    for suffix in ("pdf", "svg", "png"):
        fig.savefig(output.with_suffix(f".{suffix}"),
                    dpi=230 if suffix == "png" else None, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--extended", type=Path, required=True)
    parser.add_argument("--hip-continuous", type=Path, required=True)
    parser.add_argument("--julia-continuous", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(); output = args.output_dir.resolve(); output.mkdir(parents=True, exist_ok=True)
    index = indexed_extended(args.extended)
    hip_cont = load_continuous(args.hip_continuous, "HIP")
    julia_cont = load_continuous(args.julia_continuous, "Julia")
    merge_continuous_supplement(index, hip_cont + julia_cont)

    all_predictions = []; coefficient_manifest = {}
    selected_rows = []
    for system, continuous in (("HIP", hip_cont), ("Julia", julia_cont)):
        regular = select_regular(index, system); selected_rows.extend(regular)
        profiles = TYPE0_PROFILES[system]
        type0_rows = [enrich_type0(r, profiles) for r in regular if r["kernel"] in t0.KERNELS]
        stencil_rows = [r for r in regular if r["kernel"] in STENCIL_SIZES]
        train0 = [r for r in type0_rows if r["phase"] == "train"]
        target0 = [r for r in type0_rows if r["phase"] == "target"]
        train_stencil = [r for r in stencil_rows if r["phase"] == "train"]
        target_stencil = [r for r in stencil_rows if r["phase"] == "target"]
        runtime0, _ = t0.fit_balanced_runtime(train0)
        power0 = actual_fit.fit_type0_power(train0)
        runtime_stencil = fit_stencil_runtime(train_stencil, 3_833_328_781_108.055)
        power_stencil = fit_stencil_power(train_stencil)

        sparse = [sparse_static(r) for r in continuous if r["kernel"] in {"spmv", "spmm"}]
        selected_rows.extend(sparse)
        validate_selection(regular + sparse, system)
        train_sparse = [r for r in sparse if r["phase"] == "train"]
        target_sparse = [r for r in sparse if r["phase"] == "target"]
        runtime_sparse = t67.fit_balanced_ridge(train_sparse, "actual_runtime_ms", power=False)
        power_sparse = t67.fit_balanced_ridge(train_sparse, "actual_power_W", power=True)

        coefficient_manifest[system] = {
            "type0_runtime": runtime0, "type0_power": power0,
            "stencil_runtime": runtime_stencil, "stencil_power": power_stencil,
            "sparse_runtime": runtime_sparse, "sparse_power": power_sparse,
        }
        all_predictions += predict_type0(target0, runtime0, power0, profiles)
        all_predictions += predict_stencil(target_stencil, runtime_stencil, power_stencil)
        all_predictions += predict_sparse(target_sparse, runtime_sparse, power_sparse)

    write_json(output / "coefficients.json", coefficient_manifest)
    write_csv(output / "selected_measurements.csv", selected_rows)
    write_csv(output / "predictions_per_size.csv", all_predictions)
    write_csv(output / "mape_summary.csv", summaries(all_predictions))
    write_json(output / "normalization_audit.json", {
        "training_power_features": "static counts divided by measured runtime",
        "prediction_power_features": "static counts divided by predicted runtime",
        "training_points_per_kernel": 8, "held_out_points_per_kernel": 3,
        "sparse_measurement": "same Sirius node and one continuous job per implementation",
    })
    sparse_power_figure(hip_cont + julia_cont,
                        output / "sparse_continuous_measured_power")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
