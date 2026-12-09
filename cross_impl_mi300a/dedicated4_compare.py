#!/usr/bin/env python3
"""Evaluate GH1-generated models with minimal MI300A dedicated power fits.

Runtime and the CG power model intentionally reuse the calibration path from
``calibrate_compare.py``.  Only FMO and XSBench power use the GH1-style four
rate features: wavefronts/s, FLOPs/s, load bytes/s, and store bytes/s.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from calibrate_compare import (
    METHOD_IMPL,
    extract,
    fit,
    gh1_model,
    model_n,
    predict,
    read_csv,
    reference_features,
    saved_fmo_features,
    write_csv,
)


ALPHAS = np.logspace(-4, 4, 25)
RATE_FEATURES = ("warps_per_s", "flops_per_s", "loads_per_s", "stores_per_s")


def rate4(features: dict[str, float], runtime_ms: float) -> np.ndarray:
    seconds = max(runtime_ms / 1000.0, 1.0e-12)
    return np.asarray(
        [
            max(features["threads"] / 64.0, 1.0) / seconds,
            features["flops"] / seconds,
            features["loads"] / seconds,
            features["stores"] / seconds,
        ],
        dtype=float,
    )


def fit_ridgecv_loo(train: list[dict]) -> dict:
    """Match StandardScaler + RidgeCV(cv=None) without a sklearn dependency."""
    if len(train) < 8:
        raise ValueError(f"dedicated4 requires at least eight training rows, got {len(train)}")
    x = np.asarray([rate4(row["features"], row["runtime_ms"]) for row in train])
    y = np.asarray([row["power_W"] for row in train], dtype=float)
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1.0e-20] = 1.0
    z = (x - mean) / scale
    y_mean = float(y.mean())
    centered = y - y_mean
    best: tuple[float, float, np.ndarray] | None = None
    for alpha in ALPHAS:
        inverse = np.linalg.pinv(z.T @ z + float(alpha) * np.eye(z.shape[1]))
        coefficient_scaled = inverse @ z.T @ centered
        predicted = y_mean + z @ coefficient_scaled
        leverage = 1.0 / len(y) + np.einsum("ij,jk,ik->i", z, inverse, z)
        denominator = 1.0 - leverage
        if np.any(np.abs(denominator) < 1.0e-12):
            continue
        loo_residual = (y - predicted) / denominator
        score = float(np.mean(np.square(loo_residual)))
        if best is None or score < best[0]:
            best = (score, float(alpha), coefficient_scaled)
    if best is None:
        raise RuntimeError("no finite dedicated4 RidgeCV fit")
    coefficient = best[2] / scale
    intercept = y_mean - float(coefficient @ mean)
    training_prediction = intercept + x @ coefficient
    return {
        "alpha": best[1],
        "loo_mse": best[0],
        "intercept": intercept,
        "coefficient": coefficient.tolist(),
        "features": list(RATE_FEATURES),
        "training_rows": len(train),
        "training_sizes": sorted({row["n"] for row in train}),
        "training_mape_percent": float(np.mean(np.abs(training_prediction / y - 1.0)) * 100.0),
    }


def predict_dedicated4(model: dict, features: dict[str, float], runtime_ms: float) -> float:
    return float(model["intercept"] + rate4(features, runtime_ms) @ np.asarray(model["coefficient"]))


def parse_measurements(paths: list[Path]) -> list[dict]:
    keyed: dict[tuple[str, str, str, str, int], dict] = {}
    for path in paths:
        for row in read_csv(path):
            item = {
                **row,
                "n": int(row["n"]),
                "runtime_ms": float(row["runtime_ms"]),
                "power_W": float(row["power_W"]),
                "energy_J": float(row["energy_J"]),
            }
            item["features"] = reference_features(item["family"], item["kernel"], item["n"])
            key = (
                item["implementation"], item["family"], item["kernel"],
                item["phase"], item["n"],
            )
            if key in keyed:
                raise ValueError(f"duplicate measurement key {key}")
            keyed[key] = item
    return list(keyed.values())


def group_name(family: str, kernel: str) -> str:
    if family == "fmo":
        return "FMO"
    return "XSBench" if kernel == "XSBENCH_lookup" else "CG"


def apply_minimal_fmo_rule(method: str, family: str, kernel: str, n: int,
                           generated: dict[str, float]) -> str:
    """Correct the sole CUDA FMO double-expansion without touching other models."""
    if method != "cuda_direct" or family != "fmo" or kernel != "ifc_clear":
        return "none"
    pairs = n * (n + 1) // 2
    generated["stores"] = float(8 * pairs)
    return "ifc_clear_trip_count_is_already_triangular"


def summarize_performance(rows: list[dict], power_prefix: str) -> list[dict]:
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["method"], row["group"])].append(row)
    result = []
    for (method, group), values in sorted(grouped.items()):
        result.append({
            "method": method,
            "group": group,
            "points": len(values),
            "runtime_MAPE_percent": float(np.mean([
                abs(row["predicted_runtime_ms"] / row["actual_runtime_ms"] - 1.0) * 100.0
                for row in values
            ])),
            "power_MAPE_percent": float(np.mean([
                abs(row[f"predicted_power_W_{power_prefix}"] / row["actual_power_W"] - 1.0) * 100.0
                for row in values
            ])),
            "energy_MAPE_percent": float(np.mean([
                abs(row[f"predicted_energy_J_{power_prefix}"] / row["actual_energy_J"] - 1.0) * 100.0
                for row in values
            ])),
        })
    return result


def summarize_static(rows: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["method"], row["group"], row["metric"])].append(row)
    result = []
    for (method, group, metric), values in sorted(grouped.items()):
        result.append({
            "method": method,
            "group": group,
            "metric": metric,
            "points": len(values),
            "MAPE_percent": float(np.mean([row["APE_percent"] for row in values])),
        })
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-measurements", type=Path, required=True)
    parser.add_argument("--extra-xsbench-measurements", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--genaspen", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    base = parse_measurements([args.base_measurements])
    parsed = parse_measurements([args.base_measurements, args.extra_xsbench_measurements])
    existing = {}
    dedicated4 = {}
    for implementation in ("hip", "julia"):
        for family in ("fmo", "xscg"):
            # Freeze the original runtime and CG power calibration exactly.
            # The seven new XSBench rows are visible only to dedicated4.
            train = [
                row for row in base
                if row["implementation"] == implementation
                and row["family"] == family and row["phase"] == "train"
            ]
            existing[(implementation, family)] = {
                "runtime": fit(train, "runtime_ms", False),
                "power": fit(train, "power_W", True),
            }
        for dedicated_group in ("fmo", "xsbench"):
            train = [
                row for row in parsed
                if row["implementation"] == implementation and row["phase"] == "train"
                and (
                    (dedicated_group == "fmo" and row["family"] == "fmo")
                    or (dedicated_group == "xsbench" and row["kernel"] == "XSBENCH_lookup")
                )
            ]
            dedicated4[(implementation, dedicated_group)] = fit_ridgecv_loo(train)

    serial = {
        "existing": {f"{key[0]}:{key[1]}": value for key, value in existing.items()},
        "dedicated4": {f"{key[0]}:{key[1]}": value for key, value in dedicated4.items()},
        "selection": {
            "FMO": "existing runtime + dedicated4 power",
            "XSBench": "existing runtime + dedicated4 power",
            "CG": "existing runtime + existing power",
        },
    }
    (args.output / "calibration.json").write_text(json.dumps(serial, indent=2) + "\n")
    coefficient_rows = []
    for (implementation, group), model in sorted(dedicated4.items()):
        for feature, coefficient in zip(("intercept", *RATE_FEATURES),
                                        (model["intercept"], *model["coefficient"])):
            coefficient_rows.append({
                "implementation": implementation,
                "group": group,
                "access_type": 10 if group == "fmo" else 8,
                "feature": feature,
                "coefficient": coefficient,
                "ridge_alpha": model["alpha"],
                "training_rows": model["training_rows"],
            })
    write_csv(args.output / "dedicated4_coefficients.csv", coefficient_rows)
    parameter_names = ("warp", "flop", "load", "store")
    for implementation in ("hip", "julia"):
        lines = [
            f"// MI300A {implementation} experiment-local dedicated4 power parameters",
            "// power = intercept + warp/s*c0 + flop/s*c1 + load_B/s*c2 + store_B/s*c3",
        ]
        for group, access_type in (("fmo", 10), ("xsbench", 8)):
            model = dedicated4[(implementation, group)]
            lines += [
                "",
                f"// {group}: alpha={model['alpha']:.17g}, training_rows={model['training_rows']}",
                f"param power_intercept_{access_type} = {model['intercept']:.17g}",
            ]
            lines += [
                f"param power_{name}_{access_type} = {coefficient:.17g}"
                for name, coefficient in zip(parameter_names, model["coefficient"])
            ]
        (args.output / f"mi300a_{implementation}_dedicated4_params.aspen").write_text(
            "\n".join(lines) + "\n"
        )

    fmo_features = saved_fmo_features(args.reference)
    tools = args.genaspen / "aspen/tools/prediction"
    targets = [row for row in base if row["phase"] == "target"]
    performance: list[dict] = []
    static_rows: list[dict] = []
    failures: list[dict] = []
    for method, implementation in METHOD_IMPL.items():
        for actual in targets:
            if actual["implementation"] != implementation:
                continue
            family, kernel, n = actual["family"], actual["kernel"], actual["n"]
            if family == "fmo":
                saved = fmo_features.get((method, kernel, n))
                if saved is None or set(saved) != {"flops", "loads", "stores"}:
                    continue
                generated = dict(saved)
            else:
                source = gh1_model(args.reference, family, method, kernel, n)
                if source is None:
                    continue
                destination = args.output / "evaluated_models" / method / f"{kernel}_n{n}.aspen"
                try:
                    generated = extract(source, model_n(family, kernel, n), tools,
                                        args.genaspen, destination)
                except Exception as error:
                    failures.append({
                        "method": method, "group": group_name(family, kernel),
                        "kernel": kernel, "n": n, "error": str(error).replace("\n", " ")[:1000],
                    })
                    continue
            correction = apply_minimal_fmo_rule(method, family, kernel, n, generated)
            generated["threads"] = actual["features"]["threads"]
            family_key = "fmo" if family == "fmo" else "xscg"
            runtime = max(
                predict(existing[(implementation, family_key)]["runtime"], generated,
                        False, actual["runtime_ms"]),
                1.0e-12,
            )
            existing_power = max(
                predict(existing[(implementation, family_key)]["power"], generated, True, runtime),
                1.0e-12,
            )
            group = group_name(family, kernel)
            if group == "CG":
                selected_power = existing_power
                selected_power_raw = existing_power
                selected_power_valid = True
                power_model = "existing"
            else:
                key = "fmo" if group == "FMO" else "xsbench"
                selected_power_raw = predict_dedicated4(
                    dedicated4[(implementation, key)], generated, runtime
                )
                power_model = "dedicated4"
                selected_power_valid = math.isfinite(selected_power_raw) and selected_power_raw > 0
                if not selected_power_valid:
                    failures.append({
                        "method": method, "group": group, "kernel": kernel, "n": n,
                        "error": f"non-positive dedicated4 power {selected_power_raw}",
                    })
                selected_power = selected_power_raw if selected_power_valid else 1.0e-12
            performance.append({
                "method": method,
                "implementation": implementation,
                "group": group,
                "kernel": kernel,
                "n": n,
                "runtime_model": "existing",
                "power_model_selected": power_model,
                "minimal_correction": correction,
                "actual_runtime_ms": actual["runtime_ms"],
                "predicted_runtime_ms": runtime,
                "actual_power_W": actual["power_W"],
                "predicted_power_W_existing": existing_power,
                "predicted_power_W_selected": selected_power,
                "predicted_power_W_selected_raw": selected_power_raw,
                "selected_power_valid": selected_power_valid,
                "actual_energy_J": actual["energy_J"],
                "predicted_energy_J_existing": runtime * existing_power / 1000.0,
                "predicted_energy_J_selected": runtime * selected_power / 1000.0,
            })
            reference = actual["features"]
            for metric, expected, estimated in (
                ("flops", reference["flops"], generated["flops"]),
                ("mop_bytes", reference["loads"] + reference["stores"],
                 generated["loads"] + generated["stores"]),
            ):
                ape = (abs(estimated / expected - 1.0) * 100.0
                       if expected else (0.0 if estimated == 0 else math.inf))
                static_rows.append({
                    "method": method, "group": group, "kernel": kernel, "n": n,
                    "metric": metric, "reference": expected, "generated": estimated,
                    "APE_percent": ape, "minimal_correction": correction,
                })

    write_csv(args.output / "performance_per_size.csv", performance)
    write_csv(args.output / "performance_mape_selected.csv",
              summarize_performance(performance, "selected"))
    write_csv(args.output / "performance_mape_existing_power.csv",
              summarize_performance(performance, "existing"))
    write_csv(args.output / "static_generation_per_size.csv", static_rows)
    write_csv(args.output / "static_generation_mape.csv", summarize_static(static_rows))
    if failures:
        write_csv(args.output / "failures.csv", failures)
    print(
        "DEDICATED4_COMPARE_SUCCESS "
        f"measurement_rows={len(parsed)} performance_rows={len(performance)} "
        f"static_rows={len(static_rows)} failures={len(failures)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
