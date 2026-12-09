#!/usr/bin/env python3
"""Calibrate MI300A coefficients and compare GH1/AMD-generated app models."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np

NUM = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
FMO = ("gmat_clr", "direct", "gmat_add", "ifc_clear", "ifc", "ifc_psum")
XSCG = ("XSBENCH_lookup", "CG_stencil_ap", "CG_dot_partial",
         "CG_reduce_partial", "CG_update_x_r_z", "CG_update_p")
METHOD_IMPL = {"cuda_direct": "hip", "julia_direct": "julia", "jlir_llm": "julia"}


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise RuntimeError(f"refusing to write empty {path}")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def reference_features(family: str, kernel: str, n: int) -> dict[str, float]:
    if family == "fmo":
        p = n * (n + 1) // 2
        q = p * (p + 1) // 2
        i = p * p
        table = {
            "gmat_clr": (0, 0, 8 * q * n * n, 128 * q),
            "direct": (2752 * q + n * (p + 1) + p, 5016 * q, 48 * q, q),
            "gmat_add": (q * n * n, 8 * q * n * n, 8 * n * n, n * n),
            "ifc_clear": (0, 0, 8 * p, 128),
            "ifc": (2739 * i, 4936 * i, 8 * i, i),
            "ifc_psum": (p, 16 * p, 16 * p, 128),
        }
        flops, loads, stores, threads = table[kernel]
    elif kernel == "XSBENCH_lookup":
        flops, loads, stores, threads = 1552.724 * n, 6382.896 * n, 4 * n, n
    elif kernel == "CG_stencil_ap":
        flops, loads, stores, threads = 3 * n - 2, 24 * n - 16, 8 * n, n
    elif kernel == "CG_dot_partial":
        flops, loads, stores, threads = 2 * n, 16 * n, 8 * math.ceil(n / 8), math.ceil(n / 8)
    elif kernel == "CG_reduce_partial":
        m = math.ceil(n / 8)
        flops, loads, stores, threads = m, 8 * m, 8 * math.ceil(m / 8), math.ceil(m / 8)
    elif kernel == "CG_update_x_r_z":
        flops, loads, stores, threads = 5 * n, 40 * n, 24 * n, n
    elif kernel == "CG_update_p":
        flops, loads, stores, threads = 2 * n, 16 * n, 8 * n, n
    else:
        raise KeyError((family, kernel))
    return {"flops": float(flops), "loads": float(loads), "stores": float(stores),
            "threads": float(threads)}


def vector(features: dict[str, float], power: bool, runtime_ms: float) -> np.ndarray:
    warps = max(features["threads"] / 64.0, 1.0)
    flops, loads, stores = features["flops"], features["loads"], features["stores"]
    raw = np.asarray([warps, flops, loads, stores], dtype=float)
    if power:
        raw /= max(runtime_ms / 1000.0, 1e-12)
    total = max(loads + stores, 1.0)
    derived = np.asarray([total / warps, flops / warps, flops / total,
                          stores / total, loads / max(stores, 1.0)])
    return np.concatenate((raw, derived))


def ridge(x: np.ndarray, y: np.ndarray, alpha: float) -> tuple[float, np.ndarray]:
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-20] = 1.0
    xs = (x - mean) / scale
    design = np.column_stack((np.ones(len(xs)), xs))
    weights = 1.0 / np.square(np.maximum(y, 1e-12))
    penalty = np.eye(design.shape[1]); penalty[0, 0] = 0
    beta = np.linalg.pinv(design.T @ (weights[:, None] * design) + alpha * penalty) @ (
        design.T @ (weights * y))
    coefficient = beta[1:] / scale
    return float(beta[0] - coefficient @ mean), coefficient


def fit(train: list[dict], target: str, power: bool) -> dict:
    x = np.asarray([vector(row["features"], power, row["runtime_ms"]) for row in train])
    y = np.asarray([row[target] for row in train])
    candidates = np.concatenate(([0.0], np.logspace(-14, 6, 41)))
    sizes = sorted({row["n"] for row in train})
    best = None
    for alpha in candidates:
        predicted = np.empty(len(train)); valid = True
        for size in sizes:
            keep = np.asarray([i for i, row in enumerate(train) if row["n"] != size])
            test = np.asarray([i for i, row in enumerate(train) if row["n"] == size])
            if len(keep) < 3: valid = False; break
            intercept, coefficient = ridge(x[keep], y[keep], float(alpha))
            predicted[test] = intercept + x[test] @ coefficient
        if not valid or np.any(predicted <= 0) or np.any(~np.isfinite(predicted)):
            continue
        grouped = defaultdict(list)
        for row, actual, estimate in zip(train, y, predicted):
            grouped[row["kernel"]].append(abs(estimate / actual - 1) * 100)
        per_kernel = [float(np.mean(value)) for value in grouped.values()]
        score = max(per_kernel) + 0.25 * float(np.mean(per_kernel))
        if best is None or score < best[0]: best = (score, float(alpha))
    if best is None: raise RuntimeError("no positive balanced ridge fit")
    intercept, coefficient = ridge(x, y, best[1])
    return {"alpha": best[1], "intercept": intercept,
            "coefficient": coefficient.tolist(), "cv_score": best[0]}


def predict(model: dict, features: dict, power: bool, runtime_ms: float) -> float:
    return float(model["intercept"] + vector(features, power, runtime_ms) @
                 np.asarray(model["coefficient"]))


def set_n(source: Path, destination: Path, n: int) -> None:
    text = source.read_text(encoding="utf-8")
    text, count = re.subn(r"(?m)^(\s*param\s+n\s*=\s*)[^\n}]+",
                          lambda m: m.group(1) + str(n), text, count=1)
    if count != 1: raise ValueError(f"param n missing in {source}")
    destination.write_text(text, encoding="utf-8")


def run_metric(tool: Path, model: Path, cwd: Path) -> float:
    completed = subprocess.run([str(tool), str(model)], cwd=cwd,
        capture_output=True, text=True, timeout=90, check=False)
    if completed.returncode:
        raise RuntimeError(f"{tool.name} failed for {model}: {completed.stderr}")
    values = re.findall(NUM, completed.stdout)
    if not values: raise RuntimeError(f"no value from {tool}: {completed.stdout}")
    return float(values[-1])


def xscg_model(reference: Path, method: str, kernel: str) -> Path | None:
    slug = "xsbench" if kernel == "XSBENCH_lookup" else kernel.lower()
    cases = reference / "xscg/generation_cases" / method
    matches = list(cases.glob(f"{slug}_n*"))
    if not matches: return None
    case = max(matches, key=lambda path: int(re.search(r"_n(\d+)$", path.name).group(1)))
    if method == "cuda_direct": candidates = [case / "models/app.aspen"]
    else: candidates = sorted((case / "models/generated").glob("*.aspen"))
    candidates = [path for path in candidates if "generation_debug" not in str(path)]
    return candidates[0] if candidates and candidates[0].is_file() else None


def gh1_model(reference: Path, family: str, method: str,
              kernel: str, n: int) -> Path | None:
    if family == "fmo":
        path = reference / "fmo/models" / method / f"{kernel}_N{n}.aspen"
        return path if path.is_file() else None
    return xscg_model(reference, method, kernel)


def model_n(family: str, kernel: str, n: int) -> int:
    """Translate the experiment size into the Aspen kernel trip count."""
    if family == "fmo":
        p = n * (n + 1) // 2
        q = p * (p + 1) // 2
        return {
            "gmat_clr": q,
            "direct": q,
            "gmat_add": n * n,
            "ifc_clear": p,
            "ifc": p * p,
            "ifc_psum": p,
        }[kernel]
    if kernel == "CG_reduce_partial":
        return math.ceil(n / 8)
    return n


def extract(source: Path, n: int | None, tools: Path, cwd: Path, temp: Path) -> dict:
    temp.parent.mkdir(parents=True, exist_ok=True)
    if n is None:
        # GH1 FMO models are already generated for the exact N and their
        # `param n` is the derived kernel trip count (P, Q, N^2, or P^2), not
        # the molecular characterization size shown in the filename.
        shutil.copy2(source, temp)
    else:
        set_n(source, temp, n)
    return {metric: run_metric(tools / executable, temp, cwd)
            for metric, executable in (("flops", "flop_prediction"),
                                       ("loads", "load_prediction"),
                                       ("stores", "store_prediction"))}


def saved_fmo_features(reference: Path) -> dict[tuple[str, str, int], dict[str, float]]:
    """Load the audited GH1 FMO feature results, including incomplete panels."""
    result: dict[tuple[str, str, int], dict[str, float]] = defaultdict(dict)
    metric_names = {
        "flops": "flops",
        "loads_bytes": "loads",
        "stores_bytes": "stores",
    }
    for row in read_csv(reference / "fmo/kernel_size_model_generation.csv"):
        metric = metric_names.get(row["metric"])
        generated = row.get("generated", "").strip()
        if metric is None or not generated:
            continue
        result[(row["method"], row["kernel"], int(row["N"]))][metric] = float(generated)
    return result


def summarize(rows: list[dict], keys: tuple[str, ...], metrics: tuple[str, ...]) -> list[dict]:
    grouped = defaultdict(list)
    for row in rows: grouped[tuple(row[key] for key in keys)].append(row)
    result = []
    for group, values in sorted(grouped.items()):
        base = dict(zip(keys, group)); base["points"] = len(values)
        for metric in metrics:
            base[f"{metric}_MAPE_percent"] = sum(
                abs(float(row[f"predicted_{metric}"]) / float(row[f"actual_{metric}"]) - 1) * 100
                for row in values) / len(values)
        result.append(base)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--measurements", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--amd-models", type=Path, required=True)
    parser.add_argument("--genaspen", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    measurements = read_csv(args.measurements)
    parsed = []
    for row in measurements:
        item = {**row, "n": int(row["n"]), "runtime_ms": float(row["runtime_ms"]),
                "power_W": float(row["power_W"]), "energy_J": float(row["energy_J"])}
        item["features"] = reference_features(item["family"], item["kernel"], item["n"])
        parsed.append(item)
    calibrations = {}
    for implementation in ("hip", "julia"):
        for family in ("fmo", "xscg"):
            train = [row for row in parsed if row["implementation"] == implementation and
                     row["family"] == family and row["phase"] == "train"]
            calibrations[(implementation, family)] = {
                "runtime": fit(train, "runtime_ms", False),
                "power": fit(train, "power_W", True),
            }
    serial = {f"{impl}:{family}": value for (impl, family), value in calibrations.items()}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "calibration.json").write_text(json.dumps(serial, indent=2) + "\n")

    tools = args.genaspen / "aspen/tools/prediction"
    static_rows, performance, failures = [], [], []
    fmo_features = saved_fmo_features(args.reference)
    temp_root = args.output / "evaluated_models"
    target_rows = [row for row in parsed if row["phase"] == "target"]
    for source_label in ("gh1", "amd"):
        methods = METHOD_IMPL
        for method, implementation in methods.items():
            for actual in target_rows:
                if actual["implementation"] != implementation: continue
                family, kernel, n = actual["family"], actual["kernel"], actual["n"]
                if source_label == "gh1" and family == "fmo":
                    generated = fmo_features.get((method, kernel, n))
                    if generated is None or set(generated) != {"flops", "loads", "stores"}:
                        continue
                elif source_label == "gh1":
                    source = gh1_model(args.reference, family, method, kernel, n)
                    if source is None: continue
                    destination = temp_root / source_label / method / f"{family}_{kernel}_n{n}.aspen"
                    try:
                        generated = extract(source, model_n(family, kernel, n),
                                            tools, args.genaspen, destination)
                    except Exception as error:
                        failures.append({"model_source": source_label, "method": method,
                            "family": family, "kernel": kernel, "n": n,
                            "error": str(error).replace("\n", " ")[:1000]})
                        continue
                else:
                    source = args.amd_models / method / f"{family}_{kernel}.aspen"
                    if not source.is_file(): continue
                    destination = temp_root / source_label / method / f"{family}_{kernel}_n{n}.aspen"
                    try:
                        generated = extract(source, model_n(family, kernel, n),
                                            tools, args.genaspen, destination)
                    except Exception as error:
                        failures.append({"model_source": source_label, "method": method,
                            "family": family, "kernel": kernel, "n": n,
                            "error": str(error).replace("\n", " ")[:1000]})
                        continue
                generated["threads"] = actual["features"]["threads"]
                model = calibrations[(implementation, family)]
                runtime = max(predict(model["runtime"], generated, False,
                                      actual["runtime_ms"]), 1.0e-12)
                power = max(predict(model["power"], generated, True, runtime), 1.0e-12)
                energy = runtime / 1000.0 * power
                performance.append({
                    "model_source": source_label, "method": method,
                    "implementation": implementation, "family": family,
                    "kernel": kernel, "n": n,
                    "actual_runtime": actual["runtime_ms"], "predicted_runtime": runtime,
                    "actual_power": actual["power_W"], "predicted_power": power,
                    "actual_energy": actual["energy_J"], "predicted_energy": energy,
                })
                ref = actual["features"]
                for metric in ("flops", "loads", "stores"):
                    static_rows.append({"model_source": source_label, "method": method,
                        "family": family, "kernel": kernel, "n": n, "metric": metric,
                        "reference": ref[metric], "generated": generated[metric],
                        "APE_percent": (abs(generated[metric] / ref[metric] - 1) * 100
                                        if ref[metric] else (0 if generated[metric] == 0 else math.inf))})
                ref_mop, gen_mop = ref["loads"] + ref["stores"], generated["loads"] + generated["stores"]
                static_rows.append({"model_source": source_label, "method": method,
                    "family": family, "kernel": kernel, "n": n, "metric": "mop_bytes",
                    "reference": ref_mop, "generated": gen_mop,
                    "APE_percent": abs(gen_mop / ref_mop - 1) * 100})
    write_csv(args.output / "performance_per_size.csv", performance)
    perf_summary = summarize(performance, ("model_source", "method", "family", "kernel"),
                             ("runtime", "power", "energy"))
    overall = summarize(performance, ("model_source", "method", "family"),
                        ("runtime", "power", "energy"))
    for row in overall: row["kernel"] = "ALL"
    perf_summary.extend(overall)
    write_csv(args.output / "performance_mape_by_kernel.csv", perf_summary)
    write_csv(args.output / "static_generation_per_size.csv", static_rows)
    static_grouped = defaultdict(list)
    for row in static_rows:
        static_grouped[(row["model_source"], row["method"], row["family"], row["metric"])].append(row)
    static_summary = []
    for key, values in sorted(static_grouped.items()):
        static_summary.append({"model_source": key[0], "method": key[1], "family": key[2],
            "metric": key[3], "points": len(values),
            "MAPE_percent": sum(float(row["APE_percent"]) for row in values) / len(values)})
    write_csv(args.output / "static_generation_mape.csv", static_summary)
    if failures:
        write_csv(args.output / "model_evaluation_failures.csv", failures)
    print(f"CALIBRATION_COMPARE_SUCCESS performance_rows={len(performance)} static_rows={len(static_rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
