#!/usr/bin/env python3
"""Evaluate newly generated AMD models through the GH1-native Type routes.

Generated Aspen application models are treated as immutable inputs.  Only
per-size copies have their ordinary ``param n`` instantiated.
"""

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

from calibrate_compare import reference_features
from dedicated4_compare import fit_ridgecv_loo


NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
RUNTIME_FEATURES = (
    "warp", "flop", "load", "store", "bytes_per_warp",
    "flops_per_warp", "arith_intensity", "store_fraction",
    "load_store_ratio",
)
POWER_FEATURES = ("warp", "flop", "load", "store")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def add_top_params(text: str, parameters: dict[str, float]) -> str:
    lines = ["", "// Native dedicated route parameters added for this evaluation"]
    for name, value in parameters.items():
        if re.search(rf"(?m)^\s*param\s+{re.escape(name)}\s*=", text):
            text, count = re.subn(
                rf"(?m)^(\s*param\s+{re.escape(name)}\s*=\s*)[^\n]+",
                lambda match, number=value: match.group(1) + f"{number:.17g}",
                text,
            )
            if count != 1:
                raise ValueError(f"duplicate machine parameter: {name}")
        else:
            lines.append(f"param {name} = {value:.17g}")
    anchor = re.search(r"(?m)^socket\s+", text)
    if not anchor:
        raise ValueError("machine socket anchor missing")
    return text[:anchor.start()] + "\n".join(lines) + "\n\n" + text[anchor.start():]


def add_memory_properties(text: str, parameters: dict[str, float]) -> str:
    anchor = re.search(r"(?m)^memory\s+mem\s*\{\s*$", text)
    if not anchor:
        raise ValueError("machine memory component anchor missing")
    lines = ["", "  // Native OpenFMO Type-8 runtime parameters"]
    for name, value in parameters.items():
        if re.search(rf"(?m)^\s*property\s+{re.escape(name)}\s+\[", text):
            raise ValueError(f"duplicate machine property: {name}")
        lines.append(f"  property {name} [{value:.17g}]")
    offset = anchor.end()
    return text[:offset] + "\n".join(lines) + "\n" + text[offset:]


def copy_runtime_properties(text: str, donor: str, prefix: str) -> str:
    """Copy one calibrated runtime family without disturbing other types."""
    for suffix in ("intercept_ms", *RUNTIME_FEATURES):
        name = f"{prefix}_{suffix}"
        donor_match = re.search(
            rf"(?m)^\s*property\s+{re.escape(name)}\s+\[([^\]]+)\]\s*$",
            donor,
        )
        if donor_match is None:
            raise ValueError(f"donor machine property missing: {name}")
        text, count = re.subn(
            rf"(?m)^(\s*property\s+{re.escape(name)}\s+)\[[^\]]+\]\s*$",
            lambda match, value=donor_match.group(1):
                match.group(1) + f"[{value}]",
            text,
        )
        if count != 1:
            raise ValueError(f"base machine property count for {name}: {count}")
    return text


def cg_power_model(measurements: list[dict[str, str]], implementation: str) -> dict:
    train = []
    for row in measurements:
        if not (
            row["implementation"] == implementation
            and row["family"] == "xscg"
            and row["phase"] == "train"
            and row["kernel"].startswith("CG_")
        ):
            continue
        n = int(row["n"])
        train.append({
            "n": n,
            "runtime_ms": float(row["runtime_ms"]),
            "power_W": float(row["power_W"]),
            "features": reference_features("xscg", row["kernel"], n),
        })
    return fit_ridgecv_loo(train)


def build_machine(base: Path, calibration: Path, measurements: Path,
                  implementation: str, output: Path,
                  sparse_runtime_machine: Path | None = None) -> dict:
    text = base.read_text(encoding="utf-8")
    if sparse_runtime_machine is not None:
        text = copy_runtime_properties(
            text,
            sparse_runtime_machine.read_text(encoding="utf-8"),
            "sparse_ridge",
        )
    data = json.loads(calibration.read_text(encoding="utf-8"))
    top: dict[str, float] = {}
    for group, access_type in (("xsbench", 8), ("fmo", 10)):
        model = data["dedicated4"][f"{implementation}:{group}"]
        top[f"power_intercept_{access_type}"] = float(model["intercept"])
        for name, value in zip(POWER_FEATURES, model["coefficient"]):
            top[f"power_{name}_{access_type}"] = float(value)
    cg_model = cg_power_model(read_csv(measurements), implementation)
    top["power_intercept_9"] = float(cg_model["intercept"])
    for name, value in zip(POWER_FEATURES, cg_model["coefficient"]):
        top[f"power_{name}_9"] = float(value)
    for access_type in (8, 9, 10):
        for name in (
            "bytes_per_warp", "flops_per_warp", "arith_intensity",
            "store_fraction", "load_store_ratio",
        ):
            top[f"power_{name}_{access_type}"] = 0.0

    runtime = data["existing"][f"{implementation}:fmo"]["runtime"]
    memory = {"openfmo_ridge_intercept_ms": float(runtime["intercept"])}
    for name, value in zip(RUNTIME_FEATURES, runtime["coefficient"]):
        memory[f"openfmo_ridge_{name}"] = float(value)
    text = add_top_params(text, top)
    text = add_memory_properties(text, memory)
    if not re.search(r"(?m)^\s*machine\s+Machine\s*\{", text):
        text = (
            text.rstrip()
            + "\n\nmachine Machine { node [1] Node }\n"
            + "node Node { socket [1] amd_mi300a }\n"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8")
    return {"cg_type9": cg_model, "openfmo_type8": runtime}


def set_n(source: Path, destination: Path, n: int) -> None:
    text = source.read_text(encoding="utf-8")
    text, count = re.subn(
        r"(?m)^(\s*param\s+n\s*=\s*)[^\n}]+",
        lambda match: match.group(1) + str(n), text, count=1,
    )
    if count != 1:
        raise ValueError(f"param n missing in {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(text, encoding="utf-8")


def run(command: list[str], cwd: Path, log: Path) -> str:
    completed = subprocess.run(
        command, cwd=cwd, capture_output=True, text=True,
        timeout=120, check=False,
    )
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(
        "$ " + " ".join(command) + "\n\nSTDOUT\n" + completed.stdout
        + "\nSTDERR\n" + completed.stderr,
        encoding="utf-8",
    )
    if completed.returncode:
        raise RuntimeError(
            f"{Path(command[0]).name} failed ({completed.returncode}); see {log}"
        )
    return completed.stdout


def metric(tool: Path, app: Path, cwd: Path, log: Path) -> float:
    stdout = run([str(tool), str(app)], cwd, log)
    values = re.findall(NUMBER, stdout)
    if not values:
        raise RuntimeError(f"no numeric result from {tool.name}")
    return float(values[-1])


def static_runtime_type(text: str) -> int:
    if re.search(r"(?m)^\s*param\s+openfmo_runtime_model_type\s*=\s*8\b", text):
        return 8
    trait_text = "\n".join(
        line for line in text.splitlines()
        if re.search(r"\b(?:loads|stores)\b", line) and " as " in line
    )
    stencil = [
        int(value) for value in
        re.findall(r"stencil\s*\(\s*([123])\s*\)", trait_text)
    ]
    has_matrix = bool(re.search(r"\bmatrix\b", trait_text))
    has_vector = bool(re.search(r"\bvector\b", trait_text))
    has_sparse = bool(re.search(r"stride\s*\(\s*sparse\s*\)", trait_text))
    if 2 in stencil:
        return 4
    if 3 in stencil:
        return 5
    if has_matrix and has_vector:
        return 1
    if has_matrix:
        return 2
    if has_sparse:
        return 6
    if 1 in stencil:
        return 3
    return 0


def parse_runtime(stdout: str) -> float:
    match = re.findall(rf"Total execution time\s*:\s*({NUMBER})", stdout)
    if not match:
        raise RuntimeError("native runtime output missing total execution time")
    return float(match[-1])


def parse_power(stdout: str) -> tuple[float, int]:
    power = re.findall(rf"Predicted GPU power \[W\]\s*:\s*({NUMBER})", stdout)
    route = re.findall(r"Access type\s*:\s*(\d+)", stdout)
    if not power or not route:
        raise RuntimeError("native power output missing prediction or access type")
    return float(power[-1]), int(route[-1])


def target_model_n(family: str, kernel: str, n: int) -> int:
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


def summarize(rows: list[dict]) -> list[dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["group"]].append(row)
    output = []
    for group, values in sorted(grouped.items()):
        valid = [row for row in values if row["prediction_valid"]]
        entry = {"group": group, "points": len(valid)}
        for metric_name, actual, predicted in (
            ("runtime", "actual_runtime_ms", "predicted_runtime_ms"),
            ("power", "actual_power_W", "predicted_power_W"),
            ("energy", "actual_energy_J", "predicted_energy_J"),
        ):
            entry[f"{metric_name}_MAPE_percent"] = (
                sum(abs(row[predicted] / row[actual] - 1.0) for row in valid)
                / len(valid) * 100.0 if valid else math.nan
            )
        output.append(entry)
    return output


def summarize_static(rows: list[dict]) -> list[dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["group"]].append(row)
    output = []
    for group, values in sorted(grouped.items()):
        valid = [row for row in values if row["prediction_valid"]]
        flop_rows = [row for row in valid if row["actual_flops"] > 0]
        mop_rows = [
            row for row in valid
            if row["actual_loads"] + row["actual_stores"] > 0
        ]
        output.append({
            "group": group,
            "FLOP_points": len(flop_rows),
            "FLOP_MAPE_percent": (
                sum(abs(row["flops"] / row["actual_flops"] - 1.0)
                    for row in flop_rows) / len(flop_rows) * 100.0
                if flop_rows else math.nan
            ),
            "MOP_points": len(mop_rows),
            "MOP_MAPE_percent": (
                sum(abs(
                    (row["loads"] + row["stores"])
                    / (row["actual_loads"] + row["actual_stores"]) - 1.0
                ) for row in mop_rows) / len(mop_rows) * 100.0
                if mop_rows else math.nan
            ),
        })
    return output


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--implementation", choices=("hip", "julia"), required=True)
    parser.add_argument("--family", choices=("xscg", "fmo"), required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--expected-routes", type=Path, required=True)
    parser.add_argument("--measurements", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--base-machine", type=Path, required=True)
    parser.add_argument("--sparse-runtime-machine", type=Path)
    parser.add_argument("--genaspen", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    machine = args.output / "machine_model/amd_mi300a_native_routes.aspen"
    calibration = build_machine(
        args.base_machine, args.calibration, args.measurements,
        args.implementation, machine, args.sparse_runtime_machine,
    )
    (args.output / "machine_model/calibration_used.json").write_text(
        json.dumps(calibration, indent=2) + "\n", encoding="utf-8",
    )
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    expected = json.loads(args.expected_routes.read_text(encoding="utf-8"))
    fmo_target_ns = {
        int(case.get("problem_n", 58)) for case in cases
    }
    measurements = [
        row for row in read_csv(args.measurements)
        if row["implementation"] == args.implementation
        and row["family"] == args.family and row["phase"] == "target"
        and (args.family != "fmo" or int(row["n"]) in fmo_target_ns)
    ]
    tools = args.genaspen / "aspen/tools/prediction"
    predictions: list[dict] = []
    routes: list[dict] = []
    failures: list[dict] = []
    for case in cases:
        key = case["key"]
        source = args.models / f"{key}.aspen"
        if not source.is_file():
            failures.append({"key": key, "stage": "generation", "error": "model missing"})
            continue
        source_text = source.read_text(encoding="utf-8")
        inferred = static_runtime_type(source_text)
        expected_runtime = int(expected[key]["runtime_type"])
        expected_power = int(expected[key]["power_type"])
        route_base = {
            "key": key, "expected_runtime_type": expected_runtime,
            "generated_runtime_type": inferred,
            "runtime_type_match": inferred == expected_runtime,
            "expected_power_type": expected_power,
        }
        kernel_rows = [row for row in measurements if row["kernel"] == case["reported_kernel"]]
        observed_power_routes: set[int] = set()
        valid_count = 0
        for actual in kernel_rows:
            n = int(actual["n"])
            model_n = target_model_n(args.family, actual["kernel"], n)
            app = args.output / "instantiated_models" / f"{key}_n{n}.aspen"
            try:
                set_n(source, app, model_n)
                log_root = args.output / "raw" / f"{key}_n{n}"
                flops = metric(tools / "flop_prediction", app, args.genaspen,
                               log_root.with_name(log_root.name + "_flops.txt"))
                loads = metric(tools / "load_prediction", app, args.genaspen,
                               log_root.with_name(log_root.name + "_loads.txt"))
                stores = metric(tools / "store_prediction", app, args.genaspen,
                                log_root.with_name(log_root.name + "_stores.txt"))
                runtime_stdout = run(
                    [str(tools / "gpu_runtime_prediction"), str(app), str(machine)],
                    args.genaspen, log_root.with_name(log_root.name + "_runtime.txt"),
                )
                runtime = parse_runtime(runtime_stdout)
                power_stdout = run(
                    [str(tools / "gpu_power_prediction"), str(app), str(machine),
                     f"{runtime:.17g}", f"{flops:.17g}", f"{loads:.17g}",
                     f"{stores:.17g}"],
                    args.genaspen, log_root.with_name(log_root.name + "_power.txt"),
                )
                power, power_route = parse_power(power_stdout)
                observed_power_routes.add(power_route)
                actual_features = reference_features(
                    args.family, actual["kernel"], n,
                )
                valid = (
                    math.isfinite(runtime) and runtime > 0
                    and math.isfinite(power) and power > 0
                )
                valid_count += int(valid)
                predictions.append({
                    "implementation": args.implementation,
                    "group": "FMO" if args.family == "fmo" else
                             ("XSBench" if key == "xsbench" else "CG"),
                    "key": key, "kernel": actual["kernel"], "n": n,
                    "model_n": model_n, "flops": flops, "loads": loads,
                    "stores": stores,
                    "actual_flops": actual_features["flops"],
                    "actual_loads": actual_features["loads"],
                    "actual_stores": actual_features["stores"],
                    "actual_runtime_ms": float(actual["runtime_ms"]),
                    "predicted_runtime_ms": runtime,
                    "actual_power_W": float(actual["power_W"]),
                    "predicted_power_W": power,
                    "actual_energy_J": float(actual["energy_J"]),
                    "predicted_energy_J": runtime * power / 1000.0,
                    "runtime_type": inferred, "power_type": power_route,
                    "prediction_valid": valid,
                })
            except Exception as error:
                failures.append({
                    "key": key, "stage": f"prediction_n{n}",
                    "error": str(error).replace("\n", " ")[:1200],
                })
        routes.append({
            **route_base,
            "observed_power_types": ";".join(map(str, sorted(observed_power_routes))),
            "power_type_match": observed_power_routes == {expected_power},
            "prediction_points": valid_count,
        })
    write_csv(args.output / "predictions.csv", predictions)
    write_csv(args.output / "mape_summary.csv", summarize(predictions))
    write_csv(
        args.output / "model_generation_mape.csv",
        summarize_static(predictions),
    )
    write_csv(args.output / "routing_audit.csv", routes)
    write_csv(args.output / "failures.csv", failures)
    mismatches = [
        row for row in routes
        if not row["runtime_type_match"] or not row["power_type_match"]
    ]
    print(
        "NATIVE_ROUTE_EVALUATION_COMPLETE "
        f"generated={len(routes)}/{len(cases)} predictions={len(predictions)} "
        f"route_mismatches={len(mismatches)} failures={len(failures)}"
    )
    if args.family == "xscg" and (len(routes) != len(cases) or mismatches or failures):
        return 2
    if args.family == "fmo" and mismatches:
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
