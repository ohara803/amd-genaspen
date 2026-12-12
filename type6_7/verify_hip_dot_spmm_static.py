#!/usr/bin/env python3
"""Verify source-derived FLOP/load/store counts for HIP dot and SpMM."""

from __future__ import annotations

import argparse
import csv
import re
import subprocess
from pathlib import Path


NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"


def predict(tool: Path, model: Path, cwd: Path) -> float:
    completed = subprocess.run(
        [str(tool), str(model)], cwd=cwd, capture_output=True,
        text=True, timeout=60, check=False,
    )
    if completed.returncode:
        raise RuntimeError(
            f"{tool.name} failed for {model}:\n"
            f"{completed.stdout}\n{completed.stderr}"
        )
    values = re.findall(NUMBER, completed.stdout)
    if not values:
        raise RuntimeError(f"no numeric output from {tool.name}: {completed.stdout}")
    return float(values[-1])


def ape(predicted: float, expected: float) -> float:
    if expected == 0:
        return 0.0 if predicted == 0 else float("inf")
    return abs(predicted / expected - 1.0) * 100.0


def predictor_precision(value: int) -> float:
    """Match the six-significant-digit text emitted by Aspen prediction tools."""
    return float(f"{value:.6g}")


def materialize_size(source: Path, destination: Path, n: int) -> None:
    text = source.read_text(encoding="utf-8")
    updated, count = re.subn(
        r"(?m)^(\s*param\s+n\s*=\s*)[^\n}]+",
        lambda match: match.group(1) + str(n),
        text,
        count=1,
    )
    if count != 1:
        raise ValueError(f"{source}: missing unique param n declaration")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(updated, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--genaspen-root", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dot-n", type=int, default=1_073_741_824)
    parser.add_argument("--spmm-n", type=int, default=16_000_000)
    args = parser.parse_args()

    # dot preserves the CUDA expression `sum += a[i] * b[i]`:
    # one multiply, one add, two double loads, and one double store.
    # SpMM reads two int32 COO indices once per nonzero.  Its 1024-wide
    # inner loop performs an FMA-equivalent atomic update with three double
    # loads (vals, matrix, result) and one double store.
    q = args.spmm_n * 1024
    expected = {
        "dot": {
            "n": args.dot_n,
            "flops": 2 * args.dot_n,
            "loads": 16 * args.dot_n,
            "stores": 8 * args.dot_n,
        },
        "spmm": {
            "n": args.spmm_n,
            "flops": 2 * q,
            "loads": 8 * args.spmm_n + 24 * q,
            "stores": 8 * q,
        },
    }
    tools = args.genaspen_root / "aspen/tools/prediction"
    executables = {
        "flops": tools / "flop_prediction",
        "loads": tools / "load_prediction",
        "stores": tools / "store_prediction",
    }
    rows = []
    evaluated_dir = args.output.parent / "evaluated_models"
    for kernel in ("dot", "spmm"):
        source_model = args.model_dir / f"{kernel}.aspen"
        if not source_model.is_file():
            raise FileNotFoundError(source_model)
        model = evaluated_dir / f"{kernel}.aspen"
        materialize_size(source_model, model, expected[kernel]["n"])
        row = {"kernel": kernel, "n": expected[kernel]["n"]}
        for metric, executable in executables.items():
            predicted = predict(executable, model, args.genaspen_root)
            exact_reference = expected[kernel][metric]
            reference = predictor_precision(exact_reference)
            error = ape(predicted, reference)
            row[f"predicted_{metric}"] = predicted
            row[f"source_exact_{metric}"] = exact_reference
            row[f"reference_{metric}"] = reference
            row[f"{metric[:-1] if metric.endswith('s') else metric}_ape_percent"] = error
            if error != 0.0:
                raise SystemExit(
                    f"{kernel} {metric}: predicted={predicted}, "
                    f"reference={reference}, APE={error}"
                )
        predicted_mop = row["predicted_loads"] + row["predicted_stores"]
        exact_reference_mop = (
            row["source_exact_loads"] + row["source_exact_stores"]
        )
        reference_mop = row["reference_loads"] + row["reference_stores"]
        row["predicted_mop"] = predicted_mop
        row["source_exact_mop"] = exact_reference_mop
        row["reference_mop"] = reference_mop
        row["mop_ape_percent"] = ape(predicted_mop, reference_mop)
        if row["mop_ape_percent"] != 0.0:
            raise SystemExit(f"{kernel} MOP APE={row['mop_ape_percent']}")
        rows.append(row)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("HIP_DOT_SPMM_STATIC_EXACT rows=2 max_ape_percent=0.0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
