#!/usr/bin/env python3
"""Verify SpMV/SpMM ASPEN model-generation counts at multiple sizes."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path


NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
KERNELS = ("spmv", "spmm")
SIZES = (2_000_000, 6_000_000, 12_000_000)


def parse_output(path: Path) -> dict[str, float]:
    text = path.read_text(encoding="utf-8")
    values: dict[str, float] = {}
    for key in ("flops", "loads", "stores"):
        matches = re.findall(rf"(?m)^{key}\s+({NUMBER})\s*$", text)
        if not matches:
            raise ValueError(f"{path}: missing {key}")
        values[key] = float(matches[-1])
    return values


def ape(predicted: float, expected: int) -> float:
    return abs(predicted / expected - 1.0) * 100.0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = []
    for kernel in KERNELS:
        multiplier = 1024 if kernel == "spmm" else 1
        for n in SIZES:
            predicted = parse_output(args.raw_dir / f"{kernel}_n{n}.stdout.txt")
            q = n * multiplier
            expected = {"flops": 2 * q, "loads": 32 * q, "stores": 8 * q}
            row = {"kernel": kernel, "n": n}
            for metric in ("flops", "loads", "stores"):
                error = ape(predicted[metric], expected[metric])
                row[f"predicted_{metric}"] = predicted[metric]
                row[f"expected_{metric}"] = expected[metric]
                row[f"{metric[:-1] if metric.endswith('s') else metric}_ape_percent"] = error
                if error != 0.0:
                    raise SystemExit(
                        f"{kernel} n={n} {metric}: predicted={predicted[metric]} "
                        f"expected={expected[metric]} APE={error}"
                    )
            rows.append(row)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"SPARSE_MODEL_GENERATION_EXACT rows={len(rows)} max_ape_percent=0.0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
