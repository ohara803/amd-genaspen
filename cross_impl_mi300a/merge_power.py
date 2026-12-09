#!/usr/bin/env python3
"""Join runtime rows to AMD-SMI samples selected by monotonic intervals."""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path


def rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--interval", type=Path, required=True)
    parser.add_argument("--power", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    intervals: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for row in rows(args.interval):
        intervals[row["kernel"]].append(
            (float(row["start_monotonic_s"]), float(row["end_monotonic_s"]))
        )
    samples = [(float(row["monotonic_s"]), float(row["power_W"]))
               for row in rows(args.power)]
    output_rows = []
    for row in rows(args.runtime):
        selected = [power for stamp, power in samples
                    if any(start <= stamp <= stop
                           for start, stop in intervals[row["kernel"]])]
        if len(selected) < 8:
            raise RuntimeError(
                f"insufficient power samples for {row['kernel']}: {len(selected)}")
        trim = max(1, len(selected) // 10)
        used = selected[trim:-trim] if len(selected) > 2 * trim else selected
        mean = sum(used) / len(used)
        variance = sum((value - mean) ** 2 for value in used) / len(used)
        runtime_ms = float(row["runtime_ms"])
        output_rows.append({
            **row,
            "power_W": f"{mean:.12g}",
            "energy_J": f"{mean * runtime_ms / 1000.0:.12g}",
            "power_samples": len(selected),
            "power_used_samples": len(used),
            "power_cv_percent": f"{math.sqrt(variance) / mean * 100.0:.9g}",
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    exists = args.output.exists() and args.output.stat().st_size > 0
    with args.output.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output_rows[0]))
        if not exists:
            writer.writeheader()
        writer.writerows(output_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
