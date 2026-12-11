#!/usr/bin/env python3
"""Convert mi300a_measure.py text output into a compact CSV."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path


NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
RUN_RE = re.compile(r"^\[RUN\] (\S+) (\S+) n=(\d+) iterations=(\d+)$")
DATA_RE = re.compile(rf"^(\S+),(\d+),(\d+),({NUMBER}),({NUMBER}),")
POWER_RE = re.compile(
    rf"^\[POWER\] mean=({NUMBER}) W std=({NUMBER}) W CV=({NUMBER})% "
    r"selected=(\d+)/(\d+) quality=(\S+)$"
)


def parse(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    current: dict[str, object] | None = None

    def finish() -> None:
        nonlocal current
        if current and "actual_runtime_ms" in current and "actual_power_W" in current:
            runtime_ms = float(current["actual_runtime_ms"])
            power_w = float(current["actual_power_W"])
            current["actual_energy_J"] = runtime_ms / 1000.0 * power_w
            rows.append(current)
        current = None

    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = RUN_RE.match(line)
        if match:
            finish()
            current = {
                "kernel": match.group(1),
                "phase": match.group(2),
                "n": int(match.group(3)),
                "iterations": int(match.group(4)),
            }
            continue
        match = DATA_RE.match(line)
        if match and current and match.group(1) == current["kernel"]:
            if int(match.group(2)) == current["n"]:
                current["actual_runtime_ms"] = float(match.group(5))
            continue
        match = POWER_RE.match(line)
        if match and current:
            current.update(
                actual_power_W=float(match.group(1)),
                power_std_W=float(match.group(2)),
                power_cv_percent=float(match.group(3)),
                selected_samples=int(match.group(4)),
                total_samples=int(match.group(5)),
                power_quality=match.group(6),
            )
            continue
        if line.startswith("[RAW] ") and current:
            current["raw_power_csv"] = line[6:]
            finish()
    finish()
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = parse(args.log)
    if not rows:
        raise SystemExit("no complete measurements found")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "kernel", "phase", "n", "iterations", "actual_runtime_ms",
        "actual_power_W", "actual_energy_J", "power_std_W",
        "power_cv_percent", "selected_samples", "total_samples",
        "power_quality", "raw_power_csv",
    ]
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"HIP_MEASUREMENT_PARSE_SUCCESS rows={len(rows)} output={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
