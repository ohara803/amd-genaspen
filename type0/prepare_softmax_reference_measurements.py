#!/usr/bin/env python3
"""Adapt legacy softmax measurements for prediction-only source comparison.

The measured runtime, power, and energy remain those of the pre-change kernel.
Only the source-derived static traffic is changed from two double loads to one.
The output must therefore be labelled as a reference comparison, not a fresh
post-change measurement.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_csv", type=Path)
    parser.add_argument("output_csv", type=Path)
    parser.add_argument("audit_json", type=Path)
    args = parser.parse_args()

    with args.input_csv.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    changed = 0
    for row in rows:
        if row["kernel"] != "softmax":
            continue
        n = int(row["n"])
        row["loads_bytes"] = str(float(8 * n))
        row["stores_bytes"] = str(float(8 * n))
        row["bytes"] = str(float(16 * n))
        runtime_ms = float(row["actual_runtime_ms"])
        row["effective_bandwidth_GB_per_s"] = str(
            float(row["bytes"]) / runtime_ms / 1.0e6
        )
        changed += 1
    if changed != 15:
        raise RuntimeError(f"expected 15 softmax rows, changed {changed}")

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    args.audit_json.write_text(json.dumps({
        "status": "REFERENCE_ONLY_NO_POST_CHANGE_MEASUREMENT",
        "softmax_rows_changed": changed,
        "static_change": "loads_bytes: 16*n -> 8*n; total bytes: 24*n -> 16*n",
        "unchanged_legacy_fields": [
            "actual_runtime_ms", "actual_power_W", "actual_energy_J"
        ],
    }, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
