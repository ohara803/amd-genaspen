#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--phase", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    text = args.log.read_text(encoding="utf-8")
    matches = re.findall(
        rf"\[RESULT\]\s+kernel=(\S+)\s+problem_n=(\d+)\s+effective_n=(\d+)\s+"
        rf"iterations=(\d+)\s+single_ms=({NUMBER})\s+repeated_s=({NUMBER})\s+avg_ms=({NUMBER})",
        text,
    )
    if len(matches) != 1:
        raise RuntimeError(f"expected one RESULT in {args.log}, found {len(matches)}")
    kernel, n, effective, iterations, runtime_ms, _, _ = matches[0]
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        fieldnames = ("implementation", "family", "kernel", "phase", "n",
                      "effective_n", "iterations", "runtime_ms")
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow({
            "implementation": "hip", "family": "xscg", "kernel": kernel,
            "phase": args.phase, "n": n, "effective_n": effective,
            "iterations": iterations, "runtime_ms": runtime_ms,
        })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
