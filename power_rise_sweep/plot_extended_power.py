#!/usr/bin/env python3
"""Plot prior and lower-size MI300A measured-power sweeps."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


GROUPS = {
    "Type 0": ["axpy", "copy", "dot", "softmax", "gelu", "relu"],
    "Stencil + Laplace": ["stencil_1d", "stencil_2d", "stencil_3d", "laplace"],
    "Sparse": ["spmv", "spmm"],
}


def read_rows(path: Path, system: str | None = None,
              campaign: str = "lower sweep") -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            kernel = raw["kernel"]
            group = next((g for g, kernels in GROUPS.items() if kernel in kernels), None)
            if group is None:
                continue
            rows.append({
                "system": system or raw["system"],
                "group": group,
                "kernel": kernel,
                "phase": raw.get("phase", "sweep"),
                "n": int(float(raw["n"])),
                "actual_power_W": float(raw["actual_power_W"]),
                "actual_runtime_ms": float(raw.get("actual_runtime_ms") or "nan"),
                "campaign": campaign,
                "source": path.name,
            })
    return rows


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--hip", type=Path, required=True)
    parser.add_argument("--hip-supplement", type=Path, required=True)
    parser.add_argument("--julia", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    prior = read_rows(args.prior, campaign="prior")
    hip = read_rows(args.hip, "HIP")
    supplement = read_rows(args.hip_supplement, "HIP")
    supplement_keys = {(r["kernel"], r["n"]) for r in supplement}
    hip = [r for r in hip if (r["kernel"], r["n"]) not in supplement_keys]
    julia = read_rows(args.julia, "Julia")
    rows = prior + hip + supplement + julia

    lower = [r for r in rows if r["campaign"] == "lower sweep"]
    expected = {"HIP": 93, "Julia": 93}
    for system, count in expected.items():
        actual = sum(r["system"] == system for r in lower)
        if actual != count:
            raise ValueError(f"{system} lower-sweep rows: expected {count}, got {actual}")

    colors = plt.get_cmap("tab10").colors
    fig, axes = plt.subplots(3, 2, figsize=(14.5, 12.0), sharey="row")
    systems = ["HIP", "Julia"]
    for row_index, (group, kernels) in enumerate(GROUPS.items()):
        for col_index, system in enumerate(systems):
            ax = axes[row_index][col_index]
            for kernel_index, kernel in enumerate(kernels):
                color = colors[kernel_index]
                old = sorted(
                    (r for r in rows if r["system"] == system
                     and r["group"] == group and r["kernel"] == kernel
                     and r["campaign"] == "prior"),
                    key=lambda r: r["n"],
                )
                new = sorted(
                    (r for r in rows if r["system"] == system
                     and r["group"] == group and r["kernel"] == kernel
                     and r["campaign"] == "lower sweep"),
                    key=lambda r: r["n"],
                )
                if old:
                    ax.plot([r["n"] for r in old], [r["actual_power_W"] for r in old],
                            color=color, alpha=0.42, linewidth=1.1, linestyle="--",
                            marker="o", markersize=4.5, markerfacecolor="none")
                if new:
                    ax.plot([r["n"] for r in new], [r["actual_power_W"] for r in new],
                            color=color, linewidth=1.7, marker="s", markersize=5.2,
                            label=kernel)
            letter = chr(ord("a") + row_index * 2 + col_index)
            ax.set_title(f"({letter}) {group} — {system}", loc="left")
            ax.set_xscale("log")
            ax.set_xlabel("Problem size n (log scale)")
            if col_index == 0:
                ax.set_ylabel("Measured power (W)")
            ax.grid(True, which="major", alpha=0.28)
            ax.legend(frameon=False, fontsize=9, ncol=1, loc="best")

    fig.suptitle("AMD MI300A measured power: lower-size transition and prior range",
                 fontsize=16, y=0.995)
    fig.text(0.5, 0.012,
             "Filled squares/solid lines: new lower-size sweep; open circles/dashed lines: prior measurements",
             ha="center", fontsize=10)
    fig.tight_layout(rect=(0, 0.035, 1, 0.975), h_pad=2.5, w_pad=2.0)

    stem = args.output_dir / "mi300a_actual_power_extended_lower_sizes"
    outputs = []
    for suffix in ("pdf", "svg", "png"):
        path = stem.with_suffix(f".{suffix}")
        fig.savefig(path, dpi=220 if suffix == "png" else None, bbox_inches="tight")
        outputs.append(path)
    plt.close(fig)

    fields = ["system", "group", "kernel", "phase", "n", "actual_power_W",
              "actual_runtime_ms", "campaign", "source"]
    write_csv(args.output_dir / "extended_power_points.csv", rows, fields)
    summary = []
    grouped: dict[tuple[str, str, str], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["system"]), str(row["kernel"]),
                 str(row["campaign"]))].append(row)
    for (system, kernel, campaign), values in sorted(grouped.items()):
        powers = [float(r["actual_power_W"]) for r in values]
        sizes = [int(r["n"]) for r in values]
        mean = sum(powers) / len(powers)
        variance = sum((p - mean) ** 2 for p in powers) / len(powers)
        summary.append({
            "system": system, "kernel": kernel, "campaign": campaign,
            "points": len(values), "min_n": min(sizes), "max_n": max(sizes),
            "min_power_W": min(powers), "max_power_W": max(powers),
            "mean_power_W": mean,
            "power_cv_percent": variance ** 0.5 / mean * 100 if mean else 0.0,
        })
    summary_fields = ["system", "kernel", "campaign", "points", "min_n", "max_n",
                      "min_power_W", "max_power_W", "mean_power_W", "power_cv_percent"]
    write_csv(args.output_dir / "power_range_summary.csv", summary, summary_fields)
    audit = {
        "inputs": {name: str(getattr(args, name))
                   for name in ("prior", "hip", "hip_supplement", "julia")},
        "lower_sweep_rows": expected,
        "total_rows": len(rows),
        "outputs": {path.name: sha256(path) for path in outputs},
    }
    (args.output_dir / "plot_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
