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
    fig = plt.figure(figsize=(14.5, 15.6))
    grid = fig.add_gridspec(4, 2, height_ratios=(1, 1, 1, 0.58))
    axes = []
    for row_index in range(3):
        left = fig.add_subplot(grid[row_index, 0])
        right = fig.add_subplot(grid[row_index, 1], sharey=left)
        axes.append((left, right))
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

    size_ax = fig.add_subplot(grid[3, :])
    size_ax.axis("off")
    new_sizes = (
        "NEW LOWER SWEEP (filled squares; HIP = Julia)\n"
        "Type 0 [axpy, copy, dot, softmax, gelu, relu]\n"
        "  262,144; 524,288; 1,048,576; 2,097,152; 4,194,304; 8,388,608; 16,777,216\n"
        "stencil_1d\n"
        "  262,144; 524,288; 1,048,576; 2,097,152; 4,194,304; 8,388,608;\n"
        "  16,777,216; 33,554,432; 67,108,864\n"
        "stencil_2d / laplace\n"
        "  256; 384; 512; 768; 1,024; 1,536; 2,048; 3,072; 4,096\n"
        "stencil_3d\n"
        "  32; 48; 64; 80; 96; 128; 160; 192; 256; 300\n"
        "spmv / spmm\n"
        "  16,384; 32,768; 65,536; 131,072; 262,144; 524,288; 1,048,576"
    )
    prior_sizes = (
        "PRIOR MI300A (open circles; plotted data)\n"
        "Type 0 HIP and Julia (except Julia axpy)\n"
        "  16,777,216; 23,726,566; 33,554,432; 47,453,133; 67,108,864;\n"
        "  94,906,266; 134,217,728; 189,812,531; 268,435,456; 379,625,062;\n"
        "  536,870,912; 759,250,125; 1,073,741,824; 1,518,500,250; 2,147,483,648\n"
        "Julia axpy: 16,777,216; 23,726,566; 67,108,864; 94,906,266;\n"
        "  268,435,456; 379,625,062; 759,250,125; 1,073,741,824\n"
        "stencil_1d: 67,108,864; 94,906,266; 189,812,531; 268,435,456;\n"
        "  379,625,062; 759,250,125; 1,073,741,824; 1,518,500,250; 2,147,483,648\n"
        "stencil_2d / laplace: 4,096; 6,144; 8,192; 12,288; 16,384; 24,576\n"
        "stencil_3d: 300; 350; 400; 450; 500; 550; 600; 650; 700\n"
        "spmv / spmm: 1,000,000; 2,000,000; 4,000,000; 6,000,000;\n"
        "  8,000,000; 12,000,000; 16,000,000"
    )
    size_ax.text(0.01, 0.98, new_sizes, ha="left", va="top",
                 fontsize=8.4, linespacing=1.28, family="monospace")
    size_ax.text(0.51, 0.98, prior_sizes, ha="left", va="top",
                 fontsize=8.4, linespacing=1.28, family="monospace")

    fig.suptitle("AMD MI300A measured power: lower-size transition and prior range",
                 fontsize=16, y=0.995)
    fig.text(0.5, 0.014,
             "Filled squares/solid lines: new lower-size sweep; open circles/dashed lines: prior measurements",
             ha="center", fontsize=10)
    fig.tight_layout(rect=(0, 0.033, 1, 0.975), h_pad=2.4, w_pad=2.0)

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
