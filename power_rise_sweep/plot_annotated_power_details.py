#!/usr/bin/env python3
"""Create readable in-plot problem-size annotations for the power sweeps."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from plot_extended_power import read_rows


COLORS = plt.get_cmap("tab10").colors


def select(rows, system, group, kernel, campaign):
    return sorted(
        (r for r in rows if r["system"] == system and r["group"] == group
         and r["kernel"] == kernel and r["campaign"] == campaign),
        key=lambda r: r["n"],
    )


def plot_group_series(ax, rows, system, group, kernels):
    for index, kernel in enumerate(kernels):
        color = COLORS[index]
        old = select(rows, system, group, kernel, "prior")
        new = select(rows, system, group, kernel, "lower sweep")
        if old:
            ax.plot([r["n"] for r in old], [r["actual_power_W"] for r in old],
                    color=color, alpha=0.42, linewidth=1.2, linestyle="--",
                    marker="o", markersize=5, markerfacecolor="none")
        if new:
            ax.plot([r["n"] for r in new], [r["actual_power_W"] for r in new],
                    color=color, linewidth=1.9, marker="s", markersize=5.5,
                    label=kernel)


def annotate_size_rulers(ax, new_sizes, old_sizes):
    for index, n in enumerate(new_sizes):
        ax.axvline(n, color="#3f3f3f", linestyle=":", linewidth=0.7, alpha=0.38)
        ax.annotate(
            f"{n:,}", xy=(n, 0.015), xycoords=("data", "axes fraction"),
            xytext=(0, 16 + 9 * (index % 2)), textcoords="offset points",
            ha="center", va="bottom", rotation=90, fontsize=6.4,
            color="#252525",
            arrowprops=dict(arrowstyle="-|>", linestyle=":", linewidth=0.65,
                            color="#3f3f3f", shrinkA=1, shrinkB=1),
        )
    for index, n in enumerate(old_sizes):
        ax.axvline(n, color="#3a7ca5", linestyle="--", linewidth=0.6, alpha=0.22)
        ax.annotate(
            f"{n:,}", xy=(n, 0.985), xycoords=("data", "axes fraction"),
            xytext=(0, -16 - 9 * (index % 2)), textcoords="offset points",
            ha="center", va="top", rotation=90, fontsize=6.0,
            color="#32688a",
            arrowprops=dict(arrowstyle="-|>", linestyle="--", linewidth=0.55,
                            color="#3a7ca5", shrinkA=1, shrinkB=1),
        )
    ax.text(0.01, 0.03, "NEW n →", transform=ax.transAxes, fontsize=8,
            va="bottom", ha="left", weight="bold")
    ax.text(0.01, 0.97, "PRIOR n →", transform=ax.transAxes, fontsize=8,
            va="top", ha="left", color="#32688a", weight="bold")


def create_shared_grid_figure(rows, group, kernels, title):
    fig, axes = plt.subplots(1, 2, figsize=(18, 7.6), sharey=True)
    for ax, system in zip(axes, ("HIP", "Julia")):
        plot_group_series(ax, rows, system, group, kernels)
        new_sizes = sorted({int(r["n"]) for r in rows if r["system"] == system
                            and r["group"] == group
                            and r["campaign"] == "lower sweep"})
        old_sizes = sorted({int(r["n"]) for r in rows if r["system"] == system
                            and r["group"] == group and r["campaign"] == "prior"})
        annotate_size_rulers(ax, new_sizes, old_sizes)
        ax.set_xscale("log")
        ax.set_title(system, fontsize=14)
        ax.set_xlabel("Problem size n (log scale)")
        ax.grid(True, which="major", alpha=0.22)
        ax.legend(frameon=False, ncol=2, loc="center right")
    axes[0].set_ylabel("Measured power (W)")
    fig.suptitle(title, fontsize=17)
    fig.text(0.5, 0.015,
             "Exact n labels are inside each plot; arrows point to their x positions. "
             "NEW: filled squares / dotted guides. PRIOR: open circles / dashed guides.",
             ha="center", fontsize=10)
    fig.tight_layout(rect=(0, 0.045, 1, 0.95), w_pad=2.0)
    return fig


def annotate_points(ax, values, campaign, color):
    for index, row in enumerate(values):
        above = campaign == "lower sweep"
        base = 13 + 10 * (index % 2)
        y_offset = base if above else -base
        ax.annotate(
            f"{int(row['n']):,}",
            xy=(row["n"], row["actual_power_W"]),
            xytext=(0, y_offset), textcoords="offset points",
            ha="center", va="bottom" if above else "top",
            rotation=62, fontsize=7.0, color=color,
            arrowprops=dict(arrowstyle="-|>", linestyle=":" if above else "--",
                            linewidth=0.65, color=color, shrinkA=1, shrinkB=2),
        )


def create_stencil_figure(rows):
    kernels = ["stencil_1d", "stencil_2d", "stencil_3d", "laplace"]
    fig, axes = plt.subplots(4, 2, figsize=(18, 18), sharey="row")
    for row_index, kernel in enumerate(kernels):
        for col_index, system in enumerate(("HIP", "Julia")):
            ax = axes[row_index][col_index]
            old = select(rows, system, "Stencil + Laplace", kernel, "prior")
            new = select(rows, system, "Stencil + Laplace", kernel, "lower sweep")
            if old:
                ax.plot([r["n"] for r in old], [r["actual_power_W"] for r in old],
                        color="#3a7ca5", alpha=0.65, linewidth=1.3,
                        linestyle="--", marker="o", markerfacecolor="none",
                        label="prior")
                annotate_points(ax, old, "prior", "#32688a")
            if new:
                ax.plot([r["n"] for r in new], [r["actual_power_W"] for r in new],
                        color="#b33a3a", linewidth=1.8, marker="s",
                        label="new lower sweep")
                annotate_points(ax, new, "lower sweep", "#8d2525")
            ax.set_xscale("log")
            ax.set_title(f"{kernel} — {system}", loc="left", fontsize=12)
            ax.set_xlabel("Problem size n (log scale)")
            if col_index == 0:
                ax.set_ylabel("Measured power (W)")
            ax.grid(True, which="major", alpha=0.22)
            ax.legend(frameon=False, loc="best")
    fig.suptitle("AMD MI300A measured power — Stencil/Laplace exact problem sizes",
                 fontsize=17)
    fig.text(0.5, 0.012,
             "Every number is embedded next to its measured point and connected by an arrow.",
             ha="center", fontsize=10)
    fig.tight_layout(rect=(0, 0.032, 1, 0.965), h_pad=2.2, w_pad=2.0)
    return fig


def save_figure(fig, output_dir, stem):
    paths = []
    for suffix in ("pdf", "svg", "png"):
        path = output_dir / f"{stem}.{suffix}"
        fig.savefig(path, dpi=230 if suffix == "png" else None,
                    bbox_inches="tight")
        paths.append(path)
    return paths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--hip", type=Path, required=True)
    parser.add_argument("--hip-supplement", type=Path, required=True)
    parser.add_argument("--julia", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = read_rows(args.prior, campaign="prior")
    hip = read_rows(args.hip, "HIP")
    supplement = read_rows(args.hip_supplement, "HIP")
    supplement_keys = {(r["kernel"], r["n"]) for r in supplement}
    rows += [r for r in hip if (r["kernel"], r["n"]) not in supplement_keys]
    rows += supplement + read_rows(args.julia, "Julia")

    figures = [
        (create_shared_grid_figure(
            rows, "Type 0", ["axpy", "copy", "dot", "softmax", "gelu", "relu"],
            "AMD MI300A measured power — Type 0 exact problem sizes"),
         "mi300a_power_type0_exact_sizes"),
        (create_stencil_figure(rows), "mi300a_power_stencil_laplace_exact_sizes"),
        (create_shared_grid_figure(
            rows, "Sparse", ["spmv", "spmm"],
            "AMD MI300A measured power — Sparse exact problem sizes"),
         "mi300a_power_sparse_exact_sizes"),
    ]
    multipage = args.output_dir / "mi300a_power_exact_sizes_all_groups.pdf"
    with PdfPages(multipage) as pdf:
        for fig, stem in figures:
            save_figure(fig, args.output_dir, stem)
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)
    print(multipage)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
