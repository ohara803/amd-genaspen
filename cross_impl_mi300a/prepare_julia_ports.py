#!/usr/bin/env python3
"""Create job-local AMDGPU.jl ports without touching the GH1 snapshots."""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path


def common(text: str) -> str:
    replacements = (
        ("using CUDA", "using AMDGPU"),
        ("CUDA.functional()", "AMDGPU.functional()"),
        ("CUDA.allowscalar(false)", "AMDGPU.allowscalar(false)"),
        ("CUDA.free_memory()", "AMDGPU.free_memory()"),
        ("CUDA.unsafe_free!", "AMDGPU.unsafe_free!"),
        ("CUDA.synchronize()", "AMDGPU.synchronize()"),
        ("CUDA.@allowscalar", "AMDGPU.@allowscalar"),
        ("CUDA.zeros", "AMDGPU.zeros"),
        ("CUDA.ones", "AMDGPU.ones"),
        ("CuArray", "ROCArray"),
        ("threadIdx()", "workitemIdx()"),
        ("blockIdx()", "workgroupIdx()"),
        ("blockDim()", "workgroupDim()"),
        ("gridDim()", "gridGroupDim()"),
        ("CUDA.sync_threads()", "AMDGPU.sync_workgroup()"),
        ("CUDA.threadfence()", "AMDGPU.sync_workgroup()"),
    )
    for old, new in replacements:
        text = text.replace(old, new)
    return text


def port_fmo(source: Path, destination: Path) -> None:
    shutil.copytree(source, destination)
    for path in destination.glob("*.jl"):
        text = common(path.read_text(encoding="utf-8"))
        text = text.replace(
            "CUDA.atomic_add!(pointer(d.V_frg, ij + 1), contribution)",
            "AMDGPU.@atomic d.V_frg[ij + 1] += contribution",
        )
        # AMDGPU @roc gridsize is the number of workgroups, matching CUDA's
        # blocks= value.  Multiplying by threads over-launches every kernel and
        # causes out-of-bounds accesses in kernels without a global bounds
        # guard (for example FMO's private-G clear kernel).
        text = re.sub(
            r"@cuda\s+threads=([^\s]+)\s+blocks=(.*?)\s+(gpu_[A-Za-z0-9_]+!\()",
            r"AMDGPU.@roc groupsize=\1 gridsize=\2 \3",
            text,
        )
        text = text.replace("synchronize()", "AMDGPU.synchronize()")
        text = text.replace("AMDGPU.AMDGPU.synchronize()", "AMDGPU.synchronize()")
        path.write_text(text, encoding="utf-8")

    # The current Julia generator recognizes @kernel functions and plain
    # functions whose names end in `_kernel`.  Keep the executable port
    # unchanged and create a model-generation-only spelling for FMO direct.
    direct = destination / "gpu_twoint_direct_ssss_static_mixed.jl"
    model_direct = destination / "gpu_twoint_direct_ssss_static_mixed_kernel.jl"
    text = direct.read_text(encoding="utf-8")
    old = "function gpu_twoint_direct_ssss_static_mixed!("
    if text.count(old) != 1:
        raise RuntimeError("unexpected FMO direct kernel declaration")
    model_direct.write_text(
        text.replace(
            old,
            "function gpu_twoint_direct_ssss_static_mixed_kernel!(",
            1,
        ),
        encoding="utf-8",
    )


def port_xscg(reference: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("cg.jl", "xsbench.jl"):
        text = common((reference / "xscg/julia" / name).read_text(encoding="utf-8"))
        # The canonical launch helpers name their block count `blocks`.
        text = re.sub(
            r"CUDA\.@cuda\s+threads=([^\s]+)\s+blocks=([^\s]+)\s+",
            r"AMDGPU.@roc groupsize=\1 gridsize=\2 ",
            text,
        )
        text = re.sub(
            r"@cuda\s+threads=([^\s]+)\s+blocks=([^\s]+)\s+",
            r"AMDGPU.@roc groupsize=\1 gridsize=\2 ",
            text,
        )
        # MeasurementContext is unused by our MI300A driver.  Keep the file
        # parsable even though AMDGPU does not expose CUDA's event API.
        text = text.replace("CUDA.CuEvent()", "nothing")
        (destination / name).write_text(text, encoding="utf-8")
    kernel_only = destination / "kernel_only"
    shutil.copytree(reference / "xscg/julia_kernel_only_cg", kernel_only / "cg")
    shutil.copy2(reference / "xscg/xsbench_kernel.jl", kernel_only / "xsbench_kernel.jl")
    for path in kernel_only.rglob("*.jl"):
        path.write_text(common(path.read_text(encoding="utf-8")), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")
    args.output.mkdir(parents=True)
    port_fmo(args.reference / "fmo/julia_snapshot", args.output / "fmo")
    port_xscg(args.reference, args.output / "xscg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
