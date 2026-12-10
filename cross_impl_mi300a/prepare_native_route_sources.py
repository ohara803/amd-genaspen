#!/usr/bin/env python3
"""Prepare source-derived HIP/Julia inputs for native-route regeneration.

This script creates generation-only source bundles and application-context
copies.  It never reads or copies a saved Aspen application model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

from prepare_julia_ports import common as port_julia_text


XSCG = {
    "xsbench": ("XSBENCH_lookup", 134_217_728, 8),
    "cg_stencil_ap": ("CG_stencil_ap", 134_217_728, 9),
    "cg_dot_partial": ("CG_dot_partial", 134_217_728, 9),
    "cg_reduce_partial": ("CG_reduce_partial", 16_777_216, 9),
    "cg_update_x_r_z": ("CG_update_x_r_z", 134_217_728, 9),
    "cg_update_p": ("CG_update_p", 134_217_728, 9),
}

FMO = {
    "fmo_gmat_clr": ("gmat_clr", "gpu_Gmat_clr", 3_364),
    "fmo_direct": (
        "direct", "gpu_twoint_direct_ssss_static_mixed", 1_464_616,
    ),
    "fmo_gmat_add": ("gmat_add", "gpu_Gmat_add", 3_364),
    "fmo_ifc_clear": ("ifc_clear", "gpu_ifc4c_ClearVfrg", 1_711),
    "fmo_ifc": (
        "ifc", "gpu_ifc4c_os_ssss_static_mixed", 2_927_521,
    ),
    "fmo_ifc_psum": ("ifc_psum", "gpu_ifc4c_PsumVfrg", 1_711),
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def rename_julia_entry(text: str, entry: str) -> str:
    pattern = rf"(?m)^(\s*function\s+){re.escape(entry)}(!?\s*\()"
    replacement = rf"\1{entry}_kernel\2"
    updated, count = re.subn(pattern, replacement, text, count=1)
    if count != 1:
        raise ValueError(f"expected one Julia entry definition for {entry}")
    return updated


def prepare_xscg(language: str, reference: Path, output: Path) -> list[dict]:
    source_root = output / "sources"
    context_root = output / "application_context"
    source_root.mkdir(parents=True)
    context_root.mkdir(parents=True)
    cases: list[dict] = []

    for key, (reported_kernel, model_n, power_type) in XSCG.items():
        if key == "xsbench":
            if language == "hip":
                source = reference / "xscg/generation_sources/xsbench_kernel.cu"
                destination = source_root / "xsbench.cu"
            else:
                source = reference / "xscg/xsbench_kernel.jl"
                destination = source_root / "xsbench.jl"
            context_source = (
                reference
                / "xscg/generation_cases/cuda_direct/xsbench_n1400000000"
                / "config/application_context/xsbench.json"
            )
            context = json.loads(context_source.read_text(encoding="utf-8"))
        else:
            slug = key.removeprefix("cg_")
            if language == "hip":
                source = reference.parent / "generation_sources/cg_cuda" / f"{slug}.cu"
                destination = source_root / f"{key}.cu"
            else:
                source = reference / "xscg/julia_kernel_only_cg" / f"{slug}.jl"
                destination = source_root / f"{key}.jl"
            context = {
                "application": "Conjugate-gradient kernel",
                "limitations": {
                    "scope": (
                        "Model parameters only; derive all execution counts, "
                        "operations, arrays, and access traits from source."
                    )
                },
            }
        text = source.read_text(encoding="utf-8")
        if language == "julia":
            text = port_julia_text(text)
        destination.write_text(text, encoding="utf-8")
        context["prompt_profile"] = "lulesh" if key == "xsbench" else "generic"
        context["model_parameters"] = {"dedicated_power_model_type": power_type}
        context_path = context_root / f"{key}.json"
        write_json(context_path, context)
        cases.append({
            "key": key,
            "reported_kernel": reported_kernel,
            "model_n": model_n,
            "source": str(destination),
            "context": str(context_path),
            "prompt_profile": "lulesh" if key == "xsbench" else "generic",
        })
    return cases


def prepare_fmo(language: str, reference: Path, contexts: Path,
                output: Path) -> list[dict]:
    source_root = output / "sources"
    context_root = output / "application_context"
    source_root.mkdir(parents=True)
    context_root.mkdir(parents=True)
    cuda_root = reference / "fmo/cuda_snapshot"
    julia_root = reference / "fmo/julia_snapshot"
    common_cuda = (cuda_root / "static_mixed.cuh").read_text(encoding="utf-8")
    common_julia = port_julia_text(
        (julia_root / "common_mixed.jl").read_text(encoding="utf-8")
    )
    cases: list[dict] = []
    for key, (slug, entry, model_n) in FMO.items():
        if language == "hip":
            source = cuda_root / f"{entry}.cu"
            destination = source_root / f"{key}.cu"
            text = common_cuda + "\n" + source.read_text(encoding="utf-8")
        else:
            source = julia_root / f"{entry}.jl"
            destination = source_root / f"{key}.jl"
            kernel_text = port_julia_text(source.read_text(encoding="utf-8"))
            kernel_text = rename_julia_entry(kernel_text, entry)
            text = common_julia + "\n" + kernel_text
        destination.write_text(text, encoding="utf-8")
        context_source = contexts / f"{slug}_N58.json"
        context = json.loads(context_source.read_text(encoding="utf-8"))
        context["prompt_profile"] = "lulesh"
        context["model_parameters"] = {
            "openfmo_runtime_model_type": 8,
            "openfmo_power_model_type": 10,
        }
        context_path = context_root / f"{key}.json"
        write_json(context_path, context)
        cases.append({
            "key": key,
            "reported_kernel": slug,
            "model_n": model_n,
            "source": str(destination),
            "context": str(context_path),
            "prompt_profile": "lulesh",
        })
    return cases


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--language", choices=("hip", "julia"), required=True)
    parser.add_argument("--family", choices=("xscg", "fmo"), required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--fmo-contexts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")
    args.output.mkdir(parents=True)
    if args.family == "xscg":
        cases = prepare_xscg(args.language, args.reference, args.output)
    else:
        cases = prepare_fmo(
            args.language, args.reference, args.fmo_contexts, args.output,
        )
    for case in cases:
        case["source_sha256"] = sha256(Path(case["source"]))
        case["context_sha256"] = sha256(Path(case["context"]))
    write_json(args.output / "cases.json", cases)
    print(
        f"PREPARE_NATIVE_ROUTE_SUCCESS language={args.language} "
        f"family={args.family} cases={len(cases)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
