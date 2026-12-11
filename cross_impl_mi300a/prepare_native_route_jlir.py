#!/usr/bin/env python3
"""Prepare immutable GH1 JLIR inputs for AMD JLIR+LLM regeneration."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path


XSCG = {
    "xsbench": ("XSBENCH_lookup", 134_217_728, "xsbench_kernel", "xsbench_lookup_kernel!"),
    "cg_stencil_ap": ("CG_stencil_ap", 134_217_728, "stencil_ap", "stencil_ap_kernel!"),
    "cg_dot_partial": ("CG_dot_partial", 134_217_728, "dot_partial", "dot_partial_kernel!"),
    "cg_reduce_partial": ("CG_reduce_partial", 16_777_216, "reduce_partial", "reduce_partial_kernel!"),
    "cg_update_x_r_z": ("CG_update_x_r_z", 134_217_728, "update_x_r_z", "update_x_r_z_kernel!"),
    "cg_update_p": ("CG_update_p", 134_217_728, "update_p", "update_p_kernel!"),
}

FMO = {
    "fmo_gmat_clr": (
        "gmat_clr", "gpu_Gmat_clr", 2_595_781, "block_groups"
    ),
    "fmo_direct": (
        "direct", "gpu_twoint_direct_ssss_static_mixed", 2_595_781,
        "work_items",
    ),
    "fmo_gmat_add": (
        "gmat_add", "gpu_Gmat_add", 4_489, "work_items"
    ),
    "fmo_ifc_clear": (
        "ifc_clear", "gpu_ifc4c_ClearVfrg", 2_278, "work_items"
    ),
    "fmo_ifc": (
        "ifc", "gpu_ifc4c_os_ssss_static_mixed", 5_189_284,
        "work_items",
    ),
    "fmo_ifc_psum": (
        "ifc_psum", "gpu_ifc4c_PsumVfrg", 2_278, "work_items"
    ),
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def model_parameters(route: dict) -> dict[str, int]:
    parameters: dict[str, int] = {}
    runtime_type = int(route["runtime_type"])
    power_type = int(route["power_type"])
    if runtime_type == 8:
        parameters["openfmo_runtime_model_type"] = runtime_type
    if power_type in (8, 9):
        parameters["dedicated_power_model_type"] = power_type
    elif power_type == 10:
        parameters["openfmo_power_model_type"] = power_type
    return parameters


def prepare_xscg(reference: Path, routes: dict, output: Path) -> list[dict]:
    cases = []
    for key, (reported, model_n, slug, entry) in XSCG.items():
        if key == "xsbench":
            jlir_source = reference / "xscg/xsbench_kernel.jlir"
            julia_source = reference / "xscg/xsbench_kernel.jl"
            context_source = (
                reference / "xscg/generation_cases/cuda_direct/xsbench_n1400000000"
                / "config/application_context/xsbench.json"
            )
            context = json.loads(context_source.read_text(encoding="utf-8"))
            profile = "lulesh"
        else:
            jlir_source = reference / "xscg" / f"{slug}.jlir"
            julia_source = reference / "xscg/julia_kernel_only_cg" / f"{slug}.jl"
            context = {
                "application": "Conjugate-gradient kernel",
                "limitations": {
                    "scope": (
                        "Use the unchanged GH1 JLIR and Julia source. Derive all "
                        "execution counts and memory semantics from those inputs."
                    )
                },
            }
            profile = "generic"
        jlir = output / "jlir" / f"{key}.jlir"
        julia = output / "julia" / f"{key}.jl"
        jlir.parent.mkdir(parents=True, exist_ok=True)
        julia.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(jlir_source, jlir)
        shutil.copy2(julia_source, julia)
        context["prompt_profile"] = profile
        context["model_parameters"] = model_parameters(routes[key])
        context_path = output / "application_context" / f"{key}.json"
        write_json(context_path, context)
        cases.append({
            "key": key, "reported_kernel": reported, "model_n": model_n,
            "jlir": str(jlir), "julia": str(julia), "entry_function": entry,
            "context": str(context_path), "prompt_profile": profile,
            "jlir_sha256": sha256(jlir), "gh1_jlir_sha256": sha256(jlir_source),
            "julia_sha256": sha256(julia),
        })
    return cases


def prepare_fmo(reference: Path, contexts: Path, prepared_jlir: Path,
                routes: dict, output: Path) -> list[dict]:
    cases = []
    common = reference / "fmo/julia_snapshot/common_mixed.jl"
    for key, (reported, entry, model_n, launch_mode) in FMO.items():
        # GH1 did not feed the raw Julia-to-JLIR output directly to GenASPEN.
        # Use the captured N67 source.jlir after the documented deterministic
        # caller/specialization/atomic preparation step.
        jlir_source = prepared_jlir / f"{key}.jlir"
        julia_kernel = reference / "fmo/julia_snapshot" / f"{entry}.jl"
        jlir = output / "jlir" / f"{key}.jlir"
        julia = output / "julia" / f"{key}.jl"
        jlir.parent.mkdir(parents=True, exist_ok=True)
        julia.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(jlir_source, jlir)
        julia.write_text(
            common.read_text(encoding="utf-8").rstrip()
            + "\n\n"
            + julia_kernel.read_text(encoding="utf-8").lstrip(),
            encoding="utf-8",
        )
        context = json.loads(
            (contexts / f"{reported}_N67.json").read_text(encoding="utf-8")
        )
        context["prompt_profile"] = "lulesh"
        context["model_parameters"] = model_parameters(routes[key])
        runtime = context["runtime_configuration"]
        if launch_mode == "block_groups":
            execution_count = int(runtime["blocks"])
            logical_threads = execution_count * int(runtime["threads"])
        else:
            execution_count = None
            logical_threads = model_n
        context_path = output / "application_context" / f"{key}.json"
        write_json(context_path, context)
        cases.append({
            "key": key, "reported_kernel": reported, "model_n": model_n,
            "jlir": str(jlir), "julia": str(julia),
            "entry_function": entry + "!", "context": str(context_path),
            "prompt_profile": "lulesh", "jlir_sha256": sha256(jlir),
            "gh1_jlir_sha256": sha256(jlir_source), "julia_sha256": sha256(julia),
            "problem_n": int(runtime["nao"]),
            "execution_count": execution_count,
            "logical_threads": logical_threads,
            "julia_component_sha256": {
                "common_mixed.jl": sha256(common), f"{entry}.jl": sha256(julia_kernel),
            },
        })
    return cases


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", choices=("xscg", "fmo"), required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--fmo-contexts", type=Path, required=True)
    parser.add_argument("--fmo-prepared-jlir", type=Path, required=True)
    parser.add_argument("--expected-routes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")
    args.output.mkdir(parents=True)
    routes = json.loads(args.expected_routes.read_text(encoding="utf-8"))
    cases = (
        prepare_xscg(args.reference, routes, args.output)
        if args.family == "xscg"
        else prepare_fmo(
            args.reference, args.fmo_contexts, args.fmo_prepared_jlir,
            routes, args.output,
        )
    )
    if any(case["jlir_sha256"] != case["gh1_jlir_sha256"] for case in cases):
        raise SystemExit("a staged JLIR differs from its GH1 reference")
    write_json(args.output / "cases.json", cases)
    print(f"PREPARE_JLIR_NATIVE_ROUTE_SUCCESS family={args.family} cases={len(cases)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
