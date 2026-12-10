#!/usr/bin/env python3
"""Select generic versus context-rich prompts from explicit context metadata.

This restores the GH1 path distinction without inspecting application or
kernel names.  The patch is applied only to a disposable generator copy.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"{label}: expected one match, found {count}")
    return text.replace(old, new, 1)


def patch_hip(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    text = replace_once(
        text,
        '        app_name = input_path.stem.removeprefix("inputs_")\n'
        '        context_path = (',
        '        app_name = input_path.stem.removeprefix("inputs_")\n'
        '        for suffix in ("_hip", "_cuda", "_julia", "_jlir"):\n'
        '            if app_name.endswith(suffix):\n'
        '                app_name = app_name.removesuffix(suffix)\n'
        '                break\n'
        '        context_path = (',
        "HIP context filename suffix",
    )
    text = replace_once(
        text,
        '        json_ir_rules = load_prompt_file('
        '"json_ir_kernel_rules_lulesh_gh1_route_amd.md")',
        '        prompt_profile = (info.get("application_context") or {}).get(\n'
        '            "prompt_profile", "generic"\n'
        '        )\n'
        '        json_ir_prompt = (\n'
        '            "json_ir_kernel_rules_lulesh_gh1_route_amd.md"\n'
        '            if prompt_profile == "lulesh"\n'
        '            else "json_ir_kernel_rules_gh1_route_amd.md"\n'
        '        )\n'
        '        json_ir_rules = load_prompt_file(json_ir_prompt)',
        "HIP JSON prompt profile",
    )
    text = replace_once(
        text,
        '        aspen_rules = load_prompt_file('
        '"aspen_rules_lulesh_gh1_route_amd.md")',
        '        aspen_prompt_name = (\n'
        '            "aspen_rules_lulesh_gh1_route_amd.md"\n'
        '            if prompt_profile == "lulesh"\n'
        '            else "aspen_rules_gh1_route_amd.md"\n'
        '        )\n'
        '        aspen_rules = load_prompt_file(aspen_prompt_name)',
        "HIP Aspen prompt profile",
    )
    text = replace_once(
        text,
        '        aspen_rules = load_prompt_file(aspen_prompt_name)\n',
        '        aspen_rules = load_prompt_file(aspen_prompt_name)\n'
        '        aspen_rules = (\n'
        '            "HIGHEST-PRECEDENCE GENERAL METADATA CONTRACT:\\n"\n'
        '            "When application context contains model_parameters, "\n'
        '            "the Aspen model is invalid unless every supplied name "\n'
        '            "and numeric value appears exactly once as a top-level "\n'
        '            "param. Metadata never changes execution counts or "\n'
        '            "memory traits.\\n\\n"\n'
        '            + aspen_rules\n'
        '        )\n',
        "HIP mandatory metadata contract",
    )
    path.write_text(text, encoding="utf-8")


def patch_julia(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    text = replace_once(
        text,
        '        if application_context:\n'
        '            json_ir_rules = load_prompt_file('
        '"json_ir_kernel_rules_julia_lulesh_gh1_route_amd.md")\n'
        '        else:\n'
        '            json_ir_rules = load_prompt_file('
        '"json_ir_kernel_rules_julia_gh1_route_amd.md")',
        '        prompt_profile = (application_context or {}).get(\n'
        '            "prompt_profile", "generic"\n'
        '        )\n'
        '        json_ir_prompt = (\n'
        '            "json_ir_kernel_rules_julia_lulesh_gh1_route_amd.md"\n'
        '            if prompt_profile == "lulesh"\n'
        '            else "json_ir_kernel_rules_julia_gh1_route_amd.md"\n'
        '        )\n'
        '        json_ir_rules = load_prompt_file(json_ir_prompt)',
        "Julia JSON prompt profile",
    )
    text = replace_once(
        text,
        '        json_ir_rules = load_prompt_file(json_ir_prompt)\n',
        '        json_ir_rules = load_prompt_file(json_ir_prompt)\n'
        '        json_ir_rules += (\n'
        '            "\\n\\nHIGHEST-PRECEDENCE GENERAL HELPER CONTRACT:\\n"\n'
        '            "Recursively summarize every reachable device helper "\n'
        '            "whose definition is supplied. Preserve source call-site "\n'
        '            "and loop repetition, and never omit helper FLOPs or "\n'
        '            "global-memory operations. Derive all counts from source "\n'
        '            "and ordinary context; do not copy expected totals.\\n"\n'
        '        )\n',
        "Julia reachable-helper contract",
    )
    text = replace_once(
        text,
        '        if application_context:\n'
        '            aspen_rules = load_prompt_file('
        '"aspen_rules_lulesh_gh1_route_amd.md")\n'
        '        else:\n'
        '            aspen_rules = load_prompt_file('
        '"aspen_rules_gh1_route_amd.md")',
        '        aspen_prompt_name = (\n'
        '            "aspen_rules_lulesh_gh1_route_amd.md"\n'
        '            if prompt_profile == "lulesh"\n'
        '            else "aspen_rules_gh1_route_amd.md"\n'
        '        )\n'
        '        aspen_rules = load_prompt_file(aspen_prompt_name)',
        "Julia Aspen prompt profile",
    )
    text = replace_once(
        text,
        '        aspen_rules = load_prompt_file(aspen_prompt_name)\n',
        '        aspen_rules = load_prompt_file(aspen_prompt_name)\n'
        '        aspen_rules = (\n'
        '            "HIGHEST-PRECEDENCE GENERAL METADATA CONTRACT:\\n"\n'
        '            "When application context contains model_parameters, "\n'
        '            "the Aspen model is invalid unless every supplied name "\n'
        '            "and numeric value appears exactly once as a top-level "\n'
        '            "param. Metadata never changes execution counts or "\n'
        '            "memory traits.\\n\\n"\n'
        '            + aspen_rules\n'
        '        )\n',
        "Julia mandatory metadata contract",
    )
    path.write_text(text, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("genaspen_root", type=Path)
    args = parser.parse_args()
    root = args.genaspen_root.resolve()
    if str(root).startswith("/work/CSPP/ohara_803/genaspen"):
        raise RuntimeError("refusing to patch the canonical GenASPEN tree")
    scripts = root / "src/agenticGenASPEN"
    patch_hip(scripts / "agenticGenASPEN_cot.py")
    patch_julia(scripts / "agenticGenASPEN_cot_julia.py")
    print("installed general prompt-profile selection")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
