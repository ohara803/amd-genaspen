#!/usr/bin/env python3
"""Enforce a non-interactive, fully inlined JSON-IR generation contract.

This patch is applied only to a disposable GenASPEN copy. It adds no
application-specific counts or names: the generated model must still derive all
work from the supplied source and application context.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path


def replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"{label}: expected one match, found {count}")
    return text.replace(old, new, 1)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("generator", type=Path)
    args = parser.parse_args()
    path = args.generator.resolve()
    if "/work/CSPP/ohara_803/genaspen/" in path.as_posix():
        raise RuntimeError("refusing to modify the canonical GenASPEN tree")

    source = path.read_text(encoding="utf-8")
    source = replace_once(
        source,
        '        json_ir_rules = load_prompt_file("json_ir_kernel_rules_lulesh_general_record_access_amd_v3.md")\n'
        "        json_ir_rules += (\n",
        '        json_ir_rules = load_prompt_file("json_ir_kernel_rules_lulesh_general_record_access_amd_v3.md")\n'
        "        json_ir_rules += (\n"
        '            "\\n\\nHIGHEST-PRECEDENCE GENERAL OVERRIDE:\\n"\n'
        '            "Recursively inline every reachable helper whose definition is "\n'
        '            "present. Omit the optional top-level helpers representation, "\n'
        '            "and make every execute_blocks[].calls list empty. Derive all "\n'
        '            "counts from source semantics and application context; do not "\n'
        '            "invent or copy expected totals.\\n"\n'
        "        )\n"
        "        json_ir_rules += (\n",
        "general flattened prompt override",
    )
    source = replace_once(
        source,
        "                validate_json_ir_structure(parsed)\n"
        "                json_ir_object = parsed\n",
        "                validate_json_ir_structure(parsed)\n"
        "                if parsed.get(\"helpers\"):\n"
        "                    raise ValueError(\n"
        "                        \"General flattened contract requires helpers to be \"\n"
        "                        \"recursively inlined and the top-level helpers array omitted.\"\n"
        "                    )\n"
        "                nonempty_calls = [\n"
        "                    index for index, block in enumerate(parsed[\"execute_blocks\"])\n"
        "                    if block.get(\"calls\")\n"
        "                ]\n"
        "                if nonempty_calls:\n"
        "                    raise ValueError(\n"
        "                        \"General flattened contract requires every calls list \"\n"
        "                        f\"to be empty after recursive inlining; blocks={nonempty_calls}.\"\n"
        "                    )\n"
        "                json_ir_object = parsed\n",
        "flattened JSON validation",
    )

    expert_pattern = re.compile(
        r"def invoke_expert\(state: State\):\n.*?\n(?=def save_model\(state: State\):)",
        flags=re.DOTALL,
    )
    source, count = expert_pattern.subn(
        "def invoke_expert(state: State):\n"
        "    raise RuntimeError(\n"
        "        \"Generated Aspen model failed deterministic validation; \"\n"
        "        \"non-interactive workflow forbids direct model repair.\"\n"
        "    )\n\n",
        source,
        count=1,
    )
    if count != 1:
        raise RuntimeError(f"non-interactive expert replacement: expected one match, found {count}")

    path.write_text(source, encoding="utf-8")
    print(f"enforced general flattened generation: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
