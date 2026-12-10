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
    legacy_anchor = (
        '        json_ir_rules = load_prompt_file('
        '"json_ir_kernel_rules_lulesh_general_record_access_amd_v3.md")\n'
        "        json_ir_rules += (\n"
    )
    profiled_anchor = (
        "        json_ir_rules = load_prompt_file(json_ir_prompt)\n"
        "        json_ir_rules += (\n"
    )
    if source.count(legacy_anchor) == 1:
        anchor = legacy_anchor
    elif source.count(profiled_anchor) == 1:
        anchor = profiled_anchor
    else:
        raise RuntimeError("general flattened prompt anchor: expected one supported form")
    source = replace_once(
        source,
        anchor,
        anchor +
        '            "\\n\\nHIGHEST-PRECEDENCE GENERAL OVERRIDE:\\n"\n'
        '            "Recursively inline every reachable helper whose definition is "\n'
        '            "present by summarizing the call graph bottom-up. Multiply each "\n'
        '            "leaf summary by its source call-site, loop, and context-provided "\n'
        '            "expected repetition. Never omit reachable helper work. Omit the "\n'
        '            "optional top-level helpers representation, and make every "\n'
        '            "execute_blocks[].calls list empty. Derive all counts from source "\n'
        '            "semantics and application context; do not invent or copy expected "\n'
        '            "totals. Every active global-array role in application context "\n'
        '            "must be represented by a source-derived memory operation. A "\n'
        '            "data-dependent sparse gather or scatter uses vector data type, "\n'
        '            "regardless of the logical rank of flattened storage; matrix data "\n'
        '            "type is reserved for dense affine row, column, or tile traversal. "\n'
        '            "For aggregate records, k whole-record source loads mean k record "\n'
        '            "elements at the record byte size, never k times the field count "\n'
        '            "at that same record byte size; field expansion must instead use "\n'
        '            "each field scalar byte size.\\n"\n'
        "        )\n"
        "        json_ir_rules += (\n",
        "general flattened prompt override",
    )
    source = replace_once(
        source,
        "        for attempt in (1, 2):",
        "        for attempt in (1, 2, 3, 4, 5, 6):",
        "general JSON retry budget",
    )
    source = replace_once(
        source,
        '                "Both generate-only JSON attempts failed: "',
        '                "All generate-only JSON attempts failed: "',
        "general JSON retry failure message",
    )
    hip_validation_anchor = (
        "                validate_json_ir_structure(parsed)\n"
        "                json_ir_object = parsed\n"
    )
    julia_validation_anchor = (
        "                validate_json_ir_structure(parsed)\n"
        "                if source_type == \"julia\":\n"
        "                    validate_julia_json_ir_semantics(source_kernel, parsed)\n"
        "                validate_driver_launch_extent(\n"
        "                    parsed, info.get(\"launch_execution_count\")\n"
        "                )\n"
        "                json_ir_object = parsed\n"
    )
    if source.count(hip_validation_anchor) == 1:
        validation_anchor = hip_validation_anchor
        validation_prefix = "                validate_json_ir_structure(parsed)\n"
    elif source.count(julia_validation_anchor) == 1:
        validation_anchor = julia_validation_anchor
        validation_prefix = julia_validation_anchor.removesuffix(
            "                json_ir_object = parsed\n"
        )
    else:
        raise RuntimeError("flattened JSON validation: expected one supported form")
    source = replace_once(
        source,
        validation_anchor,
        validation_prefix +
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
        "                sparse_matrix_accesses = [\n"
        "                    (block_index, name)\n"
        "                    for block_index, block in enumerate(parsed[\"execute_blocks\"])\n"
        "                    for name, access in block.get(\"memory_operations\", {}).items()\n"
        "                    if access.get(\"access_type\") == \"stride(sparse)\"\n"
        "                    and access.get(\"data_type\") == \"matrix\"\n"
        "                ]\n"
        "                if sparse_matrix_accesses:\n"
        "                    raise ValueError(\n"
        "                        \"Data-dependent sparse gathers/scatters require vector \"\n"
        "                        \"data type; matrix is reserved for dense affine row, \"\n"
        "                        f\"column, or tile traversal: {sparse_matrix_accesses}.\"\n"
        "                    )\n"
        "                sparse_accesses = [\n"
        "                    (block_index, name)\n"
        "                    for block_index, block in enumerate(parsed[\"execute_blocks\"])\n"
        "                    for name, access in block.get(\"memory_operations\", {}).items()\n"
        "                    if access.get(\"access_type\") == \"stride(sparse)\"\n"
        "                ]\n"
        "                context_text = (\n"
        "                    json.dumps(application_context, ensure_ascii=False).lower()\n"
        "                    if application_context else \"\"\n"
        "                )\n"
        "                context_requires_sparse = (\n"
        "                    \"data-dependent\" in context_text\n"
        "                    and (\"mapping\" in context_text or \"index table\" in context_text)\n"
        "                )\n"
        "                if context_requires_sparse and not sparse_accesses:\n"
        "                    raise ValueError(\n"
        "                        \"Application context describes data-dependent indexed \"\n"
        "                        \"mapping, but the IR contains no sparse access. Preserve \"\n"
        "                        \"source-derived non-affine addresses as stride(sparse); \"\n"
        "                        \"do not relabel them as dense stride(1) or broadcast.\"\n"
        "                    )\n"
        "                parallel_names = set(re.findall(\n"
        "                    r\"\\b([A-Za-z_]\\w*)\\s*=\\s*[^;]*(?:blockIdx|threadIdx)[^;]*;\",\n"
        "                    source_kernel,\n"
        "                ))\n"
        "                direct_parallel_arrays = set()\n"
        "                fixed_neighbor_arrays = set()\n"
        "                for array_name, index_text in re.findall(\n"
        "                    r\"\\b([A-Za-z_]\\w*)\\s*\\[([^]\\n]+)\\]\",\n"
        "                    source_kernel,\n"
        "                ):\n"
        "                    compact_index = re.sub(r\"\\s+\", \"\", index_text)\n"
        "                    for parallel_name in parallel_names:\n"
        "                        if re.search(\n"
        "                            rf\"(?<![A-Za-z0-9_]){re.escape(parallel_name)}(?![A-Za-z0-9_])\",\n"
        "                            index_text,\n"
        "                        ):\n"
        "                            direct_parallel_arrays.add(array_name)\n"
        "                        if re.fullmatch(\n"
        "                            rf\"{re.escape(parallel_name)}[+-]\\d+\",\n"
        "                            compact_index,\n"
        "                        ):\n"
        "                            fixed_neighbor_arrays.add(array_name)\n"
        "                source_semantic_errors = []\n"
        "                for block_index, block in enumerate(parsed[\"execute_blocks\"]):\n"
        "                    for name, access in block.get(\"memory_operations\", {}).items():\n"
        "                        trait = access.get(\"access_type\")\n"
        "                        if name in direct_parallel_arrays and trait == \"stride(0)\":\n"
        "                            source_semantic_errors.append(\n"
        "                                (block_index, name, \"thread-dependent address cannot be broadcast\")\n"
        "                            )\n"
        "                        if name in fixed_neighbor_arrays and trait != \"stencil(1)\":\n"
        "                            source_semantic_errors.append(\n"
        "                                (block_index, name, \"fixed one-dimensional neighbors require stencil(1)\")\n"
        "                            )\n"
        "                if source_semantic_errors:\n"
        "                    raise ValueError(\n"
        "                        \"Memory traits contradict source-derived thread addresses: \"\n"
        "                        f\"{source_semantic_errors}.\"\n"
        "                    )\n"
        "                modeled_arrays = {\n"
        "                    name\n"
        "                    for block in parsed[\"execute_blocks\"]\n"
        "                    for name in block.get(\"memory_operations\", {})\n"
        "                }\n"
        "                missing_context_roles = []\n"
        "                context_aliases = set()\n"
        "                if application_context:\n"
        "                    for layout in application_context.get(\"array_layouts\", []):\n"
        "                        aliases = set(layout.get(\"names\", []))\n"
        "                        context_aliases.update(aliases)\n"
        "                        if aliases and not aliases.intersection(modeled_arrays):\n"
        "                            missing_context_roles.append(layout.get(\"role\", sorted(aliases)))\n"
        "                if missing_context_roles:\n"
        "                    raise ValueError(\n"
        "                        \"Flattening omitted active global-array roles from \"\n"
        "                        f\"application context: {missing_context_roles}. \"\n"
        "                        \"Recompute the reachable call graph bottom-up.\"\n"
        "                    )\n"
        "                unexpected_context_arrays = sorted(modeled_arrays - context_aliases)\n"
        "                if context_aliases and unexpected_context_arrays:\n"
        "                    raise ValueError(\n"
        "                        \"Only global-memory roles listed by active application \"\n"
        "                        \"context may have modeled memory operations; registers, \"\n"
        "                        \"thread-local arrays, and local constants must be omitted: \"\n"
        "                        f\"{unexpected_context_arrays}.\"\n"
        "                    )\n"
        "                json_ir_object = parsed\n",
        "flattened JSON validation",
    )
    source = replace_once(
        source,
        '        application_context = info.get("application_context")\n',
        '        application_context = info.get("application_context")\n'
        "        if application_context:\n"
        '            print("Loaded application context: active")\n',
        "application-context audit message",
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
