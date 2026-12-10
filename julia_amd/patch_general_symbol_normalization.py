#!/usr/bin/env python3
"""Patch a disposable Julia generator with general source/driver validation.

The ASPEN interface accepts only ``n`` as its symbolic problem size.  LLM output
occasionally preserves the source parameter name instead.  This patch rewrites
only identifiers that are actual function parameters, and resolves only numeric
constants declared in the supplied source.  It does not contain benchmark names,
operation totals, loop constants, or expected model values.
"""

from __future__ import annotations

import argparse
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
    helper = '''    def normalize_source_count_symbols(parsed: dict, source: str) -> dict:
        """Canonicalize source size parameters without benchmark knowledge."""

        constants = {
            match.group(1): match.group(2)
            for match in re.finditer(
                r"(?m)^\\s*(?:const\\s+)?([A-Za-z_]\\w*)\\s*=\\s*(\\d+)\\b",
                source,
            )
        }
        parameters = set()
        for signature in re.finditer(
            r"(?:@kernel\\s+)?function\\s+[^\\s(]+\\s*\\((.*?)\\)",
            source,
            flags=re.DOTALL,
        ):
            for argument in signature.group(1).split(","):
                match = re.match(r"\\s*([A-Za-z_]\\w*)", argument)
                if match:
                    parameters.add(match.group(1))

        def normalize(expression):
            if not isinstance(expression, str):
                return expression
            result = expression
            for name, value in constants.items():
                result = re.sub(rf"\\b{re.escape(name)}\\b", value, result)
            identifiers = set(re.findall(r"\\b[A-Za-z_]\\w*\\b", result))
            size_parameters = sorted((identifiers & parameters) - {"n", "N"})
            result = re.sub(r"\\bN\\b", "n", result)
            if len(size_parameters) == 1:
                result = re.sub(
                    rf"\\b{re.escape(size_parameters[0])}\\b", "n", result
                )
            return result

        parsed["cuda_logical_threads"] = normalize(
            parsed.get("cuda_logical_threads")
        )
        for owner in [parsed, *parsed.get("helpers", [])]:
            for block in owner.get("execute_blocks", []):
                block["execution_count"] = normalize(block.get("execution_count"))
        return parsed

    def validate_driver_launch_extent(
        parsed: dict, launch_execution_count
    ) -> None:
        """Require generated logical threads to match supplied driver metadata."""

        if not isinstance(launch_execution_count, str):
            return
        launch_execution_count = launch_execution_count.strip()
        if not launch_execution_count:
            return
        logical_threads = parsed.get("cuda_logical_threads", "")
        if not _n_expressions_are_equivalent(
            logical_threads, launch_execution_count
        ):
            raise ValueError(
                "cuda_logical_threads must match the authoritative driver "
                f"launch extent {launch_execution_count!r}; got "
                f"{logical_threads!r}"
            )

'''
    source = replace_once(
        source,
        "    debug_root = (\n",
        helper + "    debug_root = (\n",
        "normalization helper",
    )
    source = replace_once(
        source,
        "                parsed = normalize_complete_json(response_text)\n"
        "                validate_json_ir_structure(parsed)\n",
        "                parsed = normalize_complete_json(response_text)\n"
        "                parsed = normalize_source_count_symbols(\n"
        "                    parsed, source_kernel\n"
        "                )\n"
        "                validate_json_ir_structure(parsed)\n",
        "normalization call",
    )
    source = replace_once(
        source,
        "                if source_type == \"julia\":\n"
        "                    validate_julia_json_ir_semantics(source_kernel, parsed)\n"
        "                json_ir_object = parsed\n",
        "                if source_type == \"julia\":\n"
        "                    validate_julia_json_ir_semantics(source_kernel, parsed)\n"
        "                validate_driver_launch_extent(\n"
        "                    parsed, info.get(\"launch_execution_count\")\n"
        "                )\n"
        "                json_ir_object = parsed\n",
        "driver launch validation call",
    )
    source = replace_once(
        source,
        "        for attempt in (1, 2):\n",
        "        launch_execution_count = info.get(\"launch_execution_count\")\n"
        "        if launch_execution_count:\n"
        "            source_with_context = (\n"
        "                \"DRIVER LAUNCH METADATA (authoritative):\\n\"\n"
        "                f\"logical work-item extent = {launch_execution_count}\\n\\n\"\n"
        "                \"Use this extent for cuda_logical_threads. For each \"\n"
        "                \"operation performed once by every launched work item, \"\n"
        "                \"use the same extent as execution_count. If a source \"\n"
        "                \"guard narrows the active domain, derive that guarded \"\n"
        "                \"execution_count from the source. This metadata describes \"\n"
        "                \"the launch configuration, not reference operation totals.\"\n"
        "                \"\\n\\n\" + source_with_context\n"
        "            )\n\n"
        "        for attempt in (1, 2):\n",
        "driver launch prompt",
    )
    source = replace_once(
        source,
        "            \"application_context\": kernel_info.get(\"application_context\"),\n"
        "            \"source_file\": source_file,\n",
        "            \"application_context\": kernel_info.get(\"application_context\"),\n"
        "            \"launch_execution_count\": kernel_info.get(\"execution_count\"),\n"
        "            \"source_file\": source_file,\n",
        "driver launch state",
    )
    source = replace_once(
        source,
        "        raise ValueError(\n"
        "            \"Julia direct-vector access mismatch: all source subscripts \"\n"
        "            f\"for {array_name!r} are direct unit-coefficient scalar \"\n"
        "            \"indices, so Section 2.7 requires stride(0), not stride(1).\"\n"
        "        )\n",
        "        loop_indices = set(\n"
        "            re.findall(\n"
        "                r\"\\bfor\\s+([A-Za-z_]\\w*)\\s+(?:in|=)\",\n"
        "                source_kernel,\n"
        "            )\n"
        "        )\n"
        "        if bases and bases.issubset(loop_indices):\n"
        "            # A direct subscript by a sequential loop induction variable\n"
        "            # is contiguous across loop iterations, unlike one scalar\n"
        "            # direct access performed by each independent GPU work item.\n"
        "            continue\n\n"
        "        raise ValueError(\n"
        "            \"Julia direct-vector access mismatch: all source subscripts \"\n"
        "            f\"for {array_name!r} are direct unit-coefficient scalar \"\n"
        "            \"indices, so Section 2.7 requires stride(0), not stride(1).\"\n"
        "        )\n",
        "sequential loop vector access",
    )
    path.write_text(source, encoding="utf-8")
    print(f"patched general source-symbol normalization: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
