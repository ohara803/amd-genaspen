#!/usr/bin/env python3
"""Patch a disposable Julia generator with source-driven symbol normalization.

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
    path.write_text(source, encoding="utf-8")
    print(f"patched general source-symbol normalization: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
