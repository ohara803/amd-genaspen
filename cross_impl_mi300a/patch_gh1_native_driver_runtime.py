#!/usr/bin/env python3
"""Apply general batch fixes to captured GH1 JLIR drivers.

This does not change JLIR parsing, operation counts, memory effects, loop
semantics, or workload values.  It selects the existing ASPEN prompt from the
context profile, honors explicit caller launch metadata, and disables
interactive expert editing in batch jobs.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path


def replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise SystemExit(f"{label}: expected one match, found {count}")
    return text.replace(old, new, 1)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("driver", type=Path)
    args = parser.parse_args()
    text = args.driver.read_text(encoding="utf-8")
    text = replace_once(
        text,
        '''        if application_context:
            aspen_rules = load_prompt_file("aspen_rules_lulesh.md")
        else:
            aspen_rules = load_prompt_file("aspen_rules.md")
''',
        '''        prompt_profile = (
            str(application_context.get("prompt_profile", "generic"))
            if isinstance(application_context, dict)
            else "generic"
        )
        if prompt_profile == "lulesh":
            aspen_rules = load_prompt_file("aspen_rules_lulesh.md")
        elif prompt_profile == "generic":
            aspen_rules = load_prompt_file("aspen_rules.md")
        else:
            raise ValueError(f"unsupported prompt_profile: {prompt_profile!r}")
''',
        "prompt profile selection",
    )
    text = replace_once(
        text,
        '''    explicit_execution_count = info.get("execution_count")
''',
        '''    explicit_execution_count = info.get("execution_count")
    explicit_logical_threads = info.get("logical_threads")
''',
        "explicit caller logical threads",
    )
    text = replace_once(
        text,
        '''            "execution_count": inputs[kernel].get("execution_count"),
''',
        '''            "execution_count": inputs[kernel].get("execution_count"),
            "logical_threads": inputs[kernel].get("logical_threads"),
''',
        "forward caller logical threads",
    )
    text = replace_once(
        text,
        '''        _apply_global_linear_execution_domain(
            json_ir_object,
            application_context=application_context,
            configured_kernel_name=kernel_name,
            configured_source_stem=configured_source_stem,
            explicit_execution_count=explicit_execution_count,
        )
        _strip_internal_json_ir_fields(json_ir_object)
''',
        '''        _apply_global_linear_execution_domain(
            json_ir_object,
            application_context=application_context,
            configured_kernel_name=kernel_name,
            configured_source_stem=configured_source_stem,
            explicit_execution_count=explicit_execution_count,
        )
        if explicit_logical_threads is not None:
            json_ir_object["cuda_logical_threads"] = str(
                explicit_logical_threads
            )
        _strip_internal_json_ir_fields(json_ir_object)
''',
        "apply explicit caller logical threads",
    )
    replacement = '''def invoke_expert(state: State):
    raise RuntimeError(
        "interactive expert editing is disabled for reproducible batch generation"
    )

'''
    text, count = re.subn(
        r"def invoke_expert\(state: State\):\n.*?\n(?=def save_model\(state: State\):)",
        replacement,
        text,
        count=1,
        flags=re.DOTALL,
    )
    if count != 1:
        raise SystemExit(f"expert node: expected one match, found {count}")
    args.driver.write_text(text, encoding="utf-8")
    print(f"PATCH_GH1_NATIVE_DRIVER_RUNTIME_SUCCESS path={args.driver}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
