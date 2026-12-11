#!/usr/bin/env python3
"""Apply general, auditable fixes to a disposable JLIR+LLM driver copy.

The patch adds integer-shift parsing, selects the ASPEN serialization prompt
from the application context's prompt profile, and disables interactive expert
editing.  It does not add kernel identities, expected counts, or target values.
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


def patch_driver(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    text = replace_once(
        text,
        'rf"^({_IDENT})\\s*=\\s*(add|sub|mul|div)\\s+(.+?)\\s*,\\s*(.+?)(?:\\s*:\\s*([^\\s]+))?\\s*$"',
        'rf"^({_IDENT})\\s*=\\s*(add|sub|mul|div|shl|ashr|lshr)\\s+(.+?)\\s*,\\s*(.+?)(?:\\s*:\\s*([^\\s]+))?\\s*$"',
        "arithmetic parser",
    )
    text = replace_once(
        text,
        'rf"^({_IDENT})\\s*=\\s*call\\s+@([^\\s(]+)\\s*\\((.*)\\)(?:\\s*:\\s*([^\\s]+))?\\s*$"',
        'rf"^({_IDENT})\\s*=\\s*call\\s+[@%]([^\\s(]+)\\s*\\((.*)\\)(?:\\s*:\\s*([^\\s]+))?\\s*$"',
        "direct or function-value assigned call parser",
    )
    text = replace_once(
        text,
        're.compile(r"^call\\s+@([^\\s(]+)\\s*\\((.*)\\)\\s*$")',
        're.compile(r"^call\\s+[@%]([^\\s(]+)\\s*\\((.*)\\)\\s*$")',
        "direct or function-value call parser",
    )
    text = replace_once(
        text,
        '''    if op.kind in {"add", "sub", "mul", "div"}:
        assert op.result is not None
        args = [resolve_token(t, env) for t in op.args]
        dtype = infer_arith_dtype(op.dtype, args)
        expr = Expr.op(op.kind, args[0].expr, args[1].expr)
        env[op.result] = ValueInfo(expr, dtype)
        if is_float_dtype(dtype):
            st.block(ctx).flops += 1
        return
''',
        '''    if op.kind in {"add", "sub", "mul", "div", "shl", "ashr", "lshr"}:
        assert op.result is not None
        args = [resolve_token(t, env) for t in op.args]
        dtype = infer_arith_dtype(op.dtype, args)
        if op.kind in {"shl", "ashr", "lshr"}:
            shift = _expr_const_int(args[1].expr)
            if shift is not None and shift >= 0:
                scale = Expr.const(1 << shift)
                shift_op = "mul" if op.kind == "shl" else "div"
                expr = Expr.op(shift_op, args[0].expr, scale)
            else:
                expr = Expr.op(op.kind, args[0].expr, args[1].expr)
        else:
            expr = Expr.op(op.kind, args[0].expr, args[1].expr)
        env[op.result] = ValueInfo(expr, dtype)
        if op.kind not in {"shl", "ashr", "lshr"} and is_float_dtype(dtype):
            st.block(ctx).flops += 1
        return
''',
        "integer shift analysis",
    )
    text = replace_once(
        text,
        '''        callee = op.callee
        if callee in GPU_OBJECTS:
''',
        '''        callee = op.callee
        if re.fullmatch(r"CUDA_(?:sync_threads|threadfence)(?:_\\d+)?", callee):
            if op.result:
                env[op.result] = ValueInfo(
                    Expr.symbol(f"intrinsic:{callee}"), op.dtype or "any"
                )
            return
        if callee == "pointer":
            if not op.result or len(args) != 2:
                raise JLIRAnalysisError(
                    f"line {op.line_no}: pointer expects one result and two operands"
                )
            array_name = strip_percent(op.args[0])
            env[op.result] = ValueInfo(
                Expr.op("global_pointer", Expr.symbol(array_name), args[1].expr),
                "pointer",
            )
            return
        if re.fullmatch(r"CUDA_atomic_add!(?:_\\d+)?", callee):
            if len(args) != 2:
                raise JLIRAnalysisError(
                    f"line {op.line_no}: atomic_add expects pointer and value"
                )
            pointer = args[0].expr
            if pointer.kind != "op" or pointer.value != "global_pointer":
                raise JLIRAnalysisError(
                    f"line {op.line_no}: atomic_add target is not a global pointer"
                )
            array_name = str(pointer.args[0].value)
            if array_name not in st.formal_args:
                raise JLIRAnalysisError(
                    f"line {op.line_no}: atomic_add target is not a global array"
                )
            index = pointer.args[1]
            st.see_array(array_name)
            st.block(ctx).accesses.append(
                Access(array_name, "load", (index,), op.line_no)
            )
            st.block(ctx).accesses.append(
                Access(array_name, "store", (index,), op.line_no)
            )
            if is_float_dtype(args[1].dtype):
                st.block(ctx).flops += 1
            if op.result:
                env[op.result] = ValueInfo(
                    Expr.symbol(f"intrinsic:{callee}"), op.dtype or args[1].dtype
                )
            return
        if callee in GPU_OBJECTS:
''',
        "function-value CUDA intrinsic analysis",
    )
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
    path.write_text(text, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("driver", type=Path)
    args = parser.parse_args()
    patch_driver(args.driver)
    print(f"PATCH_JLIR_NATIVE_DRIVER_SUCCESS path={args.driver}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
