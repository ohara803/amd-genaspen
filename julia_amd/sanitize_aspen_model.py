#!/usr/bin/env python3
"""Apply language-independent ASPEN surface-syntax normalization.

This utility changes only presentation artifacts that cannot be valid ASPEN:
Markdown fence labels and punctuation in a model identifier.  It never changes
parameters, execution counts, FLOPs, memory operations, or access patterns.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


MODEL = re.compile(r"(?m)^(\s*model\s+)([^\s{]+)(\s*\{)")


def sanitize(text: str) -> tuple[str, list[str]]:
    changes: list[str] = []
    lines = text.splitlines()
    if lines and lines[0].strip().lower() in {"aspen", "```", "```aspen"}:
        lines.pop(0)
        changes.append("removed_leading_fence_label")
    if lines and lines[-1].strip() == "```":
        lines.pop()
        changes.append("removed_trailing_fence")
    normalized = "\n".join(lines)
    if text.endswith("\n"):
        normalized += "\n"

    match = MODEL.search(normalized)
    if not match:
        raise ValueError("missing ASPEN model declaration")
    original = match.group(2)
    identifier = re.sub(r"[^A-Za-z0-9_]", "_", original).strip("_")
    if not identifier:
        raise ValueError(f"model identifier has no valid characters: {original!r}")
    if identifier[0].isdigit():
        identifier = "model_" + identifier
    if identifier != original:
        normalized = (
            normalized[:match.start(2)] + identifier + normalized[match.end(2):]
        )
        changes.append(f"normalized_model_identifier:{original}->{identifier}")
    return normalized, changes


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("models", nargs="+", type=Path)
    args = parser.parse_args()
    args.audit.parent.mkdir(parents=True, exist_ok=True)
    with args.audit.open("a", encoding="utf-8") as audit:
        for path in args.models:
            before = path.read_text(encoding="utf-8")
            after, changes = sanitize(before)
            if after != before:
                path.write_text(after, encoding="utf-8")
            audit.write(json.dumps({
                "path": str(path), "changed": bool(changes), "changes": changes,
            }, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
