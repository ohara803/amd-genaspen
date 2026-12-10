#!/usr/bin/env python3
"""Recover per-stage Ollama token/time records from preserved server logs."""

from __future__ import annotations

import argparse
import csv
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path


JST = timezone(timedelta(hours=9))
NEW_PROMPT = re.compile(r"new prompt, .*task\.n_tokens = (\d+)")
OUTPUT_TOKENS = re.compile(r"\|\s+eval time\s*=\s*[0-9.]+ ms /\s*(\d+) tokens")
TOTAL_TIME = re.compile(r"\|\s+total time\s*=\s*([0-9.]+) ms /")
REQUEST = re.compile(
    r"\[GIN\] (\d{4}/\d{2}/\d{2}) - (\d{2}:\d{2}:\d{2}) .*"
    r'POST\s+"/api/(generate|chat)"'
)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"empty output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_commands(path: Path) -> list[dict]:
    commands = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        row["started"] = datetime.fromisoformat(row["started_at_utc"]).astimezone(JST)
        row["ended"] = datetime.fromisoformat(row["ended_at_utc"]).astimezone(JST)
        commands.append(row)
    return commands


def parse_calls(path: Path) -> list[dict]:
    calls = []
    prompt_tokens = output_tokens = None
    llm_elapsed_ms = None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = NEW_PROMPT.search(line)
        if match:
            prompt_tokens = int(match.group(1))
            output_tokens = None
            llm_elapsed_ms = None
            continue
        match = OUTPUT_TOKENS.search(line)
        if match:
            output_tokens = int(match.group(1))
            continue
        match = TOTAL_TIME.search(line)
        if match:
            llm_elapsed_ms = float(match.group(1))
            continue
        match = REQUEST.search(line)
        if not match:
            continue
        if prompt_tokens is None or output_tokens is None or llm_elapsed_ms is None:
            print(
                "warning: skipped incomplete Ollama request record: " + line
            )
            prompt_tokens = output_tokens = None
            llm_elapsed_ms = None
            continue
        ended = datetime.strptime(
            f"{match.group(1)} {match.group(2)}", "%Y/%m/%d %H:%M:%S"
        ).replace(tzinfo=JST)
        calls.append(
            {
                "ended": ended,
                "endpoint": match.group(3),
                "prompt_tokens": prompt_tokens,
                "output_tokens": output_tokens,
                "llm_elapsed_seconds": llm_elapsed_ms / 1000.0,
            }
        )
        prompt_tokens = output_tokens = None
        llm_elapsed_ms = None
    return calls


def stage_method_kernel(stage: str) -> tuple[str, str]:
    for prefix, method in (
        ("generate_jlir_llm_", "jlir_llm"),
        ("generate_julia_", "julia"),
    ):
        if stage.startswith(prefix):
            return method, stage.removeprefix(prefix)
    return "unknown", stage


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generation-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()

    call_rows = []
    stage_rows = []
    for job_root in sorted(path for path in args.generation_root.iterdir() if path.is_dir()):
        commands = read_commands(job_root / "timings/commands.jsonl")
        calls = parse_calls(job_root / "logs/ollama.log")
        by_stage: dict[str, list[dict]] = {row["stage"]: [] for row in commands}
        for call in calls:
            owners = [
                row for row in commands if row["started"] <= call["ended"] <= row["ended"]
            ]
            if len(owners) != 1:
                raise ValueError(f"Ollama call at {call['ended']} maps to {owners}")
            owner = owners[0]
            by_stage[owner["stage"]].append(call)

        for command in commands:
            stage = command["stage"]
            method, kernel = stage_method_kernel(stage)
            records = by_stage[stage]
            for index, record in enumerate(records, start=1):
                call_rows.append(
                    {
                        "job_id": job_root.name,
                        "stage": stage,
                        "method": method,
                        "kernel": kernel,
                        "call_index": index,
                        "endpoint": record["endpoint"],
                        "ended_at_jst": record["ended"].isoformat(),
                        "prompt_tokens": record["prompt_tokens"],
                        "output_tokens": record["output_tokens"],
                        "total_tokens": record["prompt_tokens"] + record["output_tokens"],
                        "llm_elapsed_seconds": record["llm_elapsed_seconds"],
                    }
                )
            stage_rows.append(
                {
                    "job_id": job_root.name,
                    "stage": stage,
                    "method": method,
                    "kernel": kernel,
                    "llm_record_status": (
                        "complete" if records else "missing_or_incomplete"
                    ),
                    "llm_calls": len(records),
                    "prompt_tokens": sum(row["prompt_tokens"] for row in records),
                    "output_tokens": sum(row["output_tokens"] for row in records),
                    "total_tokens": sum(
                        row["prompt_tokens"] + row["output_tokens"] for row in records
                    ),
                    "llm_elapsed_seconds": sum(row["llm_elapsed_seconds"] for row in records),
                    "command_elapsed_seconds": float(command["elapsed_seconds"]),
                    "returncode": int(command["returncode"]),
                }
            )

    output = args.output_root
    write_csv(output / "generation_llm_calls.csv", call_rows)
    write_csv(output / "generation_token_time_by_kernel.csv", stage_rows)
    methods = sorted({row["method"] for row in stage_rows})
    summary = {
        "method": methods[0] if len(methods) == 1 else "+".join(methods),
        "kernels": len({row["kernel"] for row in stage_rows}),
        "generation_attempts": len(stage_rows),
        "llm_calls": len(call_rows),
        "prompt_tokens": sum(row["prompt_tokens"] for row in call_rows),
        "output_tokens": sum(row["output_tokens"] for row in call_rows),
        "total_tokens": sum(row["total_tokens"] for row in call_rows),
        "llm_elapsed_seconds": sum(row["llm_elapsed_seconds"] for row in call_rows),
        "command_elapsed_seconds": sum(row["command_elapsed_seconds"] for row in stage_rows),
    }
    payload = json.dumps(summary, indent=2) + "\n"
    (output / "generation_token_time_derived.json").write_text(
        payload, encoding="utf-8"
    )
    (output / "generation_token_time_summary.json").write_text(
        payload, encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
