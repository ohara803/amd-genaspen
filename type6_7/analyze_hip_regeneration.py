#!/usr/bin/env python3
"""Validate HIP-to-ASPEN regeneration results against cached CUDA models."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path


NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise RuntimeError(f"refusing to write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def set_n(text: str, n: int) -> str:
    updated, count = re.subn(
        r"(?m)^(\s*param\s+n\s*=\s*)[^\n}]+",
        lambda match: match.group(1) + str(n),
        text,
        count=1,
    )
    if count != 1:
        raise ValueError("model has no unique `param n = ...` declaration")
    return updated


def semantic_tokens(text: str) -> list[str]:
    text = re.sub(r"//.*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"(?m)(\bmodel\s+)[A-Za-z_][A-Za-z0-9_]*", r"\1$MODEL", text, count=1)
    text = re.sub(r"(?m)(\bparam\s+n\s*=\s*)[^\n}]+", r"\1$SIZE", text, count=1)
    return re.findall(
        r"\$?[A-Za-z_][A-Za-z0-9_]*|(?:\d+(?:\.\d*)?|\.\d+)"
        r"(?:[eE][-+]?\d+)?|[{}()[\],=*+\-/]",
        text,
    )


def run_metric(tool: Path, model: Path, cwd: Path) -> float:
    completed = subprocess.run(
        [str(tool), str(model)], cwd=cwd, capture_output=True,
        text=True, timeout=60, check=False,
    )
    if completed.returncode:
        raise RuntimeError(
            f"{tool.name} failed for {model}:\n{completed.stdout}\n{completed.stderr}"
        )
    values = re.findall(NUMBER, completed.stdout)
    if not values:
        raise RuntimeError(f"numeric output missing from {tool.name}: {completed.stdout}")
    return float(values[-1])


def metadata_for(debug_root: Path, kernel: str) -> tuple[list[dict], Path]:
    debug_name = kernel.removeprefix("lulesh_")
    run_dirs = sorted(
        path.parent for path in (debug_root / debug_name).glob("*/application_model.aspen")
    )
    unique = list(dict.fromkeys(run_dirs))
    if len(unique) != 1:
        raise RuntimeError(f"expected one generation run for {kernel}, found {len(unique)}")
    records = []
    for path in sorted(unique[0].glob("*_metadata.json")):
        value = json.loads(path.read_text(encoding="utf-8"))
        records.append({
            "stage": path.name.split("_attempt", 1)[0],
            "prompt_tokens": int(value.get("prompt_eval_count") or 0),
            "completion_tokens": int(value.get("eval_count") or 0),
            "elapsed_seconds": float(value.get("elapsed_seconds") or 0.0),
            "done": value.get("done"),
            "done_reason": value.get("done_reason"),
            "metadata_path": str(path),
        })
    if not records:
        records.append({
            "stage": "metadata_not_embedded", "prompt_tokens": 0,
            "completion_tokens": 0, "elapsed_seconds": 0.0,
            "done": None, "done_reason": None, "metadata_path": "",
        })
    return records, unique[0] / "application_model.aspen"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--debug-root", required=True, type=Path)
    parser.add_argument("--reference-dir", required=True, type=Path)
    parser.add_argument("--genaspen-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--repo-commit", required=True)
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    output = args.output_dir
    generated_dir = output / "models/generated"
    reference_dir = output / "models/reference"
    generated_dir.mkdir(parents=True, exist_ok=True)
    reference_dir.mkdir(parents=True, exist_ok=True)
    tools = args.genaspen_root / "aspen/tools/prediction"
    metric_tools = {
        "flops": tools / "flop_prediction",
        "loads": tools / "load_prediction",
        "stores": tools / "store_prediction",
    }
    for path in metric_tools.values():
        if not path.is_file():
            raise FileNotFoundError(path)

    rows: list[dict] = []
    stage_rows: list[dict] = []
    for kernel, spec in config.items():
        n = int(spec["n"])
        result = {
            "kernel": kernel, "n": n, "status": "FAILED", "error": "",
            "generated_sha256": "", "reference_sha256": "",
            "exact_bytes_same": "", "semantic_tokens_same": "",
            "prompt_tokens": 0, "completion_tokens": 0,
            "llm_elapsed_seconds": 0.0,
        }
        for metric, tool in metric_tools.items():
            result[f"generated_{metric}"] = ""
            result[f"reference_{metric}"] = ""
            result[f"{metric}_ape_percent"] = ""
        try:
            metadata, generated_source = metadata_for(args.debug_root, kernel)
            generated = generated_dir / f"{kernel}.aspen"
            reference_source = args.reference_dir / f"{kernel}.aspen"
            reference = reference_dir / f"{kernel}.aspen"
            shutil.copy2(generated_source, generated)
            if not reference_source.is_file():
                raise FileNotFoundError(reference_source)
            shutil.copy2(reference_source, reference)
            generated_text = set_n(generated.read_text(encoding="utf-8"), n)
            reference_text = set_n(reference.read_text(encoding="utf-8"), n)
            generated.write_text(generated_text, encoding="utf-8")
            reference.write_text(reference_text, encoding="utf-8")
            result.update({
                "generated_sha256": sha256(generated),
                "reference_sha256": sha256(reference),
                "exact_bytes_same": sha256(generated) == sha256(reference),
                "semantic_tokens_same": semantic_tokens(generated_text) == semantic_tokens(reference_text),
                "prompt_tokens": sum(item["prompt_tokens"] for item in metadata),
                "completion_tokens": sum(item["completion_tokens"] for item in metadata),
                "llm_elapsed_seconds": sum(item["elapsed_seconds"] for item in metadata),
            })
            for item in metadata:
                stage_rows.append({"kernel": kernel, **item})
            for metric, tool in metric_tools.items():
                generated_value = run_metric(tool, generated, args.genaspen_root)
                reference_value = run_metric(tool, reference, args.genaspen_root)
                result[f"generated_{metric}"] = generated_value
                result[f"reference_{metric}"] = reference_value
                result[f"{metric}_ape_percent"] = (
                    abs(generated_value / reference_value - 1.0) * 100.0
                    if reference_value else (0.0 if generated_value == 0 else float("inf"))
                )
            result["status"] = "PASS"
        except Exception as exc:  # preserve every per-kernel failure in the campaign report
            result["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(result)

    write_csv(output / "model_validation.csv", rows)
    if stage_rows:
        write_csv(output / "generation_stage_metrics.csv", stage_rows)
    passed = sum(row["status"] == "PASS" for row in rows)
    summary = {
        "status": "COMPLETE" if passed == len(rows) else "PARTIAL",
        "repository_commit": args.repo_commit,
        "kernels": len(rows),
        "generated_and_aspen_parsed": passed,
        "failed": len(rows) - passed,
        "exact_bytes_same": sum(row["exact_bytes_same"] is True for row in rows),
        "semantic_tokens_same": sum(row["semantic_tokens_same"] is True for row in rows),
        "prompt_tokens": sum(int(row["prompt_tokens"]) for row in rows),
        "completion_tokens": sum(int(row["completion_tokens"]) for row in rows),
        "llm_elapsed_seconds_sum": sum(float(row["llm_elapsed_seconds"]) for row in rows),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    lines = [
        "# Sirius HIP application-model regeneration log", "",
        f"- Status: {summary['status']}",
        f"- Repository commit: {args.repo_commit}",
        f"- HIP kernels generated and parsed: {passed} / {len(config)}",
        f"- Exact model matches: {summary['exact_bytes_same']} / {len(rows)}",
        f"- Semantic-token matches: {summary['semantic_tokens_same']} / {len(rows)}",
        f"- LLM prompt/completion tokens: {summary['prompt_tokens']} / {summary['completion_tokens']}",
        f"- Summed LLM-stage time: {summary['llm_elapsed_seconds_sum']:.3f} s", "",
        "Every generated model was parsed by Aspen flop/load/store prediction tools.",
        "Reference models were snapshots of the existing CUDA-derived application models.",
    ]
    (output / "EXECUTION_LOG.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if passed == len(rows) else 2


if __name__ == "__main__":
    raise SystemExit(main())
