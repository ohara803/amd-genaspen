#!/usr/bin/env python3
"""Add parser-gated ASPEN serialization retries to a disposable generator."""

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
    text = replace_once(text, "import sys\n", "import sys\nimport subprocess\n", "subprocess import")
    old = '''        aspen_response = client.generate(
            model=model_name,
            prompt=aspen_prompt,
            system=aspen_rules,
            stream=False,
            options=generation_options,
        )
        save_generate_response("aspen", 1, aspen_response)

        if get_response_field(aspen_response, "done", False) is not True:
            raise ValueError(
                "gpt-oss generate API returned an incomplete ASPEN response."
            )
        if get_response_field(aspen_response, "done_reason", "") == "length":
            raise ValueError(
                "ASPEN generation stopped because the output-token limit "
                "was reached."
            )

        application_model = str(
            get_response_field(aspen_response, "response", "") or ""
        ).strip()

        application_model = application_model.replace(
            "sizeofDouble",
            "sizeof_double"
        )

        match = re.fullmatch(
            r"```(?:aspen)?\\s*(.*?)\\s*```",
            application_model,
            re.DOTALL | re.IGNORECASE,
        )
        if match:
            application_model = match.group(1).strip()

        if not application_model:
            raise ValueError("gpt-oss generated an empty ASPEN model.")

        if source_type == "julia":
            application_model_debug_path = (
                JULIA_ASPEN_DIR
                / "generation_debug"
                / f"{kernel_name}.aspen"
            )
            application_model_debug_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )
        else:
            application_model_debug_path = debug_dir / "application_model.aspen"

        application_model_debug_path.write_text(
            application_model,
            encoding="utf-8",
        )
        info["application_model_debug_path"] = str(
            application_model_debug_path
        )
'''
    new = '''        aspen_parser = (
            Path(__file__).resolve().parents[2]
            / "aspen/tools/prediction/flop_prediction"
        )
        if not aspen_parser.is_file():
            raise FileNotFoundError(f"ASPEN parser tool missing: {aspen_parser}")
        aspen_errors = []
        application_model = ""
        base_aspen_prompt = aspen_prompt
        for aspen_attempt in (1, 2, 3, 4, 5):
            attempt_prompt = base_aspen_prompt
            if aspen_errors:
                attempt_prompt += (
                    "\\n\\nThe previous serialization failed the canonical ASPEN "
                    "parser. Regenerate the complete model; preserve the JSON IR "
                    "counts and traits and correct only ASPEN syntax/structure. "
                    "Parser diagnostics:\\n" + aspen_errors[-1]
                )
            aspen_response = client.generate(
                model=model_name,
                prompt=attempt_prompt,
                system=aspen_rules,
                stream=False,
                options=generation_options,
            )
            save_generate_response("aspen", aspen_attempt, aspen_response)
            if get_response_field(aspen_response, "done", False) is not True:
                aspen_errors.append("generate API returned an incomplete response")
                continue
            if get_response_field(aspen_response, "done_reason", "") == "length":
                aspen_errors.append("generation reached the output-token limit")
                continue
            candidate = str(
                get_response_field(aspen_response, "response", "") or ""
            ).strip()
            candidate = re.sub(
                r"\\bsizeof_?double\\b", "sizeof_double", candidate,
                flags=re.IGNORECASE,
            )
            match = re.fullmatch(
                r"```(?:aspen)?\\s*(.*?)\\s*```",
                candidate,
                re.DOTALL | re.IGNORECASE,
            )
            if match:
                candidate = match.group(1).strip()
            if not candidate:
                aspen_errors.append("generated an empty ASPEN model")
                continue
            candidate_path = debug_dir / f"aspen_attempt{aspen_attempt}.aspen"
            validation_candidate = candidate.replace(
                "$SIZE", str(int(info.get("n", 1)))
            )
            candidate_path.write_text(
                validation_candidate + "\\n", encoding="utf-8"
            )
            completed = subprocess.run(
                [str(aspen_parser), str(candidate_path)],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            if completed.returncode == 0:
                application_model = candidate
                break
            diagnostic = (completed.stdout + "\\n" + completed.stderr).strip()
            aspen_errors.append(diagnostic[-2400:] or "ASPEN parser failed")
            print(
                "[invoke_chataspen_ollama] ASPEN serialization attempt "
                f"{aspen_attempt} failed parser validation."
            )
        if not application_model:
            raise ValueError(
                "All parser-gated ASPEN serialization attempts failed: "
                + " | ".join(aspen_errors)
            )
        if locals().get("source_type") == "julia":
            application_model_debug_path = (
                JULIA_ASPEN_DIR / "generation_debug" / f"{kernel_name}.aspen"
            )
            application_model_debug_path.parent.mkdir(parents=True, exist_ok=True)
        else:
            application_model_debug_path = debug_dir / "application_model.aspen"
        application_model_debug_path.write_text(
            application_model + "\\n", encoding="utf-8"
        )
        info["application_model_debug_path"] = str(application_model_debug_path)
'''
    if old in text:
        text = replace_once(text, old, new, "ASPEN parser-gated retry")
    else:
        hip_new = new.replace(
            '''            aspen_response = client.generate(
                model=model_name,
                prompt=attempt_prompt,
                system=aspen_rules,
                stream=False,
                options=generation_options,
            )
            save_generate_response("aspen", aspen_attempt, aspen_response)
''',
            '''            stage_started = time.perf_counter()
            aspen_response = client.generate(
                model="gpt-oss:120b",
                prompt=attempt_prompt,
                system=aspen_rules,
                stream=False,
                options=generation_options,
            )
            stage_elapsed = time.perf_counter() - stage_started
            save_generate_response(
                "aspen", aspen_attempt, aspen_response, stage_elapsed
            )
''',
        )
        hip_pattern = re.compile(
            r"        stage_started = time\.perf_counter\(\)\n"
            r"        aspen_response = client\.generate\(.*?"
            r"        \(debug_dir / \"application_model\.aspen\"\)\.write_text\(.*?"
            r"        \)\n",
            flags=re.DOTALL,
        )
        text, count = hip_pattern.subn(lambda _match: hip_new, text, count=1)
        if count != 1:
            raise SystemExit(f"ASPEN parser-gated retry: expected one match, found {count}")
    text, count = re.subn(
        r"def invoke_expert\(state: State\):\n.*?\n(?=def save_model\(state: State\):)",
        'def invoke_expert(state: State):\n'
        '    raise RuntimeError(\n'
        '        "interactive expert editing is disabled for reproducible batch generation"\n'
        '    )\n\n',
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
    print(f"PATCH_JULIA_ASPEN_RETRY_SUCCESS path={args.driver}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
