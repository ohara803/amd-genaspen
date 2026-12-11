#!/usr/bin/env python3
"""Build a one-use PBS payload containing private, hash-verified GH1 inputs."""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import tarfile
from pathlib import Path


INSERT_AFTER = 'cd "$PBSWRAP_WORK"\n'


def read_manifest(path: Path) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, relative = line.split(maxsplit=1)
        entries.append((digest, relative.strip()))
    return entries


def verified_archive(root: Path, manifest: Path) -> bytes:
    entries = read_manifest(manifest)
    for expected, relative in entries:
        source = root / relative
        actual = hashlib.sha256(source.read_bytes()).hexdigest()
        if actual != expected:
            raise SystemExit(
                f"private input hash mismatch: {relative}: {actual} != {expected}"
            )

    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for _, relative in entries:
            source = root / relative
            info = archive.gettarinfo(
                str(source), arcname=f"private_gh1_native_route/{relative}"
            )
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            with source.open("rb") as handle:
                archive.addfile(info, handle)
    return buffer.getvalue()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--private-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    payload = args.payload.read_text(encoding="utf-8")
    if payload.count(INSERT_AFTER) != 1:
        raise SystemExit("payload insertion point is not unique")
    encoded = base64.b64encode(
        verified_archive(args.private_root, args.manifest)
    ).decode("ascii")
    lines = "\n".join(
        encoded[index:index + 76] for index in range(0, len(encoded), 76)
    )
    injection = f'''private_archive="$PBSWRAP_WORK/private_gh1_native_route.tar.gz"
base64 --decode > "$private_archive" <<'GH1_PRIVATE_ARCHIVE_BASE64'
{lines}
GH1_PRIVATE_ARCHIVE_BASE64
tar -C "$PBSWRAP_WORK" -xzf "$private_archive"
rm -f "$private_archive"
export GH1_PRIVATE_INPUTS="$PBSWRAP_WORK/private_gh1_native_route"
'''
    args.output.write_text(
        payload.replace(INSERT_AFTER, INSERT_AFTER + injection, 1),
        encoding="utf-8",
    )
    args.output.chmod(0o700)
    print(
        "BUILD_PRIVATE_JLIR_SUBMISSION_SUCCESS "
        f"files={len(read_manifest(args.manifest))} "
        f"archive_bytes={len(base64.b64decode(encoded))} "
        f"output={args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
