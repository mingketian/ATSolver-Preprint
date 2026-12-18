#!/usr/bin/env python3
"""Download/check frozen Task 7 matrices; no provider, selection, or solver calls."""
from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import tarfile
import tempfile
import urllib.request

from agentic_solver.formal_protocol.rebuttal_generalization import (
    TARGET_PANELS, check_matrix_files, file_sha256, matrix_path, target_manifest,
)
from agentic_solver.formal_protocol.reporting import atomic_write_json


def download(row: dict) -> None:
    path = matrix_path(row)
    if path.exists():
        if file_sha256(path) != row["sha256"]:
            raise ValueError(f"Existing file differs; preserve and inspect it: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    for mirror in ("https://www.cise.ufl.edu/research/sparse", "https://sparse-files.engr.tamu.edu"):
        url = f"{mirror}/{'mat' if row['format'] == 'mat' else 'MM'}/{row['group']}/{row['name']}.{'mat' if row['format'] == 'mat' else 'tar.gz'}"
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                if not response.geturl().startswith("https://"):
                    raise ValueError("Refusing insecure redirect")
                blob = response.read(100_000_001)
            if len(blob) > 100_000_000:
                raise ValueError("Download exceeds the prespecified file-size ceiling")
            if row["format"] == "mtx":
                member_name = f"{row['name']}/{row['name']}.mtx"
                with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as archive:
                    members = [m for m in archive.getmembers() if m.name == member_name]
                    if len(members) != 1 or not members[0].isfile() or members[0].size > 100_000_000:
                        raise ValueError("Missing/duplicate/unsafe matrix archive member")
                    blob = archive.extractfile(members[0]).read()
            with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".task7-download-", delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(blob)
            try:
                if file_sha256(temporary) != row["sha256"]:
                    raise ValueError("Downloaded matrix does not match frozen SHA-256")
                os.link(temporary, path)  # Never overwrite another preparation's target.
            finally:
                temporary.unlink(missing_ok=True)
            return
        except (OSError, ValueError, tarfile.TarError) as exc:
            errors.append(f"{url}: {type(exc).__name__}: {exc}")
    raise ValueError("No mirror supplied the frozen bytes: " + "; ".join(errors))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("download", "check"))
    parser.add_argument("--target-panel", choices=TARGET_PANELS, default="original10")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "download":
        for row in target_manifest(args.target_panel)["targets"]:
            download(row)
    result = check_matrix_files(args.target_panel)
    atomic_write_json(args.output, result)
    print(json.dumps({"ready": result["ready"], "matrices": len(result["inputs"]), "bytes": result["matrix_bytes"]}))
    return 0 if result["ready"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
