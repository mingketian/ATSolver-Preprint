#!/usr/bin/env python3
"""Verify and unpack released reproduction inputs; never run solvers or models."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "reproduction/manifest.json"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def safe_relative(name: str) -> Path:
    p = PurePosixPath(name)
    if p.is_absolute() or not p.parts or any(x in ("..", ".") for x in p.parts):
        raise ValueError(f"Unsafe member name: {name}")
    return Path(*p.parts)


def check_file(path: Path, entry: dict) -> None:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or symlinked input: {path}")
    if path.stat().st_size != entry["bytes"] or digest(path) != entry["sha256"]:
        raise ValueError(f"Checksum mismatch: {path}")


def prepare(name: str, bundle: dict, output: Path) -> None:
    destination = output / name
    expected = bundle["members"]
    # Stage and verify all content before adding it to the requested output.
    with tempfile.TemporaryDirectory(prefix="atsolver-verify-", dir=output) as tmp:
        staging = Path(tmp)
        archive = staging / "payload.tar.gz"
        with archive.open("wb") as stream:
            for part in bundle["parts"]:
                source = ROOT / safe_relative(part["path"])
                check_file(source, part)
                with source.open("rb") as inp:
                    shutil.copyfileobj(inp, stream)
        check_file(archive, bundle["archive"])
        content = staging / "content"
        content.mkdir()
        with tarfile.open(archive, "r:gz") as handle:
            members = handle.getmembers()
            names = [member.name for member in members]
            if len(names) != len(set(names)) or set(names) != set(expected):
                raise ValueError(f"Archive membership mismatch: {name}")
            for member in members:
                rel = safe_relative(member.name)
                if not member.isfile() or member.size != expected[member.name]["bytes"]:
                    raise ValueError(f"Unexpected archive member: {member.name}")
                target = content / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                source = handle.extractfile(member)
                if source is None:
                    raise ValueError(f"Unreadable archive member: {member.name}")
                with source, target.open("xb") as out:
                    shutil.copyfileobj(source, out)
                check_file(target, expected[member.name])
                target.chmod(0o644)
        if destination.is_symlink():
            raise ValueError(f"Refusing symlinked output: {destination}")
        if destination.exists():
            actual = {str(p.relative_to(destination)) for p in destination.rglob("*") if p.is_file()}
            if actual != set(expected) or any(p.is_symlink() for p in destination.rglob("*")):
                raise ValueError(f"Existing output differs; use a new output directory: {destination}")
            for filename, entry in expected.items():
                check_file(destination / safe_relative(filename), entry)
        else:
            content.rename(destination)
        if bundle.get("retain_archive"):
            retained = output / f"{name}.tar.gz"
            if retained.exists() or retained.is_symlink():
                check_file(retained, bundle["archive"])
            else:
                # Exclusive creation avoids overwriting any existing user file.
                with archive.open("rb") as inp, retained.open("xb") as out:
                    shutil.copyfileobj(inp, out)
                retained.chmod(0o644)
        print(f"Verified {name}: {len(expected)} files -> {destination}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", default="all", help="all or a name shown by --list")
    parser.add_argument("--output-dir", type=Path, help="new/local directory outside this repository")
    parser.add_argument("--list", action="store_true", help="list bundles without extracting")
    args = parser.parse_args()
    manifest = json.loads(INDEX.read_text())
    bundles = manifest["bundles"]
    if args.list:
        for name, bundle in bundles.items():
            print(f"{name}: {len(bundle['members'])} files; {bundle['purpose']}")
        return 0
    if args.bundle != "all" and args.bundle not in bundles:
        parser.error("Unknown bundle; use --list")
    if args.output_dir is None:
        parser.error("--output-dir is required")
    output = args.output_dir.expanduser().resolve()
    if output == ROOT or ROOT in output.parents:
        parser.error("--output-dir must be outside the source repository")
    output.mkdir(parents=True, exist_ok=True)
    for name in bundles if args.bundle == "all" else [args.bundle]:
        prepare(name, bundles[name], output)
    print("Preparation only: no solver, training, network or model call was made.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
