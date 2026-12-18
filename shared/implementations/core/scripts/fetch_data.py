#!/usr/bin/env python3
"""Download the SuiteSparse matrices and unpack the MFEM inputs of the 35-matrix population."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIRRORS = ("https://www.cise.ufl.edu/research/sparse/mat", "https://sparse-files.engr.tamu.edu/mat")
MFEM_ARCHIVE = ROOT / "data/mfem_inputs.tar.gz"
MFEM_ROOT = ROOT / "data/matrices/mfem"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def install(source: Path, target: Path, expected: str) -> None:
    if sha256(source) != expected:
        raise SystemExit(f"checksum mismatch: {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def download(relative: str, target: Path, expected: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    for mirror in MIRRORS:
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as handle:
            temporary = Path(handle.name)
        try:
            with urllib.request.urlopen(f"{mirror}/{relative}", timeout=120) as response:
                with temporary.open("wb") as out:
                    shutil.copyfileobj(response, out)
            if sha256(temporary) == expected:
                temporary.chmod(0o644)
                temporary.replace(target)
                return
        except OSError:
            pass
        finally:
            temporary.unlink(missing_ok=True)
    raise SystemExit(f"could not download a verified copy of {relative}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--population", type=Path, default=ROOT / "configs/populations/research35.json")
    parser.add_argument(
        "--cache", type=Path, help="directory with <group>/<name>.mat files to copy instead of downloading"
    )
    args = parser.parse_args()
    population = json.loads(args.population.read_text())
    mfem = {}
    for workload in population:
        spec = workload["case_specs"][0]
        params = spec["params"]
        if spec["generator"] == "matrix_market":
            target = ROOT / params["matrix_path"]
            relative = params["matrix_path"].split("data/matrices/suitesparse/", 1)[1]
            if target.is_file() and sha256(target) == params["file_sha256"]:
                status = "present"
            elif args.cache and (args.cache / relative).is_file():
                install(args.cache / relative, target, params["file_sha256"])
                status = "copied"
            else:
                download(relative, target, params["file_sha256"])
                status = "downloaded"
            print(f"{status:10s} {relative}")
        else:
            name = f"{params['family']}-c{params['cells']}"
            mfem[name] = params["expected_file_sha256s"]
    files = {"matrix_sha256": "matrix.mtx", "rhs_sha256": "rhs.txt", "metadata_sha256": "metadata.json"}
    with tarfile.open(MFEM_ARCHIVE) as archive:
        members = {m.name: m for m in archive.getmembers() if m.isfile()}
        for name, expected in sorted(mfem.items()):
            for key, filename in files.items():
                member = members[f"{name}/{filename}"]
                target = MFEM_ROOT / name / filename
                if not (target.is_file() and sha256(target) == expected[key]):
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with archive.extractfile(member) as source, target.open("wb") as out:
                        shutil.copyfileobj(source, out)
                if sha256(target) != expected[key]:
                    raise SystemExit(f"checksum mismatch: {target}")
            print(f"{'unpacked':10s} mfem/{name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
