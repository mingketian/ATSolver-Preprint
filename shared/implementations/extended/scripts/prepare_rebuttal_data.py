#!/usr/bin/env python3
"""Acquire/check the exact 35-matrix rebuttal population without model/solver calls.

The immutable base plan is the identity authority. A downloaded, copied or
assembled file is usable only if its bytes match that plan. This command never
updates population files or accepts replacement matrices.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import tarfile
import urllib.request
from pathlib import Path

from agentic_solver.benchmark.advisor_inputs import (
    mfem_case_name, prepare_mfem_case,
)

ROOT = Path(__file__).resolve().parents[1]
BASE_PLAN = ROOT / "study/four_contributions_v3/plans/mechanism_rq1_matched_feedback.candidate.json"
MANIFEST = ROOT / "study/four_contributions_v3/population/suitesparse-manifest.csv"
SUITESPARSE_MIRRORS = (
    "https://www.cise.ufl.edu/research/sparse/mat",
    "https://sparse-files.engr.tamu.edu/mat",
)
MFEM_HASH_KEYS = {"matrix.mtx": "matrix_sha256", "rhs.txt": "rhs_sha256",
                  "metadata.json": "metadata_sha256"}
DEFAULT_MFEM_ARCHIVE = ROOT / "data/rebuttal_evidence/mfem-4.8.tar.gz"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def population(base_plan: Path = BASE_PLAN, manifest: Path = MANIFEST) -> list[dict]:
    """Bind the complete plan and download manifest, not a convenient subset."""
    plan = json.loads(base_plan.read_text(encoding="utf-8"))
    if any(len(item["workload"]["case_specs"]) != 1 for item in plan["workloads"]):
        raise ValueError("Every primary workload must contain exactly one matrix")
    specs = [item["workload"]["case_specs"][0] for item in plan["workloads"]]
    with manifest.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    listed = {f"{row['group']}/{row['name']}": row for row in rows}
    if len(specs) != 35 or len({item["case_id"] for item in specs}) != 35:
        raise ValueError("Expected all 35 unique base-plan matrices")
    suite = [item for item in specs if item["generator"] == "matrix_market"]
    mfem = [item for item in specs if item["generator"] == "mfem_assembly"]
    if len(suite) != 29 or len(mfem) != 6 or len(listed) != 29 or len(rows) != 29:
        raise ValueError("Expected exactly 29 SuiteSparse and 6 MFEM cases")
    for item in suite:
        params = item["params"]
        family = params["metadata"]["family"]
        row = listed.pop(family)
        expected_path = f"data/matrices/advisor/research-v1/{row['relative_path']}"
        if params["matrix_path"] != expected_path or not params.get("file_sha256"):
            raise ValueError(f"Manifest/path/hash mismatch: {item['case_id']}")
    if listed:
        raise ValueError("Unassigned SuiteSparse manifest rows")
    for item in mfem:
        if set(item["params"].get("expected_file_sha256s", {})) != set(MFEM_HASH_KEYS.values()):
            raise ValueError("MFEM plan must bind all three file hashes")
    return specs


def configured_path(root: Path, variable: str, relative_default: str) -> Path:
    """Anchor defaults to this checkout, never the caller's arbitrary cwd.

The numerical loader honors the same environment variable. Requiring an
absolute override prevents preparation and a later run resolving it differently.
"""
    configured = os.environ.get(variable)
    if configured:
        path = Path(configured)
        if not path.is_absolute():
            raise ValueError(f"{variable} must be an absolute path, identical for preparation and execution")
        return path
    return root.resolve() / relative_default


def verify_file(path: Path, expected: str) -> dict:
    result = {"path": str(path), "expected_sha256": expected, "present": path.is_file()}
    if path.is_file():
        result.update(sha256=sha256(path), bytes=path.stat().st_size)
    result["verified"] = result.get("sha256") == expected
    return result


def install_verified(source: Path, target: Path, expected: str) -> None:
    """Never replace an existing mismatched file or trust a nonempty cache."""
    if sha256(source) != expected:
        raise ValueError(f"Source SHA-256 differs from frozen input: {source}")
    if target.exists():
        if not target.is_file() or sha256(target) != expected:
            raise ValueError(f"Existing target differs; preserve and inspect it: {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".rebuttal-copy-", delete=False) as stream:
        partial = Path(stream.name)
    try:
        shutil.copyfile(source, partial)
        if sha256(partial) != expected:
            raise ValueError("Copy verification failed")
        # Do not overwrite a target created by another preparation process.
        os.link(partial, target)
    finally:
        partial.unlink(missing_ok=True)


def fetch_verified(target: Path, family: str, expected: str, *, timeout: float = 60.0) -> str:
    if target.exists():
        if sha256(target) != expected:
            raise ValueError(f"Existing cache hash mismatch; not overwritten: {target}")
        return "existing_verified_file"
    target.parent.mkdir(parents=True, exist_ok=True)
    failures = []
    for mirror in SUITESPARSE_MIRRORS:
        url = f"{mirror}/{family}.mat"
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".rebuttal-download-", delete=False) as stream:
            partial = Path(stream.name)
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "ATSolver-input-preparation/1"})
            with urllib.request.urlopen(request, timeout=timeout) as response, partial.open("wb") as out:
                if not response.geturl().startswith("https://"):
                    raise ValueError("Refusing an HTTPS-to-HTTP redirect")
                shutil.copyfileobj(response, out)
            install_verified(partial, target, expected)
            return url
        except (OSError, ValueError) as exc:
            failures.append(f"{url}: {type(exc).__name__}: {exc}")
        finally:
            partial.unlink(missing_ok=True)
    raise ValueError("No mirror supplied the frozen bytes: " + "; ".join(failures))


def install_mfem_archive(archive: Path, target_root: Path, specs: list[dict]) -> None:
    """Require archive + all 18 member hashes; never use tar extraction paths."""
    checksum = archive.with_name(archive.name + ".sha256")
    checksum_parts = checksum.read_text(encoding="ascii").strip().split()
    expected_archive = checksum_parts[0] if checksum_parts else ""
    if (len(expected_archive) != 64 or any(char not in "0123456789abcdef" for char in expected_archive)
            or sha256(archive) != expected_archive):
        raise ValueError("MFEM archive SHA-256 mismatch")
    expected = {
        f"{mfem_case_name(s['params']['family'], s['params']['cells'], s['params'].get('coefficients'))}/{filename}": s["params"]["expected_file_sha256s"][key]
        for s in specs if s["generator"] == "mfem_assembly"
        for filename, key in MFEM_HASH_KEYS.items()
    }
    with tempfile.TemporaryDirectory(prefix="atsolver-mfem-verified-") as temporary:
        staged = Path(temporary)
        seen = set()
        with tarfile.open(archive, "r:gz") as bundle:
            for member in bundle:
                if not member.isfile() or member.name not in expected or member.name in seen:
                    raise ValueError(f"Unexpected/unsafe/duplicate MFEM archive member: {member.name}")
                if member.size > 100_000_000:
                    raise ValueError("Unexpectedly large MFEM archive member")
                seen.add(member.name)
                out = staged / member.name
                out.parent.mkdir(parents=True, exist_ok=True)
                with bundle.extractfile(member) as source, out.open("wb") as stream:
                    shutil.copyfileobj(source, stream)
                if sha256(out) != expected[member.name]:
                    raise ValueError(f"MFEM archive member differs from base plan: {member.name}")
        if seen != set(expected):
            raise ValueError("MFEM archive is incomplete")
        # Validate all existing targets first; a stale target is never replaced.
        for name, digest in expected.items():
            target = target_root / name
            if target.exists() and (not target.is_file() or sha256(target) != digest):
                raise ValueError(f"Existing MFEM target differs; preserve and inspect it: {target}")
        for name, digest in expected.items():
            install_verified(staged / name, target_root / name, digest)


def prepare_data(*, fetch: bool = False, assemble_mfem: bool = False,
                 source_root: Path | None = None, mfem_executable: Path | None = None,
                 root: Path = ROOT, mfem_root: Path | None = None,
                 mfem_archive: Path | None = None) -> dict:
    specs = population()
    root = root.resolve()
    mfem_root = (mfem_root.resolve() if mfem_root else
                 configured_path(root, "ATSOLVER_MFEM_ROOT", "data/matrices/advisor/mfem-4.8"))
    if mfem_archive:
        install_mfem_archive(mfem_archive, mfem_root, specs)
    records = []
    for spec in specs:
        params, errors, acquired = spec["params"], [], []
        if spec["generator"] == "matrix_market":
            files = [(root / params["matrix_path"], params["file_sha256"])]
            target, expected = files[0]
            source = source_root / params["matrix_path"] if source_root else None
            try:
                if source and source.is_file() and not target.exists():
                    install_verified(source, target, expected)
                    acquired.append("verified_local_copy")
                if fetch and not target.exists():
                    acquired.append(fetch_verified(target, params["metadata"]["family"], expected))
            except (OSError, ValueError, subprocess.CalledProcessError) as exc:
                errors.append(str(exc))
        else:
            name = mfem_case_name(params["family"], params["cells"], params.get("coefficients"))
            directory = mfem_root / name
            files = [(directory / filename, params["expected_file_sha256s"][key])
                     for filename, key in MFEM_HASH_KEYS.items()]
            try:
                if source_root:
                    for target, expected in files:
                        source = source_root / "data/matrices/advisor/mfem-4.8" / name / target.name
                        if source.is_file() and not target.exists():
                            install_verified(source, target, expected)
                            acquired.append("verified_local_copy")
                if assemble_mfem and any(not path.exists() for path, _ in files):
                    if any(path.exists() for path, _ in files):
                        raise ValueError("Partial MFEM directory exists; inspect before assembly")
                    prepare_mfem_case(family=params["family"], cells=params["cells"],
                                      coefficients=params.get("coefficients"),
                                      output_root=directory.parent,
                                      executable=mfem_executable or configured_path(
                                          root, "ATSOLVER_MFEM_EXECUTABLE",
                                          ".native-deps/mfem-4.8/install/autopcg/bin/atsolver-mfem-assemble"))
                    acquired.append("assembled_locally_exact_hash_check_required")
            except (OSError, ValueError, subprocess.CalledProcessError) as exc:
                errors.append(str(exc))
        checked = [verify_file(path, expected) for path, expected in files]
        records.append({"case_id": spec["case_id"], "generator": spec["generator"],
                        "files": checked, "acquired_from": acquired, "errors": errors,
                        "ready": all(item["verified"] for item in checked) and not errors})
    return {"schema": "atsolver-rebuttal-data-check-v1", "ready": all(row["ready"] for row in records),
            "matrix_count": len(records), "verified_matrices": sum(row["ready"] for row in records),
            "runner_root": str(root), "active_mfem_root": str(mfem_root),
            "base_plan_sha256": sha256(BASE_PLAN), "records": records,
            "scope": "Exact source bytes only; run campaign check --inputs for materialization/RHS/rendering audits",
            "mfem_hash_policy": "Compiler/platform drift is not accepted or re-signed; obtain original bytes if assembly differs"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Fetch missing SuiteSparse files from official mirrors")
    parser.add_argument("--assemble-mfem", action="store_true", help="Assemble missing MFEM inputs, then require original hashes")
    parser.add_argument("--source-root", type=Path, help="Optional existing runner root with data/matrices/advisor/... cache")
    parser.add_argument("--mfem-executable", type=Path)
    parser.add_argument("--mfem-archive", type=Path, help="Exact-byte archive plus <archive>.sha256; all members must match the plan")
    parser.add_argument("--report", type=Path, required=True, help="New JSON report; not overwritten")
    args = parser.parse_args(argv)
    if args.report.exists():
        raise ValueError("Report exists; choose a new report path")
    report = prepare_data(fetch=args.fetch, assemble_mfem=args.assemble_mfem,
                          source_root=args.source_root, mfem_executable=args.mfem_executable,
                          mfem_archive=args.mfem_archive or (DEFAULT_MFEM_ARCHIVE if DEFAULT_MFEM_ARCHIVE.is_file() and (args.fetch or args.assemble_mfem) else None))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Verified {report['verified_matrices']}/35 matrices; report: {args.report}")
    return 0 if report["ready"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
