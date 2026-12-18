"""Package only the six exact, previously frozen MFEM inputs; never rebind hashes."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import tarfile
from pathlib import Path

from agentic_solver.cli.run_rebuttal_six_slot import BASE_PLAN, read_json


def verify(root: Path) -> dict:
    rows = []
    keys = {"matrix.mtx": "matrix_sha256", "rhs.txt": "rhs_sha256", "metadata.json": "metadata_sha256"}
    for item in read_json(BASE_PLAN)["workloads"]:
        case = item["workload"]["case_specs"][0]
        if case["generator"] != "mfem_assembly":
            continue
        params = case["params"]
        directory = f"{params['family']}-c{params['cells']}"
        expected = params["expected_file_sha256s"]
        for filename, key in keys.items():
            path = root / directory / filename
            actual = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
            rows.append({"path": f"{directory}/{filename}", "expected_sha256": expected[key],
                         "actual_sha256": actual, "matches": actual == expected[key]})
    if len(rows) != 18:
        raise ValueError("Expected precisely six MFEM inputs and three files each")
    return {"schema": "atsolver-rebuttal-mfem-package-v1", "ready": all(r["matches"] for r in rows), "files": rows}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    if args.report.exists() or (args.archive and args.archive.exists()):
        raise ValueError("Use new output paths; prior evidence is not overwritten")
    result = verify(args.root)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if not result["ready"]:
        print("Frozen MFEM checks failed; no archive was created.")
        return 2
    if args.archive:
        args.archive.parent.mkdir(parents=True, exist_ok=True)
        # Stable archive metadata, independent of the builder's username/path/time.
        with args.archive.open("xb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as zipped:
            with tarfile.open(fileobj=zipped, mode="w") as archive:
                for row in result["files"]:
                    path = args.root / row["path"]
                    info = tarfile.TarInfo(row["path"])
                    info.size = path.stat().st_size
                    info.mode = 0o644
                    with path.open("rb") as handle:
                        archive.addfile(info, handle)
        print(f"Verified and packaged 18 frozen input files: {args.archive}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
