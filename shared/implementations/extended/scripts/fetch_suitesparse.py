"""Download the SuiteSparse matrices listed in a population manifest.

Usage (from the runner root, after setting ATSOLVER_SUITESPARSE_ROOT):

    uv run python scripts/fetch_suitesparse.py
    uv run python scripts/fetch_suitesparse.py \
        --manifest study/four_contributions_v3/population/suitesparse-manifest.csv

Files land in ``$ATSOLVER_SUITESPARSE_ROOT/research-v1/mat/<group>/<name>.mat``
and a ``manifest.csv`` is written next to ``mat/`` so the ``suitesparse:`` loader
finds them. Existing files are kept. No solver is run.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import urllib.request
from pathlib import Path

RUNNER_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = RUNNER_ROOT / "study/four_contributions_v3/population/suitesparse-manifest.csv"
URL = "https://sparse.tamu.edu/mat/{group}/{name}.mat"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--root", default=os.environ.get("ATSOLVER_SUITESPARSE_ROOT"))
    parser.add_argument("--subset", default="research-v1")
    args = parser.parse_args()
    if not args.root:
        print("set ATSOLVER_SUITESPARSE_ROOT or pass --root", file=sys.stderr)
        return 2
    with open(args.manifest, newline="") as handle:
        rows = list(csv.DictReader(handle))
    subset = Path(args.root) / args.subset
    (subset / "mat").mkdir(parents=True, exist_ok=True)
    failures = 0
    for index, row in enumerate(rows, 1):
        target = subset / row["relative_path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and target.stat().st_size > 0:
            print(f"[{index}/{len(rows)}] {row['group']}/{row['name']} present")
            continue
        url = URL.format(group=row["group"], name=row["name"])
        partial = target.with_suffix(".mat.part")
        try:
            urllib.request.urlretrieve(url, partial)
            partial.replace(target)
            size = target.stat().st_size
            print(f"[{index}/{len(rows)}] {row['group']}/{row['name']} {size} bytes")
        except Exception as exc:  # noqa: BLE001
            partial.unlink(missing_ok=True)
            failures += 1
            print(f"[{index}/{len(rows)}] {row['group']}/{row['name']} FAILED: {exc}",
                  file=sys.stderr)
    with open(subset / "manifest.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"manifest written to {subset / 'manifest.csv'}; {failures} download failures")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
