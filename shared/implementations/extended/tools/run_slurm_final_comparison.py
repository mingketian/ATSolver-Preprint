#!/usr/bin/env python3
"""Build the exact matched-unit comparison for all seven formal systems."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--postprocess-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--system",
        action="append",
        help="ordered system scope; repeat to compare an explicit subset",
    )
    args = parser.parse_args(argv)
    canonical_systems = (
        "fixed_default",
        "direct_one_shot",
        "direct_best_of_n",
        "expert_guided_one_shot",
        "expert_guided_best_of_n",
        "atsolver",
        "best_of_n_seeded_atsolver",
    )
    systems = tuple(args.system or canonical_systems)
    if not systems or len(systems) != len(set(systems)):
        raise ValueError("system scope must be nonempty and unique")
    if any(system not in canonical_systems for system in systems):
        raise ValueError("unknown comparison system")
    cli = []
    for system in systems:
        cli.extend(["--system", f"{system}={args.postprocess_root / system / 'aggregate'}"])
    cli.extend(
        [
            "--output-dir", str(args.output_dir),
            "--bootstrap-samples", "10000",
            "--seed", "20260820",
        ]
    )
    if systems != canonical_systems:
        cli.append("--allow-system-subset")
    comparison_script = args.project_root / "scripts" / "compare_final_core_systems.py"
    if systems != canonical_systems:
        comparison_script = Path(__file__).resolve().parent / "compare_final_core_systems.py"
    completed = subprocess.run(
        [sys.executable, str(comparison_script), *cli],
        check=False,
    )
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
