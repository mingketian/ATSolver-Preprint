#!/usr/bin/env python3
"""Finalize formal shards and prepare memory-homogeneous retiming inputs."""

from __future__ import annotations

import argparse

from finalize_slurm_formal_shards import main as finalize_main
from prepare_slurm_retiming_trees import main as prepare_main


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-manifest", required=True)
    parser.add_argument("--raw-root", required=True)
    parser.add_argument("--merged-root", required=True)
    parser.add_argument("--retiming-tree-root", required=True)
    parser.add_argument(
        "--system",
        action="append",
        help="process only this system; repeat for an audited subset",
    )
    args = parser.parse_args(argv)
    system_args = [value for system in (args.system or []) for value in ("--system", system)]
    result = finalize_main(
        [
            "--shard-manifest", args.shard_manifest,
            "--result-root", args.raw_root,
            "--output-dir", args.merged_root,
            *system_args,
        ]
    )
    if result:
        return result
    return prepare_main(
        [
            "--shard-manifest", args.shard_manifest,
            "--merged-root", args.merged_root,
            "--output-dir", args.retiming_tree_root,
            *system_args,
        ]
    )


if __name__ == "__main__":
    raise SystemExit(main())
