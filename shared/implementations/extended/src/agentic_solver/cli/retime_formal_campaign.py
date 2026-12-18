"""Retime verified formal actions in fresh workers without provider selection cost."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentic_solver.cli.snapshot_formal_implementation import current_implementation_snapshot
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.retiming import retime_campaign_tree


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--mode",
        choices=("selected_incumbent", "winner", "feasible"),
        default="selected_incumbent",
        help=(
            "selected_incumbent retimes the action actually returned by each online run and is the "
            "claim-bearing deployment estimand; feasible retimes all accepted candidates for an "
            "oracle/appendix diagnostic; winner is a legacy diagnostic that preserves in-search "
            "timing selection bias"
        ),
    )
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--epsilon-b", type=float, default=1e-15)
    parser.add_argument("--worker-timeout-sec", type=float, default=120.0)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--implementation-snapshot",
        type=Path,
        help="Hash-bind the postprocessing implementation/environment snapshot to the run manifest.",
    )
    parser.add_argument(
        "--fail-on-unstable",
        action="store_true",
        help=(
            "Return exit code 2 when a search-successful arm has no candidate that succeeds in "
            "every fresh-worker repeat. By default instability is recorded as a deployment "
            "failure for downstream penalized aggregation, not treated as a tooling crash."
        ),
    )
    args = parser.parse_args(argv)
    if args.mode == "selected_incumbent" and args.implementation_snapshot is None:
        parser.error("selected_incumbent mode requires --implementation-snapshot")
    snapshot_sha256 = (
        _verified_implementation_snapshot_sha256(args.implementation_snapshot)
        if args.implementation_snapshot is not None
        else None
    )
    payload = retime_campaign_tree(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        mode=args.mode,
        repeats=args.repeats,
        epsilon_b=args.epsilon_b,
        worker_timeout_sec=args.worker_timeout_sec,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
        implementation_snapshot_sha256=snapshot_sha256,
    )
    print(
        json.dumps(
            {
                key: payload[key]
                for key in (
                    "mode",
                    "raw_run_count",
                    "candidate_count",
                    "all_retimed_runs_satisfied",
                    "all_candidate_groups_have_stable_winner",
                )
            },
            sort_keys=True,
        )
    )
    if args.fail_on_unstable and not payload["all_candidate_groups_have_stable_winner"]:
        return 2
    return 0


def _verified_implementation_snapshot_sha256(path: Path) -> str:
    payload = json.loads(path.read_text(encoding="utf-8"))
    observed = str(payload.get("snapshot_sha256") or "")
    schema_version = payload.get("schema_version")
    if schema_version in {
        "formal-implementation-snapshot-v2",
        "formal-implementation-snapshot-v3",
    }:
        expected = canonical_sha256(
            {
                "schema_version": schema_version,
                "source_patterns": payload.get("source_patterns"),
                "files": payload.get("files"),
            }
        )
    elif schema_version == "formal-implementation-snapshot-v1":
        expected = canonical_sha256(
            {key: value for key, value in payload.items() if key != "snapshot_sha256"}
        )
    else:
        raise SystemExit(f"unsupported implementation snapshot schema: {schema_version}")
    if observed != expected:
        raise SystemExit("implementation snapshot artifact hash is invalid")
    current = current_implementation_snapshot()["snapshot_sha256"]
    if observed != current:
        raise SystemExit(
            "retiming implementation does not match the supplied snapshot: "
            f"snapshot={observed}, runtime={current}"
        )
    return observed


if __name__ == "__main__":
    raise SystemExit(main())
