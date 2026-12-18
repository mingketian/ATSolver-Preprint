"""Offline Task 04/05 cost audit. Never invokes a model or numerical worker."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentic_solver.formal_protocol.rebuttal_cost_analysis import (
    analyze_cost_document,
    audit_e5_donor,
    example_document,
    import_matched,
    import_generalization,
    import_original_rmw,
    import_historical_archive,
    import_task01,
    prepare_e5_bank_ledger,
    source_file,
)


def _write(path: Path | None, data: dict) -> None:
    text = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if path is None:
        print(text, end="")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    # A report never overwrites its own inputs, an old report, or an old plan.
    with path.open("x", encoding="utf-8") as handle:
        handle.write(text)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    example = commands.add_parser("example", help="Emit a clearly synthetic normalized input, not experimental results")
    example.add_argument("--output", type=Path)
    analyze = commands.add_parser("analyze", help="Analyze a hash-bound normalized JSON input")
    analyze.add_argument("--input", type=Path, required=True)
    analyze.add_argument("--output", type=Path)
    task = commands.add_parser("task01", help="Import actual Task 01 manifest/search/replay files and analyze costs")
    task.add_argument("--run-dir", type=Path, required=True)
    task.add_argument("--arm-a", default="atsolver_full")
    task.add_argument("--arm-b", default="tried_list")
    task.add_argument("--persistent-rhs-assumption", help="Optional explicit assumption for projected fixed-matrix RHS reuse; does not claim a measured batch")
    task.add_argument("--normalized-output", type=Path)
    task.add_argument("--output", type=Path)
    matched = commands.add_parser("matched", help="Audit matched-space logs and import one declared K; M costs refer to complete batches")
    matched.add_argument("--run-dir", type=Path, required=True)
    matched.add_argument("--rhs-count", type=int, required=True)
    matched.add_argument("--arm-a", required=True)
    matched.add_argument("--arm-b", required=True)
    matched.add_argument("--persistent-rhs-assumption", help="S only: optional explicit constant-RHS-cost projection assumption")
    matched.add_argument("--normalized-output", type=Path)
    matched.add_argument("--output", type=Path)
    generalization = commands.add_parser("generalization", help="Audit Task 7A/7B and import paired search/replay costs; no reruns")
    generalization.add_argument("--run-dir", type=Path, required=True)
    generalization.add_argument("--arm-a", required=True)
    generalization.add_argument("--arm-b", required=True)
    generalization.add_argument("--persistent-rhs-assumption", help="Optional explicit constant-RHS-cost projection assumption")
    generalization.add_argument("--normalized-output", type=Path)
    generalization.add_argument("--output", type=Path)
    experience = commands.add_parser("experience", help="Measure actual frozen experience load/retrieval from completed Task 7B query cards; zero API/solver calls")
    experience.add_argument("--run-dir", type=Path, required=True)
    experience.add_argument("--repeats", type=int, default=20)
    experience.add_argument("--output", type=Path)
    rmw = commands.add_parser("rmw-csv", help="Preserve original cutoff/endpoints from private_run_metrics.csv")
    rmw.add_argument("--input", type=Path, action="append", required=True)
    rmw.add_argument("--arm-a", required=True)
    rmw.add_argument("--arm-b", required=True)
    rmw.add_argument("--normalized-output", type=Path)
    rmw.add_argument("--output", type=Path)
    donor = commands.add_parser("e5-audit", help="Audit donor probes and validation replays, not held-out oracle trials")
    donor.add_argument("--probes", type=Path, required=True)
    donor.add_argument("--replays", type=Path, required=True)
    donor.add_argument("--expected-donors", type=int, default=32)
    donor.add_argument("--expected-recipes", type=int, default=6)
    donor.add_argument("--output", type=Path)
    archive = commands.add_parser("historical", help="Import E1 JSONL or E5 CSV task/settings/replay exports; timer scope is unknown by default")
    archive.add_argument("--runs", type=Path, required=True)
    archive.add_argument("--replays", type=Path, required=True)
    archive.add_argument("--settings", type=Path, required=True)
    archive.add_argument("--experiment", choices=("E1", "E5"), required=True)
    archive.add_argument("--arm-a", required=True)
    archive.add_argument("--arm-b", required=True)
    archive.add_argument("--condition-a", required=True)
    archive.add_argument("--condition-b", required=True)
    archive.add_argument("--search-scope", choices=("unverified", "configuration_includes_input", "configuration_excludes_input"), default="unverified")
    archive.add_argument("--scope-evidence", type=Path, help="Source file establishing timer boundaries; required for a verified scope")
    archive.add_argument("--normalized-output", type=Path)
    archive.add_argument("--output", type=Path)
    bank = commands.add_parser("e5-bank-template", help="Prepare a source-bound real-target ledger; build costs and service order remain pending")
    bank.add_argument("--archive-input", type=Path, required=True)
    bank.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.command == "example":
        result = example_document()
    elif args.command == "experience":
        from agentic_solver.formal_protocol.rebuttal_experience_costs import measure_experience_costs
        result = measure_experience_costs(args.run_dir, repeats=args.repeats)
    elif args.command == "e5-bank-template":
        result = prepare_e5_bank_ledger(args.archive_input)
    elif args.command == "e5-audit":
        result = audit_e5_donor(args.probes, args.replays,
                                expected_donors=args.expected_donors,
                                expected_recipes=args.expected_recipes)
    else:
        if args.command == "analyze":
            with args.input.open(encoding="utf-8") as handle:
                document = json.load(handle)
        elif args.command == "task01":
            document = import_task01(args.run_dir, arm_a=args.arm_a, arm_b=args.arm_b,
                                     persistent_rhs_assumption=args.persistent_rhs_assumption)
        elif args.command == "matched":
            document = import_matched(args.run_dir, rhs_count=args.rhs_count,
                                      arm_a=args.arm_a, arm_b=args.arm_b,
                                      persistent_rhs_assumption=args.persistent_rhs_assumption)
        elif args.command == "generalization":
            document = import_generalization(args.run_dir, arm_a=args.arm_a, arm_b=args.arm_b,
                                             persistent_rhs_assumption=args.persistent_rhs_assumption)
        elif args.command == "historical":
            document = import_historical_archive(args.runs, args.replays, args.settings,
                experiment=args.experiment, arm_a=args.arm_a, arm_b=args.arm_b,
                condition_a=args.condition_a, condition_b=args.condition_b,
                search_scope=args.search_scope, scope_evidence=args.scope_evidence)
        else:
            document = import_original_rmw(args.input, arm_a=args.arm_a, arm_b=args.arm_b)
        result = analyze_cost_document(document)
        if args.command == "analyze":
            result["normalized_input_file"] = source_file(args.input)
        elif args.normalized_output:
            _write(args.normalized_output, document)
    _write(args.output, result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
