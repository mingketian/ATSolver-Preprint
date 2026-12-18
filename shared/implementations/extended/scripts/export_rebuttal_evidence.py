#!/usr/bin/env python3
"""Export a field-whitelisted historical evidence bundle; no API or solver calls.

Only the archive owner runs this export. Recipients run
scripts/analyze_rebuttal_evidence.py on the shipped public extracts.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from agentic_solver.formal_protocol.rebuttal_cost_analysis import (
    PHASES, analyze_cost_document, audit_e5_donor, import_historical_archive,
    import_original_rmw,
)

RUN_FIELDS = ("task_id", "experiment", "matrix_id", "arm", "condition", "repetition",
              "search_complete", "infrastructure_failure", "applicable", "search_satisfied",
              "selected_action_sha256", "campaign_id", "configuration_wall_time_sec",
              "context_preparation_time_sec", "search_wall_time_sec", "provider_modeled_cost_usd",
              "provider_fee_basis", "provider_latency_sec")
REPLAY_FIELDS = ("task_id", "workload_id", "source_repetition", "selected_proposal_sha256s",
                 "selected_strategy_length", "campaign_id", "retime_repetition", "is_warmup",
                 "accepted", "satisfied", *PHASES)
SETTING_FIELDS = ("task_id", "image_condition", "knowledge_top_k", "renderer_bins",
                  "renderer_resolution", "optimization_objective", "native_backend_versions",
                  "retiming_warmup_repeats", "retiming_measured_repeats")
PROVIDER_FIELDS = ("provider", "transport", "model_id", "temperature", "timeout_sec",
                   "effort", "thinking_level", "max_completion_tokens", "request_seed_supported")
CONTRACT_FIELDS = ("regime", "system_count", "rhs_count", "proposal_budget", "trusted_execution_budget",
                   "allow_direct", "available_backends", "admissible_solvers", "admissible_preconditioners",
                   "target_tolerance", "coverage_threshold", "coverage_weights", "deployment_repetitions",
                   "memory_contract_scope", "peak_memory_bytes", "per_action_timeout_sec",
                   "time_contract_scope", "workload_deadline_sec", "workload_deadline_scope",
                   "search_stopping_rule", "incumbent_min_relative_improvement",
                   "incumbent_min_absolute_improvement_sec", "execution_platform", "missing_result_rule")
CAPABILITY_FIELDS = ("hardware_class", "logical_cpu_count", "accelerator_count", "precision",
                     "matrix_representation", "available_components", "backend_versions",
                     "environment_fingerprint_sha256")
CASE_PARAM_FIELDS = ("file_sha256", "family", "cells", "coefficients", "expected_file_sha256s",
                     "rhs_protocol", "rhs_seed", "source_kind", "license_id")
RMW_FIELDS = ("arm_id", "applicable", "workload_id", "matrix_group_id", "provider_repetition_label",
              "repetition", "restricted_trusted_work_horizon_sec", "first_acceptance_observed",
              "trusted_work_to_first_acceptance_sec", "restricted_trusted_work_to_first_acceptance_sec",
              "analysis_stratum", "protocol_sha256", "infrastructure_failure")
DONOR_FIELDS = ("workload_id", "split", "arm", "recipe_id", "online_accepted",
                *["online_" + field for field in PHASES], "online_action_worker_wall_time_sec")
DONOR_REPLAY_FIELDS = ("workload_id", "split", "arm", "recipe_id", "retime_repetition",
                       "is_warmup", "accepted", *PHASES, "action_worker_wall_time_sec")


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream)) if path.suffix == ".csv" else [json.loads(line) for line in stream if line.strip()]


def select(row: dict, fields: tuple[str, ...]) -> dict:
    return {field: row[field] for field in fields if field in row}


def project_setting(row: dict) -> dict:
    result = select(row, SETTING_FIELDS)
    result["provider"] = select(row["provider"], PROVIDER_FIELDS)
    workload = row.get("workload", row)
    contract = select(workload["contract"], CONTRACT_FIELDS)
    contract["capability_record"] = select(workload["contract"].get("capability_record", {}), CAPABILITY_FIELDS)
    result["workload"] = {"contract": contract,
        "rhs_seeds": workload.get("rhs_seeds"), "rhs_provenance_sha256s": workload.get("rhs_provenance_sha256s"),
        "case_specs": [{"case_id": case["case_id"], "generator": case["generator"],
                        "params": select(case["params"], CASE_PARAM_FIELDS)} for case in workload["case_specs"]]}
    return result


def assert_public(value) -> None:
    """Fail closed if whitelisted fields unexpectedly contain private content."""
    if isinstance(value, dict):
        for key, item in value.items():
            if key.lower() in {"api_key", "authorization", "prompt", "messages", "password", "secret"}:
                raise ValueError(f"Private field cannot be published: {key}")
            assert_public(item)
    elif isinstance(value, list):
        for item in value:
            assert_public(item)
    elif isinstance(value, str) and any(marker in value for marker in ("/Users/", "/home/", "Bearer ", "sk-proj-")):
        raise ValueError("Private path or credential-like string in public extract")


def write_extract(output: Path, name: str, original: Path, rows: list[dict], *,
                  fields: tuple[str, ...] | None = None, original_count: int, rule: str) -> dict:
    assert_public(rows)
    path = output / name
    if name.endswith(".csv"):
        with path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(fields))
            writer.writeheader()
            writer.writerows(rows)
    else:
        with path.open("x", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n")
    return {"file": name, "sha256": digest(path), "bytes": path.stat().st_size, "rows": len(rows),
            "original_artifact": {"basename": original.name, "sha256": digest(original),
                                  "bytes": original.stat().st_size, "rows": original_count},
            "extraction_rule": rule, "top_level_fields": list(fields or sorted(rows[0]))}


def clean_result(result: dict) -> dict:
    # Provenance differs intentionally: public extracts replace private sources.
    return {key: value for key, value in result.items() if key not in {"provenance", "source_files"}}


def export_bundle(*, output: Path, e1_root: Path, e5_root: Path, core_root: Path, donor_root: Path) -> dict:
    if output.exists():
        raise ValueError("Output exists; evidence bundles are immutable")
    output.mkdir(parents=True)
    sources = []
    for label, experiment, root, conditions, arms, filenames in (
        ("e1", "E1", e1_root, ("G_knowledge", "G_knowledge"), ("agent", "best_of_6"),
         ("data/runs.jsonl", "data/replays.jsonl", "data/settings.jsonl")),
        ("e5", "E5", e5_root, ("G_knowledge_compatible_probe", "G_knowledge"), ("agent", "agent"),
         ("data/runs.csv", "data/replays_including_warmup.csv", "settings/tasks.jsonl")),
    ):
        paths = [root / name for name in filenames]
        kwargs = dict(experiment=experiment, arm_a=arms[0], arm_b=arms[1], condition_a=conditions[0], condition_b=conditions[1])
        original_document = import_historical_archive(*paths, **kwargs)
        task_ids = {pair[side]["task_id"] for pair in original_document["break_even_pairs"] for side in ("a", "b")}
        output_paths = []
        for kind, path, fields in zip(("runs", "replays", "settings"), paths, (RUN_FIELDS, REPLAY_FIELDS, None)):
            original_rows = read_rows(path)
            selected = [row for row in original_rows if row["task_id"] in task_ids]
            selected = [project_setting(row) if kind == "settings" else select(row, fields) for row in selected]
            name = f"{label}_{kind}.jsonl"
            sources.append(write_extract(output, name, path, selected, fields=fields,
                original_count=len(original_rows), rule=f"All assigned {experiment} paired tasks; full original importer validation first; explicit field allowlist in this exporter"))
            output_paths.append(output / name)
        projected = import_historical_archive(*output_paths, **kwargs)
        if clean_result(projected) != clean_result(original_document):
            raise ValueError(f"{experiment} extraction changed the analytical inputs")
    for control in ("atsolver", "direct_best_of_n", "expert_guided_best_of_n"):
        path = core_root / f"core_{control}" / "aggregate/private_run_metrics.csv"
        rows = read_rows(path)
        sources.append(write_extract(output, f"rmw_{control}.csv", path,
            [select(row, RMW_FIELDS) for row in rows], fields=RMW_FIELDS, original_count=len(rows),
            rule="All original rows, only identity/contract/acceptance/first-work/original-restricted-endpoint fields"))
    for control in ("direct_best_of_n", "expert_guided_best_of_n"):
        originals = [core_root / f"core_{name}/aggregate/private_run_metrics.csv" for name in ("atsolver", control)]
        extracts = [output / f"rmw_{name}.csv" for name in ("atsolver", control)]
        original = import_original_rmw(originals, arm_a="structured_free_parent", arm_b="independent_best_of_n")
        extracted = import_original_rmw(extracts, arm_a="structured_free_parent", arm_b="independent_best_of_n")
        if clean_result(original) != clean_result(extracted):
            raise ValueError("RMW extraction changed the analytical inputs")
        analyze_cost_document(extracted)
    for name, filename, fields in (("e5_donor_probes.csv", "probe_results.csv", DONOR_FIELDS),
                                    ("e5_donor_replays.csv", "retiming_runs.csv", DONOR_REPLAY_FIELDS)):
        path = donor_root / filename
        rows = read_rows(path)
        sources.append(write_extract(output, name, path, [select(row, fields) for row in rows], fields=fields,
            original_count=len(rows), rule="All donor archive rows; identity/acceptance/replay-index/measured numeric phases only"))
    original = audit_e5_donor(donor_root / "probe_results.csv", donor_root / "retiming_runs.csv")
    extracted = audit_e5_donor(output / "e5_donor_probes.csv", output / "e5_donor_replays.csv")
    if clean_result(original) != clean_result(extracted):
        raise ValueError("Donor extraction changed the numerical ledger")
    manifest = {"schema": "atsolver-public-historical-evidence-v1", "files": sources,
        "exporter_sha256": digest(Path(__file__)),
        "verified_during_export": "Full original archive hashes and import validation; extracted analytical inputs compared exactly with originals",
        "recipient_scope": "Recipients can verify bundled extract hashes, not absent original private artifacts. Original artifact hashes identify the owner's source version.",
        "unknowns_preserved": ["historical full search timer scope", "actual billed API fees", "full E5 bank build wall time/cost", "submitted Expert RMW version alignment"],
        "not_new_results": True}
    assert_public(manifest)
    with (output / "manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("e1-root", "e5-root", "core-root", "donor-root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args(argv)
    manifest = export_bundle(**vars(args))
    print(f"Exported {len(manifest['files'])} source-bound public extracts to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
