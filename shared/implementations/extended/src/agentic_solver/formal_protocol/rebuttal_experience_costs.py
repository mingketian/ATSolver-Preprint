"""Current-host measurements of the actual frozen experience retrieval code.

No matrices, numerical workers, providers, or donor-building jobs are invoked.
This is a separately reported microbenchmark, not a reconstruction of missing
historical timings and never an additional charge on recorded search time.
"""
from __future__ import annotations

import json
import platform
import statistics
import time
from pathlib import Path

from agentic_solver.formal_protocol import rebuttal_generalization_retrieval as retrieval
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.rebuttal_cost_analysis import source_file


def _measure(call, repeats: int):
    call()  # Explicit warm-up, excluded from the timing distribution.
    times = []
    value = None
    for _ in range(repeats):
        start = time.perf_counter()
        value = call()
        times.append(time.perf_counter() - start)
    return value, {"count": len(times), "samples_sec": times,
                   "minimum_sec": min(times), "median_sec": statistics.median(times),
                   "maximum_sec": max(times)}


def measure_experience_costs(run_dir: Path, *, repeats: int = 20) -> dict:
    """Use source-bound initial query cards from completed Task 7B searches.

    The warm OS-cache load and the whole retrieval function are measured
    separately. Whole retrieval includes loading/validation; they cannot be
    added. Prompt bytes are descriptive, not a token count or billing estimate.
    """
    from agentic_solver.cli import run_rebuttal_generalization as cli
    from agentic_solver.formal_protocol.schemas import FormalWorkload

    if type(repeats) is not int or not 1 <= repeats <= 1000:
        raise ValueError("repeats must be an integer from 1 through 1000")
    manifest_path = run_dir / "manifest.json"
    manifest = cli.base.read_json(manifest_path)
    if manifest.get("study_kind") != "retrieval":
        raise ValueError("experience microbenchmark requires a Task 7B retrieval run")
    cli.validate_plan({k: v for k, v in manifest.items() if k != "run_kind"}, frozen=True)
    families = set(manifest["isolation_audit"]["source_families"])
    assigned = [(w, rep, arm) for w, rep, arm in cli.task_order(manifest, manifest["run_kind"])
                if arm == "knowledge_experience"]
    queries, missing, source_paths = [], [], [manifest_path, retrieval.BANK, retrieval.CATALOG, retrieval.RANKING]
    for raw, rep, arm in assigned:
        workload = FormalWorkload.model_validate(raw)
        path = run_dir / "tasks" / cli.base.task_id(workload.workload_id, rep, arm) / "search.json"
        if not path.exists():
            missing.append({"workload_id": workload.workload_id, "reason": "search_missing"})
            continue
        row = cli.base.read_json(path)
        source_paths.append(path)
        if row.get("status") != "completed":
            missing.append({"workload_id": workload.workload_id, "reason": "search_not_completed"})
            continue
        isolated = cli.validate_search_row(row, manifest, workload, rep, arm, manifest["run_kind"])
        if not isolated.result.public_cards:
            raise ValueError("completed Task 7B search lacks an initial query card")
        query = isolated.result.public_cards[0]
        queries.append((workload.workload_id, query, row["input_audit"]["experience_retrieval"]))
    if not queries:
        raise ValueError("no completed Task 7B query cards available; run smoke or formal search first")
    _, loading = _measure(retrieval.load_bank, repeats)
    measured = []
    for wid, query, expected_audit in queries:
        def execute():
            return retrieval.select_experience(query, target_families=families)
        (cards, audit), timing = _measure(execute, repeats)
        if audit != expected_audit:
            raise ValueError("stored query does not reproduce its frozen retrieval audit")
        measured.append({"workload_id": wid,
            "query_sha256": canonical_sha256(query.model_dump(mode="json")),
            "selected_card_ids": audit["selected_card_ids"],
            "shown_execution_rows": audit["shown_execution_rows"],
            "retrieval_including_load_validation_sec": timing,
            "retrieved_context_utf8_bytes": len(json.dumps(cards, ensure_ascii=False, sort_keys=True).encode("utf-8"))})
    sources = [source_file(p) for p in source_paths]
    return {
        "schema_version": "atsolver-experience-microbenchmark-v1",
        "provenance": {"kind": "current_host_microbenchmark", "source_files": sources},
        "protocol_sha256": manifest["protocol_sha256"], "run_kind": manifest["run_kind"],
        "environment": {"platform": platform.platform(), "python": platform.python_version(),
                        "machine": platform.machine(), "clock": "time.perf_counter"},
        "storage": {"corpus_bytes": retrieval.BANK.stat().st_size,
                    "bundle_bytes": sum(p.stat().st_size for p in (retrieval.BANK, retrieval.CATALOG, retrieval.RANKING)),
                    "scope": "JSON/CSV files on disk, not process peak RAM"},
        "assigned_queries": len(assigned), "measured_queries": len(measured), "unavailable_queries": missing,
        "warmups_per_measurement": 1, "measured_repetitions": repeats,
        "load_and_validate_bank_sec": loading, "records": measured,
        "accounting": {
            "api_calls": 0, "numerical_executions": 0,
            "historical_retrieval_time_sec": None, "complete_bank_build_wall_time_sec": None,
            "scope": "Current-host warm-OS-cache measurement of exact frozen load/validation/ranking/projection code. Query preparation, matrix/image features, tokenization and network calls excluded.",
            "do_not_add_load_to_retrieval": True,
            "do_not_add_to_recorded_online_search": True,
            "not_a_historical_cost_reconstruction": True,
        },
    }
