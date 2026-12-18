"""Derive a feasibility-oracle registry from the frozen advisor native probe.

The comparator derives ``FEASIBLE_CERTIFIED`` from matched accepted witnesses
inside a run, so a workload that every system fails stays ``ORACLE_UNKNOWN`` even
when an admissible action was known to exist before the run started. The advisor
probe (``native_probe.candidate.json``, frozen 2026-09-08, before any model run)
is exactly such prespecified evidence, and ``compare_final_core_systems.py
--oracle-registry`` already merges it: supplied rows may only upgrade
``ORACLE_UNKNOWN``, and contradicting runtime evidence raises.

Certification rule, applied per workload and deliberately conservative:

* the probe contract must match the workload contract (tolerance and per-action
  timeout); otherwise the workload is not certified;
* an action counts only if its probed peak RSS fits the workload's declared
  ``peak_memory_bytes`` -- the probe ran under a 6 GB cap, the study does not;
* ``FEASIBLE_CERTIFIED`` iff at least one such action exists.

A probe that accepted nothing is never reported as infeasible. The study action
bank is a superset of the probed one (it adds FGMRES, FSAI and further
combinations), so "the probe found nothing" is not proof that nothing exists.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

MB = 1024 * 1024
PROBE_TOLERANCE = 1e-8
PROBE_PER_ACTION_TIMEOUT_SEC = 30.0


def _probe_key(family_id: str) -> str | None:
    prefix = "SuiteSparse/"
    return family_id[len(prefix) :] if family_id.startswith(prefix) else None


def _admissible_actions(entry: dict[str, Any], cap_bytes: int) -> list[str]:
    """Probe-accepted actions whose probed peak fits the workload memory cap."""
    cap_mb = cap_bytes / MB
    admissible: list[str] = []
    direct_peak = entry.get("superlu_peak_mb")
    if not entry.get("superlu_failed") and direct_peak is not None and direct_peak <= cap_mb:
        admissible.append("direct")
    iterative_peak = entry.get("cheapest_iterative_peak_mb")
    if iterative_peak is not None and iterative_peak <= cap_mb:
        admissible.extend(
            action for action in entry.get("accepted_actions", []) if action != "direct"
        )
    return admissible


def build_rows(population: dict[str, Any], probe: dict[str, Any]) -> list[dict[str, Any]]:
    matrices = probe["matrices"]
    rows: list[dict[str, Any]] = []
    for entry in population["rows"]:
        key = _probe_key(str(entry.get("family_id") or ""))
        if key is None or key not in matrices:
            continue
        contract = entry["declared_contract"]
        if (
            float(contract["relative_tolerance"]) != PROBE_TOLERANCE
            or float(contract["per_action_timeout_sec"]) != PROBE_PER_ACTION_TIMEOUT_SEC
        ):
            continue
        cap_bytes = int(contract["peak_memory_bytes"])
        admissible = _admissible_actions(matrices[key], cap_bytes)
        if not admissible:
            continue
        rows.append(
            {
                "workload_id": entry["workload_id"],
                "oracle_status": "FEASIBLE_CERTIFIED",
                "evidence_basis": "advisor_frozen_native_probe_admissible_action",
                "accepted_witness_count": 0,
                "probe_matrix": key,
                "admissible_actions": ";".join(admissible),
                "declared_peak_memory_bytes": cap_bytes,
            }
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--population", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    population = json.loads(args.population.read_text(encoding="utf-8"))
    probe = json.loads(args.probe.read_text(encoding="utf-8"))
    if not probe.get("frozen_before_any_model_run"):
        raise ValueError("probe is not marked frozen before any model run")

    rows = build_rows(population, probe)
    if not rows:
        raise ValueError("probe certified no workload; refusing to write an empty registry")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0])
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    sidecar = args.output.with_suffix(".provenance.json")
    sidecar.write_text(
        json.dumps(
            {
                "certified_workload_count": len(rows),
                "population_candidate_sha256": population.get("candidate_sha256"),
                "population_id": population.get("population_id"),
                "probe_candidate_sha256": probe.get("candidate_sha256"),
                "probe_frozen_before_any_model_run": probe["frozen_before_any_model_run"],
                "probe_configuration": probe.get("probe_configuration"),
                "probe_source": probe.get("source"),
                "rule": (
                    "FEASIBLE_CERTIFIED when the frozen probe accepted at least one action whose "
                    "probed peak RSS fits the workload's declared peak_memory_bytes, under a "
                    "matching tolerance and per-action timeout"
                ),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote {args.output} ({len(rows)} certified workloads)")
    print(f"wrote {sidecar}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
