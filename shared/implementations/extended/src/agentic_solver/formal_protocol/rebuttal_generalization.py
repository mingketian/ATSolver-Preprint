"""Named source-family-disjoint panels for Task 7 and its six-matrix subset."""
from __future__ import annotations

from copy import deepcopy
import csv
import hashlib
import json
import re
from pathlib import Path

from agentic_solver.benchmark.cases import materialize_case
from agentic_solver.formal_protocol.fingerprints import sparse_matrix_fingerprint
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.schemas import FormalWorkload

ROOT = Path(__file__).resolve().parents[3]
TARGETS = ROOT / "configs/rebuttal/task7_targets.json"
BANK = ROOT / "configs/rebuttal/task7_e5/corpus.json"
CATALOG = ROOT / "configs/rebuttal/task7_e5/donor_catalog.csv"
RANKING = ROOT / "configs/rebuttal/task7_e5/ranking_spec.json"
OLD_MAIN = ROOT / "study/four_contributions_v3/population/research_v1.population.candidate.json"
OLD_DEV = ROOT / "study/four_contributions_v3/population/development_v1.population.candidate.json"
BASE_PLAN = ROOT / "study/four_contributions_v3/plans/mechanism_rq1_matched_feedback.candidate.json"
TARGET_COUNT = 10
TARGET_PANELS = ("original10", "subset6")
SUBSET_TARGETS = ROOT / "configs/rebuttal/task7_targets_subset6.json"
SUBSET_IDS = (
    "Hohn/fd12", "Hohn/sinc15", "vanHeukelum/cage9", "vanHeukelum/cage10",
    "VDOL/dynamicSoaringProblem_8", "VDOL/freeFlyingRobot_16",
)
STUDY_CONTRACTS = {
    # Task 7A is a transfer test of the common Task 3B parameter protocol.
    "configuration": {"per_action_timeout_sec": 120.0, "workload_deadline_sec": 900.0,
                      "incumbent_min_relative_improvement": 0.0},
    # Task 7B preserves the historical E5 numerical budget and replacement rule.
    "retrieval": {"per_action_timeout_sec": 300.0, "workload_deadline_sec": 2400.0,
                  "incumbent_min_relative_improvement": 0.05},
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def target_path(panel: str = "original10") -> Path:
    if panel not in TARGET_PANELS:
        raise ValueError("Unknown Task 7 target panel")
    return TARGETS if panel == "original10" else SUBSET_TARGETS


def target_manifest(panel: str = "original10") -> dict:
    data = json.loads(target_path(panel).read_text())
    rows = data["targets"]
    expected_count = TARGET_COUNT if panel == "original10" else len(SUBSET_IDS)
    if data.get("schema") != "atsolver-task7-targets-v2" or len(rows) != expected_count:
        raise ValueError(f"Task 7 panel {panel} requires its complete {expected_count}-target manifest")
    ids, hashes = set(), set()
    for row in rows:
        identity = f"{row['group']}/{row['name']}"
        if (identity in ids or row["sha256"] in hashes or row["format"] not in {"mat", "mtx"}
                or not re.fullmatch(r"[a-zA-Z0-9_-]+", row["group"])
                or not re.fullmatch(r"[a-zA-Z0-9_-]+", row["name"])
                or not re.fullmatch(r"[a-f0-9]{64}", row["sha256"])):
            raise ValueError("Invalid/duplicate target identity or frozen hash")
        ids.add(identity)
        hashes.add(row["sha256"])
    if panel == "subset6":
        original = target_manifest("original10")
        expected = [row for row in original["targets"]
                    if f"{row['group']}/{row['name']}" in SUBSET_IDS]
        if rows != expected or data.get("parent_manifest") != str(TARGETS.relative_to(ROOT)):
            raise ValueError("Six-matrix subset differs from its declared original-panel entries")
    return data


def matrix_path(row: dict) -> Path:
    return ROOT / "data/matrices/rebuttal/task07" / row["group"] / f"{row['name']}.{row['format']}"


def source_isolation_audit(panel: str = "original10") -> dict:
    """Conservative source-collection exclusion, not just different file names.

    Frozen target bytes are verified at input preflight. All original main,
    development and E5 matrices have a different dimension from every target.
    This establishes no exact/scaled/permuted duplicate of those matrices, not
    universal graph-isomorphism or absence from model pretraining.
    """
    targets = target_manifest(panel)["targets"]
    main = json.loads(OLD_MAIN.read_text())["rows"]
    dev = json.loads(OLD_DEV.read_text())["rows"]
    with CATALOG.open(newline="") as stream:
        donors = list(csv.DictReader(stream))
    old_groups = {str(r["family_id"]).removeprefix("SuiteSparse/").split("/")[0] for r in main}
    target_groups = {r["group"] for r in targets}
    old_families = {r["family_id"] for r in main + dev}
    donor_families = {r["family"] for r in donors}
    target_families = {r["family"] for r in targets}
    overlaps = target_groups & old_groups | target_families & old_families | target_families & donor_families
    if overlaps or len(main) != 35 or len(dev) != 7 or len(donors) != 32:
        raise ValueError("Task 7 source isolation or source populations changed")
    if {r["n"] for r in targets} & {int(r["interior_dofs"]) for r in donors}:
        raise ValueError("Target/donor dimensions overlap; require an explicit numerical duplicate audit")
    original_dimensions = {r["shape"][0] for r in main}
    development_dimensions = set()
    for row in dev:
        # The exact advisor generators use n-by-n grids; saddlepoint appends
        # floor(n*n/4) pressure unknowns. Never treat grid n as matrix size.
        if row["generator"] not in {"scaledspd", "shiftedlap2d", "advdiff2d", "saddlepoint2d"}:
            raise ValueError("Unknown development generator; dimension audit required")
        size = row["generator_params"]["n"] ** 2
        if row["generator"] == "saddlepoint2d":
            size += size // 4
        development_dimensions.add(size)
    if {r["n"] for r in targets} & (original_dimensions | development_dimensions):
        raise ValueError("Target/main/development dimensions overlap; numerical duplicate audit required")
    return {
        "original_main_count": 35, "development_count": 7, "e5_donor_count": 32,
        "source_groups": sorted(target_groups), "source_families": sorted(target_families),
        "excluded_donor_families": sorted(donor_families), "overlap_count": 0,
        "main_source_collection_overlap_count": 0,
        "original_and_development_dimensions": sorted(original_dimensions | development_dimensions),
        "original_exact_scaled_permuted_duplicate_exclusion": "different matrix dimensions",
        "donor_exact_scaled_permuted_duplicate_exclusion": "different matrix dimensions",
        "near_duplicate_scope": "exclude entire documented source series; no claim of universal graph-isomorphism detection",
        "novelty_scope": target_manifest(panel)["novelty_scope"],
        "source_hashes": {str(p.relative_to(ROOT)): file_sha256(p)
                          for p in dict.fromkeys((OLD_MAIN, OLD_DEV, CATALOG, TARGETS, target_path(panel)))},
    }


def workloads(study: str = "configuration", panel: str = "original10") -> list[dict]:
    if study not in STUDY_CONTRACTS:
        raise ValueError("Unknown Task 7 study contract")
    source_isolation_audit(panel)
    contract = deepcopy(json.loads(BASE_PLAN.read_text())["workloads"][0]["workload"]["contract"])
    contract.update(proposal_budget=6, trusted_execution_budget=6, allow_direct=False,
                    available_backends=["hypre_native_session"],
                    admissible_solvers=["pcg", "gmres", "fgmres", "bicgstab"],
                    **STUDY_CONTRACTS[study], incumbent_min_absolute_improvement_sec=0.0,
                    search_stopping_rule="fixed_horizon")
    contract["capability_record"].update(available_components=["hypre_native_session"],
                                        backend_versions={}, environment_fingerprint_sha256=None)
    result = []
    for row in target_manifest(panel)["targets"]:
        identity = f"{row['group']}/{row['name']}"
        c = deepcopy(contract)
        c["contract_id"] = "task7::" + canonical_sha256({k: v for k, v in c.items() if k != "contract_id"})
        spec = {"case_id": "task7-" + identity.replace("/", "-"), "generator": "matrix_market", "params": {
            "matrix_path": str(matrix_path(row).relative_to(ROOT)), "file_sha256": row["sha256"],
            "rhs_protocol": "seeded_gaussian", "rhs_seed": 7, "source_kind": "suite_sparse",
            "source_uri": "https://sparse.tamu.edu/" + identity,
            "license_id": "LicenseRef-SuiteSparse-Matrix-Specific-Terms",
            "metadata": {"source": "suitesparse", "family": row["family"],
                         "matrix_origin": ("task7_prespecified_unmodified_source" if panel == "original10"
                                           else "task7_subset6_unmodified_source")}}}
        result.append(FormalWorkload(workload_id=spec["case_id"], contract=c, case_specs=[spec],
                                    rhs_seeds=[7], provenance_sha256s=[canonical_sha256(row["family"])]).model_dump(mode="json"))
    return result


def check_matrix_files(panel: str = "original10") -> dict:
    audits, failures = {}, {}
    by_id = {w["workload_id"]: w for w in workloads(panel=panel)}
    fingerprints = set()
    for row in target_manifest(panel)["targets"]:
        identity = "task7-" + row["group"] + "-" + row["name"]
        try:
            spec = FormalWorkload.model_validate(by_id[identity]).case_specs[0]
            case = materialize_case(spec)
            if case.A.shape != (row["n"], row["n"]) or case.A.nnz != row["nnz"]:
                raise ValueError("Downloaded matrix shape/nnz differs from official metadata")
            fingerprint = sparse_matrix_fingerprint(case.A)
            if fingerprint in fingerprints:
                raise ValueError("Duplicate numerical target matrix")
            fingerprints.add(fingerprint)
            audits[identity] = {"file_sha256": row["sha256"], "matrix_sha256": fingerprint,
                                "shape": list(case.A.shape), "nnz": case.A.nnz, "bytes": matrix_path(row).stat().st_size}
        except Exception as exc:
            failures[identity] = f"{type(exc).__name__}: {exc}"
    return {"ready": not failures, "inputs": audits, "failures": failures,
            "isolation": source_isolation_audit(panel), "matrix_bytes": sum(r["bytes"] for r in audits.values())}
