"""Conservative source-level readiness audit against every TODOFACT gate."""

from __future__ import annotations

from pathlib import Path
import json

from agentic_solver.formal_protocol.artifact_binding import verify_sealed_artifact
from agentic_solver.formal_protocol.campaign_plan import load_campaign_plan
from agentic_solver.formal_protocol.population import formal_population_violations
from agentic_solver.formal_protocol.registry import REQUIRED_GATE_DESCRIPTIONS
from agentic_solver.formal_protocol.schemas import GateCheck

EXTERNAL_SOURCE_KINDS = frozenset({"suite_sparse", "application"})
PROJECT_FIXTURE_LICENSES = frozenset({"LicenseRef-Project-Fixture", "LicenseRef-Project-Generated"})

GATE_REQUIRED_PATHS: dict[str, tuple[str, ...]] = {
    "population_frozen": ("configs/formal_protocol/population_manifest.json",),
    "contract_grid_frozen": ("configs/formal_protocol/contract_grid.json",),
    "action_registry_frozen": ("configs/formal_protocol/action_registry.json",),
    "verifier_frozen": ("configs/formal_protocol/verifier_protocol.json",),
    "rq_assignments_frozen": ("configs/formal_protocol/arm_assignments.json",),
    "f2_integrity_passed": ("formal_results/f2/integrity_gate.json",),
    "rq4_corpus_frozen": ("configs/formal_protocol/rq4_corpus_manifest.json",),
    "lifecycle_protocol_frozen": ("configs/formal_protocol/lifecycle_protocol.json",),
    "analysis_plan_frozen": ("configs/formal_protocol/analysis_plan.json",),
    "campaign_plan_frozen": ("configs/formal_protocol/formal_campaign_plan.json",),
    "reproducibility_bundle_complete": ("formal_results/reproducibility/artifact_index.json",),
}


def audit_readiness(repo_root: Path, *, result_root: Path | None = None) -> list[GateCheck]:
    checks: list[GateCheck] = []
    for check_id, description in REQUIRED_GATE_DESCRIPTIONS.items():
        required = GATE_REQUIRED_PATHS[check_id]
        resolved = [_resolve_gate_path(repo_root, result_root, check_id, path) for path in required]
        existing = [str(path) for path in resolved if path.is_file()]
        missing = [str(path) for path in resolved if not path.is_file()]
        non_frozen: list[str] = []
        for relative, artifact in zip(required, resolved, strict=True):
            if not artifact.is_file():
                continue
            try:
                payload = json.loads(artifact.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                non_frozen.append(f"{relative}:unreadable_json")
                continue
            if payload.get("status") not in {"frozen", "pass", "complete"}:
                non_frozen.append(f"{relative}:status={payload.get('status', 'missing')}")
                continue
            if check_id == "campaign_plan_frozen":
                continue
            if not verify_sealed_artifact(payload):
                non_frozen.append(f"{relative}:artifact_sha256_invalid_or_missing")
                continue
            non_frozen.extend(f"{relative}:{item}" for item in _artifact_semantic_violations(check_id, payload))
        if check_id == "campaign_plan_frozen" and not missing and not non_frozen:
            non_frozen.extend(_campaign_binding_violations(repo_root))
        passed = not missing and not non_frozen
        checks.append(
            GateCheck(
                check_id=check_id,
                description=description,
                status="pass" if passed else "fail",
                evidence_artifacts=existing,
                blocking_reason=(
                    None
                    if passed
                    else ";".join(
                        ["missing:" + ",".join(missing) if missing else "", "not_frozen:" + ",".join(non_frozen) if non_frozen else ""]
                    ).strip(";")
                ),
            )
        )
    return checks


def _resolve_gate_path(
    repo_root: Path, result_root: Path | None, check_id: str, relative: str
) -> Path:
    if result_root is not None and check_id == "f2_integrity_passed":
        return result_root / "03_evaluation" / "campaigns" / "f2" / "integrity_gate.json"
    if result_root is not None and check_id == "reproducibility_bundle_complete":
        return result_root / "07_reproducibility" / "artifact_index.json"
    return repo_root / relative


def _artifact_semantic_violations(check_id: str, payload: dict) -> list[str]:
    violations: list[str] = []
    if check_id == "population_frozen":
        violations.extend(
            formal_population_violations(payload, allowed_statuses={"frozen"})
        )
        rows = payload.get("rows") or []
        requirements = payload.get("external_validity_requirements") or {}
        if requirements.get("status") != "frozen":
            violations.append("external_validity_requirements_not_frozen")
        minimum_matrices = requirements.get("minimum_formal_evaluation_matrices")
        minimum_families = requirements.get("minimum_formal_evaluation_families")
        required_kinds = set(requirements.get("required_source_kinds") or [])
        if not isinstance(minimum_matrices, int) or minimum_matrices < 1:
            violations.append("external_validity_minimum_matrices_invalid")
        if not isinstance(minimum_families, int) or minimum_families < 1:
            violations.append("external_validity_minimum_families_invalid")
        if not required_kinds or not required_kinds <= EXTERNAL_SOURCE_KINDS:
            violations.append("external_validity_required_source_kinds_invalid")

        external_rows = [
            row
            for row in rows
            if row.get("split") == "formal_evaluation" and row.get("source_kind") in EXTERNAL_SOURCE_KINDS
        ]
        for index, row in enumerate(external_rows):
            if not row.get("source_uri"):
                violations.append(f"external_row_{index}:source_uri_missing")
            if not row.get("license_id") or row.get("license_id") in PROJECT_FIXTURE_LICENSES:
                violations.append(f"external_row_{index}:external_license_missing_or_fixture")
            rhs_protocol = row.get("rhs_protocol") or {}
            if rhs_protocol.get("source_kind") == "synthetic" and rhs_protocol.get("application_rhs_claim_allowed") is not False:
                violations.append(f"external_row_{index}:synthetic_rhs_claim_guard_missing")
        matrix_count = len({row.get("matrix_sha256") for row in external_rows if row.get("matrix_sha256")})
        family_count = len(
            {
                row.get("external_collection") or row.get("family_group") or row.get("family_id")
                for row in external_rows
            }
        )
        observed_kinds = {row.get("source_kind") for row in external_rows}
        if isinstance(minimum_matrices, int) and matrix_count < minimum_matrices:
            violations.append(f"external_validity_matrix_shortfall:{matrix_count}<{minimum_matrices}")
        if isinstance(minimum_families, int) and family_count < minimum_families:
            violations.append(f"external_validity_family_shortfall:{family_count}<{minimum_families}")
        if required_kinds and not required_kinds <= observed_kinds:
            violations.append("external_validity_required_source_kind_missing")
    elif check_id == "contract_grid_frozen":
        if len(set(payload.get("target_tolerances") or payload.get("shared", {}).get("target_tolerances", []))) < 2:
            violations.append("fewer_than_two_tolerances")
        conditions = payload.get("recommended_resource_conditions") or payload.get("resource_conditions") or []
        if len(conditions) < 2:
            violations.append("fewer_than_two_resource_conditions")
    elif check_id == "action_registry_frozen" and not payload.get("sentinel_passed"):
        violations.append("action_sentinel_not_passed")
    elif check_id == "verifier_frozen":
        if payload.get("tolerance_multiplier", 1.0) != 1.0:
            violations.append("verifier_tolerance_multiplier_not_exact")
        if not payload.get("original_system_validation"):
            violations.append("original_system_validation_disabled")
    elif check_id == "f2_integrity_passed" and payload.get("integrity_violations"):
        violations.append("f2_integrity_violations_present")
    elif check_id == "reproducibility_bundle_complete":
        if not payload.get("privacy_passed", payload.get("privacy_audit_sha256") is not None):
            violations.append("privacy_audit_not_passed")
        if not payload.get("replay_certificate_count"):
            violations.append("replay_certificates_missing")
    return violations


def _campaign_binding_violations(repo_root: Path) -> list[str]:
    path = repo_root / "configs/formal_protocol/formal_campaign_plan.json"
    try:
        plan = load_campaign_plan(path, require_frozen=True)
    except (OSError, ValueError) as exc:
        return [f"formal_campaign_plan_invalid:{exc}"]
    if plan.artifact_bindings is None:
        return ["formal_campaign_artifact_bindings_missing"]
    binding_paths = {
        "population_manifest_sha256": "configs/formal_protocol/population_manifest.json",
        "contract_grid_sha256": "configs/formal_protocol/contract_grid.json",
        "action_registry_sha256": "configs/formal_protocol/action_registry.json",
        "verifier_protocol_sha256": "configs/formal_protocol/verifier_protocol.json",
        "arm_assignments_sha256": "configs/formal_protocol/arm_assignments.json",
        "lifecycle_protocol_sha256": "configs/formal_protocol/lifecycle_protocol.json",
        "analysis_plan_sha256": "configs/formal_protocol/analysis_plan.json",
    }
    payload = plan.artifact_bindings.model_dump(mode="json")
    violations: list[str] = []
    for key, relative in binding_paths.items():
        artifact_path = repo_root / relative
        try:
            artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            violations.append(f"bound_artifact_unreadable:{relative}")
            continue
        if payload.get(key) != artifact.get("artifact_sha256") or not verify_sealed_artifact(artifact):
            violations.append(f"bound_artifact_hash_mismatch:{relative}")
    return violations
