"""V3 claim-evidence audit for repeated sparse linear workload experiments."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Literal

from pydantic import Field

from agentic_solver.schemas import StrictModel, utc_now
from agentic_solver.tracing.redaction import redact_value

AuditStatus = Literal["supported", "directional", "weak", "blocked", "not_claimed"]


class V3PolicyRunAuditRow(StrictModel):
    """One summarized policy-baseline run used by the V3 claim audit."""

    label: str
    output_dir: str
    experiment_id: str
    row_count: int
    protocol_count: int
    constrained_oracle_match_count: int
    constrained_oracle_comparable_count: int
    constrained_oracle_match_rate: float | None = None
    mean_constrained_oracle_gap_sec: float | None = None
    constrained_mean_deployment_sec: float | None = None
    fixed_no_reuse_mean_deployment_sec: float | None = None
    fixed_shared_mean_deployment_sec: float | None = None
    oracle_mean_deployment_sec: float | None = None
    constrained_vs_fixed_no_reuse_delta_sec: float | None = None
    constrained_vs_fixed_shared_delta_sec: float | None = None
    constrained_accepted_budget_count: int = 0
    constrained_row_count: int = 0
    constrained_accepted_budget_rate: float | None = None
    distinct_cases: list[str] = Field(default_factory=list)
    distinct_rhs_counts: list[int] = Field(default_factory=list)
    distinct_selected_workflows: list[str] = Field(default_factory=list)
    distinct_selected_reuse_modes: list[str] = Field(default_factory=list)


class V3AmortizationAuditRow(StrictModel):
    """One summarized amortization experiment used by the V3 claim audit."""

    label: str
    output_dir: str
    experiment_id: str
    paired_delta_count: int
    shared_setup_supported_count: int
    no_reuse_supported_count: int
    inconclusive_count: int
    timing_noise_count: int
    no_valid_pair_count: int
    accepted_pair_count: int
    total_pair_count: int
    shared_supported_rate: float | None = None
    timing_noise_rate: float | None = None


class V3ClaimAuditRow(StrictModel):
    """One conservative V3 research claim with exact supporting artifacts."""

    claim_id: str
    claim_summary: str
    status: AuditStatus
    evidence_artifacts: list[str] = Field(default_factory=list)
    empirical_signal: str
    limitation: str
    next_step: str


class V3EvidenceAuditManifest(StrictModel):
    """Generated artifact manifest for a V3 claim-evidence audit."""

    audit_id: str
    output_dir: str
    created_at: str
    policy_runs_json: str
    policy_runs_csv: str
    amortization_runs_json: str
    amortization_runs_csv: str
    claim_rows_json: str
    claim_rows_csv: str
    claim_matrix_md: str
    manifest_json: str
    policy_run_count: int
    amortization_run_count: int
    claim_count: int
    status_counts: dict[str, int]


def build_v3_evidence_audit(
    *,
    audit_id: str,
    policy_outputs: dict[str, Path],
    output_dir: Path,
    amortization_outputs: dict[str, Path] | None = None,
    transfer_label: str | None = None,
    exact_label: str | None = None,
) -> V3EvidenceAuditManifest:
    """Build a conservative claim audit from already generated V3 artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    amortization_outputs = amortization_outputs or {}
    policy_rows = [_audit_policy_output(label, path) for label, path in sorted(policy_outputs.items())]
    amortization_rows = [_audit_amortization_output(label, path) for label, path in sorted(amortization_outputs.items())]
    transfer = _find_policy_row(policy_rows, transfer_label, prefer_non_exact=True)
    exact = _find_policy_row(policy_rows, exact_label, prefer_non_exact=False)
    claim_rows = _build_claim_rows(
        policy_rows=policy_rows,
        amortization_rows=amortization_rows,
        transfer=transfer,
        exact=exact,
    )

    policy_runs_json = output_dir / "v3_policy_run_audit_rows.json"
    policy_runs_csv = output_dir / "v3_policy_run_audit_rows.csv"
    amortization_runs_json = output_dir / "v3_amortization_audit_rows.json"
    amortization_runs_csv = output_dir / "v3_amortization_audit_rows.csv"
    claim_rows_json = output_dir / "v3_claim_audit_rows.json"
    claim_rows_csv = output_dir / "v3_claim_audit_rows.csv"
    claim_matrix_md = output_dir / "v3_claim_evidence_audit.md"
    manifest_json = output_dir / "v3_evidence_audit_manifest.json"

    _write_json(policy_runs_json, [row.model_dump(mode="json") for row in policy_rows])
    _write_csv(policy_runs_csv, [row.model_dump(mode="json") for row in policy_rows], list(V3PolicyRunAuditRow.model_fields))
    _write_json(amortization_runs_json, [row.model_dump(mode="json") for row in amortization_rows])
    _write_csv(
        amortization_runs_csv,
        [row.model_dump(mode="json") for row in amortization_rows],
        list(V3AmortizationAuditRow.model_fields),
    )
    _write_json(claim_rows_json, [row.model_dump(mode="json") for row in claim_rows])
    _write_csv(claim_rows_csv, [row.model_dump(mode="json") for row in claim_rows], list(V3ClaimAuditRow.model_fields))
    claim_matrix_md.write_text(_markdown_claims(audit_id, claim_rows, policy_rows, amortization_rows), encoding="utf-8")

    status_counts: dict[str, int] = {}
    for row in claim_rows:
        status_counts[row.status] = status_counts.get(row.status, 0) + 1
    manifest = V3EvidenceAuditManifest(
        audit_id=audit_id,
        output_dir=str(output_dir),
        created_at=utc_now().isoformat(),
        policy_runs_json=str(policy_runs_json),
        policy_runs_csv=str(policy_runs_csv),
        amortization_runs_json=str(amortization_runs_json),
        amortization_runs_csv=str(amortization_runs_csv),
        claim_rows_json=str(claim_rows_json),
        claim_rows_csv=str(claim_rows_csv),
        claim_matrix_md=str(claim_matrix_md),
        manifest_json=str(manifest_json),
        policy_run_count=len(policy_rows),
        amortization_run_count=len(amortization_rows),
        claim_count=len(claim_rows),
        status_counts=status_counts,
    )
    _write_json(manifest_json, manifest.model_dump(mode="json"))
    return manifest


def _audit_policy_output(label: str, output_dir: Path) -> V3PolicyRunAuditRow:
    """Read one policy-baseline artifact directory and summarize claim-relevant fields."""
    summary_path = output_dir / "policy_baseline_summary.json"
    rows_path = output_dir / "policy_baseline_rows.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    rows = json.loads(rows_path.read_text(encoding="utf-8"))
    constrained_rows = [row for row in rows if row.get("baseline_id") == "constrained_memory_policy"]
    constrained_ok = [
        row for row in constrained_rows if bool(row.get("all_rhs_accepted")) and bool(row.get("budget_satisfied"))
    ]
    comparable = int(summary.get("constrained_oracle_comparable_count") or 0)
    match_count = int(summary.get("constrained_oracle_match_count") or 0)
    means = summary.get("mean_deployment_sec_by_baseline") or {}
    constrained_mean = _optional_float(means.get("constrained_memory_policy"))
    fixed_no_reuse_mean = _optional_float(means.get("fixed_first_no_reuse"))
    fixed_shared_mean = _optional_float(means.get("fixed_first_shared"))
    return V3PolicyRunAuditRow(
        label=label,
        output_dir=str(output_dir),
        experiment_id=str(summary.get("experiment_id") or label),
        row_count=int(summary.get("row_count") or len(rows)),
        protocol_count=int(summary.get("protocol_count") or 0),
        constrained_oracle_match_count=match_count,
        constrained_oracle_comparable_count=comparable,
        constrained_oracle_match_rate=(match_count / comparable if comparable else None),
        mean_constrained_oracle_gap_sec=_optional_float(summary.get("mean_constrained_oracle_gap_sec")),
        constrained_mean_deployment_sec=constrained_mean,
        fixed_no_reuse_mean_deployment_sec=fixed_no_reuse_mean,
        fixed_shared_mean_deployment_sec=fixed_shared_mean,
        oracle_mean_deployment_sec=_optional_float(means.get("oracle_observed")),
        constrained_vs_fixed_no_reuse_delta_sec=(
            fixed_no_reuse_mean - constrained_mean
            if fixed_no_reuse_mean is not None and constrained_mean is not None
            else None
        ),
        constrained_vs_fixed_shared_delta_sec=(
            fixed_shared_mean - constrained_mean if fixed_shared_mean is not None and constrained_mean is not None else None
        ),
        constrained_accepted_budget_count=len(constrained_ok),
        constrained_row_count=len(constrained_rows),
        constrained_accepted_budget_rate=(len(constrained_ok) / len(constrained_rows) if constrained_rows else None),
        distinct_cases=sorted({str(row.get("case_id")) for row in constrained_rows if row.get("case_id")}),
        distinct_rhs_counts=sorted({int(row.get("rhs_count")) for row in constrained_rows if row.get("rhs_count") is not None}),
        distinct_selected_workflows=sorted(
            {str(row.get("selected_workflow_id")) for row in constrained_rows if row.get("selected_workflow_id")}
        ),
        distinct_selected_reuse_modes=sorted(
            {str(row.get("selected_reuse_mode")) for row in constrained_rows if row.get("selected_reuse_mode")}
        ),
    )


def _audit_amortization_output(label: str, output_dir: Path) -> V3AmortizationAuditRow:
    """Read one amortization artifact directory and summarize paired-delta reliability."""
    manifest_path = output_dir / "artifact_manifest.json"
    paired_path = output_dir / "amortization_paired_deltas.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = json.loads(paired_path.read_text(encoding="utf-8"))
    counts: dict[str, int] = {}
    for row in rows:
        label_value = str(row.get("interpretation_label") or "unknown")
        counts[label_value] = counts.get(label_value, 0) + 1
    accepted_pairs = sum(int(row.get("both_accepted_repeat_count") or 0) for row in rows)
    total_pairs = sum(int(row.get("paired_repeat_count") or 0) for row in rows)
    return V3AmortizationAuditRow(
        label=label,
        output_dir=str(output_dir),
        experiment_id=str(manifest.get("experiment_id") or label),
        paired_delta_count=len(rows),
        shared_setup_supported_count=counts.get("shared_setup_supported", 0),
        no_reuse_supported_count=counts.get("no_reuse_supported", 0),
        inconclusive_count=counts.get("inconclusive", 0),
        timing_noise_count=counts.get("timing_noise", 0),
        no_valid_pair_count=counts.get("no_valid_pairs", 0),
        accepted_pair_count=accepted_pairs,
        total_pair_count=total_pairs,
        shared_supported_rate=(counts.get("shared_setup_supported", 0) / len(rows) if rows else None),
        timing_noise_rate=(counts.get("timing_noise", 0) / len(rows) if rows else None),
    )


def _build_claim_rows(
    *,
    policy_rows: list[V3PolicyRunAuditRow],
    amortization_rows: list[V3AmortizationAuditRow],
    transfer: V3PolicyRunAuditRow | None,
    exact: V3PolicyRunAuditRow | None,
) -> list[V3ClaimAuditRow]:
    """Convert run audits into conservative paper-facing V3 claims."""
    artifacts = [row.output_dir for row in policy_rows + amortization_rows]
    claims: list[V3ClaimAuditRow] = []
    all_constrained_ok = bool(policy_rows) and all(
        row.constrained_row_count > 0 and row.constrained_accepted_budget_count == row.constrained_row_count
        for row in policy_rows
    )
    claims.append(
        V3ClaimAuditRow(
            claim_id="V3-CLAIM-01",
            claim_summary="The V3 workload policy remains execution-grounded and budget-checked: constrained-policy rows must pass true solver validation and explicit user budgets.",
            status="supported" if all_constrained_ok else "directional",
            evidence_artifacts=artifacts,
            empirical_signal=_budget_signal(policy_rows),
            limitation="This audit checks generated artifact fields; it does not replace rerunning the raw solver traces on another machine.",
            next_step="Add machine/environment metadata and retiming repeats before making final wall-clock performance claims.",
        )
    )
    claims.append(_transfer_claim(transfer, artifacts))
    claims.append(_exact_vs_transfer_claim(transfer, exact, artifacts))
    claims.append(_workload_policy_claim(transfer or (policy_rows[0] if policy_rows else None), artifacts))
    claims.append(_amortization_claim(amortization_rows, artifacts))
    return claims


def _transfer_claim(transfer: V3PolicyRunAuditRow | None, artifacts: list[str]) -> V3ClaimAuditRow:
    """Build the conservative cross-workload transfer claim."""
    if transfer is None:
        return V3ClaimAuditRow(
            claim_id="V3-CLAIM-02",
            claim_summary="Workflow-performance memory transfers across related workloads.",
            status="blocked",
            evidence_artifacts=artifacts,
            empirical_signal="No transfer policy run was supplied to the audit.",
            limitation="Cannot evaluate transfer without a non-exact memory run.",
            next_step="Run a cross-seed or cross-parameter policy baseline with workflow-performance memory.",
        )
    match_rate = transfer.constrained_oracle_match_rate or 0.0
    gap = transfer.mean_constrained_oracle_gap_sec
    beats_no_reuse = (transfer.constrained_vs_fixed_no_reuse_delta_sec or 0.0) > 0.0
    beats_shared = (transfer.constrained_vs_fixed_shared_delta_sec or 0.0) > 0.0
    if match_rate >= 0.70 and gap is not None and gap <= 0.005 and beats_no_reuse and beats_shared:
        status: AuditStatus = "supported"
    elif beats_no_reuse or beats_shared:
        status = "directional"
    else:
        status = "weak"
    return V3ClaimAuditRow(
        claim_id="V3-CLAIM-02",
        claim_summary="Verifier-backed workflow-performance memory can transfer across related repeated sparse workloads and reduce deployment cost versus fixed baselines.",
        status=status,
        evidence_artifacts=[transfer.output_dir],
        empirical_signal=(
            f"{transfer.label}: constrained/oracle match "
            f"{transfer.constrained_oracle_match_count}/{transfer.constrained_oracle_comparable_count}, "
            f"mean oracle gap {gap}, fixed-no-reuse minus constrained "
            f"{transfer.constrained_vs_fixed_no_reuse_delta_sec}, fixed-shared minus constrained "
            f"{transfer.constrained_vs_fixed_shared_delta_sec}."
        ),
        limitation="This supports the current generated workload family only; broader claims require more PDE/SuiteSparse families and larger matrices.",
        next_step="Scale the same protocol to larger n, more parameter values, more repeats, and real PDE/SuiteSparse-derived matrices.",
    )


def _exact_vs_transfer_claim(
    transfer: V3PolicyRunAuditRow | None,
    exact: V3PolicyRunAuditRow | None,
    artifacts: list[str],
) -> V3ClaimAuditRow:
    """Build the exact-only versus transfer-memory claim."""
    if transfer is None or exact is None:
        return V3ClaimAuditRow(
            claim_id="V3-CLAIM-03",
            claim_summary="Cross-workload memory should be compared against strict exact-only memory.",
            status="blocked",
            evidence_artifacts=artifacts,
            empirical_signal="Audit needs both transfer and exact-only policy runs.",
            limitation="Without exact-only control, memory transfer can be overclaimed.",
            next_step="Run the same benchmark with require-exact-memory-case and require-exact-memory-rhs-count.",
        )
    transfer_gap = transfer.mean_constrained_oracle_gap_sec
    exact_gap = exact.mean_constrained_oracle_gap_sec
    transfer_match = transfer.constrained_oracle_match_rate or 0.0
    exact_match = exact.constrained_oracle_match_rate or 0.0
    better = (
        transfer_gap is not None
        and exact_gap is not None
        and transfer_gap < exact_gap
        and transfer_match > exact_match
    )
    return V3ClaimAuditRow(
        claim_id="V3-CLAIM-03",
        claim_summary="Exact-only memory is not enough for unseen related workloads; cross-workload workflow-performance memory is a necessary V3 mechanism.",
        status="supported" if better else "weak",
        evidence_artifacts=[transfer.output_dir, exact.output_dir],
        empirical_signal=(
            f"Transfer match/gap = {transfer.constrained_oracle_match_count}/"
            f"{transfer.constrained_oracle_comparable_count}, {transfer_gap}; exact-only match/gap = "
            f"{exact.constrained_oracle_match_count}/{exact.constrained_oracle_comparable_count}, {exact_gap}."
        ),
        limitation="The current control is exact-case/RHS only; other retrieval granularities still need ablation.",
        next_step="Add bucket-level memory controls: same family only, same matrix size only, same parameter neighborhood only.",
    )


def _workload_policy_claim(row: V3PolicyRunAuditRow | None, artifacts: list[str]) -> V3ClaimAuditRow:
    """Build the claim that V3 is workload policy optimization, not one-shot solver selection."""
    if row is None:
        status: AuditStatus = "blocked"
        signal = "No policy run was supplied."
    else:
        has_cases = len(row.distinct_cases) >= 2
        has_rhs = len(row.distinct_rhs_counts) >= 2
        has_workflow_choice = len(row.distinct_selected_workflows) >= 2
        has_reuse_choice = len(row.distinct_selected_reuse_modes) >= 2
        status = "supported" if has_cases and has_rhs and has_workflow_choice and has_reuse_choice else "directional"
        signal = (
            f"{row.label}: cases={row.distinct_cases}, rhs={row.distinct_rhs_counts}, "
            f"selected workflows={row.distinct_selected_workflows}, reuse modes={row.distinct_selected_reuse_modes}."
        )
    return V3ClaimAuditRow(
        claim_id="V3-CLAIM-04",
        claim_summary="V3 upgrades AutoPreconditioner from one-shot solver selection to budget-aware workload policy optimization over workflow and setup-reuse decisions.",
        status=status,
        evidence_artifacts=artifacts,
        empirical_signal=signal,
        limitation="The current action space is still SciPy/PyAMG linear-solver workflows; nonlinear/eigenvalue extensions remain future work.",
        next_step="Add more budget protocols and larger workload families to stress workflow and reuse decisions.",
    )


def _amortization_claim(rows: list[V3AmortizationAuditRow], artifacts: list[str]) -> V3ClaimAuditRow:
    """Build the setup-amortization reliability claim."""
    supported = sum(row.shared_setup_supported_count for row in rows)
    noisy = sum(row.timing_noise_count for row in rows)
    paired = sum(row.paired_delta_count for row in rows)
    if paired == 0:
        status: AuditStatus = "blocked"
    elif supported > 0 and noisy / max(paired, 1) <= 0.5:
        status = "supported"
    elif supported > 0:
        status = "directional"
    else:
        status = "weak"
    return V3ClaimAuditRow(
        claim_id="V3-CLAIM-05",
        claim_summary="Multi-RHS experiments provide direct evidence for setup-cost amortization, but timing-noise labels control how strongly this can be claimed.",
        status=status,
        evidence_artifacts=[row.output_dir for row in rows] or artifacts,
        empirical_signal=f"Across audited amortization runs: {supported} shared-setup-supported groups, {noisy} timing-noise groups, {paired} paired-delta groups.",
        limitation="Small matrices and local CPU timing can still dominate wall-clock results.",
        next_step="Increase matrix size, use more repeats, and report confidence intervals before final performance claims.",
    )


def _budget_signal(rows: list[V3PolicyRunAuditRow]) -> str:
    """Return a concise budget feasibility signal for audited policy runs."""
    if not rows:
        return "No policy rows were supplied."
    parts = [
        f"{row.label}: constrained accepted+budget {row.constrained_accepted_budget_count}/{row.constrained_row_count}"
        for row in rows
    ]
    return "; ".join(parts) + "."


def _find_policy_row(
    rows: list[V3PolicyRunAuditRow],
    label: str | None,
    *,
    prefer_non_exact: bool,
) -> V3PolicyRunAuditRow | None:
    """Find a policy audit row by label, or infer a transfer/exact row from labels."""
    if not rows:
        return None
    if label:
        return next((row for row in rows if row.label == label), None)
    candidates = [row for row in rows if ("exact" in row.label.lower()) is (not prefer_non_exact)]
    if candidates:
        return candidates[0]
    return rows[0] if prefer_non_exact else None


def _optional_float(value: object) -> float | None:
    """Convert optional JSON numeric values to float."""
    if value is None:
        return None
    return float(value)


def _write_json(path: Path, payload: object) -> None:
    """Write a redacted JSON artifact."""
    path.write_text(json.dumps(redact_value(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    """Write rows to CSV with stable field order."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_cell(row.get(key)) for key in fieldnames})


def _csv_cell(value: object) -> str:
    """Serialize nested cells without losing structure."""
    if value is None:
        return ""
    if isinstance(value, (list, dict)):
        return json.dumps(value, sort_keys=True)
    return str(value)


def _markdown_claims(
    audit_id: str,
    claim_rows: list[V3ClaimAuditRow],
    policy_rows: list[V3PolicyRunAuditRow],
    amortization_rows: list[V3AmortizationAuditRow],
) -> str:
    """Render a teacher/reviewer-facing markdown audit."""
    lines = [
        f"# V3 Evidence Audit: `{audit_id}`",
        "",
        "This audit is intentionally conservative. It maps V3 paper-facing claims to generated artifacts and downgrades claims when evidence is noisy, small-scale, or missing.",
        "",
        "## Claim Matrix",
        "",
        "| claim | status | summary | empirical signal | limitation | next step |",
        "|---|---|---|---|---|---|",
    ]
    for row in claim_rows:
        lines.append(
            f"| `{row.claim_id}` | `{row.status}` | {_md(row.claim_summary)} | "
            f"{_md(row.empirical_signal)} | {_md(row.limitation)} | {_md(row.next_step)} |"
        )
    lines.extend(["", "## Policy Run Audit", "", "| label | match | gap | constrained mean | fixed no-reuse mean | fixed shared mean | oracle mean |", "|---|---:|---:|---:|---:|---:|---:|"])
    for row in policy_rows:
        lines.append(
            f"| `{row.label}` | {row.constrained_oracle_match_count}/{row.constrained_oracle_comparable_count} | "
            f"{_fmt(row.mean_constrained_oracle_gap_sec)} | {_fmt(row.constrained_mean_deployment_sec)} | "
            f"{_fmt(row.fixed_no_reuse_mean_deployment_sec)} | {_fmt(row.fixed_shared_mean_deployment_sec)} | "
            f"{_fmt(row.oracle_mean_deployment_sec)} |"
        )
    lines.extend(["", "## Amortization Audit", "", "| label | paired groups | shared supported | timing noise | no-reuse supported |", "|---|---:|---:|---:|---:|"])
    for row in amortization_rows:
        lines.append(
            f"| `{row.label}` | {row.paired_delta_count} | {row.shared_setup_supported_count} | "
            f"{row.timing_noise_count} | {row.no_reuse_supported_count} |"
        )
    lines.append("")
    return "\n".join(lines)


def _md(value: str) -> str:
    """Escape markdown table cells."""
    return value.replace("|", "\\|").replace("\n", " ")


def _fmt(value: float | None) -> str:
    """Format optional floats for markdown tables."""
    return "" if value is None else f"{value:.6g}"
