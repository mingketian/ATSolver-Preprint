"""Public/private artifact writer for formal experiment campaigns."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile

from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.projector import assert_identity_free
from agentic_solver.formal_protocol.schemas import FormalCampaignResult


def write_formal_campaign(campaign: FormalCampaignResult, output_dir: Path) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    private_dir = output_dir / "private"
    public_dir = output_dir / "public"
    private_dir.mkdir(exist_ok=True)
    public_dir.mkdir(exist_ok=True)

    private_campaign = private_dir / "campaign.json"
    _atomic_write_text(private_campaign, campaign.model_dump_json(indent=2))
    lifecycle_path = private_dir / "lifecycle_events.jsonl"
    lifecycle_buffer = io.StringIO()
    for arm_id, isolated_rows in campaign.arm_results.items():
        for isolated in isolated_rows:
            if isolated.result is None:
                continue
            for event in isolated.result.lifecycle_events:
                lifecycle_buffer.write(
                    json.dumps(
                        {"arm_id": arm_id, **event.model_dump(mode="json")},
                        sort_keys=True,
                    )
                    + "\n"
                )
    _atomic_write_text(lifecycle_path, lifecycle_buffer.getvalue())

    public_payload = _public_campaign_payload(campaign)
    assert_identity_free(public_payload)
    public_campaign = public_dir / "campaign_summary.json"
    _atomic_write_text(public_campaign, json.dumps(public_payload, indent=2, sort_keys=True))
    summary_csv = public_dir / "arm_summary.csv"
    public_summaries = public_payload["summaries"]
    summary_buffer = io.StringIO(newline="")
    if public_summaries:
        writer = csv.DictWriter(summary_buffer, fieldnames=list(public_summaries[0]))
        writer.writeheader()
        writer.writerows(public_summaries)
    _atomic_write_text(summary_csv, summary_buffer.getvalue())
    integrity = public_dir / "integrity_audit.json"
    _atomic_write_text(
        integrity,
        json.dumps(
            {
                "campaign_sha256": canonical_sha256(campaign),
                "integrity_violation_count": len(campaign.integrity_violations),
                "public_projection_identity_free": True,
            },
            indent=2,
            sort_keys=True,
        ),
    )
    artifacts = {
        "private_campaign_json": str(private_campaign),
        "private_lifecycle_jsonl": str(lifecycle_path),
        "public_campaign_json": str(public_campaign),
        "public_arm_summary_csv": str(summary_csv),
        "public_integrity_json": str(integrity),
    }
    if campaign.retrieval_audit:
        retrieval_audit = private_dir / "retrieval_audit.json"
        _atomic_write_text(
            retrieval_audit,
            json.dumps(campaign.retrieval_audit, indent=2, sort_keys=True) + "\n",
        )
        artifacts["private_retrieval_audit_json"] = str(retrieval_audit)
    for key, path in (
        ("private_provider_calls_jsonl", private_dir / "provider_calls.append.jsonl"),
        ("private_runtime_events_jsonl", private_dir / "runtime_events.append.jsonl"),
    ):
        if path.is_file():
            artifacts[key] = str(path)
    completion = private_dir / "campaign_completion.json"
    completion_payload = {
        "status": "complete",
        "campaign_id": campaign.campaign_id,
        "campaign_sha256": canonical_sha256(campaign),
        "protocol_sha256": campaign.protocol_sha256,
        "evidence_tier": campaign.evidence_tier,
        "artifact_sha256s": {
            key: _file_sha256(Path(path)) for key, path in sorted(artifacts.items())
        },
    }
    _atomic_write_text(completion, json.dumps(completion_payload, indent=2, sort_keys=True) + "\n")
    artifacts["private_completion_json"] = str(completion)
    return artifacts


def load_completed_campaign(
    output_dir: Path, *, expected_campaign_id: str, expected_protocol_sha256: str
) -> tuple[FormalCampaignResult, dict[str, str]]:
    completion = output_dir / "private" / "campaign_completion.json"
    campaign_path = output_dir / "private" / "campaign.json"
    if not completion.is_file() or not campaign_path.is_file():
        raise ValueError("campaign completion marker is missing")
    marker = json.loads(completion.read_text(encoding="utf-8"))
    raw_campaign = json.loads(campaign_path.read_text(encoding="utf-8"))
    # Verify exactly the semantic payload that was sealed. Re-serializing an
    # older artifact through a newer Pydantic schema may add new defaulted
    # fields and must not make an otherwise intact artifact appear corrupted.
    if marker.get("campaign_sha256") != canonical_sha256(raw_campaign):
        raise ValueError("completed campaign hash mismatch")
    campaign = FormalCampaignResult.model_validate(raw_campaign)
    if marker.get("status") != "complete":
        raise ValueError("campaign completion status is not complete")
    if campaign.campaign_id != expected_campaign_id or marker.get("campaign_id") != expected_campaign_id:
        raise ValueError("completed campaign identity mismatch")
    if campaign.protocol_sha256 != expected_protocol_sha256 or marker.get("protocol_sha256") != expected_protocol_sha256:
        raise ValueError("completed campaign protocol mismatch")
    artifacts = {
        "private_campaign_json": str(campaign_path),
        "private_lifecycle_jsonl": str(output_dir / "private" / "lifecycle_events.jsonl"),
        "public_campaign_json": str(output_dir / "public" / "campaign_summary.json"),
        "public_arm_summary_csv": str(output_dir / "public" / "arm_summary.csv"),
        "public_integrity_json": str(output_dir / "public" / "integrity_audit.json"),
    }
    if "private_retrieval_audit_json" in (marker.get("artifact_sha256s") or {}):
        artifacts["private_retrieval_audit_json"] = str(
            output_dir / "private" / "retrieval_audit.json"
        )
    for key, path in (
        ("private_provider_calls_jsonl", output_dir / "private" / "provider_calls.append.jsonl"),
        ("private_runtime_events_jsonl", output_dir / "private" / "runtime_events.append.jsonl"),
    ):
        if key in (marker.get("artifact_sha256s") or {}):
            artifacts[key] = str(path)
    expected_hashes = marker.get("artifact_sha256s") or {}
    for key, path in artifacts.items():
        artifact = Path(path)
        if not artifact.is_file() or expected_hashes.get(key) != _file_sha256(artifact):
            raise ValueError(f"completed campaign artifact mismatch:{key}")
    artifacts["private_completion_json"] = str(completion)
    return campaign, artifacts


def load_completed_campaign_path(
    campaign_path: Path,
) -> tuple[FormalCampaignResult, dict[str, str]]:
    """Load one campaign.json only through its hash-verified completion marker."""
    output_dir = campaign_path.parent.parent
    completion = output_dir / "private" / "campaign_completion.json"
    if not completion.is_file():
        raise ValueError(f"campaign completion marker is missing: {output_dir}")
    marker = json.loads(completion.read_text(encoding="utf-8"))
    return load_completed_campaign(
        output_dir,
        expected_campaign_id=str(marker.get("campaign_id") or ""),
        expected_protocol_sha256=str(marker.get("protocol_sha256") or ""),
    )


def atomic_write_json(path: Path, payload: object) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _public_campaign_payload(campaign: FormalCampaignResult) -> dict:
    summaries = []
    for summary in campaign.summaries:
        row = summary.model_dump(mode="json")
        row.pop("workload_id", None)
        row["anonymous_workload"] = "workload_0000"
        summaries.append(row)
    runs = []
    for arm_id, isolated_rows in campaign.arm_results.items():
        for isolated in isolated_rows:
            result = isolated.result
            runs.append(
                {
                    "arm_id": arm_id,
                    "anonymous_workload": "workload_0000",
                    "satisfied": bool(result and result.satisfied),
                    "terminal_outcome": result.run.terminal_outcome if result else "worker_failed",
                    "worker_failed": result is None,
                    "proposal_count": len(result.run.proposals) if result else 0,
                    "trusted_execution_count": len(result.run.executions) if result else 0,
                    "worker_audit": {
                        "wall_time_sec": isolated.worker_audit.wall_time_sec,
                        "peak_rss_bytes": isolated.worker_audit.peak_rss_bytes,
                        "retained_rss_bytes": isolated.worker_audit.retained_rss_bytes,
                        "timed_out": isolated.worker_audit.timed_out,
                    },
                    "policy_decisions": (
                        [item.model_dump(mode="json") for item in result.policy_decisions]
                        if result
                        else []
                    ),
                    "reflection_summary": (
                        result.reflection_summary.model_dump(mode="json")
                        if result and result.reflection_summary is not None
                        else None
                    ),
                    "terminal_feedback": result.terminal_feedback if result else {},
                }
            )
    return {
        "campaign_id": f"campaign_{canonical_sha256({'private_campaign_id': campaign.campaign_id})[:16]}",
        "protocol_sha256": campaign.protocol_sha256,
        "evidence_tier": campaign.evidence_tier,
        "eligibility_status": campaign.eligibility_status,
        "eligibility_reason": campaign.eligibility_reason,
        "summaries": summaries,
        "runs": runs,
        "integrity_violation_count": len(campaign.integrity_violations),
        "retrieval_audit": _public_retrieval_audit(campaign.retrieval_audit),
    }


def _public_retrieval_audit(audit: dict) -> dict:
    if not audit:
        return {}
    output = {
        "schema_version": audit.get("schema_version"),
        "retrieval_limit": audit.get("retrieval_limit"),
        "online_updates_allowed": audit.get("online_updates_allowed"),
        "context_balance": dict(audit.get("context_balance") or {}),
    }
    for condition in ("compatible",):
        source = dict(audit.get(condition) or {})
        output[condition] = {
            key: source.get(key)
            for key in (
                "condition",
                "compatibility_policy_version",
                "ranking_policy_version",
                "requested_limit",
                "corpus_card_count",
                "eligible_card_count",
                "excluded_card_count",
                "excluded_reason_counts",
                "selected_match_scores",
            )
        }
    return output
