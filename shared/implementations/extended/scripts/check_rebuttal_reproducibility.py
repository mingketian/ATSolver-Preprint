#!/usr/bin/env python3
"""Read-only Task 6 audit: delivered assets are not historical reproducibility.

No downloads, numerical solves, fitting, providers or paper edits. Historical
imports reuse the existing validated importers; this script does not reconstruct
new performance numbers or certify absent original controller traces.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

REQUIRED_FILES = (
    "pyproject.toml", "uv.lock",
    "scripts/rebuttal_delivery.py", "scripts/prepare_rebuttal_data.py",
    "scripts/analyze_rebuttal_evidence.py", "scripts/export_rebuttal_evidence.py",
    "scripts/check_rebuttal_native.py",
    "scripts/rebuttal_delivery_all.py", "scripts/prepare_rebuttal_generalization_data.py",
    "lima/rebuttal_task1_to9.sh", "lima/guest_rebuttal_task1_to9.sh",
    "lima/rebuttal_task1_to5.sh", "lima/guest_rebuttal_task1_to5.sh", "lima/guest_rebuttal_scope.sh",
    "src/agentic_solver/cli/prepare_rebuttal_campaigns.py",
    "src/agentic_solver/cli/run_rebuttal_six_slot.py",
    "src/agentic_solver/cli/run_rebuttal_matched.py",
    "src/agentic_solver/cli/run_rebuttal_generalization.py",
    "src/agentic_solver/cli/analyze_rebuttal_costs.py",
    "src/agentic_solver/cli/analyze_rebuttal_development.py",
    "src/agentic_solver/formal_protocol/rebuttal_feedback.py",
    "src/agentic_solver/formal_protocol/rebuttal_smac.py",
    "src/agentic_solver/formal_protocol/rebuttal_generalization.py",
    "src/agentic_solver/formal_protocol/rebuttal_generalization_retrieval.py",
    "src/agentic_solver/formal_protocol/rebuttal_experience_costs.py",
    "configs/rebuttal/task7_targets.json",
    "configs/rebuttal/task7_e5/corpus.json", "configs/rebuttal/task7_e5/donor_catalog.csv",
    "configs/rebuttal/task7_e5/ranking_spec.json",
    "src/agentic_solver/formal_protocol/rebuttal_cost_analysis.py",
    "src/agentic_solver/formal_protocol/rebuttal_development_costs.py",
    "configs/rebuttal/rq3_m_control_bundle.json", "configs/rebuttal/development_evidence.json",
    "configs/knowledge/student-v1.json",
    "study/four_contributions_v3/plans/mechanism_rq1_matched_feedback.candidate.json",
    "study/four_contributions_v3/population/suitesparse-manifest.csv",
    "data/rebuttal_evidence/mfem-4.8.tar.gz", "data/rebuttal_evidence/mfem-4.8.tar.gz.sha256",
    "docs/REBUTTAL_TASK1_TO9_CN.md",
)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def inspect_package(root: Path) -> dict:
    records = []
    for name in REQUIRED_FILES:
        path = root / name
        row = {"path": name, "present": path.is_file(), "valid": False}
        if row["present"]:
            row.update(sha256=digest(path), bytes=path.stat().st_size)
            try:
                if path.suffix == ".py":
                    ast.parse(path.read_text(encoding="utf-8"), filename=name)
                elif path.suffix == ".sh":
                    check = subprocess.run(["bash", "-n", str(path)], capture_output=True,
                                           text=True, check=False, timeout=10)
                    if check.returncode:
                        raise ValueError(check.stderr.strip())
                elif path.suffix == ".json":
                    json.loads(path.read_text(encoding="utf-8"))
                row["valid"] = True
            except (OSError, SyntaxError, ValueError, subprocess.TimeoutExpired) as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
        records.append(row)
    return {"verified": all(row["valid"] for row in records), "files": records,
            "scope": "Presence, hashes and syntax only; not runtime correctness or historical identity"}


def inspect_lock(root: Path) -> dict:
    lock = tomllib.loads((root / "uv.lock").read_text(encoding="utf-8"))
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    expected = {"smac": "2.4.0", "configspace": "1.2.2", "scikit-learn": "1.6.1"}
    versions = {name: sorted({p["version"] for p in lock["package"] if p["name"] == name})
                for name in expected}
    if any(versions[name] != [version] for name, version in expected.items()):
        raise ValueError("SMAC/ConfigSpace/scikit-learn lock differs from the audited delivery")
    if lock["requires-python"] != project["project"]["requires-python"]:
        raise ValueError("Project and lock Python requirements differ")
    return {"verified": True, "lock_sha256": digest(root / "uv.lock"),
            "python_requirement": lock["requires-python"], "optimizer_versions": versions,
            "scope": "Parsed lock and declared versions; installed environment not checked"}


def inspect_input_manifest(root: Path) -> dict:
    import prepare_rebuttal_data as data

    base = root / "study/four_contributions_v3/plans/mechanism_rq1_matched_feedback.candidate.json"
    listing = root / "study/four_contributions_v3/population/suitesparse-manifest.csv"
    specs = data.population(base, listing)
    hashes = []
    for spec in specs:
        params = spec["params"]
        hashes.extend([params["file_sha256"]] if spec["generator"] == "matrix_market"
                      else params["expected_file_sha256s"].values())
    if any(len(h) != 64 or any(c not in "0123456789abcdef" for c in h) for h in hashes):
        raise ValueError("Primary population contains an invalid input SHA-256")
    archive = root / "data/rebuttal_evidence/mfem-4.8.tar.gz"
    checksum = archive.with_name(archive.name + ".sha256").read_text(encoding="ascii").split()
    if not checksum or digest(archive) != checksum[0]:
        raise ValueError("Bundled exact-byte MFEM archive checksum differs")
    return {"verified": True, "matrix_count": len(specs),
            "suitesparse_count": sum(s["generator"] == "matrix_market" for s in specs),
            "mfem_count": sum(s["generator"] == "mfem_assembly" for s in specs),
            "bound_source_file_count": len(hashes), "base_plan_sha256": digest(base),
            "download_manifest_sha256": digest(listing), "mfem_archive_sha256": checksum[0],
            "scope": "Frozen identities and shipped archive; use --check-inputs for materialized matrix bytes"}


def inspect_historical_extracts(root: Path) -> dict:
    from analyze_rebuttal_evidence import verify_bundle
    from agentic_solver.formal_protocol.rebuttal_cost_analysis import (
        audit_e5_donor, import_historical_archive, import_original_rmw,
    )
    from agentic_solver.formal_protocol.rebuttal_development_costs import audit_development_evidence

    bundle = root / "configs/rebuttal/evidence"
    manifest = verify_bundle(bundle)
    imported = []
    for study, arms, conditions in (
        ("e1", ("agent", "best_of_6"), ("G_knowledge", "G_knowledge")),
        ("e5", ("agent", "agent"), ("G_knowledge_compatible_probe", "G_knowledge")),
    ):
        import_historical_archive(
            *[bundle / f"{study}_{kind}.jsonl" for kind in ("runs", "replays", "settings")],
            experiment=study.upper(), arm_a=arms[0], arm_b=arms[1],
            condition_a=conditions[0], condition_b=conditions[1])
        imported.append(study)
    for control in ("direct_best_of_n", "expert_guided_best_of_n"):
        import_original_rmw([bundle / "rmw_atsolver.csv", bundle / f"rmw_{control}.csv"],
                            arm_a="structured_free_parent", arm_b="independent_best_of_n")
        imported.append(f"rmw_{control}")
    audit_e5_donor(bundle / "e5_donor_probes.csv", bundle / "e5_donor_replays.csv")
    development = root / "configs/rebuttal/development_evidence.json"
    controls = root / "configs/rebuttal/rq3_m_control_bundle.json"
    audit_development_evidence(json.loads(development.read_text(encoding="utf-8")), controls)
    return {"verified": True, "verified_extract_count": len(manifest["files"]),
            "manifest_sha256": digest(bundle / "manifest.json"),
            "files": [{k: row[k] for k in ("file", "sha256", "rows", "bytes")} for row in manifest["files"]],
            "validated_imports": imported + ["e5_donor", "development_control_bundle"],
            "development_export_sha256": digest(development),
            "control_bundle_sha256": digest(controls),
            "recipient_scope": manifest["recipient_scope"],
            "unknowns_preserved": manifest["unknowns_preserved"],
            "not_new_results": True,
            "scope": "Portable analytical extracts only; no absent originals or generating code certified"}


def checked(callable_, *args) -> dict:
    try:
        return callable_(*args)
    except (OSError, ValueError, KeyError, TypeError, ImportError) as exc:
        return {"verified": False, "error": f"{type(exc).__name__}: {exc}"}


def audit(root: Path = ROOT, *, check_inputs: bool = False) -> dict:
    package = checked(inspect_package, root)
    lock = checked(inspect_lock, root)
    inputs = checked(inspect_input_manifest, root)
    historical = checked(inspect_historical_extracts, root)
    matrix_bytes = {"verified": None, "status": "not_checked"}
    if check_inputs:
        import prepare_rebuttal_data as data
        # No acquisition flags or archive are passed: this is read-only.
        matrix_bytes = checked(lambda: data.prepare_data(root=root, fetch=False, assemble_mfem=False))
        matrix_bytes["verified"] = matrix_bytes.get("ready") is True
        matrix_bytes["status"] = "exact_bytes_verified" if matrix_bytes["verified"] else "missing_or_changed_inputs"
    return {
        "schema_version": "atsolver-rebuttal-reproducibility-audit-v1",
        "api_calls": 0, "numerical_experiments_run": 0,
        "current_delivery_artifacts_verified": all(s.get("verified") is True for s in (package, lock, inputs, historical)),
        "current_package": package, "dependency_lock": lock,
        "primary_input_manifest": inputs, "materialized_primary_input_bytes": matrix_bytes,
        "portable_historical_analysis_extracts": historical,
        "historical_reproduction": {
            "established": False,
            "status": "per_study_source_and_full_replay_not_verified",
            "required": [
                "Bind each submitted table/figure to its exact original code commit, configuration, model and generating command.",
                "Supply or audit complete original controller prompts/responses, search ledgers, selected configurations and native environment as appropriate.",
                "Resolve original-data/replay availability and any submitted-versus-located numerical-version discrepancies.",
            ],
            "current_runner_is_not_a_replacement_for_original_generating_code": True,
        },
        "anonymous_reviewer_release": {
            "verified": False, "status": "anonymous_link_permissions_and_identity_leakage_not_checked",
            "note": "A personal GitHub repository is not an anonymous reviewer artifact.",
        },
        "teacher_execution_readiness": {
            "verified": False, "status": "machine_specific_native_input_freeze_and_api_smoke_still_required",
            "note": "This Task 6 audit does not run or substitute for the campaign preflight/smoke.",
        },
        "prior_ci_reference": {
            "url": None,
            "commit_prefix": None,
            "scope": "Previously reported earlier delivery validation; not verification of this working tree or this new audit code",
        },
        "full_historical_reproducibility_verified": False,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-inputs", action="store_true", help="Read and hash materialized 35-matrix source files; never fetch")
    parser.add_argument("--report", type=Path, help="Optional new JSON report; existing files preserved")
    parser.add_argument("--require-current-assets", action="store_true")
    parser.add_argument("--require-historical-reproduction", action="store_true")
    args = parser.parse_args(argv)
    if args.report and args.report.exists():
        parser.error("Report exists; choose a new report path")
    report = audit(check_inputs=args.check_inputs)
    text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("x", encoding="utf-8") as stream:
            stream.write(text)
    print(text, end="")
    if args.require_historical_reproduction:
        return 2
    if args.require_current_assets and not report["current_delivery_artifacts_verified"]:
        return 2
    if args.check_inputs and not report["materialized_primary_input_bytes"]["verified"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
