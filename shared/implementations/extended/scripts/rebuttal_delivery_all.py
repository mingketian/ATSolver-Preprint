"""Task 1-7 delivery: explicit independent studies, no hidden paid runs.

Tasks 4/5 are offline analysis. Task 6 audits the delivered study assets.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import importlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import uuid

if __package__:
    from . import rebuttal_delivery as legacy
else:
    import rebuttal_delivery as legacy

ROOT = legacy.ROOT
RESULTS = Path("/results/rebuttal_task1_to9")
M_PRESET_ARMS = ("restricted_atsolver", "model_based", "smac", "random")
STUDIES = {
    "task01": ("agentic_solver.cli.run_rebuttal_six_slot", []),
    "m_presets": ("agentic_solver.cli.run_rebuttal_matched", [
        "--study", "m-presets", "--control-bundle", "configs/rebuttal/rq3_m_control_bundle.json",
        "--arms", *M_PRESET_ARMS]),
    "s_parameters": ("agentic_solver.cli.run_rebuttal_matched", ["--study", "s-parameters"]),
    "m_defaults": ("agentic_solver.cli.run_rebuttal_matched", ["--study", "m-defaults"]),
    "generalization": ("agentic_solver.cli.run_rebuttal_generalization", ["--study", "configuration"]),
    "retrieval": ("agentic_solver.cli.run_rebuttal_generalization", ["--study", "retrieval"]),
}
# Optional legacy studies remain callable, but are never paid for implicitly.
DEFAULT_STUDIES = ("task01", "m_presets", "s_parameters", "generalization", "retrieval")
AUDIT_CHECKS = (
    ("reproducibility", "scripts/check_rebuttal_reproducibility.py",
     ["--check-inputs", "--require-current-assets"], "--report"),
    ("task7_inputs", "scripts/prepare_rebuttal_generalization_data.py", ["check"], "--output"),
)


def campaign_root(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name):
        raise ValueError("Use a short alphanumeric campaign name with _ or -")
    return RESULTS / name


def invoke(study, *args, plan=None):
    command = [sys.executable, "-m", STUDIES[study][0], *args]
    if plan is not None:
        command = ["bash", "lima/guest_rebuttal_scope.sh", plan, *command]
    legacy.run(*command)


def plan_file(base, study, frozen=True):
    return base / "plans" / f"{study}_{'frozen' if frozen else 'draft'}.json"


def check(study, path, require_frozen=False):
    plan = legacy.read(path)
    if study == "m_presets" and plan.get("arms") != list(M_PRESET_ARMS):
        raise ValueError("Teacher M plan must include Task2A and Task3A together: "
                         "restricted_atsolver, model_based, smac, random; prepare a new plan")
    frozen = require_frozen or plan.get("state") == "frozen"
    importlib.import_module(STUDIES[study][0]).validate_plan(plan, frozen=frozen)
    with tempfile.TemporaryDirectory(prefix="atsolver-all-preflight-") as temporary:
        report = Path(temporary) / "check.json"
        invoke(study, "check", "--plan", path, "--inputs", "--native", "--output", report, plan=path)
        current = legacy.read(report)
    if current.get("input_check", {}).get("ready") is not True or not current.get("native_binding"):
        raise ValueError(f"{study}: incomplete data/native preflight")
    if frozen and (current["native_binding"] != plan.get("native_binding")
                   or current["input_check"]["inputs"] != plan.get("input_audits")):
        raise ValueError(f"{study}: frozen data/native binding changed")


def smoke_evidence(base, study):
    plan = plan_file(base, study)
    output = base / "smoke" / study
    invoke(study, "summarize", "--output", output)
    report = legacy.read(output / "summary.json")
    if report.get("protocol_sha256") != legacy.read(plan)["protocol_sha256"] or report.get("run_kind") != "smoke":
        raise ValueError("Smoke has wrong protocol/kind")
    complete = report.get("search_complete") if study == "task01" else (
        report.get("completed_tasks") == report.get("expected_tasks") and report.get("expected_tasks", 0) > 0)
    replay = report.get("replay_status_by_arm") if study == "task01" else report.get("replay_status")
    if not complete or not replay:
        raise ValueError("Smoke search/replay incomplete")
    if any(count and status not in {"stable", "search_rejected"}
           for counts in replay.values() for status, count in counts.items()):
        raise ValueError("Smoke replay is incomplete or unstable; inspect before formal")
    if study == "m_defaults":
        if any(group["arms"]["exhaustive_defaults"]["incomplete_or_unknown_enumerations"]
               for group in report["by_rhs_count"].values()):
            raise ValueError("Smoke exhaustive reference did not cover its declared domain")
    if study == "retrieval" and report.get("reference_complete") is not True:
        raise ValueError("Retrieval smoke needs its fixed-recipe reference before approval")
    return {"plan_sha256": legacy.digest(plan), "summary_sha256": legacy.digest(output / "summary.json")}


def run_stage(base, study, kind, search):
    plan, output = plan_file(base, study), base / kind / study
    if search:
        invoke(study, "run", "--plan", plan, "--output", output, "--kind", kind,
               "--allow-live-api", plan=plan)
    invoke(study, "replay", "--plan", plan, "--output", output, "--kind", kind, plan=plan)
    if study == "retrieval":
        invoke(study, "reference", "--plan", plan, "--output", output, "--kind", kind, plan=plan)
    invoke(study, "summarize", "--output", output)


def _replace_audit_link(path, target):
    temporary = path.with_name(f".{path.name}-{uuid.uuid4().hex}")
    try:
        temporary.symlink_to(target)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def audit_current(base):
    """Always inspect current assets; keep immutable report generations.

    A single atomic latest pointer binds the public paths to one generation.
    Publishing the running generation first prevents an interrupted/failed
    recheck from leaving an earlier successful report presented as current.
    The advisory lock is released by the OS even after a killed process.
    """
    from agentic_solver.formal_protocol.reporting import atomic_write_json

    destination = base / "audit"
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / ".audit.lock").open("a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("An audit is already running for this campaign") from None
        history = destination / "history"
        history.mkdir(exist_ok=True)
        names = [f"{name}.json" for name, *_ in AUDIT_CHECKS] + ["status.json"]
        for name in names:
            alias = destination / name
            if alias.is_symlink() and os.readlink(alias) != f"latest/{name}":
                raise ValueError(f"Unexpected audit link preserved: {alias}")
            if alias.exists() and not alias.is_file():
                raise ValueError(f"Unexpected audit directory preserved: {alias}")
        latest = destination / "latest"
        if latest.exists() and not latest.is_symlink():
            raise ValueError("Unexpected audit latest path preserved")
        # Preserve reports produced by the older cache-based implementation.
        old_reports = [destination / name for name in names
                       if (destination / name).is_file() and not (destination / name).is_symlink()]
        if old_reports:
            archive = Path(tempfile.mkdtemp(prefix="legacy-", dir=history))
            for report in old_reports:
                report.rename(archive / report.name)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ-")
        generation = Path(tempfile.mkdtemp(prefix=stamp, dir=history))
        status = {"schema_version": "rebuttal-current-audit-v1", "state": "running",
                  "generation": str(generation.relative_to(destination)),
                  "started_at_utc": datetime.now(timezone.utc).isoformat(), "checks": {}}
        atomic_write_json(generation / "status.json", status)
        for name in names:
            if not (destination / name).is_symlink():
                _replace_audit_link(destination / name, f"latest/{name}")
        _replace_audit_link(latest, generation.relative_to(destination))
        try:
            for name, command, flags, output_flag in AUDIT_CHECKS:
                report = generation / f"{name}.json"
                argv = [sys.executable, command, *flags, output_flag, report]
                entry = {"command": [str(arg) for arg in argv], "state": "running"}
                status["checks"][name] = entry
                atomic_write_json(generation / "status.json", status)
                try:
                    legacy.run(*argv)
                    legacy.read(report)  # A zero exit without a valid report is not completion.
                    entry.update(state="completed", exit_code=0)
                except Exception as exc:
                    entry.update(state="failed", error_type=type(exc).__name__,
                                 exit_code=exc.returncode if isinstance(exc, subprocess.CalledProcessError) else None)
                if report.is_file():
                    entry.update(report=report.name, sha256=legacy.digest(report))
                atomic_write_json(generation / "status.json", status)
            status["state"] = "completed" if all(e["state"] == "completed"
                                                  for e in status["checks"].values()) else "failed"
        except BaseException:
            status["state"] = "interrupted"
            raise
        finally:
            status["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
            atomic_write_json(generation / "status.json", status)
        return 0 if status["state"] == "completed" else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "check", "freeze", "smoke", "approve-smoke", "formal", "replay", "summarize"):
        p = sub.add_parser(name)
        p.add_argument("campaign")
        p.add_argument("--studies", nargs="+", choices=list(STUDIES), default=list(DEFAULT_STUDIES))
        if name == "prepare":
            p.add_argument("provider_json")
        if name in {"smoke", "formal"}:
            p.add_argument("--allow-live-api", action="store_true", required=True)
        if name == "approve-smoke":
            p.add_argument("--reviewed", action="store_true", required=True)
        if name in {"replay", "summarize"}:
            p.add_argument("kind", choices=("smoke", "formal"))
    for name in ("cost", "historical-cost"):
        sub.add_parser(name).add_argument("campaign")
    sub.add_parser("audit").add_argument("campaign")
    sub.add_parser("data")
    args = parser.parse_args(argv)
    if args.command == "data":
        legacy.run(sys.executable, "scripts/prepare_rebuttal_generalization_data.py", "download",
                   "--output", RESULTS / "task7_data_check.json")
        return 0
    base = campaign_root(args.campaign)
    if args.command == "audit":
        return audit_current(base)
    if args.command in {"cost", "historical-cost"}:
        base.mkdir(parents=True, exist_ok=True)
        print("New-run cost scope: task01, selected M controls, s_parameters and completed Task7 studies. "
              "Historical missing costs remain unknown, not zero.")
        (legacy.cost if args.command == "cost" else legacy.historical_cost)(base)
        return 0
    studies = args.studies
    if len(studies) != len(set(studies)):
        raise ValueError("Do not repeat study names")
    if args.command == "prepare":
        config = legacy.provider_file(args.provider_json)
        for study in studies:
            invoke(study, "prepare", *STUDIES[study][1], "--provider-config", config,
                   "--output", plan_file(base, study, False))
    elif args.command in {"check", "freeze"}:
        for study in studies:
            frozen, draft = plan_file(base, study), plan_file(base, study, False)
            check(study, frozen if frozen.exists() else draft, frozen.exists())
            if args.command == "freeze" and not frozen.exists():
                invoke(study, "freeze", "--plan", draft, "--output", frozen, plan=draft)
    elif args.command == "approve-smoke":
        from agentic_solver.formal_protocol.reporting import atomic_write_json
        for study in studies:
            evidence = smoke_evidence(base, study)
            atomic_write_json(base / f"{study}_smoke_reviewed.json",
                              {"human_reviewed": True, "evidence": evidence})
    elif args.command in {"smoke", "formal"}:
        providers = [legacy.read(plan_file(base, study))["provider"] for study in studies]
        if not providers or any(p != providers[0] for p in providers):
            raise ValueError("Selected studies must use the same frozen provider")
        # Every selected study is checked before the first paid call.
        for study in studies:
            check(study, plan_file(base, study), True)
            if args.command == "formal":
                if legacy.read(base / f"{study}_smoke_reviewed.json") != {
                    "human_reviewed": True, "evidence": smoke_evidence(base, study)}:
                    raise ValueError("Matching smoke review required")
        legacy.prompt_key(providers[0])
        for study in studies:
            run_stage(base, study, args.command, True)
    elif args.command == "replay":
        for study in studies:
            run_stage(base, study, args.kind, False)
    else:
        for study in studies:
            invoke(study, "summarize", "--output", base / args.kind / study)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
