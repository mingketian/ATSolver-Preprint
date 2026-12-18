"""Fail-closed phase orchestration for the dedicated Mac/Lima delivery.

Credentials are prompted only inside the Linux guest, held in process memory,
and inherited by the audited runner; never written or included in argv.
"""
from __future__ import annotations

import argparse
import getpass
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import warnings

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path("/results/rebuttal_task1_to5")
CAMPAIGNS = ("task01", "m_presets", "s_parameters")
MODULES = {
    "task01": "agentic_solver.cli.run_rebuttal_six_slot",
    "m_presets": "agentic_solver.cli.run_rebuttal_matched",
    "s_parameters": "agentic_solver.cli.run_rebuttal_matched",
}


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(*args: object) -> None:
    subprocess.run([str(arg) for arg in args], cwd=ROOT, check=True)


def campaign_root(name: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name):
        raise ValueError("Campaign must be a short name using letters, digits, _ or -")
    return RESULTS / name


def plan_path(base: Path, campaign: str, *, frozen: bool = True) -> Path:
    return base / "plans" / f"{campaign}_{'frozen' if frozen else 'draft'}.json"


def cli(campaign: str, *args: object, scope: Path | None = None) -> None:
    command = [sys.executable, "-m", MODULES[campaign], *args]
    if scope is not None:
        command = ["bash", "lima/guest_rebuttal_scope.sh", scope, *command]
    run(*command)


def check_plan(campaign: str, path: Path, *, require_frozen: bool = False) -> None:
    """Check current evidence against the frozen snapshot before any paid call.

    The underlying diagnostic CLI reports the current binding. Execution checks
    it again, but all three campaigns must fail here before the first API call.
    """
    plan = read(path)
    frozen = require_frozen or plan.get("state") == "frozen"
    importlib.import_module(MODULES[campaign]).validate_plan(plan, frozen=frozen)
    with tempfile.TemporaryDirectory(prefix="atsolver-preflight-") as temporary:
        report = Path(temporary) / "check.json"
        cli(campaign, "check", "--plan", path, "--inputs", "--native", "--output", report, scope=path)
        current = read(report)
    if current.get("input_check", {}).get("ready") is not True or not current.get("native_binding"):
        raise ValueError(f"{campaign}: incomplete native/input preflight")
    if frozen and (current["native_binding"] != plan.get("native_binding")
                   or current["input_check"].get("inputs") != plan.get("input_audits")):
        raise ValueError(f"{campaign}: current native/input evidence differs from frozen plan; prepare a new campaign")


def report_context(*inputs: Path) -> dict:
    """Bind resumable offline reports to all source records and current code."""
    from agentic_solver.cli.run_rebuttal_six_slot import source_snapshot

    files = {}
    for path in inputs:
        if not path.exists():
            raise ValueError(f"Report input is missing: {path}")
        for item in ([path] if path.is_file() else sorted(path.rglob("*"))):
            if item.is_file():
                files[str(item.resolve())] = digest(item)
    return {"source_files": source_snapshot(), "input_files": files}


def report_once(base: Path, name: str, context: dict, outputs: list[Path], *args: object) -> None:
    """Skip only source-bound complete results; keep partial/changed files intact."""
    marker = base / ".delivery_reports" / f"{name}.json"
    binding = {"command": [str(arg) for arg in args], "context": context}
    if marker.exists():
        saved = read(marker)
        if saved.get("binding") != binding or not saved.get("outputs"):
            raise ValueError(f"{name}: report sources changed; existing outputs preserved")
        for filename, expected in saved["outputs"].items():
            path = Path(filename)
            if not path.is_file() or digest(path) != expected:
                raise ValueError(f"{name}: completed report is missing or changed; outputs preserved")
        return
    if any(path.exists() for path in outputs):
        raise ValueError(f"{name}: partial or untracked report exists; inspect it, no output was overwritten")
    run(*args)
    completed = {}
    for output in outputs:
        if not output.exists():
            raise ValueError(f"{name}: report command did not create {output}")
        for path in ([output] if output.is_file() else sorted(output.rglob("*"))):
            if path.is_file():
                completed[str(path.resolve())] = digest(path)
    if not completed:
        raise ValueError(f"{name}: no report files were created")
    marker.parent.mkdir(parents=True, exist_ok=True)
    with marker.open("x", encoding="utf-8") as stream:
        json.dump({"binding": binding, "outputs": completed}, stream, sort_keys=True, indent=2)
        stream.write("\n")


def scope_check(path: Path) -> None:
    from agentic_solver.cli import run_rebuttal_matched as matched
    from agentic_solver.cli import run_rebuttal_six_slot as six_slot

    plan = read(path)
    if plan.get("schema_version") in {"atsolver-rebuttal-generalization-v1", "atsolver-rebuttal-generalization-v2"}:
        from agentic_solver.cli import run_rebuttal_generalization
        run_rebuttal_generalization.validate_plan(plan)
    else:
        (six_slot if plan.get("arms") == list(six_slot.ARMS) else matched).validate_plan(plan)
    largest = max(item["contract"]["peak_memory_bytes"] for item in plan["workloads"])
    available = int(next(line.split()[1] for line in Path("/proc/meminfo").read_text().splitlines()
                         if line.startswith("MemTotal:"))) * 1024
    if available <= largest:
        raise ValueError(f"Guest RAM {available} must exceed this plan's {largest}-byte action contract")
    # Contract plus interpreter/OS/input preparation requires extra RAM in use;
    # the measured plan binding records the actual machine, not a fictitious 8 GiB cap.
    print(f"Guest RAM={available}; largest action contract={largest} bytes")


def provider_file(relative: str) -> Path:
    from agentic_solver.formal_protocol.schemas import FormalProviderPlan

    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("Provider JSON must be relative to the checkout, without '..'")
    path = Path("/mnt/atsolver-src") / path
    try:
        provider = FormalProviderPlan.model_validate(read(path))
    except (ValueError, TypeError):
        # Pydantic's input_value may echo an accidentally pasted credential.
        raise ValueError("Invalid provider JSON. Use the supplied template; never put credentials in this file.") from None
    if provider.provider == "scripted" or not provider.model_id.strip() or any(
        token in provider.model_id.upper() for token in ("REPLACE", "YOUR_", "<", ">", "PLACEHOLDER")
    ):
        raise ValueError("Choose an actual provider and model explicitly before prepare")
    return path


def prompt_key(provider: dict) -> None:
    # Never read host credentials or call getpass's echoing stdin fallback.
    from agentic_solver.formal_protocol.preflight import _LIVE_KEY_ENV_NAMES

    names = _LIVE_KEY_ENV_NAMES.get(provider["provider"])
    if not names:
        raise ValueError("No live credential mapping for this provider")
    with open("/dev/tty", "w+", encoding="utf-8") as terminal, warnings.catch_warnings():
        warnings.simplefilter("error", getpass.GetPassWarning)
        key = getpass.getpass(f"{provider['provider']} API key (hidden, process-only): ", stream=terminal)
    if not key.strip():
        raise ValueError("Empty API key")
    for name in names:
        os.environ.pop(name, None)
    os.environ[names[0]] = key.strip()


def run_kind(base: Path, kind: str, *, search: bool) -> None:
    for campaign in CAMPAIGNS:
        plan = plan_path(base, campaign)
        output = base / kind / campaign
        if search:
            cli(campaign, "run", "--plan", plan, "--output", output, "--kind", kind,
                "--allow-live-api", scope=plan)
        cli(campaign, "replay", "--plan", plan, "--output", output, "--kind", kind, scope=plan)
        cli(campaign, "summarize", "--output", output)


def smoke_evidence(base: Path) -> dict:
    evidence = {}
    for campaign in CAMPAIGNS:
        plan = plan_path(base, campaign)
        output = base / "smoke" / campaign
        # Revalidate the raw ledger/replays, not a possibly edited summary.
        cli(campaign, "summarize", "--output", output)
        summary = read(output / "summary.json")
        if summary.get("protocol_sha256") != read(plan)["protocol_sha256"] or summary.get("run_kind") != "smoke":
            raise ValueError("Smoke does not belong to this frozen plan")
        if campaign == "task01":
            complete = summary["search_complete"]
            replay = summary["replay_status_by_arm"]
        else:
            complete = summary["completed_tasks"] == summary["expected_tasks"]
            replay = summary["replay_status"]
        if not complete:
            raise ValueError(f"{campaign}: smoke searches are incomplete")
        bad = {status for counts in replay.values() for status, count in counts.items()
               if count and status not in {"stable", "search_rejected"}}
        if bad:
            raise ValueError(f"{campaign}: smoke replay needs review: {sorted(bad)}")
        evidence[campaign] = {"plan_sha256": digest(plan), "summary_sha256": digest(output / "summary.json")}
    return evidence


def cost(base: Path) -> None:
    from agentic_solver.cli.run_rebuttal_six_slot import COMPARISONS

    destination = base / "cost"
    destination.mkdir(exist_ok=True)
    extra_studies = [name for name in ("generalization", "retrieval")
                     if (base / "formal" / name).is_dir()]
    context = report_context(*(base / "formal" / campaign for campaign in (*CAMPAIGNS, *extra_studies)),
                             ROOT / "configs/rebuttal/development_evidence.json",
                             ROOT / "configs/rebuttal/rq3_m_control_bundle.json")
    def emit(name: str, *args: object) -> None:
        outputs = [Path(args[index + 1]) for index, arg in enumerate(args)
                   if arg in ("--output", "--normalized-output")]
        report_once(base, name, context, outputs, *args)
    module = "agentic_solver.cli.analyze_rebuttal_costs"
    for comparison in COMPARISONS:
        arm_a, arm_b = comparison.split("-")
        emit(f"task01_{arm_a}_vs_{arm_b}", sys.executable, "-m", module, "task01", "--run-dir", base / "formal/task01",
            "--arm-a", arm_a, "--arm-b", arm_b,
            "--normalized-output", destination / f"task01_{arm_a}_vs_{arm_b}_input.json",
            "--output", destination / f"task01_{arm_a}_vs_{arm_b}.json")
    m_plan = read(plan_path(base, "m_presets"))
    references = [arm for arm in ("model_based", "smac", "random") if arm in m_plan["arms"]]
    if not references or "restricted_atsolver" not in m_plan["arms"]:
        raise ValueError("M cost comparison requires the frozen ATSolver/control arms")
    for k in (2, 8, 32):
        for reference in references:
            emit(f"m_k{k}_vs_{reference}", sys.executable, "-m", module, "matched", "--run-dir", base / "formal/m_presets",
                "--rhs-count", k, "--arm-a", "restricted_atsolver", "--arm-b", reference,
                "--normalized-output", destination / f"m_k{k}_vs_{reference}_input.json",
                "--output", destination / f"m_k{k}_vs_{reference}.json")
    emit("s_parameters", sys.executable, "-m", module, "matched", "--run-dir", base / "formal/s_parameters",
        "--rhs-count", 1, "--arm-a", "atsolver_parameters", "--arm-b", "smac_parameters",
        "--normalized-output", destination / "s_parameters_input.json",
        "--output", destination / "s_parameters.json")
    for k in (2, 8, 32):
        emit(f"m_k{k}_development", sys.executable, "-m", "agentic_solver.cli.analyze_rebuttal_development", "ledger-template",
            "--matched-input", destination / f"m_k{k}_vs_model_based_input.json",
            "--evidence", "configs/rebuttal/development_evidence.json",
            "--output", destination / f"m_k{k}_development_pending.json")
    for study in extra_studies:
        pairs = (("atsolver_parameters", "tried_list_parameters"),
                 ("atsolver_parameters", "smac_parameters")) if study == "generalization" else (
                     ("knowledge_experience", "knowledge"),)
        for arm_a, arm_b in pairs:
            name = f"{study}_{arm_a}_vs_{arm_b}"
            emit(name, sys.executable, "-m", module, "generalization",
                 "--run-dir", base / "formal" / study,
                 "--arm-a", arm_a, "--arm-b", arm_b,
                 "--normalized-output", destination / f"{name}_input.json",
                 "--output", destination / f"{name}.json")
    if "retrieval" in extra_studies:
        from agentic_solver.formal_protocol.worker import environment_fingerprint

        report = destination / "experience_microbenchmark.json"
        measured_context = dict(context, measurement_environment=environment_fingerprint())
        report_once(base, "experience_microbenchmark", measured_context, [report], sys.executable,
                    "-m", module, "experience", "--run-dir", base / "formal/retrieval",
                    "--repeats", 20, "--output", report)
    print("New-run cost reports complete. Historical RMW/E5/bank accounting uses its separate evidence bundle.")


def historical_cost(base: Path) -> None:
    context = report_context(ROOT / "configs/rebuttal/evidence",
                             ROOT / "configs/rebuttal/development_evidence.json",
                             ROOT / "configs/rebuttal/rq3_m_control_bundle.json")
    directory = base / "historical_cost"
    report_once(base, "historical_evidence", context, [directory], sys.executable,
                "scripts/analyze_rebuttal_evidence.py", "--output", directory)
    report_once(base, "historical_development", context, [directory / "development_report.json"],
                sys.executable, "-m", "agentic_solver.cli.analyze_rebuttal_development", "audit",
                "--evidence", "configs/rebuttal/development_evidence.json",
                "--output", directory / "development_report.json")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "check", "freeze", "smoke", "approve-smoke", "formal", "replay", "summarize", "cost", "historical-cost"):
        item = commands.add_parser(name)
        item.add_argument("campaign")
        if name == "prepare": item.add_argument("provider_json")
        if name in {"smoke", "formal"}: item.add_argument("--allow-live-api", action="store_true", required=True)
        if name == "approve-smoke": item.add_argument("--reviewed", action="store_true", required=True)
        if name in {"replay", "summarize"}: item.add_argument("kind", choices=("smoke", "formal"))
    scope = commands.add_parser("scope-check")
    scope.add_argument("plan", type=Path)
    args = parser.parse_args(argv)
    if args.command == "scope-check":
        scope_check(args.plan)
        return 0
    base = campaign_root(args.campaign)
    if args.command == "prepare":
        config = provider_file(args.provider_json)
        # Existing plans are deliberately refused; interrupted preparation is retained.
        run(sys.executable, "-m", "agentic_solver.cli.prepare_rebuttal_campaigns",
            "--provider-config", config, "--output", base / "plans")
    elif args.command in {"check", "freeze"}:
        for campaign in CAMPAIGNS:
            draft = plan_path(base, campaign, frozen=False)
            frozen = plan_path(base, campaign)
            target = frozen if frozen.exists() else draft
            check_plan(campaign, target, require_frozen=frozen.exists())
            if args.command == "freeze" and not frozen.exists():
                cli(campaign, "freeze", "--plan", draft, "--output", frozen, scope=draft)
    elif args.command == "approve-smoke":
        from agentic_solver.formal_protocol.reporting import atomic_write_json
        evidence = smoke_evidence(base)
        atomic_write_json(base / "smoke_reviewed.json", {"human_reviewed": True, "evidence": evidence})
    elif args.command in {"smoke", "formal"}:
        providers = [read(plan_path(base, campaign))["provider"] for campaign in CAMPAIGNS]
        if any(provider != providers[0] for provider in providers):
            raise ValueError("Campaign providers differ")
        # Validate all plans before prompting or starting the first paid call.
        for campaign in CAMPAIGNS:
            plan = plan_path(base, campaign)
            check_plan(campaign, plan, require_frozen=True)
        if args.command == "formal":
            marker = read(base / "smoke_reviewed.json")
            if marker != {"human_reviewed": True, "evidence": smoke_evidence(base)}:
                raise ValueError("Review the matching smoke/replay before formal execution")
        prompt_key(providers[0])
        run_kind(base, args.command, search=True)
    elif args.command == "replay":
        run_kind(base, args.kind, search=False)
    elif args.command == "summarize":
        for campaign in CAMPAIGNS:
            cli(campaign, "summarize", "--output", base / args.kind / campaign)
    elif args.command == "cost":
        cost(base)
    elif args.command == "historical-cost":
        historical_cost(base)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
