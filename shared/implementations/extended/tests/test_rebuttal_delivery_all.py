"""No VM/provider: fail-closed Task 1–7 orchestration and native host dispatch."""

from __future__ import annotations

from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "scripts.rebuttal_delivery_all", ROOT / "scripts/rebuttal_delivery_all.py")
delivery = importlib.util.module_from_spec(SPEC)
sys.path.insert(0, str(ROOT))
try:
    SPEC.loader.exec_module(delivery)
finally:
    sys.path.pop(0)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def make_plans(tmp_path, studies=None):
    studies = studies or list(delivery.STUDIES)
    for study in studies:
        write(delivery.plan_file(tmp_path, study), {
            "state": "frozen", "protocol_sha256": study,
            "provider": {"provider": "openai", "model_id": "offline-only"},
            "native_binding": {"worker": "exact-byte-sha"},
            "input_audits": {"one": {"matrix": "exact-matrix-sha"}},
        })


def make_smoke(tmp_path, study, *, status="stable", complete=True, reference=True):
    plan = delivery.plan_file(tmp_path, study)
    if not plan.exists():
        make_plans(tmp_path, [study])
    summary = {"protocol_sha256": study, "run_kind": "smoke"}
    replay = {"test-arm": {status: 1}}
    if study == "task01":
        summary.update(search_complete=complete, replay_status_by_arm=replay)
    else:
        summary.update(expected_tasks=1, completed_tasks=int(complete), replay_status=replay)
    if study == "m_defaults":
        summary["by_rhs_count"] = {"2": {"arms": {"exhaustive_defaults": {
            "incomplete_or_unknown_enumerations": 0 if complete else 1}}}}
    if study == "retrieval":
        summary["reference_complete"] = reference
    path = tmp_path / "smoke" / study / "summary.json"
    write(path, summary)
    return path


def test_script_and_package_imports_are_both_supported():
    subprocess.run([sys.executable, "-c", "import scripts.rebuttal_delivery_all"], cwd=ROOT, check=True)
    subprocess.run([sys.executable, ROOT / "scripts/rebuttal_delivery_all.py", "--help"],
                   cwd=ROOT, check=True, capture_output=True)


def test_default_profile_counts_and_protocols_use_real_bound_populations(monkeypatch):
    from agentic_solver.cli import run_rebuttal_six_slot as six
    from agentic_solver.cli import run_rebuttal_matched as matched
    from agentic_solver.cli import run_rebuttal_generalization as generalization

    monkeypatch.setattr(six, "source_snapshot", lambda: {"src/offline-fixture.py": "s" * 64})
    plans = {
        "task01": six.prepare_plan(SimpleNamespace(base_plan=six.BASE_PLAN, repetitions=1,
            provider_config=None, action_timeout=120.0, numerical_budget=900.0)),
        "m_presets": matched.prepare_plan(SimpleNamespace(study="m-presets", repetitions=1,
            provider_config=None, control_bundle=ROOT / "configs/rebuttal/rq3_m_control_bundle.json",
            arms=list(delivery.M_PRESET_ARMS))),
        "s_parameters": matched.prepare_plan(SimpleNamespace(study="s-parameters", repetitions=1,
            provider_config=None, control_bundle=None)),
        "generalization": generalization.prepare_plan(SimpleNamespace(study="configuration", provider_config=None)),
        "retrieval": generalization.prepare_plan(SimpleNamespace(study="retrieval", provider_config=None)),
    }
    counts, calls, smoke_calls = {}, {}, 0
    for name in delivery.DEFAULT_STUDIES:
        module = six if name == "task01" else generalization if name in {
            "generalization", "retrieval"} else matched
        plan = plans[name]
        module.validate_plan(plan)
        tasks = module.task_order(plan, "formal")
        llm = set(plan["arms"]) - {"model_based", "smac", "random", "smac_parameters"}
        counts[name] = len(tasks)
        calls[name] = sum(w["contract"]["proposal_budget"] for w, _, arm in tasks if arm in llm)
        smoke_calls += sum(w["contract"]["proposal_budget"] for w, _, arm in
                           module.task_order(plan, "smoke") if arm in llm)
    assert list(counts.values()) == [175, 420, 70, 30, 20]
    assert sum(counts.values()) == 715
    assert sum(calls.values()) == 1815
    assert smoke_calls == 69
    assert sum(counts.values()) * 6 == 4290
    assert len(matched.task_order(plans["m_presets"], "smoke")) == 12
    m_tasks = matched.task_order(plans["m_presets"], "formal")
    assert len({(w["workload_id"], repetition, arm) for w, repetition, arm in m_tasks}) == 420
    assert {arm: sum(a == arm for _, _, a in m_tasks) for arm in delivery.M_PRESET_ARMS} == {
        "restricted_atsolver": 105, "model_based": 105, "smac": 105, "random": 105}
    assert plans["task01"]["workloads"][0]["contract"]["incumbent_min_relative_improvement"] == 0.05
    assert plans["retrieval"]["workloads"][0]["contract"]["workload_deadline_sec"] == 2400


@pytest.mark.parametrize("name", ("../escape", "/results", "a/b", "", "a b", "a" * 65))
def test_campaign_rejects_path_escape(name):
    with pytest.raises(ValueError):
        delivery.campaign_root(name)


def test_prepare_only_creates_selected_plans_and_never_prompts_or_runs(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(delivery, "RESULTS", tmp_path)
    monkeypatch.setattr(delivery.legacy, "provider_file", lambda path: Path("/safe/provider.json"))
    monkeypatch.setattr(delivery.legacy, "prompt_key", lambda *_: pytest.fail("prepare requested credentials"))
    monkeypatch.setattr(delivery, "invoke", lambda *args, **kwargs: calls.append((args, kwargs)))
    assert delivery.main(["prepare", "teacher", "provider.json"]) == 0
    assert [args[0] for args, _ in calls] == list(delivery.DEFAULT_STUDIES)
    assert "m_defaults" not in [args[0] for args, _ in calls]
    assert all(args[1] == "prepare" and "--allow-live-api" not in args for args, _ in calls)
    assert all(not kwargs for _, kwargs in calls)
    m_args = next(args for args, _ in calls if args[0] == "m_presets")
    start = m_args.index("--arms") + 1
    assert m_args[start:start + 4] == delivery.M_PRESET_ARMS
    assert sum(args[0] == "m_presets" for args, _ in calls) == 1
    assert {args[args.index("--study") + 1] for args, _ in calls if args[0] in {"generalization", "retrieval"}} == {"configuration", "retrieval"}
    assert not {"task08", "task09", "mm_autosolver", "learning_to_relax"} & set(delivery.STUDIES)


@pytest.mark.parametrize("arms", (None, ["restricted_atsolver", "model_based"],
    ["restricted_atsolver", "model_based", "smac"],
    ["restricted_atsolver", "model_based", "random", "smac"]))
def test_teacher_preflight_rejects_missing_or_reordered_m_controls(tmp_path, monkeypatch, arms):
    path = tmp_path / "m_plan.json"
    write(path, {"arms": arms})
    monkeypatch.setattr(delivery, "invoke", lambda *a, **kw: pytest.fail("invalid M plan executed"))
    with pytest.raises(ValueError, match="Task2A and Task3A together"):
        delivery.check("m_presets", path)


def test_check_binds_current_native_and_inputs_and_checks_frozen_sources(monkeypatch, tmp_path):
    make_plans(tmp_path, ["retrieval"])
    path = delivery.plan_file(tmp_path, "retrieval")
    plan = delivery.legacy.read(path)
    validations = []
    monkeypatch.setattr(delivery.importlib, "import_module", lambda name: SimpleNamespace(
        validate_plan=lambda value, *, frozen: validations.append((name, value, frozen))))

    def invoke(study, *args, **kwargs):
        assert study == "retrieval"
        assert args[:4] == ("check", "--plan", path, "--inputs")
        assert "--native" in args and kwargs == {"plan": path}
        write(args[args.index("--output") + 1], {
            "native_binding": plan["native_binding"],
            "input_check": {"ready": True, "inputs": plan["input_audits"]},
        })

    monkeypatch.setattr(delivery, "invoke", invoke)
    delivery.check("retrieval", path, require_frozen=True)
    assert validations == [(delivery.STUDIES["retrieval"][0], plan, True)]


@pytest.mark.parametrize("defect", ("native", "inputs", "not_ready", "truthy_not_boolean"))
def test_preflight_rejects_changed_frozen_evidence(monkeypatch, tmp_path, defect):
    make_plans(tmp_path, ["generalization"])
    path = delivery.plan_file(tmp_path, "generalization")
    plan = delivery.legacy.read(path)
    monkeypatch.setattr(delivery.importlib, "import_module", lambda _: SimpleNamespace(
        validate_plan=lambda *args, **kwargs: None))
    current = {"native_binding": deepcopy(plan["native_binding"]),
               "input_check": {"ready": True, "inputs": deepcopy(plan["input_audits"])}}
    if defect == "native":
        current["native_binding"]["worker"] = "changed"
    elif defect == "inputs":
        current["input_check"]["inputs"] = {"wrong": {}}
    else:
        current["input_check"]["ready"] = False if defect == "not_ready" else "false"
    monkeypatch.setattr(delivery, "invoke", lambda study, *args, **kwargs:
                        write(args[args.index("--output") + 1], current))
    with pytest.raises(ValueError):
        delivery.check("generalization", path, require_frozen=True)


@pytest.mark.parametrize("command", ("smoke", "formal", "approve-smoke"))
def test_live_and_human_approval_flags_are_required(command):
    with pytest.raises(SystemExit):
        delivery.main([command, "teacher"])


@pytest.mark.parametrize("stage", ("smoke", "formal"))
def test_every_selected_preflight_runs_before_first_key_or_api(monkeypatch, tmp_path, stage):
    studies = ["task01", "m_defaults", "generalization", "retrieval"]
    make_plans(tmp_path / "teacher", studies)
    events = []
    monkeypatch.setattr(delivery, "RESULTS", tmp_path)
    monkeypatch.setattr(delivery, "check", lambda study, path, frozen: events.append(("check", study)))
    evidence = {"plan_sha256": "p", "summary_sha256": "s"}
    monkeypatch.setattr(delivery, "smoke_evidence", lambda base, study: evidence)
    for study in studies:
        write(tmp_path / "teacher" / f"{study}_smoke_reviewed.json",
              {"human_reviewed": True, "evidence": evidence})
    monkeypatch.setattr(delivery.legacy, "prompt_key", lambda provider: events.append(("key",)))
    monkeypatch.setattr(delivery, "run_stage", lambda base, study, kind, search: events.append(("run", study)))
    assert delivery.main([stage, "teacher", "--allow-live-api", "--studies", *studies]) == 0
    assert events == [("check", study) for study in studies] + [("key",)] + [("run", study) for study in studies]


@pytest.mark.parametrize("defect", ("late_preflight", "missing_review", "stale_review", "different_provider"))
def test_formal_failure_in_last_selected_study_causes_zero_paid_calls(monkeypatch, tmp_path, defect):
    studies = ["task01", "retrieval"]
    base = tmp_path / "teacher"
    make_plans(base, studies)
    evidence = {"plan_sha256": "p", "summary_sha256": "s"}
    for study in studies:
        if defect == "missing_review" and study == "retrieval":
            continue
        write(base / f"{study}_smoke_reviewed.json", {"human_reviewed": True, "evidence":
              ({"plan_sha256": "old", "summary_sha256": "s"} if defect == "stale_review" and study == "retrieval" else evidence)})
    if defect == "different_provider":
        path = delivery.plan_file(base, "retrieval")
        value = delivery.legacy.read(path)
        value["provider"]["model_id"] = "different-model"
        write(path, value)

    def check(study, path, frozen):
        if defect == "late_preflight" and study == "retrieval":
            raise ValueError("late study changed")

    monkeypatch.setattr(delivery, "RESULTS", tmp_path)
    monkeypatch.setattr(delivery, "check", check)
    monkeypatch.setattr(delivery, "smoke_evidence", lambda base, study: evidence)
    monkeypatch.setattr(delivery.legacy, "prompt_key", lambda *_: pytest.fail("prompt before every check"))
    monkeypatch.setattr(delivery, "run_stage", lambda *_: pytest.fail("paid run before every check"))
    with pytest.raises((ValueError, FileNotFoundError)):
        delivery.main(["formal", "teacher", "--allow-live-api", "--studies", *studies])


@pytest.mark.parametrize("status", ("pending", "replay_rejected", "search_unknown", "timing_incomplete"))
def test_smoke_rejects_incomplete_or_unstable_replays(monkeypatch, tmp_path, status):
    make_smoke(tmp_path, "retrieval", status=status)
    monkeypatch.setattr(delivery, "invoke", lambda *args, **kwargs: None)
    with pytest.raises(ValueError):
        delivery.smoke_evidence(tmp_path, "retrieval")


@pytest.mark.parametrize("reference", (False, None, "true", 1))
def test_retrieval_smoke_cannot_be_approved_without_complete_fixed_reference(monkeypatch, tmp_path, reference):
    make_smoke(tmp_path, "retrieval", reference=reference)
    monkeypatch.setattr(delivery, "invoke", lambda *args, **kwargs: None)
    with pytest.raises(ValueError, match="fixed-recipe reference"):
        delivery.smoke_evidence(tmp_path, "retrieval")


def test_smoke_recomputes_raw_evidence_before_hashing_and_requires_all_exhaustive_configs(monkeypatch, tmp_path):
    path = make_smoke(tmp_path, "m_defaults")
    calls = []
    monkeypatch.setattr(delivery, "invoke", lambda *args, **kwargs: calls.append(args))
    evidence = delivery.smoke_evidence(tmp_path, "m_defaults")
    assert calls[0][:2] == ("m_defaults", "summarize")
    assert evidence["summary_sha256"] == delivery.legacy.digest(path)
    report = delivery.legacy.read(path)
    report["by_rhs_count"]["2"]["arms"]["exhaustive_defaults"]["incomplete_or_unknown_enumerations"] = 1
    write(path, report)
    with pytest.raises(ValueError, match="declared domain"):
        delivery.smoke_evidence(tmp_path, "m_defaults")


@pytest.mark.parametrize("search", (True, False))
def test_retrieval_stage_runs_bound_reference_without_extra_model_permission(monkeypatch, tmp_path, search):
    calls = []
    monkeypatch.setattr(delivery, "invoke", lambda *args, **kwargs: calls.append((args, kwargs)))
    delivery.run_stage(tmp_path, "retrieval", "smoke", search)
    assert [args[1] for args, _ in calls] == (["run"] if search else []) + ["replay", "reference", "summarize"]
    for args, kwargs in calls:
        assert ("--allow-live-api" in args) == (args[1] == "run")
        assert ("plan" in kwargs) == (args[1] != "summarize")
    assert calls[-2][0][-1] == "smoke"


def test_teacher_audit_runs_current_checks_without_paid_calls(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(delivery, "RESULTS", tmp_path)
    def run(*args):
        calls.append(args)
        write(Path(args[-1]), {"api_calls": 0})
    monkeypatch.setattr(delivery.legacy, "run", run)
    monkeypatch.setattr(delivery.legacy, "report_once", lambda *args: pytest.fail("stale audit cache reused"))
    monkeypatch.setattr(delivery.legacy, "prompt_key", lambda *_: pytest.fail("audit requested key"))
    assert delivery.main(["audit", "teacher"]) == 0
    assert [args[1] for args in calls] == ["scripts/check_rebuttal_reproducibility.py",
        "scripts/prepare_rebuttal_generalization_data.py"]
    assert "--check-inputs" in calls[0] and "--require-current-assets" in calls[0]
    assert all("--allow-live-api" not in args and "--fetch" not in args for args in calls)
    assert calls[1][2] == "check"
    assert delivery.legacy.read(tmp_path / "teacher/audit/status.json")["state"] == "completed"


def test_task7_data_command_only_downloads_bound_inputs_without_provider(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(delivery, "RESULTS", tmp_path)
    monkeypatch.setattr(delivery.legacy, "run", lambda *args: calls.append(args))
    monkeypatch.setattr(delivery.legacy, "prompt_key", lambda *_: pytest.fail("data requested credentials"))
    assert delivery.main(["data"]) == 0
    assert calls == [(sys.executable, "scripts/prepare_rebuttal_generalization_data.py", "download",
                      "--output", tmp_path / "task7_data_check.json")]


def test_duplicate_selected_study_is_rejected_before_any_preparation(monkeypatch, tmp_path):
    monkeypatch.setattr(delivery, "RESULTS", tmp_path)
    monkeypatch.setattr(delivery, "invoke", lambda *_args, **_kwargs: pytest.fail("duplicate study invoked"))
    with pytest.raises(ValueError, match="repeat study"):
        delivery.main(["prepare", "teacher", "p.json", "--studies", "task01", "task01"])


def test_freeze_reuses_existing_frozen_plan_without_overwriting(monkeypatch, tmp_path):
    base = tmp_path / "teacher"
    make_plans(base, ["retrieval"])
    calls = []
    monkeypatch.setattr(delivery, "RESULTS", tmp_path)
    monkeypatch.setattr(delivery, "check", lambda *args: calls.append(args))
    monkeypatch.setattr(delivery, "invoke", lambda *_args, **_kwargs: pytest.fail("existing plan overwritten"))
    assert delivery.main(["freeze", "teacher", "--studies", "retrieval"]) == 0
    assert calls == [("retrieval", delivery.plan_file(base, "retrieval"), True)]


@pytest.mark.parametrize("defect", ("protocol", "kind"))
def test_smoke_evidence_rejects_wrong_protocol_or_run_kind(monkeypatch, tmp_path, defect):
    path = make_smoke(tmp_path, "generalization")
    report = delivery.legacy.read(path)
    report["protocol_sha256" if defect == "protocol" else "run_kind"] = "not-the-smoke-plan"
    write(path, report)
    monkeypatch.setattr(delivery, "invoke", lambda *args, **kwargs: None)
    with pytest.raises(ValueError, match="protocol/kind"):
        delivery.smoke_evidence(tmp_path, "generalization")


def test_resync_protects_task7_downloads_and_results_stay_outside_delete_target():
    rules = (ROOT / "lima/rsync-filter.txt").read_text().splitlines()
    assert "- /data/matrices/rebuttal/" in rules
    bootstrap = (ROOT / "lima/guest_rebuttal_task1_to5.sh").read_text()
    assert 'code_root=/opt/atsolver' in bootstrap
    delete_lines = [line for line in bootstrap.splitlines() if "rsync -a --delete" in line]
    assert len(delete_lines) == 1
    assert '"$source_root/" "$code_root/"' in delete_lines[0]
    assert "/results" not in delete_lines[0]
    assert 'AGENTIC_SOLVER_ALLOW_LIVE_API=0' in bootstrap


def test_new_shells_have_valid_syntax_and_guest_fails_without_both_mounts():
    for name in ("rebuttal_task1_to9.sh", "guest_rebuttal_task1_to9.sh"):
        path = ROOT / "lima" / name
        subprocess.run(["bash", "-n", path], check=True)
        assert "--preserve-env" not in path.read_text()
    guest = (ROOT / "lima/guest_rebuttal_task1_to9.sh").read_text()
    assert "mountpoint -q /results ||" in guest
    assert "mountpoint -q /mnt/atsolver-src ||" in guest
    assert "cd /opt/atsolver" in guest


@pytest.mark.parametrize("command,arguments,target", (
    ("prepare", ["teacher", "provider.json"], "lima/guest_rebuttal_task1_to9.sh"),
    ("bootstrap", [], "/mnt/atsolver-src/lima/guest_rebuttal_task1_to5.sh"),
))
def test_host_uses_dedicated_instance_and_mounted_bootstrap_without_key_forwarding(tmp_path, command, arguments, target):
    fake = tmp_path / "limactl"
    logfile = tmp_path / "calls.jsonl"
    fake.write_text("#!/usr/bin/env python3\nimport json,os,sys\n"
                    "with open(os.environ['DELIVERY_TEST_LOG'],'a') as f: f.write(json.dumps(sys.argv[1:])+'\\n')\n"
                    "if sys.argv[1]=='list': print('Running')\n")
    fake.chmod(0o755)
    env = dict(os.environ, LIMACTL=str(fake), DELIVERY_TEST_LOG=str(logfile),
               OPENAI_API_KEY="offline-synthetic-secret", ATSOLVER_REBUTTAL_RESULTS_ROOT=str(tmp_path / "results"))
    env.pop("ATSOLVER_REBUTTAL_INSTANCE", None)
    subprocess.run(["bash", ROOT / "lima/rebuttal_task1_to9.sh", command, *arguments],
                   check=True, env=env, capture_output=True, text=True)
    calls = [json.loads(line) for line in logfile.read_text().splitlines()]
    forwarded = [command, *arguments]
    assert calls[-1] == ["shell", "--workdir", "/opt/atsolver", "atsolver-rebuttal-task1-to9",
                         "bash", target, *forwarded]
    assert "offline-synthetic-secret" not in logfile.read_text()


def test_host_rejects_old_study_vm_before_running_any_command(tmp_path):
    env = dict(os.environ, ATSOLVER_REBUTTAL_INSTANCE="atsolver-formal")
    completed = subprocess.run(["bash", ROOT / "lima/rebuttal_task1_to9.sh", "prepare", "teacher", "p.json"],
                               env=env, capture_output=True)
    assert completed.returncode == 2
