"""No VM/API: exercise delivery dispatch, approvals and audited CLI wiring."""
from __future__ import annotations

import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("rebuttal_delivery", ROOT / "scripts/rebuttal_delivery.py")
delivery = importlib.util.module_from_spec(spec)
spec.loader.exec_module(delivery)


def test_scripts_have_valid_shell_syntax_and_do_not_call_old_study():
    for name in ("rebuttal_task1_to5.sh", "guest_rebuttal_task1_to5.sh", "guest_rebuttal_scope.sh"):
        path = ROOT / "lima" / name
        subprocess.run(["bash", "-n", path], check=True)
        text = path.read_text()
        assert "run_automatic_openai_study.sh" not in text
        assert "make prepare-study" not in text
        assert "run-study" not in text
        assert "--preserve-env" not in text


def test_host_dispatch_is_separate_and_does_not_forward_secrets(tmp_path):
    fake = tmp_path / "limactl"
    logfile = tmp_path / "calls.jsonl"
    fake.write_text("#!/usr/bin/env python3\nimport json,os,sys\n"
                    "with open(os.environ['DELIVERY_TEST_LOG'],'a') as f: f.write(json.dumps(sys.argv[1:])+'\\n')\n"
                    "if sys.argv[1] == 'list': print('Running')\n")
    fake.chmod(0o755)
    env = dict(os.environ, LIMACTL=str(fake), DELIVERY_TEST_LOG=str(logfile),
               OPENAI_API_KEY="synthetic-secret-not-a-real-key")
    subprocess.run(["bash", ROOT / "lima/rebuttal_task1_to5.sh", "prepare", "audit", "provider.json"],
                   check=True, env=env)
    calls = [json.loads(line) for line in logfile.read_text().splitlines()]
    assert calls[-1] == ["shell", "--workdir", "/opt/atsolver", "atsolver-rebuttal-task1-to5",
                         "bash", "lima/guest_rebuttal_task1_to5.sh", "prepare", "audit", "provider.json"]
    assert "synthetic-secret" not in logfile.read_text()


@pytest.mark.parametrize("initial", ("Running", "Stopped", ""))
def test_host_bootstrap_uses_mounted_script_before_guest_sync(tmp_path, initial):
    fake = tmp_path / "limactl"
    logfile, state = tmp_path / "calls.jsonl", tmp_path / "state"
    state.write_text(initial)
    # This checks dispatch, not host suitability.  Keep the absent-VM path
    # independent of the test host's OS/memory probes (sysctl may be sandboxed).
    for name, arguments, output in (
        ("uname", "-s", "Darwin"),
        ("sw_vers", "-productVersion", "15.0"),
        ("sysctl", "-n hw.memsize", "17179869184"),
    ):
        probe = tmp_path / name
        probe.write_text(f'#!/bin/sh\n[ "$*" = "{arguments}" ] || exit 2\n'
                         f"printf '%s\\n' '{output}'\n")
        probe.chmod(0o755)
    fake.write_text("#!/usr/bin/env python3\nimport json,os,sys\nfrom pathlib import Path\n"
                    "with open(os.environ['DELIVERY_TEST_LOG'],'a') as f: f.write(json.dumps(sys.argv[1:])+'\\n')\n"
                    "state=Path(os.environ['DELIVERY_TEST_STATE'])\n"
                    "if sys.argv[1]=='list': print(state.read_text())\n"
                    "if sys.argv[1]=='start': state.write_text('Running')\n")
    fake.chmod(0o755)
    env = dict(os.environ, PATH=f"{tmp_path}{os.pathsep}{os.environ.get('PATH', os.defpath)}",
               LIMACTL=str(fake), DELIVERY_TEST_LOG=str(logfile),
               DELIVERY_TEST_STATE=str(state), ATSOLVER_REBUTTAL_RESULTS_ROOT=str(tmp_path / "results"))
    subprocess.run(["bash", ROOT / "lima/rebuttal_task1_to5.sh", "bootstrap"],
                   check=True, env=env, capture_output=True, text=True)
    calls = [json.loads(line) for line in logfile.read_text().splitlines()]
    assert calls[-1] == ["shell", "--workdir", "/opt/atsolver", "atsolver-rebuttal-task1-to5",
                         "bash", "/mnt/atsolver-src/lima/guest_rebuttal_task1_to5.sh", "bootstrap"]
    starts = [call for call in calls if call[0] == "start"]
    assert len(starts) == (0 if initial == "Running" else 1)
    if initial == "":
        assert "--name" in starts[0] and "atsolver-rebuttal-task1-to5" in starts[0]
        assert str(ROOT / "lima/atsolver-formal.yaml") in starts[0]
    assert "automatic" not in logfile.read_text()


def test_bootstrap_installs_locked_smac_and_preserves_result_mount():
    text = (ROOT / "lima/guest_rebuttal_task1_to5.sh").read_text()
    assert "--frozen --extra dev --extra smac --python 3.12" in text
    assert "scripts/prepare_rebuttal_data.py --fetch" in text
    assert "data/rebuttal_evidence/mfem-4.8.tar.gz.sha256" in text
    assert "Required frozen MFEM input package is missing" in text
    assert "build_mfem_assembly.sh" not in text
    assert "--assemble-mfem" not in text
    assert "--filter=\"merge $source_root/lima/rsync-filter.txt\"" in text
    assert "tests/test_rebuttal*.py" in text
    assert "AGENTIC_SOLVER_ALLOW_LIVE_API=0" in text
    assert "--output" not in text  # never rewrites the original population manifest
    assert "rm " not in text


@pytest.mark.parametrize("name", ("../old", "/results", "a/b", "a b", "", "a" * 65))
def test_campaign_rejects_path_escape(name):
    with pytest.raises(ValueError):
        delivery.campaign_root(name)


@pytest.mark.parametrize("command", ("smoke", "formal", "approve-smoke"))
def test_paid_or_review_stage_requires_explicit_flag(command):
    with pytest.raises(SystemExit):
        delivery.main([command, "audit"])


def test_provider_path_cannot_escape_checkout():
    for name in ("/tmp/provider.json", "../provider.json"):
        with pytest.raises(ValueError):
            delivery.provider_file(name)


def test_run_kind_runs_three_campaigns_not_duplicate_m(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(delivery, "cli", lambda *args, **kwargs: calls.append((args, kwargs)))
    delivery.run_kind(tmp_path, "smoke", search=True)
    assert [args[:2] for args, _ in calls] == [
        (campaign, stage) for campaign in delivery.CAMPAIGNS for stage in ("run", "replay", "summarize")
    ]
    assert sum(args[:2] == ("m_presets", "run") for args, _ in calls) == 1
    for args, kwargs in calls:
        assert ("--allow-live-api" in args) == (args[1] == "run")
        assert (kwargs.get("scope") is not None) == (args[1] in {"run", "replay"})


def make_smoke(tmp_path, *, status="stable", complete=True):
    (tmp_path / "plans").mkdir()
    for campaign in delivery.CAMPAIGNS:
        plan = delivery.plan_path(tmp_path, campaign)
        plan.write_text(json.dumps({"protocol_sha256": campaign}))
        output = tmp_path / "smoke" / campaign
        output.mkdir(parents=True)
        summary = {"protocol_sha256": campaign, "run_kind": "smoke"}
        if campaign == "task01":
            summary.update(search_complete=complete, replay_status_by_arm={"a": {status: 1}})
        else:
            summary.update(expected_tasks=2, completed_tasks=2 if complete else 1, replay_status={"a": {status: 1}})
        (output / "summary.json").write_text(json.dumps(summary))


@pytest.mark.parametrize("status", ("stable", "search_rejected"))
def test_smoke_evidence_validates_all_raw_sources_before_approval(monkeypatch, tmp_path, status):
    make_smoke(tmp_path, status=status)
    calls = []
    monkeypatch.setattr(delivery, "cli", lambda *args, **kwargs: calls.append(args))
    evidence = delivery.smoke_evidence(tmp_path)
    assert set(evidence) == set(delivery.CAMPAIGNS)
    assert all(args[1] == "summarize" for args in calls)
    assert len(calls) == 3
    assert all(len(item["plan_sha256"]) == 64 for item in evidence.values())


@pytest.mark.parametrize("status", ("pending", "replay_rejected", "search_unknown", "timing_incomplete"))
def test_smoke_incomplete_replays_block_approval(monkeypatch, tmp_path, status):
    make_smoke(tmp_path, status=status)
    monkeypatch.setattr(delivery, "cli", lambda *args, **kwargs: None)
    with pytest.raises(ValueError, match="replay needs review"):
        delivery.smoke_evidence(tmp_path)


def test_smoke_missing_search_blocks_approval(monkeypatch, tmp_path):
    make_smoke(tmp_path, complete=False)
    monkeypatch.setattr(delivery, "cli", lambda *args, **kwargs: None)
    with pytest.raises(ValueError, match="incomplete"):
        delivery.smoke_evidence(tmp_path)


def test_wrong_smoke_protocol_blocks_approval(monkeypatch, tmp_path):
    make_smoke(tmp_path)
    delivery.plan_path(tmp_path, "task01").write_text('{"protocol_sha256":"changed"}')
    monkeypatch.setattr(delivery, "cli", lambda *args, **kwargs: None)
    with pytest.raises(ValueError, match="frozen plan"):
        delivery.smoke_evidence(tmp_path)


def test_cost_runs_pairwise_reports_without_provider_or_new_search(monkeypatch, tmp_path):
    calls = []
    context_inputs = []
    def context(*inputs):
        context_inputs.extend(inputs)
        return {}
    monkeypatch.setattr(delivery, "report_context", context)
    monkeypatch.setattr(delivery, "report_once", lambda base, name, context, outputs, *args: calls.append(args))
    delivery.plan_path(tmp_path, "m_presets").parent.mkdir(parents=True)
    delivery.plan_path(tmp_path, "m_presets").write_text(
        '{"arms":["restricted_atsolver","model_based"]}')
    delivery.cost(tmp_path)
    assert len(calls) == 14
    paired = [args for args in calls if "agentic_solver.cli.analyze_rebuttal_costs" in args]
    assert len(paired) == 11
    assert not any("smac" == arg or "random" == arg for args in calls for arg in args)
    assert all("--normalized-output" in args for args in paired)
    assert sum("ledger-template" in args for args in calls) == 3
    assert all("--allow-live-api" not in args for args in calls)
    assert ROOT / "configs/rebuttal/development_evidence.json" in context_inputs
    assert ROOT / "configs/rebuttal/rq3_m_control_bundle.json" in context_inputs


def test_cost_covers_task7_without_inventing_absent_optional_m_arms(monkeypatch, tmp_path):
    calls = []
    delivery.plan_path(tmp_path, "m_presets").parent.mkdir(parents=True)
    delivery.plan_path(tmp_path, "m_presets").write_text(
        '{"arms":["restricted_atsolver","model_based","smac","random"]}')
    for study in ("generalization", "retrieval"):
        (tmp_path / "formal" / study).mkdir(parents=True)
    monkeypatch.setattr(delivery, "report_context", lambda *args: {})
    monkeypatch.setattr(delivery, "report_once", lambda base, name, context, outputs, *args: calls.append(args))
    delivery.cost(tmp_path)
    task7 = [args for args in calls if "generalization" in args]
    assert len(task7) == 3
    assert {args[args.index("--arm-b") + 1] for args in task7} == {
        "tried_list_parameters", "smac_parameters", "knowledge"}
    micro = [args for args in calls if "experience" in args]
    assert len(micro) == 1
    assert micro[0][micro[0].index("--repeats") + 1] == 20
    assert all("--allow-live-api" not in args for args in calls)


def test_formal_without_review_cannot_reach_key_or_paid_run(monkeypatch, tmp_path):
    base = tmp_path / "audit"
    (base / "plans").mkdir(parents=True)
    for campaign in delivery.CAMPAIGNS:
        delivery.plan_path(base, campaign).write_text('{"provider":{"provider":"openai","model_id":"real"}}')
    monkeypatch.setattr(delivery, "RESULTS", tmp_path)
    checks = []
    monkeypatch.setattr(delivery, "check_plan", lambda *args, **kwargs: checks.append((args, kwargs)))
    monkeypatch.setattr(delivery, "prompt_key", lambda *_: pytest.fail("must not prompt"))
    monkeypatch.setattr(delivery, "run_kind", lambda *_, **__: pytest.fail("must not start"))
    with pytest.raises(FileNotFoundError):
        delivery.main(["formal", "audit", "--allow-live-api"])
    assert len(checks) == 3


def test_changed_review_cannot_reach_paid_run(monkeypatch, tmp_path):
    base = tmp_path / "audit"
    (base / "plans").mkdir(parents=True)
    for campaign in delivery.CAMPAIGNS:
        delivery.plan_path(base, campaign).write_text('{"provider":{"provider":"openai","model_id":"real"}}')
    (base / "smoke_reviewed.json").write_text('{"human_reviewed":true,"evidence":{"old":"hash"}}')
    monkeypatch.setattr(delivery, "RESULTS", tmp_path)
    monkeypatch.setattr(delivery, "check_plan", lambda *args, **kwargs: None)
    monkeypatch.setattr(delivery, "smoke_evidence", lambda *_: {"new": "hash"})
    monkeypatch.setattr(delivery, "prompt_key", lambda *_: pytest.fail("must not prompt"))
    with pytest.raises(ValueError, match="matching smoke"):
        delivery.main(["formal", "audit", "--allow-live-api"])


def test_guest_key_is_process_only_and_empty_key_is_rejected(monkeypatch):
    monkeypatch.setattr("builtins.open", lambda *_, **__: io.StringIO())
    monkeypatch.setattr(delivery.getpass, "getpass", lambda *_, **__: " synthetic-credential ")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    delivery.prompt_key({"provider": "openai"})
    assert os.environ["OPENAI_API_KEY"] == "synthetic-credential"
    monkeypatch.setattr(delivery.getpass, "getpass", lambda *_, **__: " ")
    with pytest.raises(ValueError, match="Empty"):
        delivery.prompt_key({"provider": "openai"})


def test_freeze_resumes_without_overwriting_existing_frozen_plan(monkeypatch, tmp_path):
    base = tmp_path / "audit"
    (base / "plans").mkdir(parents=True)
    for campaign in delivery.CAMPAIGNS:
        delivery.plan_path(base, campaign).write_text("{}")
    monkeypatch.setattr(delivery, "RESULTS", tmp_path)
    calls = []
    monkeypatch.setattr(delivery, "check_plan", lambda *args, **kwargs: calls.append((args, kwargs)))
    assert delivery.main(["freeze", "audit"]) == 0
    assert len(calls) == 3
    assert all(kwargs == {"require_frozen": True} for args, kwargs in calls)
    assert [args[1] for args, _ in calls] == [delivery.plan_path(base, name) for name in delivery.CAMPAIGNS]


def test_historical_cost_uses_portable_bundle_without_private_paths(monkeypatch, tmp_path):
    monkeypatch.setattr(delivery, "RESULTS", tmp_path)
    calls = []
    monkeypatch.setattr(delivery, "report_context", lambda *_: {})
    monkeypatch.setattr(delivery, "report_once", lambda base, name, context, outputs, *args: calls.append(args))
    delivery.main(["historical-cost", "audit"])
    assert calls[0] == (delivery.sys.executable, "scripts/analyze_rebuttal_evidence.py",
                       "--output", tmp_path / "audit/historical_cost")
    assert len(calls) == 2
    assert "agentic_solver.cli.analyze_rebuttal_development" in calls[1]
    assert "configs/rebuttal/development_evidence.json" in calls[1]


def test_bad_provider_config_does_not_echo_accidentally_pasted_key(monkeypatch):
    monkeypatch.setattr(delivery, "read", lambda _: {"provider": "openai", "model_id": "example",
                                                    "api_key": "test-secret-do-not-echo"})
    with pytest.raises(ValueError) as raised:
        delivery.provider_file("provider.json")
    assert "test-secret-do-not-echo" not in str(raised.value)
    assert raised.value.__suppress_context__ is True


@pytest.mark.parametrize("missing", ("/results", "/mnt/atsolver-src"))
def test_guest_missing_mount_stops_before_entering_code_tree(missing):
    # Source the actual script: no VM or guest files are touched because the
    # mocked mount guard must exit before the first cd or directory creation.
    command = r'''
uname() { printf 'Linux\n'; }
mountpoint() { [[ "$2" != "$1_MISSING" ]]; }
cd() { printf 'UNSAFE_CODE_ENTRY\n'; }
source "$1" check audit
'''.replace('"$1_MISSING"', '"' + missing + '"')
    result = subprocess.run(["bash", "-c", command, "test",
                             str(ROOT / "lima/guest_rebuttal_task1_to5.sh")],
                            text=True, capture_output=True)
    assert result.returncode == 2
    assert "not mounted" in result.stderr
    assert "UNSAFE_CODE_ENTRY" not in result.stdout


@pytest.mark.parametrize("changed", (None, "native", "inputs", "incomplete"))
def test_check_plan_requires_current_frozen_evidence_before_credentials(monkeypatch, tmp_path, changed):
    path = tmp_path / "plan.json"
    native = {"native_sha256": "original"}
    inputs = {"matrix": {"sha256": "original"}}
    path.write_text(json.dumps({"state": "frozen", "native_binding": native, "input_audits": inputs}))
    validations = []
    module = SimpleNamespace(validate_plan=lambda plan, **kwargs: validations.append(kwargs))
    monkeypatch.setattr(delivery.importlib, "import_module", lambda _: module)
    report = {"native_binding": native, "input_check": {"ready": True, "inputs": inputs}}
    if changed == "native": report["native_binding"] = {"native_sha256": "drifted"}
    if changed == "inputs": report["input_check"]["inputs"] = {"matrix": {"sha256": "drifted"}}
    if changed == "incomplete": report["input_check"]["ready"] = False
    def check(*args, **kwargs):
        assert args[:2] == ("task01", "check")
        assert kwargs["scope"] == path
        Path(args[args.index("--output") + 1]).write_text(json.dumps(report))
    monkeypatch.setattr(delivery, "cli", check)
    if changed is None:
        delivery.check_plan("task01", path, require_frozen=True)
    else:
        with pytest.raises(ValueError, match="preflight|differs from frozen"):
            delivery.check_plan("task01", path, require_frozen=True)
    assert validations == [{"frozen": True}]


def test_check_plan_rejects_unfrozen_source_before_native_check(monkeypatch, tmp_path):
    path = tmp_path / "plan.json"
    path.write_text('{"state":"draft"}')
    def validate(plan, *, frozen):
        assert frozen is True
        raise ValueError("frozen protocol required")
    monkeypatch.setattr(delivery.importlib, "import_module", lambda _: SimpleNamespace(validate_plan=validate))
    monkeypatch.setattr(delivery, "cli", lambda *_, **__: pytest.fail("native check must not begin"))
    with pytest.raises(ValueError, match="frozen protocol"):
        delivery.check_plan("m_presets", path, require_frozen=True)


@pytest.mark.parametrize("kind", ("smoke", "formal"))
def test_second_campaign_drift_blocks_all_paid_work(monkeypatch, tmp_path, kind):
    base = tmp_path / "audit"
    (base / "plans").mkdir(parents=True)
    for campaign in delivery.CAMPAIGNS:
        delivery.plan_path(base, campaign).write_text('{"provider":{"provider":"openai","model_id":"real"}}')
    monkeypatch.setattr(delivery, "RESULTS", tmp_path)
    checks = []
    def check(campaign, path, *, require_frozen):
        assert require_frozen is True
        checks.append(campaign)
        if campaign == "m_presets": raise ValueError("native binding drifted")
    monkeypatch.setattr(delivery, "check_plan", check)
    monkeypatch.setattr(delivery, "prompt_key", lambda *_: pytest.fail("key must not be requested"))
    monkeypatch.setattr(delivery, "run_kind", lambda *_, **__: pytest.fail("no search may start"))
    with pytest.raises(ValueError, match="binding drifted"):
        delivery.main([kind, "audit", "--allow-live-api"])
    assert checks == ["task01", "m_presets"]


def test_report_resume_requires_identical_complete_outputs(monkeypatch, tmp_path):
    output = tmp_path / "report.json"
    calls = []
    def generate(*args):
        calls.append(args)
        output.write_text('{"complete":true}')
    monkeypatch.setattr(delivery, "run", generate)
    context = {"input": "sha256-original"}
    for _ in range(2):
        delivery.report_once(tmp_path, "test", context, [output], "analysis", "--output", output)
    assert len(calls) == 1
    with pytest.raises(ValueError, match="sources changed"):
        delivery.report_once(tmp_path, "test", {"input": "new"}, [output], "analysis", "--output", output)
    output.write_text('{"edited":true}')
    with pytest.raises(ValueError, match="missing or changed"):
        delivery.report_once(tmp_path, "test", context, [output], "analysis", "--output", output)
    assert output.read_text() == '{"edited":true}'
    output.unlink()
    with pytest.raises(ValueError, match="missing or changed"):
        delivery.report_once(tmp_path, "test", context, [output], "analysis", "--output", output)
    assert len(calls) == 1


def test_report_context_binds_development_inputs_and_input_changes(tmp_path):
    record = tmp_path / "search.json"
    record.write_text('{"original":true}')
    context = delivery.report_context(tmp_path, ROOT / "configs/rebuttal/development_evidence.json",
                                      ROOT / "configs/rebuttal/rq3_m_control_bundle.json")
    for filename in ("configs/rebuttal/development_evidence.json", "configs/rebuttal/rq3_m_control_bundle.json"):
        expected = delivery.digest(ROOT / filename)
        assert context["source_files"][filename] == expected
        assert context["input_files"][str((ROOT / filename).resolve())] == expected
    record.write_text('{"changed":true}')
    assert context["input_files"][str(record.resolve())] != delivery.report_context(tmp_path)["input_files"][str(record.resolve())]


def test_interrupted_report_preserves_partial_data_and_blocks_overwrite(monkeypatch, tmp_path):
    first, second = tmp_path / "first.json", tmp_path / "second.json"
    def interrupted(*args):
        first.write_text("partial")
        raise subprocess.CalledProcessError(1, args)
    monkeypatch.setattr(delivery, "run", interrupted)
    with pytest.raises(subprocess.CalledProcessError):
        delivery.report_once(tmp_path, "test", {}, [first, second], "analysis")
    assert not (tmp_path / ".delivery_reports/test.json").exists()
    monkeypatch.setattr(delivery, "run", lambda *_: pytest.fail("must not rerun over partial data"))
    with pytest.raises(ValueError, match="partial or untracked"):
        delivery.report_once(tmp_path, "test", {}, [first, second], "analysis")
    assert first.read_text() == "partial"
    assert not second.exists()


def test_completed_directory_report_allows_following_report_then_resume(monkeypatch, tmp_path):
    directory = tmp_path / "historical"
    calls = []
    def generate(name):
        calls.append(name)
        directory.mkdir(exist_ok=True)
        (directory / f"{name}.json").write_text(name)
    monkeypatch.setattr(delivery, "run", generate)
    for _ in range(2):
        delivery.report_once(tmp_path, "first", {}, [directory], "first")
        delivery.report_once(tmp_path, "second", {}, [directory / "second.json"], "second")
    assert calls == ["first", "second"]


@pytest.mark.parametrize("manager", ("running", "degraded", "offline"))
def test_scope_requires_guest_manager_and_keeps_key_out_of_argv(tmp_path, manager):
    fake_bash = tmp_path / "bash"
    fake_bash.write_text("#!/usr/bin/env python3\nimport json,os,sys\n"
                         "print(json.dumps({'argv':sys.argv[1:], 'credential_in_environment':"
                         "os.environ.get('OPENAI_API_KEY')=='scope-only-test-key',"
                         "'runtime':os.environ.get('XDG_RUNTIME_DIR'),"
                         "'bus':os.environ.get('DBUS_SESSION_BUS_ADDRESS')}))\n")
    fake_bash.chmod(0o755)
    command = r'''
pwd() { printf '/opt/atsolver\n'; }
uname() { printf 'Linux\n'; }
stat() { printf 'cgroup2fs\n'; }
mountpoint() { return 0; }
function .venv/bin/python() { [[ "$1" == scripts/rebuttal_delivery.py && "$2" == scope-check ]]; }
id() { printf '1234\n'; }
systemctl() { printf '%s\n' "$DELIVERY_TEST_MANAGER"; }
grep() { return 0; }
source "$1" plan.json numerical-command --plan plan.json
'''
    env = dict(os.environ, PATH=str(tmp_path) + os.pathsep + os.environ["PATH"],
               DELIVERY_TEST_MANAGER=manager, OPENAI_API_KEY="scope-only-test-key")
    for name in ("ATSOLVER_NATIVE_CGROUP_PARENT", "XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS"):
        env.pop(name, None)
    result = subprocess.run(["/bin/bash", "-c", command, "test",
                             str(ROOT / "lima/guest_rebuttal_scope.sh")],
                            env=env, capture_output=True, text=True)
    if manager == "offline":
        assert result.returncode == 2
        assert "systemd is unavailable" in result.stderr
        assert not result.stdout
        return
    assert result.returncode == 0, result.stderr
    record = json.loads(result.stdout)
    assert record == {"argv": ["scripts/with_native_cgroup.sh", "numerical-command", "--plan", "plan.json"],
                      "credential_in_environment": True, "runtime": "/run/user/1234",
                      "bus": "unix:path=/run/user/1234/bus"}
    assert "scope-only-test-key" not in result.stdout + result.stderr
