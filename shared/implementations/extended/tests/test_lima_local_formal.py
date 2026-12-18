"""Static checks for the Lima formal environment wrappers under ``lima/``.

The Lima guest replaces the former Docker image.  These tests pin the
properties that make it acceptable as a formal cgroup-v2 environment without
running Lima: the guest path routes through the unchanged
``scripts/with_native_cgroup.sh``, no provider key is ever forwarded, the guest
reserves headroom for the largest action contract, the sync never carries
secrets or build products, and ``lima/`` stays outside the implementation
snapshot.
"""

from __future__ import annotations

import re
from pathlib import Path

from agentic_solver.cli.snapshot_formal_implementation import (
    SOURCE_PATTERNS,
    build_implementation_snapshot,
)

ROOT = Path(__file__).resolve().parents[1]
LIMA = ROOT / "lima"


def _read(relative: str) -> str:
    return (ROOT / relative).read_text(encoding="utf-8")


def test_lima_guest_exec_routes_through_native_cgroup_wrapper() -> None:
    guest = _read("lima/guest_formal_exec.sh")
    for needle in (
        "set -euo pipefail",
        "scripts/with_native_cgroup.sh",
        "cgroup2fs",
        "XDG_RUNTIME_DIR",
        "systemctl --user is-system-running",
        "cgroup.controllers",
        "8589934592",
        ".native-deps/install/autopcg/bin/autopcg-native-resource-launcher",
        "mountpoint -q /results",
        "ATSOLVER_NATIVE_CGROUP_PARENT",
    ):
        assert needle in guest, needle
    assert guest.rstrip().endswith('exec bash "$code_root/scripts/with_native_cgroup.sh" "$@"')

    host = _read("lima/lima_formal.sh")
    for needle in (
        "set -euo pipefail",
        "lima/guest_formal_exec.sh",
        "--workdir",
        "/opt/atsolver",
        "hw.memsize",
        "below 10 GiB",
        "--vm-type vz",
        "--source-commit=",
    ):
        assert needle in host, needle


def test_lima_wrappers_never_forward_or_name_provider_keys() -> None:
    scripts = sorted(LIMA.glob("*.sh"))
    assert scripts
    key_pattern = re.compile(r"(GEMINI|GOOGLE|ANTHROPIC|OPENAI|MINIMAX_IO|MINIMAX|NVIDIA)_API_KEY")
    for path in scripts:
        text = path.read_text(encoding="utf-8")
        assert text.startswith("#!/usr/bin/env bash\n"), path.name
        assert "--preserve-env" not in text, path.name
        assert "--privileged" not in text, path.name
        assert "--cgroupns" not in text, path.name
        assert key_pattern.search(text) is None, path.name


def test_lima_template_reserves_headroom_and_isolates_the_checkout() -> None:
    template = _read("lima/atsolver-formal.yaml")
    memory = re.search(r'^memory:\s*"?(\d+)GiB"?', template, re.M)
    assert memory is not None
    assert int(memory.group(1)) >= 10

    assert "minimumLimaVersion" in template
    assert re.search(r"^base:", template, re.M) is None
    assert re.search(r"^\s*PYTHONPATH", template, re.M) is None
    assert "mountPoint: /opt/atsolver" not in template

    source_mount = re.search(
        r"mountPoint: /mnt/atsolver-src\n\s+writable: false", template
    )
    results_mount = re.search(r"mountPoint: /results\n\s+writable: true", template)
    assert source_mount is not None
    assert results_mount is not None
    assert template.count("mountPoint:") == 2

    assert "containerd:\n  system: false\n  user: false" in template
    assert "mode: system" in template
    assert "enable-linger" in template
    assert "cgroup2fs" in template
    assert "OMP_NUM_THREADS" in template


def test_lima_rsync_filter_excludes_build_products_secrets_and_caches() -> None:
    rules = [
        line.strip()
        for line in _read("lima/rsync-filter.txt").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    excluded = {rule[2:] for rule in rules if rule.startswith("- ")}
    for pattern in (
        ".git/",
        ".venv/",
        ".native-deps/",
        ".hypre-native-deps/",
        ".superlu-native-deps/",
        ".env*",
        "atsolver_secrets.env",
        "formal_results/",
        "formal-run/",
        "outputs/",
        "tmp/",
        "*.log",
        "/data/matrices/advisor/",
        "/data/matrices/suitesparse/",
    ):
        assert pattern in excluded, pattern
    assert rules.index("+ /.env.example") < rules.index("- .env*")
    assert rules.index("+ /reports/README.md") < rules.index("- /reports/*")


def test_lima_is_outside_the_implementation_snapshot_and_docker_is_gone() -> None:
    assert not any(pattern.startswith("lima/") for pattern in SOURCE_PATTERNS)
    assert not any(pattern.startswith("docker/") for pattern in SOURCE_PATTERNS)
    snapshot = build_implementation_snapshot(repo_root=ROOT, label="lima-test")
    assert not any(record["path"].startswith("lima/") for record in snapshot["files"])

    assert not (ROOT / "docker").exists()
    assert not (ROOT / ".dockerignore").exists()
    assert not (ROOT / "docs/LOCAL_DOCKER_FORMAL.md").exists()
    assert (ROOT / "docs/LOCAL_LIMA_FORMAL.md").is_file()


def test_lima_bootstrap_orders_sync_build_inputs_then_tests() -> None:
    bootstrap = _read("lima/guest_bootstrap.sh")
    steps = [
        "rsync -a --delete",
        "make install",
        "make native-build",
        "build_mfem_assembly.sh",
        "download_matrix_registry",
        "fetch_suitesparse.py",
        "prepare_advisor_mfem_inputs.py",
        "check_population_inputs.py",
        "make compile",
        "make test",
    ]
    positions = [bootstrap.index(step) for step in steps]
    assert positions == sorted(positions)
    assert "/mnt/atsolver-src" in bootstrap
    assert "/opt/atsolver" in bootstrap
    assert "rsync-filter.txt" in bootstrap
    assert "--allow-network" in bootstrap
    assert "matrix_registry.submission_frozen_candidate.json" in bootstrap
    # OMP_NUM_THREADS=1 in the guest makes GNU nproc report 1 CPU.
    assert "getconf _NPROCESSORS_ONLN" in bootstrap
    assert "jobs=$(nproc)" not in bootstrap


def test_lima_formal_smoke_requires_cgroup_receipts() -> None:
    smoke = _read("lima/guest_formal_smoke.sh")
    for needle in (
        "four_workload_numeric_smoke.source.candidate.json",
        "build_final_native_pilot_plan.py",
        "build_implementation_snapshot",
        "--protocol-sha256",
        "--allow-development-draft",
        '"formal": *true',
        '"formal": *false',
        "cgroup_v2_memory_peak_charge",
        "linux_process_group_rss_polling",
        "ATSOLVER_NATIVE_CGROUP_PARENT",
    ):
        assert needle in smoke, needle


def test_release_audit_syntax_checks_lima_scripts() -> None:
    makefile = _read("Makefile")
    assert "find scripts lima -type f -name '*.sh'" in makefile
    assert "lima-formal-smoke:" in makefile
    assert "lima/guest_formal_smoke.sh /results/formal-smoke" in makefile
