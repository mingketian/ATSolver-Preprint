"""Hash the exact implementation inputs used by a development or formal campaign."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

from agentic_solver.formal_protocol.manifest import canonical_sha256


SOURCE_PATTERNS = (
    "src/agentic_solver/cli/*formal*.py",
    "src/agentic_solver/cli/build_external_stress_appendix_plan.py",
    "src/agentic_solver/cli/build_legacy_167_development_plan.py",
    "src/agentic_solver/cli/build_paper320_compatibility_plan.py",
    "src/agentic_solver/cli/build_unified_benchmark_plan.py",
    "src/agentic_solver/cli/augment_formal_population.py",
    "src/agentic_solver/cli/download_external_stress_matrices.py",
    "src/agentic_solver/cli/postflight_final_native_campaign.py",
    "src/agentic_solver/cli/run_final_research_study.py",
    "src/agentic_solver/formal_protocol/*.py",
    "src/agentic_solver/backends/*.py",
    "src/agentic_solver/providers/*.py",
    "src/agentic_solver/evidence/*.py",
    "src/agentic_solver/validation/*.py",
    "src/agentic_solver/workflows/*.py",
    "src/agentic_solver/benchmark/*.py",
    "src/agentic_solver/matrix_cases/*.py",
    "src/agentic_solver/profiling/*.py",
    "src/agentic_solver/tracing/*.py",
    "src/agentic_solver/config.py",
    "src/agentic_solver/schemas.py",
    "src/agentic_solver/solver_policy.py",
    "src/agentic_linear_solver/*.py",
    "native/**/*.c",
    "native/**/*.cpp",
    "native/**/*.hpp",
    "native/**/CMakeLists.txt",
    "scripts/build_all.sh",
    "scripts/build_atsolver_native_platform.sh",
    "scripts/build_native_resource_launcher.sh",
    "scripts/build_mfem_assembly.sh",
    "scripts/build_final_core_comparison_plans.py",
    "scripts/build_final_mechanism_plans.py",
    "scripts/prepare_final_research_study.py",
    "scripts/prepare_final_dependent_study_assets.py",
    "scripts/prepare_final_rq2_feedback_assets.py",
    "scripts/prepare_final_rq3_m_control_assets.py",
    "scripts/build_final_native_pilot_plan.py",
    "scripts/build_advisor_base_plan.py",
    "scripts/build_advisor_rq_plans.py",
    "scripts/build_contribution_plans.py",
    "scripts/bind_c4_experience_plan.py",
    "scripts/prepare_c4_experience_assets.py",
    "scripts/prepare_finalized_paper_study.py",
    "scripts/prepare_advisor_mfem_inputs.py",
    "scripts/reprobe_c3_resource_routes.py",
    "scripts/finalize_native_rag_artifacts.sh",
    "scripts/run_final_core_system.py",
    "scripts/run_final_core_system_secure_prompt.sh",
    "scripts/run_final_native_pilot_secure_prompt.sh",
    "scripts/run_final_native_rag_corpus_secure_prompt.sh",
    "scripts/run_final_native_rag_pipeline.sh",
    "scripts/run_formal_rag_rq4_secure_prompt.sh",
    "scripts/run_formal_rag_deployment_secure_prompt.sh",
    "scripts/run_final_research_study_secure_prompt.sh",
    "scripts/with_native_cgroup.sh",
    "scripts/with_native_slurm_step.sh",
    "scripts/compare_final_core_systems.py",
)

SNAPSHOT_SCHEMA_VERSION = "formal-implementation-snapshot-v3"


def build_implementation_snapshot(*, repo_root: Path, label: str) -> dict:
    """Build a code-bound snapshot whose hash is independent of host metadata."""
    root = repo_root.resolve()
    files = sorted(
        {
            path.resolve()
            for pattern in SOURCE_PATTERNS
            for path in root.glob(pattern)
            if path.is_file()
        }
    )
    if not files:
        raise ValueError("no formal implementation files were discovered")
    records = [
        {
            "path": str(path.relative_to(root)),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "size_bytes": path.stat().st_size,
        }
        for path in files
    ]
    code_identity = {
        "schema_version": SNAPSHOT_SCHEMA_VERSION,
        "source_patterns": list(SOURCE_PATTERNS),
        "files": records,
    }
    executable = Path(sys.executable).resolve()
    try:
        executable_display = str(executable.relative_to(root))
        executable_scope = "repo_relative"
    except ValueError:
        # The exact interpreter version and implementation are already recorded.
        # A host-absolute path adds no code identity but can expose an author
        # username in a double-blind artifact.
        executable_display = executable.name
        executable_scope = "external_basename"
    payload = {
        **code_identity,
        "label": label,
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "executable": executable_display,
        "executable_scope": executable_scope,
        "file_count": len(records),
    }
    payload["snapshot_sha256"] = canonical_sha256(code_identity)
    return payload


def current_implementation_snapshot(*, label: str = "runtime-verification") -> dict:
    """Hash the repository that supplied this imported implementation."""
    repo_root = Path(__file__).resolve().parents[3]
    return build_implementation_snapshot(repo_root=repo_root, label=label)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--label", default="formal-implementation-snapshot")
    args = parser.parse_args(argv)
    try:
        payload = build_implementation_snapshot(repo_root=args.repo_root, label=args.label)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "file_count": payload["file_count"],
                "snapshot_sha256": payload["snapshot_sha256"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
