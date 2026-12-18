"""Write a machine-readable and human-readable formal protocol readiness audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentic_solver.formal_protocol.readiness import audit_readiness


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--result-root", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    checks = audit_readiness(args.repo_root, result_root=args.result_root)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = [check.model_dump(mode="json") for check in checks]
    (args.output_dir / "formal_protocol_readiness.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    lines = ["# Formal Protocol Readiness Audit", "", "Development evidence is not formal-result evidence.", ""]
    for check in checks:
        mark = "PASS" if check.status == "pass" else "BLOCKED"
        lines.extend([f"## {check.check_id}: {mark}", "", check.description, ""])
        if check.blocking_reason:
            lines.extend([f"Blocking reason: `{check.blocking_reason}`", ""])
        if check.evidence_artifacts:
            lines.extend(["Evidence:", *[f"- `{path}`" for path in check.evidence_artifacts], ""])
    passed = sum(check.status == "pass" for check in checks)
    lines.extend(["## Summary", "", f"Passed factual gates: **{passed}/{len(checks)}**.", ""])
    (args.output_dir / "FORMAL_PROTOCOL_READINESS.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"passed": passed, "total": len(checks), "output_dir": str(args.output_dir)}))
    return 0 if passed == len(checks) else 2


if __name__ == "__main__":
    raise SystemExit(main())
