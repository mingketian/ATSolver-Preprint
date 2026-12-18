#!/usr/bin/env python3
"""Run a spec, and recover from a SuperLU_MT library failure on serial SuperLU.

SuperLU_MT preallocates factor storage and cannot grow it.  On matrices whose
fill-in exceeds its estimate it aborts at setup even though every parameter was
legal.  Serial SuperLU manages that memory dynamically and does not have the
failure mode, so this wrapper re-runs the same recommendation there.

Only a library or protocol failure triggers the recovery.  A singular matrix, a
non-converging iteration, and a timeout are real answers about the problem and
the configuration; retrying them on another build would be dishonest, so they
are reported as-is.

Every other backend, including HYPRE, runs exactly once.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
RUNNER = HERE / "run_trusted_workload.py"

# The three fields SuperLU_MT exposes that serial SuperLU does not.  The four
# that remain carry identical names and meanings in both libraries.
MT_ONLY_FIELDS = ("threads", "panel_size", "relax")
SERIAL_FIELDS = frozenset(
    {"column_ordering", "equilibration", "symmetric_mode", "diagonal_pivot_threshold"}
)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text())


def spec_backend(spec: dict) -> str | None:
    backends = spec.get("backends") or []
    if len(backends) != 1:
        return None
    return backends[0].get("kind")


def is_infrastructure_failure(result_path: Path, audit_path: Path) -> tuple[bool, str]:
    """Did the native library or its protocol fail, as opposed to the maths?"""

    if result_path.exists():
        public = load_json(result_path)
        for entry in public.get("events") or []:
            payload = (entry.get("event") or {}).get("payload") or {}
            if payload.get("infrastructure_failure") is True:
                return True, str(payload.get("failure_type") or "infrastructure_failure")
        return False, ""
    # The runner raised before writing a public record; it still wrote a failure
    # envelope to the audit path.
    if audit_path.exists():
        envelope = load_json(audit_path)
        failure = envelope.get("failure") or {}
        message = str(failure.get("message") or "")
        for marker in (
            "native_protocol_or_process_failure",
            "native_process_failure",
            "session build receipt",
            "bootstrap_failed",
        ):
            if marker in message:
                return True, marker
        return False, message
    return False, "the runner produced no record at all"


def to_serial(spec: dict, executable: Path, receipt: Path) -> dict:
    """Rewrite a SuperLU_MT spec onto the serial driver."""

    out = json.loads(json.dumps(spec))
    backend = out["backends"][0]
    backend["kind"] = "superlu_serial_session"
    backend["executable"] = str(executable)
    backend["build_receipt"] = str(receipt)
    for step in out["steps"]:
        solver = (step.get("action") or {}).get("solver")
        if not solver or solver.get("backend") != "superlu_mt_session":
            continue
        configuration = solver["configuration"]
        remaining = {
            key: value
            for key, value in configuration.items()
            if key not in MT_ONLY_FIELDS
        }
        if set(remaining) != SERIAL_FIELDS:
            raise SystemExit(
                "cannot project this SuperLU_MT configuration onto serial "
                f"SuperLU: unexpected fields {sorted(set(remaining) - SERIAL_FIELDS)}"
            )
        solver["backend"] = "superlu_serial_session"
        solver["configuration"] = remaining
    return out


def run_once(spec: Path, output: Path, audit: Path, passthrough: list[str]) -> int:
    command = [
        sys.executable,
        str(RUNNER),
        "--spec",
        str(spec),
        "--output",
        str(output),
        "--audit-output",
        str(audit),
        *passthrough,
    ]
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.stdout.strip():
        print(completed.stdout.rstrip())
    if completed.returncode != 0 and completed.stderr.strip():
        # Keep the last few lines; the full traceback is rarely the useful part.
        tail = completed.stderr.rstrip().splitlines()[-3:]
        print("\n".join(tail), file=sys.stderr)
    return completed.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path, required=True)
    parser.add_argument(
        "--resource-mode", choices=("formal", "development"), required=True
    )
    parser.add_argument("--cgroup-parent", type=Path)
    parser.add_argument("--resource-launcher", type=Path)
    parser.add_argument("--resource-launcher-sha256")
    parser.add_argument("--serial-executable", type=Path)
    parser.add_argument("--serial-receipt", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    for path in (args.spec, args.output, args.audit_output):
        if not path.is_absolute():
            parser.error(f"path must be absolute: {path}")

    passthrough = ["--resource-mode", args.resource_mode]
    if args.cgroup_parent:
        passthrough += ["--cgroup-parent", str(args.cgroup_parent.resolve())]
    if args.resource_launcher:
        passthrough += ["--resource-launcher", str(args.resource_launcher.resolve())]
    if args.resource_launcher_sha256:
        passthrough += ["--resource-launcher-sha256", args.resource_launcher_sha256]
    if args.overwrite:
        passthrough.append("--overwrite")

    spec = load_json(args.spec)
    backend = spec_backend(spec)

    code = run_once(args.spec, args.output, args.audit_output, passthrough)
    if backend != "superlu_mt_session":
        if backend is None:
            print(
                "note: spec does not advertise exactly one backend; ran it "
                "unchanged with no fallback",
                file=sys.stderr,
            )
        return code

    failed, reason = is_infrastructure_failure(args.output, args.audit_output)
    if not failed:
        return code

    # Locate the serial driver.  By default it sits next to the MT one.
    mt_executable = Path(spec["backends"][0]["executable"])
    executable = args.serial_executable or (
        mt_executable.parent / "autopcg-superlu-serial-session"
    )
    receipt = args.serial_receipt or Path(str(executable) + ".receipt.json")
    if not executable.exists() or not receipt.exists():
        print(
            f"SuperLU_MT failed ({reason}) but the serial driver is not built.\n"
            f"  expected: {executable}\n"
            "  run scripts/build_superlu_serial_session_backend.sh, or pass "
            "--serial-executable and --serial-receipt",
            file=sys.stderr,
        )
        return code or 1

    print(
        f"SuperLU_MT failed with {reason}; re-running the same configuration on "
        "serial SuperLU (threads, panel_size, and relax dropped)",
        file=sys.stderr,
    )

    mt_output = args.output.with_suffix(args.output.suffix + ".superlu_mt")
    mt_audit = args.audit_output.with_suffix(args.audit_output.suffix + ".superlu_mt")
    for source, destination in ((args.output, mt_output), (args.audit_output, mt_audit)):
        if source.exists():
            destination.write_bytes(source.read_bytes())
            source.unlink()

    serial_spec_path = args.spec.with_suffix(args.spec.suffix + ".serial_fallback")
    serial_spec_path.write_text(
        json.dumps(to_serial(spec, executable, receipt), indent=2, sort_keys=True) + "\n"
    )
    code = run_once(serial_spec_path, args.output, args.audit_output, passthrough)

    print(
        json.dumps(
            {
                "superlu_mt_fallback_used": True,
                "superlu_mt_failure": reason,
                "superlu_mt_record": str(mt_output),
                "serial_spec": str(serial_spec_path),
                "final_record": str(args.output),
            },
            indent=2,
        )
    )
    return code


if __name__ == "__main__":
    raise SystemExit(main())
